"""Long-running HTTP API: thin routes over the existing ingest/index/answer/evaluate functions.

Ingestion is async: /v1/ingest and /v1/index validate the source
synchronously (so a bad request still gets an immediate 400/404, exactly
as before) then enqueue a job and return 202 -- the real dispatch/
build_index work happens in the separate worker process (worker.py),
never during a request."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from pydantic import BaseModel, Field

from citesearch.access import caller_labels
from citesearch.answer import answer
from citesearch.bm25_index import get_bm25_index
from citesearch.config import get_settings
from citesearch.evaluate import run_evaluation, summarize
from citesearch.errors_http import HttpError, http_error_handler
from citesearch.routes.health import router as health_router
from citesearch.routes.ingest import router as ingest_router
from citesearch.routes.ground import router as ground_router
from citesearch.index import load_index
from citesearch.ingest import (
    PathSecurityError,
    UnsupportedFileTypeError,
    UrlSecurityError,
)
from citesearch.jobs import (
    JobStoreError,
    close_async_cache_client,
)
from citesearch.llm import LLMUnavailableError
from citesearch.queue import close_publisher
from citesearch.reranker import DEFAULT_RERANKER_MODEL, get_reranker
from citesearch.router import Turn
from citesearch.seed import seed_if_needed
from citesearch.tracing import configure_logging, configure_metrics, configure_tracing

logger = logging.getLogger(__name__)

# uvicorn only configures its own loggers (uvicorn, uvicorn.access), never
# arbitrary app loggers -- without this, seed.py's INFO-level progress logs
# are silently dropped by the default root logger (WARNING threshold).
_package_logger = logging.getLogger("citesearch")
if not _package_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    _package_logger.addHandler(_handler)
_package_logger.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_tracing("citesearch-app", get_settings())
    configure_logging("citesearch-app", get_settings())
    configure_metrics("citesearch-app", get_settings())
    settings = get_settings()
    seed_if_needed(settings)
    if settings.rerank_enabled:
        # Loads the CrossEncoder model once at startup instead of on the
        # first real request -- get_reranker is itself lru_cache'd, so this
        # just moves the one-time load cost off the user's first message.
        get_reranker(DEFAULT_RERANKER_MODEL)
    # Same reasoning, applied to the Chroma/BM25 resident caches added in
    # this branch -- moves their one-time construction cost off the first
    # real /v1/ask request instead of paying it on the user's behalf.
    # Best-effort: a broken index directory or an unreadable cache entry
    # must not crash startup -- the first real request rebuilds anyway.
    try:
        load_index(settings)
        get_bm25_index(settings)
    except Exception:
        logger.warning("Warming the resident index/BM25 caches failed; continuing without warm-up.", exc_info=True)
    yield
    await close_publisher()
    await close_async_cache_client()

GOLDEN_QUESTIONS_PATH = Path("evals/golden_questions.yaml")

app = FastAPI(title="citesearch", lifespan=lifespan)
app.include_router(ground_router)
app.include_router(health_router)
app.include_router(ingest_router)
app.add_exception_handler(HttpError, http_error_handler)

FastAPIInstrumentor.instrument_app(app)


@app.exception_handler(PathSecurityError)
@app.exception_handler(UrlSecurityError)
@app.exception_handler(UnsupportedFileTypeError)
def _bad_request_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(FileNotFoundError)
def _not_found_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(JobStoreError)
@app.exception_handler(LLMUnavailableError)
def _service_unavailable_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


MAX_QUERY_CHARS = 4000  # same bound as a history turn
MAX_K = 50  # the retrieval candidate pool's default size


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    k: int = Field(default=5, ge=1, le=MAX_K)
    history: list[Turn] = Field(default=[], max_length=50)
    session_id: str | None = None
    labels: list[str] | None = Field(default=None, max_length=50)
    audience: str | None = Field(default=None, max_length=50)
    include_superseded: bool = False


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    kind: Literal["answer", "refusal", "chitchat", "meta"]


@app.post("/v1/ask")
def ask(request: AskRequest) -> AskResponse:
    if request.session_id is not None:
        # Lets Tempo group every trace in one chat conversation together
        # (TraceQL `span.session.id = ...`) -- any span in the trace carries
        # this, so setting it once here is enough, no propagation needed.
        trace.get_current_span().set_attribute("session.id", request.session_id)
    result = answer(
        request.query,
        get_settings(),
        k=request.k,
        history=request.history,
        labels=caller_labels(request.labels, request.audience),
        include_superseded=request.include_superseded,
    )
    return AskResponse(answer=result.text, citations=result.citations, kind=result.kind)


class EvaluateRequest(BaseModel):
    embeddings: Literal["ollama", "huggingface"] | None = None
    hybrid_alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    rerank_enabled: bool | None = None
    query_rewrite_enabled: bool | None = None


class JudgeScoreOut(BaseModel):
    accuracy: float
    answer_relevance: float
    context_relevance: float
    completeness: float
    justification: str


class EvalResultOut(BaseModel):
    question: str
    score: JudgeScoreOut | None
    error: str | None
    intent: str | None = None
    expected_intent: str | None = None
    latency_seconds: float | None = None


class EvaluateSummaryOut(BaseModel):
    intent_accuracy: float | None
    p50_latency_seconds: float | None
    p95_latency_seconds: float | None


class EvaluateResponse(BaseModel):
    results: list[EvalResultOut]
    summary: EvaluateSummaryOut


@app.post("/v1/evaluate")
def evaluate(request: EvaluateRequest) -> EvaluateResponse:
    settings = get_settings()
    overrides = {}
    if request.embeddings:
        overrides["embeddings_backend"] = request.embeddings
    if request.hybrid_alpha is not None:
        overrides["hybrid_alpha"] = request.hybrid_alpha
    if request.rerank_enabled is not None:
        overrides["rerank_enabled"] = request.rerank_enabled
    if request.query_rewrite_enabled is not None:
        overrides["query_rewrite_enabled"] = request.query_rewrite_enabled
    if overrides:
        settings = settings.model_copy(update=overrides)

    results = run_evaluation(settings, GOLDEN_QUESTIONS_PATH)
    summary = EvaluateSummaryOut(**summarize(results))
    return EvaluateResponse(
        results=[
            EvalResultOut(
                question=r.question,
                score=JudgeScoreOut(**vars(r.score)) if r.score else None,
                error=r.error,
                intent=r.intent,
                expected_intent=r.expected_intent,
                latency_seconds=r.latency_seconds,
            )
            for r in results
        ],
        summary=summary,
    )

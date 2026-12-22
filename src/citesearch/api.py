"""Long-running HTTP API: thin routes over the existing ingest/index/answer/evaluate functions.

Ingestion is async: /v1/ingest and /v1/index validate the source
synchronously (so a bad request still gets an immediate 400/404, exactly
as before) then enqueue a job and return 202 -- the real dispatch/
build_index work happens in the separate worker process (worker.py),
never during a request."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from citesearch.bm25_index import get_bm25_index
from citesearch.config import get_settings
from citesearch.errors_http import HttpError, http_error_handler
from citesearch.routes.ask import router as ask_router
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
app.include_router(ask_router)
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

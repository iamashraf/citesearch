"""Question-answering routes: /v1/ask and /v1/evaluate."""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends
from opentelemetry import trace
from pydantic import BaseModel, Field

from citesearch.access import caller_labels
from citesearch.config import Settings, get_settings
from citesearch.deps import Answerer, Evaluator, get_answerer, get_evaluator, body_docs, json_body
from citesearch.errors_http import error_responses
from citesearch.evaluate import summarize
from citesearch.router import Turn
from citesearch.security import Role, require

GOLDEN_QUESTIONS_PATH = Path("evals/golden_questions.yaml")
MAX_QUERY_CHARS = 4000  # same bound as a history turn
MAX_K = 50  # the retrieval candidate pool's default size

router = APIRouter(dependencies=[Depends(require(Role.API))])


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    k: int = Field(default=5, ge=1, le=MAX_K)
    history: list[Turn] = Field(default=[], max_length=50)
    session_id: str | None = None
    labels: list[str] | None = Field(default=None, max_length=50)
    audience: str | None = Field(default=None, max_length=50)
    include_superseded: bool = False


ask_body = json_body(AskRequest)


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    kind: Literal["answer", "refusal", "chitchat", "meta"]


@router.post("/v1/ask", openapi_extra=body_docs(AskRequest), responses=error_responses(401, 415, 422, 503))
def ask(
    request: AskRequest = Depends(ask_body), settings: Settings = Depends(get_settings), answerer: Answerer = Depends(get_answerer)
) -> AskResponse:
    if request.session_id is not None:
        # Lets Tempo group every trace in one chat conversation together (TraceQL `span.session.id = ...`).
        trace.get_current_span().set_attribute("session.id", request.session_id)
    result = answerer(
        request.query,
        settings,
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


evaluate_body = json_body(EvaluateRequest)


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


@router.post("/v1/evaluate", openapi_extra=body_docs(EvaluateRequest), responses=error_responses(401, 415, 422, 503))
def evaluate(
    request: EvaluateRequest = Depends(evaluate_body), settings: Settings = Depends(get_settings), evaluator: Evaluator = Depends(get_evaluator)
) -> EvaluateResponse:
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

    results = evaluator(settings, GOLDEN_QUESTIONS_PATH)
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

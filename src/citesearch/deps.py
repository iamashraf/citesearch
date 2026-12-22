"""The collaborators route handlers receive through Depends, so tests override them instead of patching modules."""

from collections.abc import Awaitable, Callable
from pathlib import Path

from fastapi import Depends, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ValidationError

from citesearch.answer import AnswerResult, answer
from citesearch.config import Settings, get_settings
from citesearch.enqueue import Publisher
from citesearch.evaluate import EvalResult, run_evaluation
from citesearch.ground_service import Retriever
from citesearch.ingest import validate_source
from citesearch.jobs import JobStore, get_async_cache_client
from citesearch.queue import publish_ingest_job
from citesearch.retrieve import retrieve


Answerer = Callable[..., AnswerResult]
Evaluator = Callable[[Settings, Path], list[EvalResult]]


def json_body[M: BaseModel](model: type[M]) -> Callable[[Request], Awaitable[M]]:
    """Parses the body inside a dependency: FastAPI decodes a body parameter before any auth dependency runs, so unauthenticated bad JSON would get a 422."""

    async def parse(request: Request) -> M:
        try:
            return model.model_validate_json(await request.body())
        except ValidationError as error:
            raise RequestValidationError([{**e, "loc": ("body", *e["loc"])} for e in error.errors(include_url=False)]) from None

    return parse


def get_retriever() -> Retriever:
    return retrieve


def get_job_store(settings: Settings = Depends(get_settings)) -> JobStore:
    return JobStore(get_async_cache_client(settings))


def get_publisher() -> Publisher:
    return publish_ingest_job


def get_source_validator() -> Callable[[str], None]:
    return validate_source


def get_answerer() -> Answerer:
    return answer


def get_evaluator() -> Evaluator:
    return run_evaluation

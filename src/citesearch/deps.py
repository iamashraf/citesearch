"""The collaborators route handlers receive through Depends, so tests override them instead of patching modules."""

from collections.abc import Callable
from pathlib import Path

from fastapi import Depends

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

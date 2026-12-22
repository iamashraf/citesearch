"""Ingestion and job-status routes. Ingestion is async: a request is validated, enqueued and answered 202."""

import uuid

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from citesearch.config import Settings, get_settings
from citesearch.deps import get_job_store, get_publisher, get_source_validator, body_docs, json_body
from citesearch.enqueue import Publisher, enqueue_job
from citesearch.errors_http import HttpError, error_responses, log_failure
from citesearch.jobs import JobStore
from citesearch.queue import QueuePublishError
from citesearch.security import Role, require

router = APIRouter()


class IngestRequest(BaseModel):
    source: str = Field(min_length=1)


ingest_body = json_body(IngestRequest)


class JobAcceptedResponse(BaseModel):
    job_id: str
    status: str


class JobStatusResponse(BaseModel):
    job_id: str
    kind: str
    source: str | None
    status: str
    result: dict | None
    error: str | None


class JobListItem(JobStatusResponse):
    created_at: str
    updated_at: str


class JobListResponse(BaseModel):
    jobs: list[JobListItem]


async def _accept(
    request: Request, store: JobStore, publish: Publisher, settings: Settings, kind: str, source: str | None
) -> JobAcceptedResponse:
    try:
        job_id = await enqueue_job(store, publish, settings, kind, source)
    except QueuePublishError as exc:
        log_failure(request, exc, str(exc))
        raise HttpError(503, "queue_unavailable") from exc
    return JobAcceptedResponse(job_id=job_id, status="queued")


@router.post(
    "/v1/ingest",
    status_code=202,
    dependencies=[Depends(require(Role.WRITE))],
    openapi_extra=body_docs(IngestRequest),
    responses=error_responses(400, 401, 404, 415, 422, 503),
)
async def ingest(
    http_request: Request,
    request: IngestRequest = Depends(ingest_body),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    publish: Publisher = Depends(get_publisher),
    validate=Depends(get_source_validator),
) -> JobAcceptedResponse:
    try:
        validate(request.source)
    except FileNotFoundError as exc:  # only here is a missing file the caller's mistake; elsewhere it is a server fault
        log_failure(http_request, exc)
        raise HttpError(404, "not_found") from exc
    return await _accept(http_request, store, publish, settings, "ingest", request.source)


@router.post("/v1/index", status_code=202, dependencies=[Depends(require(Role.WRITE))], responses=error_responses(401, 503))
async def index(
    request: Request,
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    publish: Publisher = Depends(get_publisher),
) -> JobAcceptedResponse:
    """Enqueues a bulk re-index of everything under docs_dir; the worker discovers and dispatches the files."""
    return await _accept(request, store, publish, settings, "index", None)


@router.get("/v1/jobs", dependencies=[Depends(require(Role.API))], responses=error_responses(401, 422, 503))
async def get_jobs(limit: int = Query(default=50, ge=1, le=200), store: JobStore = Depends(get_job_store)) -> JobListResponse:
    return JobListResponse(jobs=[JobListItem(**job) for job in await store.list(limit)])


@router.get("/v1/jobs/{job_id}", dependencies=[Depends(require(Role.API))], responses=error_responses(401, 404, 503))
async def get_job_status(job_id: str, store: JobStore = Depends(get_job_store)) -> JobStatusResponse:
    try:
        job_id = str(uuid.UUID(job_id))
    except ValueError:
        raise HttpError(404, "not_found") from None
    job = await store.get(job_id)
    if job is None:
        raise HttpError(404, "not_found")
    return JobStatusResponse(**job)

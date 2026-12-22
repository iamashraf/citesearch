"""Accepting an ingestion job: record it, then hand it to the queue the worker reads."""

import logging
import uuid
from collections.abc import Awaitable, Callable

from citesearch.config import Settings
from citesearch.jobs import JobStore
from citesearch.queue import QueuePublishError

logger = logging.getLogger(__name__)

Publisher = Callable[..., Awaitable[None]]


async def enqueue_job(store: JobStore, publish: Publisher, settings: Settings, kind: str, source: str | None) -> str:
    """Returns the job id; a failed publish marks the job failed and raises QueuePublishError."""
    job_id = str(uuid.uuid4())
    await store.create(job_id, kind, source)
    try:
        await publish(settings, job_id, kind=kind, source=source)
    except QueuePublishError as exc:
        try:
            await store.update(job_id, status="failed", error=str(exc))
        except Exception:
            logger.warning("Failed to mark job %s failed after a publish error", job_id, exc_info=True)
        raise
    return job_id

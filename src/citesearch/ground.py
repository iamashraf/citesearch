"""Evidence-first grounding provider (contract v0.1): verbatim, hashed, labelled chunks and never prose."""

import asyncio
import hashlib
import logging
import threading
import unicodedata
from datetime import date
from functools import lru_cache, partial
from importlib.metadata import version

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from citesearch.access import caller_labels
from citesearch.config import Settings, get_settings
from citesearch.index import get_index_generation, markdown_heading_prefix
from citesearch.ingest import display_source
from citesearch.retrieve import retrieve

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 300
PROVIDER = {"name": "citesearch", "version": version("citesearch")}
UNAVAILABLE = {"error": "unavailable"}

router = APIRouter()


class Unavailable(Exception):
    """A retrieval side failed, so an empty result would be a lie."""


class GroundRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    labels: list[str] = Field(min_length=1)
    deadline_ms: int = Field(ge=1)
    include_superseded: bool = False
    max_items: int | None = Field(default=None, ge=1)
    want_draft: bool = False  # no draft is ever produced
    as_of: date | None = None  # the data cannot say when a document was superseded
    tags: list[str] = []  # chunks carry no tags

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("blank")
        return value

    @field_validator("as_of", "tags")
    @classmethod
    def _unsupported(cls, value):
        if value:
            raise ValueError("unsupported")
        return value


def normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _iso_date(value: object) -> str | None:
    try:
        return date.fromisoformat(str(value)).isoformat()
    except ValueError:
        return None


def _evidence(chunk: Document, score: float | None, settings: Settings) -> dict:
    meta = chunk.metadata
    heading = markdown_heading_prefix(meta)
    text = chunk.page_content.removeprefix(f"{heading}\n") if heading else chunk.page_content
    text = normalise(text)
    item = {
        "id": f"citesearch:{meta['source_doc_id']}#{meta['chunk_index']}",
        "text": text,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "document_id": display_source(str(meta["source"]), settings.docs_dir),
        "title": str(meta.get("title") or heading),
        "labels": sorted(label for label in str(meta.get("labels", "")).split("|") if label),
        "effective_date": _iso_date(meta.get("effective_date", "")),
        "superseded_by": meta.get("superseded_by") or None,
        "heading_path": heading,
    }
    if score is not None:
        item["score"] = score
    return item


def _response(settings: Settings, status: str, evidence: list[dict], reason: str | None = None) -> dict:
    body = {
        "status": status,
        "evidence": evidence,
        "index_version": str(get_index_generation(settings)),
        "provider": PROVIDER,
    }
    if reason:
        body["reason"] = reason
    return body


def _ground(request: GroundRequest, settings: Settings) -> dict:
    """Retrieval only: no router, rewrite, graph search, generation or answer cache."""
    k = min(request.max_items or settings.ground_default_items, settings.ground_max_items)
    chunks = retrieve(
        request.query,
        settings.model_copy(update={"graph_enabled": False}),
        k=k,
        labels=caller_labels(request.labels, None),
        include_superseded=request.include_superseded,
    )
    if chunks.degraded:
        raise Unavailable
    if not chunks:
        return _response(settings, "none", [], "not_in_corpus")
    scores = chunks.scores or [None] * len(chunks)
    if settings.ground_min_score is not None and scores[0] < settings.ground_min_score:
        return _response(settings, "none", [], "below_gate")
    return _response(settings, "found", [_evidence(c, s, settings) for c, s in zip(chunks, scores)])


@lru_cache
def _slots(size: int) -> threading.BoundedSemaphore:
    return threading.BoundedSemaphore(size)


def _release(slots: threading.BoundedSemaphore, work: asyncio.Future) -> None:
    """Frees the slot when the worker thread ends, not when the response is sent: a timed-out retrieve keeps running."""
    work.cancelled() or work.exception()
    slots.release()


def _invalid(error: ValidationError) -> JSONResponse:
    """A fixed body: pydantic's own would echo the query text."""
    first = error.errors()[0]
    field = "unknown_field" if first["type"] == "extra_forbidden" else ".".join(map(str, first["loc"])) or "body"
    return JSONResponse(status_code=422, content={"error": "invalid", "field": field})


@router.post("/v1/ground")
async def ground(http_request: Request) -> JSONResponse:
    try:
        request = GroundRequest.model_validate_json(await http_request.body())
    except ValidationError as error:
        return _invalid(error)
    settings = get_settings()
    slots = _slots(settings.ground_max_concurrency)
    if not slots.acquire(blocking=False):
        return JSONResponse(status_code=429, content={"error": "busy"}, headers={"Retry-After": "1"})
    work = asyncio.ensure_future(asyncio.to_thread(_ground, request, settings))
    work.add_done_callback(partial(_release, slots))
    try:
        return JSONResponse(await asyncio.wait_for(asyncio.shield(work), request.deadline_ms / 1000))
    except TimeoutError:
        return JSONResponse(_response(settings, "none", [], "deadline"))
    except Exception as error:
        logger.warning("ground unavailable: %s", type(error).__name__)
        return JSONResponse(status_code=503, content=UNAVAILABLE)

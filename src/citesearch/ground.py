"""Evidence-first grounding provider (contract v0.2-draft): verbatim, hashed, labelled chunks and never prose."""

import asyncio
import hashlib
import hmac
import logging
import re
import threading
import time
import unicodedata
import uuid
from collections.abc import Awaitable, Callable
from datetime import date
from functools import lru_cache, partial
from importlib.metadata import version

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from citesearch.access import caller_labels
from citesearch.config import Settings, get_settings
from citesearch.embeddings import get_embeddings
from citesearch.index import CHUNK_SIZE, get_chunk_count, get_index_generation, list_labels, markdown_heading_prefix
from citesearch.ingest import display_source
from citesearch.retrieve import retrieve

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 300
PROVIDER = {"name": "citesearch", "version": version("citesearch")}
RETRY_MS = 1000
TRACEPARENT = re.compile(r"(?!ff)[0-9a-f]{2}-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}")

router = APIRouter()


class Unavailable(Exception):
    """A retrieval side failed, so an empty result would be a lie."""


class GroundRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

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
            raise PydanticCustomError("unsupported_field", "unsupported")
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


def _notes(request: GroundRequest, settings: Settings) -> list[str]:
    return [
        *(["rerank_skipped"] if not settings.rerank_enabled else []),
        *(["truncated"] if request.max_items and request.max_items > settings.ground_max_items else []),
    ]


def _response(
    settings: Settings, request: GroundRequest, status: str, evidence: list[dict], reason: str | None = None
) -> dict:
    body = {
        "status": status,
        "evidence": evidence,
        "index_version": str(get_index_generation(settings)),
        "provider": PROVIDER,
    }
    if reason:
        body["reason"] = reason
    if notes := _notes(request, settings):
        body["notes"] = notes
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
        return _response(settings, request, "none", [], "not_in_corpus")
    scores = chunks.scores or [None] * len(chunks)
    if settings.ground_min_score is not None and scores[0] < settings.ground_min_score:
        return _response(settings, request, "none", [], "below_gate")
    items = {}
    for chunk, score in zip(chunks, scores):
        item = _evidence(chunk, score, settings)
        items.setdefault(item["id"], item)  # ids are unique within a response
    return _response(settings, request, "found", list(items.values()))


@lru_cache
def _slots(size: int) -> threading.BoundedSemaphore:
    return threading.BoundedSemaphore(size)


def _release(slots: threading.BoundedSemaphore, work: asyncio.Future) -> None:
    """Frees the slot when the worker thread ends, not when the response is sent: a timed-out retrieve keeps running."""
    work.cancelled() or work.exception()
    slots.release()


def _read_token(settings: Settings) -> bytes | None:
    try:
        token = settings.ground_token_file.read_bytes().strip() if settings.ground_token_file else b""
    except OSError:
        return None
    return token or None


def _error(
    status: int, error: str, request_id: str | None = None, field: str | None = None, headers: dict[str, str] | None = None
) -> JSONResponse:
    """The one error body: {error, field?, retry_after_ms?, request_id?}, with Retry-After on 429 and 503."""
    body = {"error": error}
    if field:
        body["field"] = field
    headers = dict(headers or {})
    if status in (429, 503):
        headers["Retry-After"] = str(RETRY_MS // 1000)
    if status == 429:
        body["retry_after_ms"] = RETRY_MS
    if request_id:
        body["request_id"] = request_id
    return JSONResponse(status_code=status, content=body, headers=headers)


def _refuse(http_request: Request, settings: Settings, request_id: str) -> JSONResponse | None:
    """Fails closed: with no usable token the routes are 503, never open."""
    token = _read_token(settings)
    if token is None:
        return _error(503, "unavailable", request_id)
    scheme, _, given = http_request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() == "bearer" and hmac.compare_digest(given.encode(), token):
        return None
    return _error(401, "unauthorized", request_id, headers={"WWW-Authenticate": "Bearer"})


def _invalid(error: ValidationError, request_id: str) -> JSONResponse:
    """A fixed body: pydantic's own would echo the query text."""
    errors = error.errors()
    first = next((e for e in errors if e["type"] != "unsupported_field"), errors[0])
    field = ".".join(map(str, first["loc"])) or "body"
    return _error(422, "unsupported_field" if first["type"] == "unsupported_field" else "invalid", request_id, field)


def _trace_id(http_request: Request) -> str | None:
    """The W3C trace id of a well-formed traceparent header, else None. tracestate is not read: it holds vendor data."""
    match = TRACEPARENT.fullmatch(http_request.headers.get("traceparent", ""))
    return match[1] if match and match[1] != "0" * 32 else None


async def _logged(route: str, http_request: Request, handler: Callable[[Request, str], Awaitable[JSONResponse]]) -> JSONResponse:
    """One log line per call: status, request id, trace id and time. Never the query or the token."""
    request_id, started = uuid.uuid4().hex, time.monotonic()
    response = await handler(http_request, request_id)
    logger.info(
        "%s status=%d request_id=%s trace=%s ms=%d",
        route, response.status_code, request_id, _trace_id(http_request) or "-", (time.monotonic() - started) * 1000,
    )  # fmt: skip
    return response


@router.post("/v1/ground")
async def ground(http_request: Request) -> JSONResponse:
    return await _logged("ground", http_request, _ground_route)


async def _ground_route(http_request: Request, request_id: str) -> JSONResponse:
    settings = get_settings()
    if refused := _refuse(http_request, settings, request_id):
        return refused
    try:
        request = GroundRequest.model_validate_json(await http_request.body())
    except ValidationError as error:
        return _invalid(error, request_id)
    slots = _slots(settings.ground_max_concurrency)
    if not slots.acquire(blocking=False):
        return _error(429, "overloaded", request_id)
    work = asyncio.ensure_future(asyncio.to_thread(_ground, request, settings))
    work.add_done_callback(partial(_release, slots))
    try:
        body = await asyncio.wait_for(asyncio.shield(work), min(request.deadline_ms, settings.ground_max_deadline_ms) / 1000)
    except TimeoutError:
        body = _response(settings, request, "none", [], "deadline")
    except Exception as error:
        logger.warning("ground unavailable: %s", type(error).__name__)
        return _error(503, "unavailable", request_id)
    return JSONResponse({**body, "request_id": request_id})


def _capabilities(settings: Settings) -> dict:
    return {
        "contract": "0.2",
        "provider": PROVIDER,
        "provenance": "quotable",
        "labels": list_labels(settings),
        "tags": [],
        "limits": {
            "max_query_chars": MAX_QUERY_CHARS,
            "max_items": settings.ground_max_items,
            "max_item_chars": CHUNK_SIZE,
            "max_concurrency": settings.ground_max_concurrency,
            "max_deadline_ms": settings.ground_max_deadline_ms,
        },
        "supports": {"draft": False, "as_of": False, "include_superseded": True, "tags": False},
        "index_version": str(get_index_generation(settings)),
    }


@router.get("/v1/capabilities")
async def capabilities(http_request: Request) -> JSONResponse:
    return await _logged("capabilities", http_request, _capabilities_route)


async def _capabilities_route(http_request: Request, request_id: str) -> JSONResponse:
    settings = get_settings()
    if refused := _refuse(http_request, settings, request_id):
        return refused
    try:
        return JSONResponse(await asyncio.to_thread(_capabilities, settings))
    except Exception as error:
        logger.warning("capabilities unavailable: %s", type(error).__name__)
        return _error(503, "unavailable", request_id)


@router.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


def _probe(settings: Settings) -> None:
    get_chunk_count(settings)
    get_embeddings(settings).embed_query("ready")


@router.get("/readyz")
async def readyz() -> JSONResponse:
    """Open, and a real probe: the index answers a count and the embedding backend embeds."""
    try:
        await asyncio.to_thread(_probe, get_settings())
    except Exception as error:
        logger.warning("not ready: %s", type(error).__name__)
        return _error(503, "unavailable")
    return JSONResponse({"status": "ready"})

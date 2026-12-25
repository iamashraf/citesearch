"""Evidence-first grounding (contract v0.2): verbatim, hashed, labelled chunks and never prose. No HTTP types in here."""

import asyncio
import hashlib
import logging
import threading
import unicodedata
from collections.abc import Callable
from datetime import date
from functools import lru_cache, partial
from importlib.metadata import version

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import PydanticCustomError

from citesearch.access import _day, caller_labels, edition_of
from citesearch.config import Settings
from citesearch import ground_guard, ground_rail
from citesearch.ground_breaker import Breaker
from citesearch.embeddings import embed_query_cap, get_embeddings
from citesearch.documents_record import DOCUMENT_ID_PATTERN, allowed_labels, max_ingest_body_bytes
from citesearch.index import CHUNK_SIZE, get_index_version, list_labels, markdown_heading_prefix
from citesearch.ingest import display_source
from citesearch.retrieve import RetrievedChunks, VectorSearchFailed, fail_fast

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 300
PROBE_TEXT = "breaker probe"  # fixed: a probe never carries caller text
PROVIDER = {"name": "citesearch", "version": version("citesearch")}

Retriever = Callable[..., RetrievedChunks]


class Unavailable(Exception):
    """A retrieval side failed, so an empty result would be a lie. retry_after is the whole seconds a host should wait."""

    def __init__(self, retry_after: int = 1):
        super().__init__()
        self.retry_after = retry_after


class GroundRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    labels: list[str] = Field(min_length=1)
    deadline_ms: int = Field(ge=1)
    include_superseded: bool = False
    max_items: int | None = Field(default=None, ge=1)
    want_draft: bool = False  # no draft is ever produced
    as_of: str = Field(default=None)  # None only when absent: a sent null is 422 (the contract types it as a date string). A str, not a date: pydantic reads "1735689600" as an epoch date
    tags: list[str] = []  # chunks carry no tags

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("blank")
        if any(unicodedata.category(c) == "Cc" and c not in "\t\n\r" for c in value):
            raise ValueError("control character")
        return value

    @field_validator("as_of")
    @classmethod
    def _canonical_day(cls, value: str) -> str:
        if _day(value) is None:  # the round trip keeps out everything but YYYY-MM-DD
            raise ValueError("not a canonical date")
        return value

    @field_validator("tags")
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
    ingested = meta.get("doc_id")
    superseded_by, valid_until = edition_of(chunk, None)  # retrieve already stamped the state's fields onto the chunk
    item = {
        "id": f"citesearch:{ingested}@r{meta['doc_revision']}#{meta['chunk_index']}" if ingested else f"citesearch:{meta['source_doc_id']}#{meta['chunk_index']}",
        "text": text,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "document_id": ingested or display_source(str(meta["source"]), settings.docs_dir),
        "title": str(meta.get("title") or heading),
        "labels": sorted(label for label in str(meta.get("labels", "")).split("|") if label),
        "effective_date": _iso_date(meta.get("effective_date", "")),
        "superseded_by": superseded_by,
        "valid_until": valid_until,
        "heading_path": heading,
    }
    if score is not None:
        item["score"] = score
    return item


def _notes(request: GroundRequest, settings: Settings, flagged: str | None = None) -> list[str]:
    return [
        *(["rerank_skipped"] if not settings.rerank_enabled else []),
        *(["truncated"] if request.max_items and request.max_items > settings.ground_max_items else []),
        *([flagged] if flagged else []),
    ]


def _response(
    settings: Settings,
    request: GroundRequest,
    status: str,
    evidence: list[dict],
    reason: str | None = None,
    version: str | None = None,
    low_confidence: bool | None = None,
    flagged: str | None = None,
) -> dict:
    body = {
        "status": status,
        "evidence": evidence,
        "index_version": get_index_version(settings) if version is None else version,
        "provider": PROVIDER,
    }
    if reason:
        body["reason"] = reason
    if low_confidence is not None:
        body["low_confidence"] = low_confidence
    if notes := _notes(request, settings, flagged):
        body["notes"] = notes
    return body


def _ground(request: GroundRequest, settings: Settings, retrieve: Retriever, flagged: str | None = None) -> dict:
    """Runs one ground retrieval with the fail-fast embed settings, and puts the context back as it was."""
    cap, fast = embed_query_cap.set(settings.ground_embed_timeout_ms / 1000), fail_fast.set(True)
    try:
        return _retrieve_and_build(request, settings, retrieve, flagged)
    finally:
        embed_query_cap.reset(cap)
        fail_fast.reset(fast)


def _retrieve_and_build(request: GroundRequest, settings: Settings, retrieve: Retriever, flagged: str | None) -> dict:
    """Retrieval only: no router, rewrite, graph search, generation or answer cache."""
    k = min(request.max_items or settings.ground_default_items, settings.ground_max_items)
    version = get_index_version(settings)  # read before retrieval: a reply's version is never newer than its evidence
    breaker = _breaker(settings.ground_breaker_failures, settings.ground_breaker_open_seconds)
    try:
        chunks = retrieve(
            request.query,
            settings.model_copy(update={"graph_enabled": False}),
            k=k,
            labels=caller_labels(request.labels, None),
            include_superseded=request.include_superseded,
            as_of=request.as_of,
        )
    except VectorSearchFailed:
        breaker.failure()
        raise Unavailable from None
    breaker.success()
    if chunks.degraded:
        raise Unavailable
    if not chunks:
        return _response(settings, request, "none", [], "not_in_corpus", version)
    scores = chunks.scores or [None] * len(chunks)
    if settings.ground_min_score is not None and scores[0] < settings.ground_min_score:
        return _response(settings, request, "none", [], "below_gate", version)
    items = {}
    for chunk, score in zip(chunks, scores, strict=True):
        item = _evidence(chunk, score, settings)
        items.setdefault(item["id"], item)  # ids are unique within a response
    mark = settings.ground_mark
    low_confidence = None if mark is None else scores[0] is None or scores[0] < mark  # a missing score fails closed
    if flagged:
        low_confidence = True  # a flagging scope rule: the topic match cannot confirm an answer about the caller's own data
    return _response(settings, request, "found", list(items.values()), version=version, low_confidence=low_confidence, flagged=flagged)


class _Slots:
    """The concurrency slots and the load counters beside them. In-process: they reset on restart, and hold numbers only."""

    def __init__(self, size: int):
        self._semaphore = threading.BoundedSemaphore(size)
        self._lock = threading.Lock()
        self.in_flight = 0
        self.shed_total = 0
        self.scope_hits = dict.fromkeys(ground_guard.COUNTED, 0)
        self.found_total = 0
        self.low_confidence_total = 0

    def acquire(self) -> bool:
        taken = self._semaphore.acquire(blocking=False)
        with self._lock:
            if taken:
                self.in_flight += 1
            else:
                self.shed_total += 1
        return taken

    def found(self, reply: dict) -> None:
        with self._lock:
            self.found_total += reply["status"] == "found"
            self.low_confidence_total += reply.get("low_confidence") is True

    def hit(self, rule: str) -> None:
        with self._lock:
            self.scope_hits[rule] += 1

    def release(self) -> None:
        with self._lock:
            self.in_flight -= 1
        self._semaphore.release()

    def hits(self) -> dict:
        with self._lock:
            return dict(self.scope_hits)

    def load(self) -> dict:
        with self._lock:
            return {"in_flight": self.in_flight, "queue_depth": 0, "queue_max": 0, "shed_total": self.shed_total, "found_total": self.found_total, "low_confidence_total": self.low_confidence_total}  # no queue: a call over the cap is shed at once


@lru_cache
def _slots(size: int) -> _Slots:
    return _Slots(size)


@lru_cache
def _breaker(failures: int, open_seconds: int) -> Breaker:
    return Breaker(failures, open_seconds)


def _probe(breaker: Breaker, settings: Settings) -> None:
    """The half-open probe, off the request path: one embed of fixed text with its own longer timeout. Always reports, so the breaker is never left half open."""
    embed_query_cap.set(settings.ground_breaker_probe_timeout_ms / 1000)  # this thread has its own context
    try:
        get_embeddings(settings).embed_query(PROBE_TEXT)
    except Exception:
        logger.warning("ground breaker probe failed", exc_info=True)
        breaker.failure()
    else:
        breaker.success()


def _release(slots: _Slots, work: asyncio.Future) -> None:
    """Frees the slot when the worker thread ends, not when the response is sent: a timed-out retrieve keeps running."""
    work.cancelled() or work.exception()
    slots.release()


def _ingest_capabilities(settings: Settings) -> dict:
    """What a host needs to use the write path; empty when no documents token is set, so a read-only provider declares none of it."""
    if settings.documents_token_file is None:
        return {}
    extra = {"ingest_labels": sorted(allowed)} if (allowed := allowed_labels(settings)) else {}
    purge = settings.purge_token_file is not None
    return {
        "supports": {"ingest": True, "ingest_async": True, "include_superseded": True, "supersedes_mode": "retain", **({"purge": True} if purge else {})},  # keep_superseded keeps the old edition; the state file hides it from default requests
        "limits": {
            "max_document_bytes": settings.max_document_bytes,
            "max_documents": settings.max_documents,
            "max_ingest_body_bytes": max_ingest_body_bytes(settings),
            "document_id_pattern": DOCUMENT_ID_PATTERN,
            "reserved_ids": [],
            **({"purge_complete_days": settings.backup_retention_days, "backup_retention_days": settings.backup_retention_days} if purge else {}),  # 0 without backups: the rebuild that erases the rows runs inside the purge request; else the days a backup lives
        },
        **extra,
    }


def _scope(settings: Settings) -> dict:
    off = settings.ground_guard_disabled
    actions = {rule: "off" if rule in off else ("refuse" if refuses else "flag") for rule, refuses in ground_guard.RULES.items()}
    return {"enabled": len(off) < len(actions), "actions": actions, "disabled": sorted(off)}


def capabilities(settings: Settings) -> dict:
    ingest = _ingest_capabilities(settings)
    breaker = _breaker(settings.ground_breaker_failures, settings.ground_breaker_open_seconds)
    return {
        "contract": "0.6",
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
            **ingest.pop("limits", {}),
        },
        "supports": {"draft": False, "as_of": True, "include_superseded": True, "tags": False, **({"score_gated": True} if settings.ground_mark is not None else {}), **ingest.pop("supports", {})},
        "index_version": get_index_version(settings),
        "load": _slots(settings.ground_max_concurrency).load(),  # integers only; found_total and low_confidence_total are citesearch additions, not in the contract
        "scope_hits": _slots(settings.ground_max_concurrency).hits(),  # citesearch additions, as is scope
        "breaker": {"state": breaker.state, "opens_total": breaker.opens_total},  # a state word and a count, as is breaker only
        "scope": _scope(settings),
        **ingest,
    }


def log_guard(settings: Settings) -> None:
    """Startup line: a scope rule switched off by GROUND_GUARD_RULES is never silent."""
    logger.info("ground guard disabled=%s", ",".join(sorted(settings.ground_guard_disabled)) or "none")


class Overloaded(Exception):
    """Every concurrency slot is taken."""


async def ground(request: GroundRequest, settings: Settings, retrieve: Retriever) -> dict:
    """Runs the retrieval in a worker thread within the caller's deadline; raises Overloaded when no slot is free."""
    if rule := ground_rail.check(request.query):  # before any slot, embedding or retrieval
        logger.info("ground refused rail=%s", rule)
        return _response(settings, request, "none", [], "refused")
    slots = _slots(settings.ground_max_concurrency)
    flagged = None
    if rule := ground_guard.check(request.query, settings.ground_guard_disabled):  # the rule id goes to the log and the counter, never the query
        if ground_guard.RULES[rule]:
            logger.info("ground scope=%s", rule)
            slots.hit(rule)  # a refusal never takes a slot, so it is never shed
            return _response(settings, request, "none", [], "out_of_scope")
        flagged = rule
    breaker = _breaker(settings.ground_breaker_failures, settings.ground_breaker_open_seconds)
    if wait := breaker.admit():  # not closed: no slot, no caller embed call
        if breaker.start_probe():
            threading.Thread(target=_probe, args=(breaker, settings), daemon=True).start()
        raise Unavailable(wait)
    if not slots.acquire():
        raise Overloaded
    work = asyncio.ensure_future(asyncio.to_thread(_ground, request, settings, retrieve, flagged))
    work.add_done_callback(partial(_release, slots))
    try:
        reply = await asyncio.wait_for(asyncio.shield(work), min(request.deadline_ms, settings.ground_max_deadline_ms) / 1000)
        slots.found(reply)
        if flagged:  # log and counter together, only for a reply that was built: a shed, timed-out or unavailable call has neither
            logger.info("ground scope=%s", flagged)
            slots.hit(flagged)
        return reply
    except TimeoutError:
        return _response(settings, request, "none", [], "deadline")

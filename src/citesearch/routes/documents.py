"""HTTP face of the optional write path: PUT, DELETE and GET on /v1/documents/{id}. Mounted only when DOCUMENTS_TOKEN_FILE is set."""

import asyncio
import json
import logging
from datetime import datetime

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from citesearch.config import Settings, get_settings
from citesearch.documents_record import DOCUMENT_ID, DocumentPut, build_record, max_ingest_body_bytes
from citesearch.documents_store import DocumentStore
from citesearch.documents_view import POLL_AFTER_MS
from citesearch.errors_http import HttpError
from citesearch.request_body import read_capped, require_json
from citesearch.routes.logged import LoggedRoute, trace_id
from citesearch.security import Role, require, require_document_reader

logger = logging.getLogger(__name__)
PAGE_SIZE = 100  # a host sizes its page cap from max_documents

router = APIRouter(route_class=LoggedRoute)
write_only = [Depends(require(Role.DOCUMENTS))]


def get_document_store(settings: Settings = Depends(get_settings)) -> DocumentStore:
    return DocumentStore(settings)


def _wake(http_request: Request, document_id: str | None = None) -> None:
    if runner := getattr(http_request.app.state, "documents_runner", None):
        runner.wake(document_id)


def _audit(http_request: Request, op: str, document_id: str, revision: object, content_sha256: str, before: str, after: str, result: str) -> None:
    """One line per write: ids, counts, hashes and codes. Never text, title or label values."""
    document_id = document_id if DOCUMENT_ID.fullmatch(document_id) else "invalid"  # a path id is caller input: no newline may forge a line
    logger.info(
        "document.write op=%s id=%s revision=%s content_sha256=%s version_before=%s version_after=%s result=%s trace=%s",
        op, document_id, revision, content_sha256[:12] or "-", before, after, result, trace_id(http_request) or "-",
    )  # fmt: skip


def _parse(raw: bytes) -> DocumentPut:
    try:
        return DocumentPut.model_validate(json.loads(raw))  # not model_validate_json: it rejects a lone surrogate escape, which I5 wants as field text
    except ValidationError as error:
        loc = error.errors()[0]["loc"]
        raise HttpError(422, "invalid", field=".".join(map(str, loc)) or "body") from None
    except (ValueError, RecursionError):  # ValidationError is a ValueError, so it goes first
        raise HttpError(422, "invalid", field="body") from None


@router.put("/v1/documents/{document_id}", dependencies=write_only)
async def put_document(
    document_id: str,
    http_request: Request,
    dry_run: bool = False,
    settings: Settings = Depends(get_settings),
    store: DocumentStore = Depends(get_document_store),
) -> JSONResponse:
    before, claimed = store.index_version(), ""
    try:
        require_json(http_request)
        put = _parse(await read_capped(http_request, max_ingest_body_bytes(settings)))
        claimed = put.content_sha256
        record = build_record(document_id, put, settings)
        if dry_run:
            return JSONResponse(await asyncio.to_thread(store.dry_run, record))
        accepted = await asyncio.to_thread(store.accept, record)
    except HttpError as error:
        if not dry_run:
            _audit(http_request, "put", document_id, "-", claimed, before, store.index_version(), error.error)
        raise
    result = ("accepted" if accepted.created else "repeat") if accepted.status == 202 else "noop"
    _audit(http_request, "put", document_id, record.revision, record.content_sha256, before, store.index_version(), result)
    if accepted.status == 202:
        _wake(http_request)
        return JSONResponse(accepted.state, 202, headers={"Retry-After": str(POLL_AFTER_MS // 1000)})
    return JSONResponse(accepted.state)


@router.delete("/v1/documents/{document_id}", dependencies=write_only)
async def withdraw_document(
    document_id: str, http_request: Request, reason: str = "withdrawn", store: DocumentStore = Depends(get_document_store)
) -> JSONResponse:
    before = store.index_version()
    try:
        if reason not in ("withdrawn", "unrouted"):
            raise HttpError(422, "invalid", field="reason")
        view = await asyncio.to_thread(store.withdraw, document_id, reason)
    except HttpError as error:
        _audit(http_request, "delete", document_id, "-", "", before, store.index_version(), error.error)
        raise
    _audit(http_request, "delete", document_id, view["revision"], "", before, store.index_version(), view["state"])
    _wake(http_request, document_id)  # the committer task removes the withdrawn rows
    return JSONResponse(view)


@router.get("/v1/documents", dependencies=write_only)
async def list_documents(
    cursor: str | None = None, state: str | None = None, updated_since: str | None = None, store: DocumentStore = Depends(get_document_store)
) -> JSONResponse:
    if state not in (None, "pending", "indexed", "failed", "withdrawn"):
        raise HttpError(422, "invalid", field="state")
    since = None
    if updated_since is not None:
        try:
            since = datetime.fromisoformat(updated_since)
        except ValueError:
            raise HttpError(422, "invalid", field="updated_since") from None
        if since.tzinfo is None:
            raise HttpError(422, "invalid", field="updated_since")
    documents, next_cursor = await asyncio.to_thread(store.list, cursor, state, since, PAGE_SIZE)
    return JSONResponse({"documents": documents, **({"next": next_cursor} if next_cursor else {})})


@router.get("/v1/documents/{document_id}", dependencies=[Depends(require_document_reader())])
async def get_document(document_id: str, store: DocumentStore = Depends(get_document_store)) -> JSONResponse:
    if (view := await asyncio.to_thread(store.get, document_id)) is None:
        raise HttpError(404, "not_found")
    if view.get("purged") and (purged := await asyncio.to_thread(store.purge_of, document_id)):
        return JSONResponse(purged, 410)
    return JSONResponse(view)

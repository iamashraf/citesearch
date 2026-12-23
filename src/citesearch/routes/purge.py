"""POST /v1/documents/{id}/purge: destroys a withdrawn or superseded document. Own token, own route, mounted with the documents routes."""

import asyncio
import json
import logging
from typing import Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from citesearch.config import Settings, get_settings
from citesearch.cache import get_cache_client
from citesearch.documents_purge import Purger
from citesearch.documents_record import DOCUMENT_ID, MAX_TEXT_FIELD
from citesearch.errors_http import HttpError
from citesearch.request_body import read_capped, require_json
from citesearch.routes.logged import LoggedRoute, trace_id
from citesearch.security import Role, require

logger = logging.getLogger(__name__)
MAX_PURGE_BODY_BYTES = 4096


class PurgeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    purge_request_id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")
    expected_record_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reason: Literal["retention", "erasure", "legal", "mistake"]
    dry_run: bool = False
    audit_id: str = Field(min_length=1, max_length=MAX_TEXT_FIELD)
    approved_by: str = Field(min_length=1, max_length=MAX_TEXT_FIELD)


def require_purge(request: Request, settings: Settings = Depends(get_settings)) -> None:
    """A provider with no purge token does not support purge: 422, before any credential is looked at."""
    if settings.purge_token_file is None:
        raise HttpError(422, "unsupported")
    require(Role.PURGE)(request, settings)


router = APIRouter(route_class=LoggedRoute, dependencies=[Depends(require_purge)])


def _parse(raw: bytes) -> PurgeRequest:
    try:
        return PurgeRequest.model_validate_json(raw)
    except ValidationError as error:
        raise HttpError(422, "invalid", field=".".join(map(str, error.errors()[0]["loc"])) or "body") from None


def _audit(http_request: Request, document_id: str, request: PurgeRequest, result: str, purge_id: str = "-") -> None:
    """One line per purge: ids and codes, never text. The two free-text fields are quoted so a newline cannot forge a line."""
    document_id = document_id if DOCUMENT_ID.fullmatch(document_id) else "invalid"
    logger.info(
        "document.purge id=%s purge_id=%s purge_request_id=%s reason=%s audit_id=%s approved_by=%s result=%s trace=%s",
        document_id, purge_id, request.purge_request_id, request.reason, json.dumps(request.audit_id), json.dumps(request.approved_by), result, trace_id(http_request) or "-",
    )  # fmt: skip


def get_purger(settings: Settings = Depends(get_settings)) -> Purger:
    """Only the full app answers /v1/ask, so only it writes the answer cache: a provider process never opens a cache connection."""
    return Purger(settings, cache=(lambda: get_cache_client(settings)) if settings.serve_mode == "full" else (lambda: None))


@router.post("/v1/documents/{document_id}/purge")
async def purge_document(document_id: str, http_request: Request, purger: Purger = Depends(get_purger)) -> JSONResponse:
    require_json(http_request)
    request = _parse(await read_capped(http_request, MAX_PURGE_BODY_BYTES))
    if request.dry_run:
        return JSONResponse(await asyncio.to_thread(purger.dry_run, document_id, request))
    try:
        receipt = await asyncio.to_thread(purger.purge, document_id, request)
    except HttpError as error:
        _audit(http_request, document_id, request, error.error)
        raise
    done = all(status == "erased" for status in receipt["stores"].values())  # rev 8: 200 means every store is erased, kept backups included
    _audit(http_request, document_id, request, "done" if done else "moving", receipt["purge_id"])
    return JSONResponse(receipt, 200 if done else 202)

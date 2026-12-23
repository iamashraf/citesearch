"""POST /v1/documents/{id}/purge: destroys a withdrawn or superseded document. Own token, own route, mounted with the documents routes."""

import asyncio
from typing import Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from citesearch.config import Settings, get_settings
from citesearch.cache import get_cache_client
from citesearch.documents_purge import Purger
from citesearch.documents_record import MAX_TEXT_FIELD
from citesearch.errors_http import HttpError
from citesearch.request_body import read_capped, require_json
from citesearch.routes.logged import LoggedRoute
from citesearch.security import Role, require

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


def get_purger(settings: Settings = Depends(get_settings)) -> Purger:
    """Only the full app answers /v1/ask, so only it writes the answer cache: a provider process never opens a cache connection."""
    return Purger(settings, cache=(lambda: get_cache_client(settings)) if settings.serve_mode == "full" else (lambda: None))


@router.post("/v1/documents/{document_id}/purge")
async def purge_document(document_id: str, http_request: Request, purger: Purger = Depends(get_purger)) -> JSONResponse:
    require_json(http_request)
    request = _parse(await read_capped(http_request, MAX_PURGE_BODY_BYTES))
    if request.dry_run:
        return JSONResponse(await asyncio.to_thread(purger.dry_run, document_id, request))
    raise HttpError(501, "not_implemented")

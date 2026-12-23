"""HTTP face of the grounding provider: POST /v1/ground and GET /v1/capabilities."""

import asyncio
import logging

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from citesearch import ground_service
from citesearch.config import Settings, get_settings
from citesearch.deps import get_retriever
from citesearch.errors_http import error_response, request_id
from citesearch.ground_service import GroundRequest, Overloaded, Retriever, Unavailable
from citesearch.request_body import read_capped, require_json
from citesearch.routes.logged import LoggedRoute
from citesearch.security import Role, require

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 65536  # a request holds a 300-character query and a label list
def _invalid(error: ValidationError, rid: str) -> JSONResponse:
    """A fixed body: pydantic's own would echo the query text. Not the shared validation handler: the ground contract puts unsupported_field first and has no "body." prefix."""
    errors = error.errors()
    first = next((e for e in errors if e["type"] != "unsupported_field"), errors[0])
    field = ".".join(map(str, first["loc"])) or "body"
    return error_response(422, "unsupported_field" if first["type"] == "unsupported_field" else "invalid", rid, field)


router = APIRouter(route_class=LoggedRoute, dependencies=[Depends(require(Role.GROUND))])


@router.post("/v1/ground")
async def ground(
    http_request: Request, settings: Settings = Depends(get_settings), retriever: Retriever = Depends(get_retriever)
) -> JSONResponse:
    rid = request_id(http_request)
    try:
        require_json(http_request)
        request = GroundRequest.model_validate_json(await read_capped(http_request, MAX_BODY_BYTES))
    except ValidationError as error:
        return _invalid(error, rid)
    try:
        body = await ground_service.ground(request, settings, retriever)
    except Overloaded:
        return error_response(503, "overloaded", rid)  # S11: hosts tell this from a failed dependency by the error code, never the status
    except Unavailable as error:  # the breaker may ask for more than 1 s
        return error_response(503, "unavailable", rid, headers={"Retry-After": str(error.retry_after)})
    except Exception as error:
        logger.warning("ground unavailable: %s", type(error).__name__)
        return error_response(503, "unavailable", rid)
    return JSONResponse({**body, "request_id": rid})


@router.get("/v1/capabilities")
async def capabilities(http_request: Request, settings: Settings = Depends(get_settings)) -> JSONResponse:
    try:
        return JSONResponse(await asyncio.to_thread(ground_service.capabilities, settings))
    except Exception as error:
        logger.warning("capabilities unavailable: %s", type(error).__name__)
        return error_response(503, "unavailable", request_id(http_request))

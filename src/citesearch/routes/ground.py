"""HTTP face of the grounding provider: POST /v1/ground and GET /v1/capabilities."""

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError

from citesearch import ground_service
from citesearch.config import Settings, get_settings
from citesearch.deps import get_retriever
from citesearch.embeddings import get_embeddings
from citesearch.errors_http import HttpError, error_response, request_id
from citesearch.ground_service import GroundRequest, Overloaded, Retriever
from citesearch.index import get_chunk_count
from citesearch.security import Role, require

logger = logging.getLogger(__name__)

TRACEPARENT = re.compile(r"(?!ff)[0-9a-f]{2}-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}")

def _invalid(error: ValidationError, request_id: str) -> JSONResponse:
    """A fixed body: pydantic's own would echo the query text."""
    errors = error.errors()
    first = next((e for e in errors if e["type"] != "unsupported_field"), errors[0])
    field = ".".join(map(str, first["loc"])) or "body"
    return error_response(422, "unsupported_field" if first["type"] == "unsupported_field" else "invalid", request_id, field)


def _trace_id(http_request: Request) -> str | None:
    """The W3C trace id of a well-formed traceparent header, else None. tracestate is not read: it holds vendor data."""
    match = TRACEPARENT.fullmatch(http_request.headers.get("traceparent", ""))
    return match[1] if match and match[1] != "0" * 32 else None


class LoggedRoute(APIRoute):
    """One log line per call: status, request id, trace id and time. Never the query or the token."""

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handler = super().get_route_handler()

        async def logged(http_request: Request) -> Response:
            started = time.monotonic()
            try:
                response = await handler(http_request)
            except HttpError as error:
                response = error.response(http_request)
            logger.info(
                "%s status=%d request_id=%s trace=%s ms=%d",
                self.name, response.status_code, request_id(http_request), _trace_id(http_request) or "-", (time.monotonic() - started) * 1000,
            )  # fmt: skip
            return response

        return logged


router = APIRouter(route_class=LoggedRoute, dependencies=[Depends(require(Role.GROUND))])
probes = APIRouter()


router = APIRouter(route_class=LoggedRoute, dependencies=[Depends(require(Role.GROUND))])
probes = APIRouter()


@router.post("/v1/ground")
async def ground(
    http_request: Request, settings: Settings = Depends(get_settings), retriever: Retriever = Depends(get_retriever)
) -> JSONResponse:
    rid = request_id(http_request)
    try:
        request = GroundRequest.model_validate_json(await http_request.body())
    except ValidationError as error:
        return _invalid(error, rid)
    try:
        body = await ground_service.ground(request, settings, retriever)
    except Overloaded:
        return error_response(429, "overloaded", rid)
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


@probes.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


def _probe(settings: Settings) -> None:
    get_chunk_count(settings)
    get_embeddings(settings).embed_query("ready")


@probes.get("/readyz")
async def readyz(settings: Settings = Depends(get_settings)) -> JSONResponse:
    """Open, and a real probe: the index answers a count and the embedding backend embeds."""
    try:
        await asyncio.to_thread(_probe, settings)
    except Exception as error:
        logger.warning("not ready: %s", type(error).__name__)
        return error_response(503, "unavailable")
    return JSONResponse({"status": "ready"})

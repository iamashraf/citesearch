"""The one error body every route returns, plus a per-request id."""

import logging
import re
import uuid
from http import HTTPStatus

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

RETRY_MS = 1000


class ErrorBody(BaseModel):
    """The shape error_response sends, for the OpenAPI entries."""

    error: str
    field: str | None = None
    retry_after_ms: int | None = None
    request_id: str | None = None


def error_responses(*statuses: int) -> dict[int | str, dict]:
    """The `responses=` entries that document each status with the shared body."""
    return {status: {"model": ErrorBody, "description": HTTPStatus(status).phrase} for status in statuses}


def error_response(
    status: int, error: str, request_id: str | None = None, field: str | None = None, headers: dict[str, str] | None = None
) -> JSONResponse:
    """{error, field?, retry_after_ms?, request_id?}, with Retry-After on 429 and 503."""
    body = {"error": error}
    if field:
        body["field"] = field
    headers = dict(headers or {})
    if status in (429, 503):
        headers.setdefault("Retry-After", str(RETRY_MS // 1000))
    if status == 429 or error == "overloaded":
        body["retry_after_ms"] = RETRY_MS
    if request_id:
        body["request_id"] = request_id
    return JSONResponse(status_code=status, content=body, headers=headers)


class HttpError(Exception):
    """Raised by a dependency to refuse a call with the standard error body."""

    def __init__(self, status: int, error: str, headers: dict[str, str] | None = None, field: str | None = None):
        super().__init__(error)
        self.status, self.error, self.headers, self.field = status, error, headers, field

    def response(self, request: Request) -> JSONResponse:
        return error_response(self.status, self.error, request_id(request), self.field, self.headers)


async def http_error_handler(request: Request, error: Exception) -> JSONResponse:
    return error.response(request)


async def validation_error_handler(request: Request, error: Exception) -> JSONResponse:
    """Names the first failing field and nothing else: pydantic's own body echoes the submitted values."""
    loc = error.errors()[0]["loc"]
    field = ".".join(map(str, loc[1:])) or str(loc[0])
    return error_response(422, "invalid", request_id(request), field)


_USERINFO = re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^/\s@]*@", re.IGNORECASE)


def log_failure(request: Request, error: BaseException, detail: str | None = None) -> None:
    """One WARNING per refusal the body hides: the route template (never the caller's path), the exception class and the request id; detail only from a fixed-text error, with any user and password in a URL removed."""
    route = getattr(request.scope.get("route"), "path", "-")
    detail = _USERINFO.sub(r"\1", detail) if detail else detail
    logger.warning("%s on %s request_id=%s%s", type(error).__name__, route, request_id(request), f": {detail}" if detail else "")


def request_id(request: Request) -> str:
    """Made on first use and kept on the request, so a refusal, the reply and the log line share one id."""
    if not hasattr(request.state, "request_id"):
        request.state.request_id = uuid.uuid4().hex
    return request.state.request_id

"""The one HTTP error body every router returns, plus a per-request id."""

import uuid

from fastapi import Request
from fastapi.responses import JSONResponse

RETRY_MS = 1000


def error_response(
    status: int, error: str, request_id: str | None = None, field: str | None = None, headers: dict[str, str] | None = None
) -> JSONResponse:
    """{error, field?, retry_after_ms?, request_id?}, with Retry-After on 429 and 503."""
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


def request_id(request: Request) -> str:
    """Made on first use and kept on the request, so a refusal, the reply and the log line share one id."""
    if not hasattr(request.state, "request_id"):
        request.state.request_id = uuid.uuid4().hex
    return request.state.request_id

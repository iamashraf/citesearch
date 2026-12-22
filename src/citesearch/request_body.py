"""Reads a JSON request body with a byte cap, so an oversized upload is refused before it is held in memory."""

from fastapi import Request

from citesearch.errors_http import HttpError


def require_json(request: Request) -> None:
    """Only application/json is read: a form or text body needs no CORS preflight."""
    if request.headers.get("Content-Type", "").partition(";")[0].strip().lower() != "application/json":
        raise HttpError(415, "unsupported_media_type")


async def read_capped(request: Request, limit: int) -> bytes:
    """Refuses on the declared length first, then on the bytes actually received (a chunked body has no declared length)."""
    declared = request.headers.get("Content-Length", "")
    if declared.isdigit() and int(declared) > limit:
        raise HttpError(413, "too_large")
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > limit:
            raise HttpError(413, "too_large")
    return bytes(body)

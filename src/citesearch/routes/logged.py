"""The route class that logs one line per call, shared by the ground and documents routes."""

import logging
import re
import time
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from fastapi.routing import APIRoute

from citesearch.errors_http import HttpError, request_id

TRACEPARENT = re.compile(r"(?!ff)[0-9a-f]{2}-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}")


def trace_id(http_request: Request) -> str | None:
    """The W3C trace id of a well-formed traceparent header, else None. tracestate is not read: it holds vendor data."""
    match = TRACEPARENT.fullmatch(http_request.headers.get("traceparent", ""))
    return match[1] if match and match[1] != "0" * 32 else None


class LoggedRoute(APIRoute):
    """One log line per call: status, request id, trace id and time, under the logger of the module that holds the route. Never the body or the token."""

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handler = super().get_route_handler()
        logger = logging.getLogger(self.endpoint.__module__)

        async def logged(http_request: Request) -> Response:
            started = time.monotonic()
            try:
                response = await handler(http_request)
            except HttpError as error:
                response = error.response(http_request)
            logger.info(
                "%s status=%d request_id=%s trace=%s ms=%d",
                self.name, response.status_code, request_id(http_request), trace_id(http_request) or "-", (time.monotonic() - started) * 1000,
            )  # fmt: skip
            return response

        return logged

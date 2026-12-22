"""Open liveness and readiness probes: no token, no model, nothing that needs the index to be healthy to answer /health."""

import asyncio
import logging

import requests
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from citesearch.config import Settings, get_settings
from citesearch.embeddings import get_embeddings
from citesearch.errors_http import error_response
from citesearch.index import get_chunk_count
from citesearch.jobs import get_async_cache_client

logger = logging.getLogger(__name__)

READY_OLLAMA_TIMEOUT_SECONDS = 5

router = APIRouter()  # full mode only
probes = APIRouter()  # the contract's probes, mounted in every mode


@router.get("/health")
@probes.get("/healthz")
def health() -> dict[str, str]:
    """Reflects only "is the process up": the compose healthcheck gates on this."""
    return {"status": "ok"}


@router.get("/ready")
async def ready(settings: Settings = Depends(get_settings)) -> JSONResponse:
    """Checks each dependency independently so a 503 body says which one is down."""
    dependencies = {}

    try:
        # get_chunk_count runs a real count() against Chroma on every call; the resident load_index would report "ok" forever.
        get_chunk_count(settings)
        dependencies["chroma"] = "ok"
    except Exception:
        dependencies["chroma"] = "unreachable"

    try:
        await get_async_cache_client(settings).ping()
        dependencies["redis"] = "ok"
    except Exception:
        dependencies["redis"] = "unreachable"

    try:
        response = await asyncio.to_thread(
            requests.get,
            f"{settings.ollama_base_url}/api/tags",
            timeout=READY_OLLAMA_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        dependencies["ollama"] = "ok"
    except Exception:
        dependencies["ollama"] = "unreachable"

    status_code = 200 if all(status == "ok" for status in dependencies.values()) else 503
    return JSONResponse(status_code=status_code, content=dependencies)


def _probe(settings: Settings) -> None:
    get_chunk_count(settings)
    get_embeddings(settings).embed_query("ready")


@probes.get("/readyz")
async def readyz(request: Request, settings: Settings = Depends(get_settings)) -> JSONResponse:
    """A real probe: the index answers a count and the embedding backend embeds. Not ready while the startup warm-up runs."""
    if getattr(request.app.state, "warming", False):
        return error_response(503, "unavailable")
    try:
        await asyncio.to_thread(_probe, settings)
    except Exception as error:
        logger.warning("not ready: %s", type(error).__name__)
        return error_response(503, "unavailable")
    return JSONResponse({"status": "ready"})

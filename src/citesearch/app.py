"""Composition root: builds the FastAPI app, wires telemetry and error handlers, and mounts the routers for the serve mode."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from citesearch.bm25_index import get_bm25_index
from citesearch.config import Settings, get_settings
from citesearch.errors_http import HttpError, http_error_handler, validation_error_handler
from citesearch.index import load_index
from citesearch.ingest import PathSecurityError, UnsupportedFileTypeError, UrlSecurityError
from citesearch.jobs import JobStoreError, close_async_cache_client
from citesearch.llm import LLMUnavailableError
from citesearch.queue import close_publisher
from citesearch.reranker import DEFAULT_RERANKER_MODEL, get_reranker
from citesearch.routes import ask, ground, health, ingest
from citesearch.security import assert_distinct_tokens
from citesearch.seed import seed_if_needed
from citesearch.tracing import configure_logging, configure_metrics, configure_tracing

logger = logging.getLogger(__name__)


def _configure_package_logger() -> None:
    """uvicorn configures only its own loggers; without this the app's INFO logs (seed progress) are dropped."""
    package_logger = logging.getLogger("citesearch")
    if not package_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
        package_logger.addHandler(handler)
    package_logger.setLevel(logging.INFO)


def _lifespan(settings: Settings):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        assert_distinct_tokens(settings)
        configure_tracing("citesearch-app", settings)
        configure_logging("citesearch-app", settings)
        configure_metrics("citesearch-app", settings)
        seed_if_needed(settings)
        if settings.rerank_enabled:
            # Moves the CrossEncoder load off the first user request; get_reranker is lru_cache'd.
            get_reranker(DEFAULT_RERANKER_MODEL)
        # Same for the resident Chroma/BM25 caches. Best-effort: a broken index directory must not
        # crash startup, the first real request rebuilds anyway.
        try:
            load_index(settings)
            get_bm25_index(settings)
        except Exception:
            logger.warning("Warming the resident index/BM25 caches failed; continuing without warm-up.", exc_info=True)
        yield
        await close_publisher()
        await close_async_cache_client()

    return lifespan


def _bad_request_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def _not_found_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


def _service_unavailable_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def create_app(settings: Settings | None = None) -> FastAPI:
    """An explicit settings object is also what the routes receive; None reads the environment."""
    _configure_package_logger()
    resolved = settings or get_settings()
    full = resolved.serve_mode == "full"
    # Provider mode serves only what the contract lists: no schema or docs that would list the rest.
    docs = {} if full else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="citesearch", lifespan=_lifespan(resolved), **docs)
    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: settings
    routers = [ground.router, health.probes]
    if full:
        routers += [health.router, ask.router, ingest.router]
    for router in routers:
        app.include_router(router)
    app.add_exception_handler(HttpError, http_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    for exc in (PathSecurityError, UrlSecurityError, UnsupportedFileTypeError):
        app.add_exception_handler(exc, _bad_request_handler)
    app.add_exception_handler(FileNotFoundError, _not_found_handler)
    for exc in (JobStoreError, LLMUnavailableError):
        app.add_exception_handler(exc, _service_unavailable_handler)
    FastAPIInstrumentor.instrument_app(app)
    return app

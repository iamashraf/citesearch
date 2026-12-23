"""Composition root: builds the FastAPI app, wires telemetry and error handlers, and mounts the routers for the serve mode."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from starlette.exceptions import HTTPException as StarletteHTTPException

from citesearch.bm25_index import get_bm25_index
from citesearch.config import Settings, get_settings
from citesearch.deps import get_retriever
from citesearch.documents_runner import Runner
from citesearch.documents_startup import claim_index
from citesearch.errors_http import HttpError, error_response, http_error_handler, log_failure, request_id, validation_error_handler
from citesearch import ground_service
from citesearch.index import load_index
from citesearch.index_state import get_store
from citesearch.ingest import PathSecurityError, UnsupportedFileTypeError, UrlSecurityError
from citesearch.jobs import JobStoreError, close_async_cache_client
from citesearch.llm import LLMUnavailableError
from citesearch.queue import QueuePublishError, close_publisher
from citesearch.reranker import DEFAULT_RERANKER_MODEL, get_reranker
from citesearch.routes import ask, documents, ground, health, ingest, purge
from citesearch.security import assert_distinct_tokens
from citesearch.seed import seed_if_needed
from citesearch.tracing import configure_logging, configure_metrics, configure_tracing

logger = logging.getLogger(__name__)

# The code is what clients branch on; the exception text can hold paths and URLs, so it never leaves the server.
ERROR_CODES = {
    PathSecurityError: (400, "path_not_allowed"),
    UrlSecurityError: (400, "url_not_allowed"),
    UnsupportedFileTypeError: (400, "unsupported_type"),
    JobStoreError: (503, "unavailable"),
    LLMUnavailableError: (503, "model_unavailable"),
}
FIXED_TEXT = (JobStoreError, LLMUnavailableError, QueuePublishError)  # messages we wrote: no caller input; a URL in them has its user and password stripped before logging
STATUS_CODES = {404: "not_found", 405: "method_not_allowed"}


def _configure_package_logger() -> None:
    """uvicorn configures only its own loggers; without this the app's INFO logs (seed progress) are dropped."""
    package_logger = logging.getLogger("citesearch")
    if not package_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
        package_logger.addHandler(handler)
    package_logger.setLevel(logging.INFO)


async def _warm_up(app: FastAPI, settings: Settings) -> None:
    """One throwaway retrieval loads the embedder (the reranker is loaded at startup); it sees no documents and skips graph search. A failure is logged and ends the warm-up like a success."""
    retrieve = app.dependency_overrides.get(get_retriever, get_retriever)()
    try:
        await asyncio.to_thread(retrieve, "warm-up", settings.model_copy(update={"graph_enabled": False}), k=1, labels=frozenset())
    except Exception:
        logger.warning("Warm-up retrieval failed; continuing without warm-up.", exc_info=True)
    finally:
        app.state.warming = False


def _lifespan(settings: Settings):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        assert_distinct_tokens(settings)
        configure_tracing("citesearch-app", settings)
        configure_logging("citesearch-app", settings)
        configure_metrics("citesearch-app", settings)
        ground_service.log_guard(settings)
        if settings.documents_token_file is not None or get_store(settings.index_dir).snapshot():
            claim_index(settings)  # a provider that takes documents starts empty: no seed corpus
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
        # A task, not an await: the server takes no request until startup ends, and /readyz must say "not ready" meanwhile.
        app.state.warming = settings.ground_warmup
        warm_up = asyncio.create_task(_warm_up(app, settings)) if settings.ground_warmup else None
        runner = None
        if settings.documents_token_file is not None:
            runner = app.state.documents_runner = Runner(settings)
            await runner.start()
        yield
        if runner:
            await runner.stop()
        if warm_up:
            warm_up.cancel()
        await close_publisher()
        await close_async_cache_client()

    return lifespan


def _coded(status: int, code: str):
    async def handler(request: Request, exc: Exception) -> JSONResponse:
        log_failure(request, exc, str(exc) if isinstance(exc, FIXED_TEXT) else None)
        return error_response(status, code, request_id(request))

    return handler


async def _internal_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Starlette logs the traceback after this runs; the caller gets only the code and the id."""
    log_failure(request, exc)
    return error_response(500, "internal", request_id(request))


async def _http_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    return error_response(exc.status_code, STATUS_CODES.get(exc.status_code, "error"), request_id(request), headers=exc.headers)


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
    if resolved.documents_token_file is not None:
        routers += [documents.router, purge.router]
    if full:
        routers += [health.router, ask.router, ingest.router]
    for router in routers:
        app.include_router(router)
    app.add_exception_handler(HttpError, http_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)
    app.add_exception_handler(Exception, _internal_error_handler)
    for exc, (status, code) in ERROR_CODES.items():
        app.add_exception_handler(exc, _coded(status, code))
    FastAPIInstrumentor.instrument_app(app)
    return app

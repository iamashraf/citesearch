import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from citesearch.app import create_app
from citesearch.config import ProviderConfig, Settings
from citesearch.reranker import DEFAULT_RERANKER_MODEL


def make_settings() -> Settings:
    return Settings(
        generator=ProviderConfig(provider="ollama", model="llama3.1:8b"),
        judge=ProviderConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="x"),
    )


def test_startup_triggers_seeding(monkeypatch):
    app = create_app(make_settings())
    monkeypatch.setattr("citesearch.app.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.app.get_bm25_index", lambda settings: (None, []))
    captured = {}
    monkeypatch.setattr(
        "citesearch.app.seed_if_needed", lambda settings: captured.setdefault("called", True)
    )

    with TestClient(app):
        pass

    assert captured.get("called") is True


def test_startup_configures_tracing(monkeypatch):
    app = create_app(make_settings())
    monkeypatch.setattr("citesearch.app.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.app.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.app.get_bm25_index", lambda settings: (None, []))
    captured = {}
    monkeypatch.setattr(
        "citesearch.app.configure_tracing",
        lambda service_name, settings: captured.setdefault("service_name", service_name),
    )

    with TestClient(app):
        pass

    assert captured["service_name"] == "citesearch-app"


def test_startup_warms_the_reranker_when_rerank_enabled(monkeypatch):
    """The reranker's CrossEncoder model is cached in-process but loaded
    lazily on first use -- without this, the first real user request after
    a restart pays that load cost instead of it happening at startup."""
    app = create_app(make_settings())
    monkeypatch.setattr("citesearch.app.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.app.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.app.get_bm25_index", lambda settings: (None, []))
    captured = {}
    monkeypatch.setattr(
        "citesearch.app.get_reranker", lambda model_name: captured.setdefault("model_name", model_name)
    )

    with TestClient(app):
        pass

    assert captured["model_name"] == DEFAULT_RERANKER_MODEL


def test_startup_warms_the_resident_index_and_bm25_caches(monkeypatch):
    """load_index and get_bm25_index are resident (Chroma reopened / BM25
    rebuilt once per generation, not once per request) -- warming them
    here moves that one-time cost off the first real /v1/ask request,
    same reasoning as the reranker warm-up above."""
    app = create_app(make_settings())
    monkeypatch.setattr("citesearch.app.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.app.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.get_reranker", lambda model_name: None)
    called = []
    monkeypatch.setattr("citesearch.app.load_index", lambda settings: called.append("load_index"))
    monkeypatch.setattr("citesearch.app.get_bm25_index", lambda settings: called.append("get_bm25_index") or (None, []))

    with TestClient(app):
        pass

    assert called == ["load_index", "get_bm25_index"]


def test_startup_survives_a_warm_up_failure(monkeypatch):
    """A broken index directory or a cache deserialization failure must
    not crash the whole app at startup -- the warm-up is best-effort, and
    the first real request rebuilds anyway. Reproduces, at the lifespan
    level, the exact live failure this branch's own ledger recorded
    (a stale cache entry crashing app startup) -- this is the guard that
    failure's root-cause fix (bm25_index.py's broadened except) didn't by
    itself add at the call site that invokes it."""
    app = create_app(make_settings())
    monkeypatch.setattr("citesearch.app.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.app.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.get_reranker", lambda model_name: None)

    def broken_load_index(settings):
        raise RuntimeError("index directory is unreadable")

    monkeypatch.setattr("citesearch.app.load_index", broken_load_index)
    monkeypatch.setattr("citesearch.app.get_bm25_index", lambda settings: (None, []))

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200


def test_startup_skips_reranker_warmup_when_rerank_disabled(monkeypatch):
    def settings_with_rerank_disabled() -> Settings:
        settings = make_settings()
        settings.rerank_enabled = False
        return settings

    app = create_app(settings_with_rerank_disabled())
    monkeypatch.setattr("citesearch.app.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.app.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.app.get_bm25_index", lambda settings: (None, []))
    called = []
    monkeypatch.setattr("citesearch.app.get_reranker", lambda model_name: called.append(model_name))

    with TestClient(app):
        pass

    assert called == []


def test_startup_configures_logging_and_metrics_alongside_tracing(monkeypatch):
    """lifespan must wire up configure_logging/configure_metrics alongside
    configure_tracing -- the app emits logs and records metrics, so both
    need their OTel providers set up before the app starts serving."""
    app = create_app(make_settings())
    monkeypatch.setattr("citesearch.app.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.app.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.app.get_bm25_index", lambda settings: (None, []))
    order = []
    monkeypatch.setattr(
        "citesearch.app.configure_tracing",
        lambda service_name, settings: order.append(("tracing", service_name)),
    )
    monkeypatch.setattr(
        "citesearch.app.configure_logging",
        lambda service_name, settings: order.append(("logging", service_name)),
    )
    monkeypatch.setattr(
        "citesearch.app.configure_metrics",
        lambda service_name, settings: order.append(("metrics", service_name)),
    )

    with TestClient(app):
        pass

    assert order == [
        ("tracing", "citesearch-app"),
        ("logging", "citesearch-app"),
        ("metrics", "citesearch-app"),
    ]


def test_package_logger_configured_for_info_with_a_handler():
    create_app(make_settings())
    """create_app must configure the citesearch logger so
    INFO-level messages (e.g. seed.py's progress logs) actually reach
    console output -- uvicorn only configures its own loggers, not ours."""
    package_logger = logging.getLogger("citesearch")
    assert package_logger.getEffectiveLevel() <= logging.INFO
    assert len(package_logger.handlers) >= 1


GROUND_ROUTES = {"/v1/ground", "/v1/capabilities"}
HEALTH_ROUTES = {"/health", "/healthz", "/ready", "/readyz"}
APP_ROUTES = {"/v1/ask", "/v1/evaluate", "/v1/ingest", "/v1/index", "/v1/jobs", "/v1/jobs/{job_id}"}


def paths(app) -> set[str]:
    return set(app.openapi()["paths"])


def test_serve_mode_defaults_to_full_and_mounts_every_route():
    assert make_settings().serve_mode == "full"
    assert {*GROUND_ROUTES, *HEALTH_ROUTES, *APP_ROUTES} <= paths(create_app(make_settings()))


def test_provider_mode_mounts_only_ground_capabilities_and_health():
    app = create_app(Settings(serve_mode="provider"))

    assert {*GROUND_ROUTES, *HEALTH_ROUTES} <= paths(app)
    assert not APP_ROUTES & paths(app)


@pytest.mark.parametrize("method, path", [("post", "/v1/ask"), ("post", "/v1/evaluate"), ("post", "/v1/ingest"), ("post", "/v1/index"), ("get", "/v1/jobs")])
def test_provider_mode_answers_404_for_the_app_routes(method, path):
    client = TestClient(create_app(Settings(serve_mode="provider")))

    assert getattr(client, method)(path).status_code == 404


def test_an_unknown_serve_mode_is_refused():
    with pytest.raises(ValidationError):
        Settings(serve_mode="everything")

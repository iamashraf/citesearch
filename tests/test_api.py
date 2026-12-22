import logging

from fastapi.testclient import TestClient

from citesearch.api import app
from citesearch.config import ProviderConfig, Settings
from citesearch.reranker import DEFAULT_RERANKER_MODEL


def make_settings() -> Settings:
    return Settings(
        generator=ProviderConfig(provider="ollama", model="llama3.1:8b"),
        judge=ProviderConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="x"),
    )


def test_startup_triggers_seeding(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))
    captured = {}
    monkeypatch.setattr(
        "citesearch.api.seed_if_needed", lambda settings: captured.setdefault("called", True)
    )

    with TestClient(app):
        pass

    assert captured.get("called") is True


def test_startup_configures_tracing(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))
    captured = {}
    monkeypatch.setattr(
        "citesearch.api.configure_tracing",
        lambda service_name, settings: captured.setdefault("service_name", service_name),
    )

    with TestClient(app):
        pass

    assert captured["service_name"] == "citesearch-app"


def test_startup_warms_the_reranker_when_rerank_enabled(monkeypatch):
    """The reranker's CrossEncoder model is cached in-process but loaded
    lazily on first use -- without this, the first real user request after
    a restart pays that load cost instead of it happening at startup."""
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))
    captured = {}
    monkeypatch.setattr(
        "citesearch.api.get_reranker", lambda model_name: captured.setdefault("model_name", model_name)
    )

    with TestClient(app):
        pass

    assert captured["model_name"] == DEFAULT_RERANKER_MODEL


def test_startup_warms_the_resident_index_and_bm25_caches(monkeypatch):
    """load_index and get_bm25_index are resident (Chroma reopened / BM25
    rebuilt once per generation, not once per request) -- warming them
    here moves that one-time cost off the first real /v1/ask request,
    same reasoning as the reranker warm-up above."""
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.get_reranker", lambda model_name: None)
    called = []
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: called.append("load_index"))
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: called.append("get_bm25_index") or (None, []))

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
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.get_reranker", lambda model_name: None)

    def broken_load_index(settings):
        raise RuntimeError("index directory is unreadable")

    monkeypatch.setattr("citesearch.api.load_index", broken_load_index)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200


def test_startup_skips_reranker_warmup_when_rerank_disabled(monkeypatch):
    def settings_with_rerank_disabled() -> Settings:
        settings = make_settings()
        settings.rerank_enabled = False
        return settings

    monkeypatch.setattr("citesearch.api.get_settings", settings_with_rerank_disabled)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))
    called = []
    monkeypatch.setattr("citesearch.api.get_reranker", lambda model_name: called.append(model_name))

    with TestClient(app):
        pass

    assert called == []


def test_startup_configures_logging_and_metrics_alongside_tracing(monkeypatch):
    """lifespan must wire up configure_logging/configure_metrics alongside
    configure_tracing -- the app emits logs and records metrics, so both
    need their OTel providers set up before the app starts serving."""
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))
    order = []
    monkeypatch.setattr(
        "citesearch.api.configure_tracing",
        lambda service_name, settings: order.append(("tracing", service_name)),
    )
    monkeypatch.setattr(
        "citesearch.api.configure_logging",
        lambda service_name, settings: order.append(("logging", service_name)),
    )
    monkeypatch.setattr(
        "citesearch.api.configure_metrics",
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
    """Importing api.py must configure the citesearch logger so
    INFO-level messages (e.g. seed.py's progress logs) actually reach
    console output -- uvicorn only configures its own loggers, not ours."""
    package_logger = logging.getLogger("citesearch")
    assert package_logger.getEffectiveLevel() <= logging.INFO
    assert len(package_logger.handlers) >= 1

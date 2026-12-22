import logging
import threading

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from citesearch.app import create_app
from citesearch.config import ProviderConfig, Settings
from citesearch.deps import get_retriever
from citesearch.reranker import DEFAULT_RERANKER_MODEL


def make_settings() -> Settings:
    return Settings(
        generator=ProviderConfig(provider="ollama", model="llama3.1:8b"),
        judge=ProviderConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="x"),
    )


@pytest.fixture
def startup_stubs(monkeypatch):
    """Stubs everything the lifespan touches; a test re-patches only the step it asserts on."""
    for name in ("configure_tracing", "configure_logging", "configure_metrics"):
        monkeypatch.setattr(f"citesearch.app.{name}", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.app.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.app.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.app.get_bm25_index", lambda settings: (None, []))
    monkeypatch.setattr("citesearch.app.get_reranker", lambda model_name: None)


def start(settings=None):
    with TestClient(create_app(settings or make_settings())):
        pass


def test_startup_triggers_seeding(startup_stubs, monkeypatch):
    called = []
    monkeypatch.setattr("citesearch.app.seed_if_needed", lambda settings: called.append(True))

    start()

    assert called == [True]


def test_startup_configures_tracing(startup_stubs, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "citesearch.app.configure_tracing", lambda service_name, settings: captured.setdefault("service_name", service_name)
    )

    start()

    assert captured["service_name"] == "citesearch-app"


def test_startup_warms_the_reranker_when_rerank_enabled(startup_stubs, monkeypatch):
    """The CrossEncoder is loaded lazily on first use, so without this the first real request after a restart pays for it."""
    captured = {}
    monkeypatch.setattr("citesearch.app.get_reranker", lambda model_name: captured.setdefault("model_name", model_name))

    start()

    assert captured["model_name"] == DEFAULT_RERANKER_MODEL


def test_startup_warms_the_resident_index_and_bm25_caches(startup_stubs, monkeypatch):
    """Moves the one-time Chroma/BM25 construction cost off the first real /v1/ask request."""
    called = []
    monkeypatch.setattr("citesearch.app.load_index", lambda settings: called.append("load_index"))
    monkeypatch.setattr("citesearch.app.get_bm25_index", lambda settings: called.append("get_bm25_index") or (None, []))

    start()

    assert called == ["load_index", "get_bm25_index"]


def test_startup_survives_a_warm_up_failure(startup_stubs, monkeypatch):
    """A broken index directory or cache entry must not crash startup: the first real request rebuilds anyway."""

    def broken_load_index(settings):
        raise RuntimeError("index directory is unreadable")

    monkeypatch.setattr("citesearch.app.load_index", broken_load_index)

    with TestClient(create_app(make_settings())) as client:
        response = client.get("/health")

    assert response.status_code == 200


def test_startup_skips_reranker_warmup_when_rerank_disabled(startup_stubs, monkeypatch):
    called = []
    monkeypatch.setattr("citesearch.app.get_reranker", lambda model_name: called.append(model_name))

    start(make_settings().model_copy(update={"rerank_enabled": False}))

    assert called == []


def test_startup_configures_logging_and_metrics_alongside_tracing(startup_stubs, monkeypatch):
    """The app emits logs and records metrics, so all three OTel providers must be set up before it serves."""
    order = []
    for name, label in (("configure_tracing", "tracing"), ("configure_logging", "logging"), ("configure_metrics", "metrics")):
        monkeypatch.setattr(f"citesearch.app.{name}", lambda service_name, settings, label=label: order.append((label, service_name)))

    start()

    assert order == [("tracing", "citesearch-app"), ("logging", "citesearch-app"), ("metrics", "citesearch-app")]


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


def test_the_shared_app_fixture_stays_in_full_mode_whatever_the_environment_says(monkeypatch):
    monkeypatch.setenv("SERVE_MODE", "provider")

    assert "/v1/ask" in paths(create_app(Settings(serve_mode="full")))


def test_provider_mode_mounts_exactly_the_contract_routes():
    app = create_app(Settings(serve_mode="provider"))

    assert paths(app) == {*GROUND_ROUTES, "/healthz", "/readyz"}


def test_provider_mode_serves_no_docs_or_schema():
    client = TestClient(create_app(Settings(serve_mode="provider")))

    for path in ("/docs", "/redoc", "/openapi.json", "/health", "/ready"):
        assert client.get(path).status_code == 404, path


def test_full_mode_still_serves_the_docs_and_every_probe():
    client = TestClient(create_app(make_settings()))

    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    assert HEALTH_ROUTES <= paths(client.app)


@pytest.mark.parametrize("method, path", [("post", "/v1/ask"), ("post", "/v1/evaluate"), ("post", "/v1/ingest"), ("post", "/v1/index"), ("get", "/v1/jobs")])
def test_provider_mode_answers_404_for_the_app_routes(method, path):
    client = TestClient(create_app(Settings(serve_mode="provider")))

    assert getattr(client, method)(path).status_code == 404


def test_an_unknown_path_and_a_wrong_method_use_the_shared_error_body():
    client = TestClient(create_app(make_settings()))

    missing, wrong = client.get("/nope"), client.get("/v1/ask")

    assert (missing.status_code, missing.json()["error"]) == (404, "not_found")
    assert (wrong.status_code, wrong.json()["error"]) == (405, "method_not_allowed")


@pytest.mark.parametrize("path, field", [("/v1/ask", "query"), ("/v1/ingest", "source"), ("/v1/evaluate", "hybrid_alpha")])
def test_the_json_body_routes_still_document_their_request_body(path, field):
    schema = TestClient(create_app(make_settings())).get("/openapi.json").json()
    body = schema["paths"][path]["post"]["requestBody"]

    assert body["required"] is True
    assert field in body["content"]["application/json"]["schema"]["properties"]
    assert "$ref" not in str(body)


def test_an_unknown_serve_mode_is_refused():
    with pytest.raises(ValidationError):
        Settings(serve_mode="everything")


class _Retriever:
    """Stands in for retrieve: records the call and can hold it until the test lets go."""

    def __init__(self, fail=False, hold=False):
        self.calls, self.fail, self.gate, self.done = [], fail, threading.Event(), threading.Event()
        if not hold:
            self.gate.set()

    def __call__(self, query, settings, **kwargs):
        self.calls.append((query, settings, kwargs))
        assert self.gate.wait(10)
        try:
            if self.fail:
                raise RuntimeError("models unavailable")
            return []
        finally:
            self.done.set()


def _warm_app(retriever, **fields):
    app = create_app(make_settings().model_copy(update={"ground_warmup": True, **fields}))
    app.dependency_overrides[get_retriever] = lambda: retriever
    return app


def _wait_until_warm(app):
    for _ in range(500):
        if not app.state.warming:
            return
        threading.Event().wait(0.01)
    pytest.fail("warm-up never finished")


def test_warmup_is_on_by_default(monkeypatch):
    monkeypatch.delenv("GROUND_WARMUP")

    assert Settings().ground_warmup is True


def test_startup_runs_one_throwaway_retrieval_that_sees_no_documents(startup_stubs):
    retriever = _Retriever()
    app = _warm_app(retriever)

    with TestClient(app):
        _wait_until_warm(app)

    [(query, settings, kwargs)] = retriever.calls
    assert query and kwargs["labels"] == frozenset() and kwargs["k"] == 1
    assert settings.graph_enabled is False


def test_startup_does_not_wait_for_the_warmup_and_readyz_says_not_ready_until_it_ends(startup_stubs, monkeypatch):
    monkeypatch.setattr("citesearch.routes.health._probe", lambda settings: None)
    retriever = _Retriever(hold=True)
    app = _warm_app(retriever)

    with TestClient(app) as client:  # entering returned while the retrieval is still held
        assert client.get("/healthz").status_code == 200
        held = client.get("/readyz")
        retriever.gate.set()
        retriever.done.wait(10)
        _wait_until_warm(app)
        after = client.get("/readyz")

    assert (held.status_code, held.json()) == (503, {"error": "unavailable"})
    assert (after.status_code, after.json()) == (200, {"status": "ready"})


def test_a_failed_warmup_is_logged_never_blocks_start_and_ends_the_not_ready_state(startup_stubs, monkeypatch, caplog):
    monkeypatch.setattr("citesearch.routes.health._probe", lambda settings: None)
    retriever = _Retriever(fail=True)
    app = _warm_app(retriever)

    with caplog.at_level(logging.WARNING, logger="citesearch.app"), TestClient(app) as client:
        _wait_until_warm(app)
        response = client.get("/readyz")

    assert response.status_code == 200
    assert "Warm-up retrieval failed" in caplog.text


def test_warmup_off_runs_nothing_and_readyz_is_not_held(startup_stubs, monkeypatch):
    monkeypatch.setattr("citesearch.routes.health._probe", lambda settings: None)
    retriever = _Retriever()
    app = _warm_app(retriever, ground_warmup=False)

    with TestClient(app) as client:
        response = client.get("/readyz")

    assert retriever.calls == [] and response.status_code == 200


def test_warmup_runs_in_provider_mode_too(startup_stubs):
    retriever = _Retriever()
    app = _warm_app(retriever, serve_mode="provider")

    with TestClient(app):
        _wait_until_warm(app)

    assert len(retriever.calls) == 1

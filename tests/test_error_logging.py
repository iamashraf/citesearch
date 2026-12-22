"""A mapped error body hides the cause from the caller, so the server log must keep it, with the route template and the request id."""

import logging

import pytest
from fastapi.testclient import TestClient

from citesearch.config import Settings, get_settings
from citesearch.deps import get_answerer, get_evaluator, get_job_store, get_publisher, get_source_validator
from citesearch.jobs import JobStoreError
from citesearch.llm import LLMUnavailableError
from citesearch.queue import QueuePublishError

pytestmark = pytest.mark.usefixtures("open_roles")

JOB = "6f1c1a3e-6c0e-4a43-9d57-3a7f1f2b9a11"


class BrokenStore:
    async def get(self, job_id):
        raise JobStoreError("Failed to read job")

    async def create(self, job_id, kind, source):
        return None

    async def update(self, job_id, *, status, error=None):
        return None


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_a_model_failure_is_logged_with_its_route_class_and_request_id(app, caplog):
    def refuse(*args, **kwargs):
        raise LLMUnavailableError("Anthropic rejected the credentials.")

    app.dependency_overrides[get_settings] = lambda: Settings()
    app.dependency_overrides[get_answerer] = lambda: refuse

    response = TestClient(app).post("/v1/ask", json={"query": "hi"})

    [line] = warnings(caplog)
    assert "LLMUnavailableError" in line
    assert "/v1/ask" in line
    assert response.json()["request_id"] in line
    assert "Anthropic rejected the credentials." in line


def test_a_url_in_the_logged_text_loses_its_user_and_password(app, caplog):
    def refuse(*args, **kwargs):
        raise LLMUnavailableError("Could not reach Ollama at http://svc-user:hunter2@ollama.lan:11434. Is it running?")

    app.dependency_overrides[get_settings] = lambda: Settings()
    app.dependency_overrides[get_answerer] = lambda: refuse

    TestClient(app).post("/v1/ask", json={"query": "hi"})

    [line] = warnings(caplog)
    assert "http://ollama.lan:11434. Is it running?" in line
    assert "svc-user" not in line
    assert "hunter2" not in line


def test_the_log_names_the_route_template_never_the_caller_supplied_path(app, caplog):
    app.dependency_overrides[get_job_store] = BrokenStore

    response = TestClient(app).get(f"/v1/jobs/{JOB}")

    [line] = warnings(caplog)
    assert "/v1/jobs/{job_id}" in line
    assert JOB not in line
    assert "JobStoreError" in line
    assert response.json()["request_id"] in line


def test_an_unexpected_exception_is_a_json_500_that_never_shows_its_text(app, caplog):
    def explode(*args, **kwargs):
        raise RuntimeError("secret /etc/path detail")

    app.dependency_overrides[get_answerer] = lambda: explode

    response = TestClient(app, raise_server_exceptions=False).post("/v1/ask", json={"query": "hi"})

    assert response.status_code == 500
    assert response.headers["content-type"] == "application/json"
    assert set(response.json()) == {"error", "request_id"}
    assert response.json()["error"] == "internal"
    assert "secret" not in response.text
    [line] = warnings(caplog)
    assert "RuntimeError" in line
    assert "/v1/ask" in line
    assert response.json()["request_id"] in line
    assert "secret" not in line


def test_a_missing_file_is_the_callers_fault_only_on_ingest(app, caplog):
    def missing(source):
        raise FileNotFoundError(source)

    def no_golden_file(settings, path):
        raise FileNotFoundError(path)

    app.dependency_overrides[get_job_store] = BrokenStore
    app.dependency_overrides[get_source_validator] = lambda: missing
    app.dependency_overrides[get_evaluator] = lambda: no_golden_file
    client = TestClient(app, raise_server_exceptions=False)

    ingest = client.post("/v1/ingest", json={"source": "/docs/nope.md"})
    evaluate = client.post("/v1/evaluate", json={})

    assert (ingest.status_code, ingest.json()["error"]) == (404, "not_found")
    assert (evaluate.status_code, evaluate.json()["error"]) == (500, "internal")
    ingest_line, evaluate_line = warnings(caplog)
    assert "FileNotFoundError" in ingest_line and "/v1/ingest" in ingest_line
    assert "nope.md" not in ingest_line
    assert "FileNotFoundError" in evaluate_line and "/v1/evaluate" in evaluate_line


def test_a_failed_publish_is_logged_too(app, caplog):
    async def publish(settings, job_id, kind, source):
        raise QueuePublishError("Failed to publish job to the queue")

    app.dependency_overrides[get_job_store] = BrokenStore
    app.dependency_overrides[get_publisher] = lambda: publish
    app.dependency_overrides[get_source_validator] = lambda: lambda source: None

    response = TestClient(app).post("/v1/ingest", json={"source": "a.md"})

    [line] = warnings(caplog)
    assert response.json()["error"] == "queue_unavailable"
    assert "QueuePublishError" in line
    assert "/v1/ingest" in line
    assert response.json()["request_id"] in line

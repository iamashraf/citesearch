import uuid

import pytest
from fastapi.testclient import TestClient

from citesearch.config import Settings, get_settings
from citesearch.deps import get_job_store, get_publisher, get_source_validator
from citesearch.ingest import PathSecurityError, UnsupportedFileTypeError, UrlSecurityError
from citesearch.jobs import JobStoreError
from citesearch.queue import QueuePublishError


pytestmark = pytest.mark.usefixtures("open_roles")


class FakeStore:
    def __init__(self):
        self.created, self.updated, self.looked_up, self.listed = [], [], [], []
        self.records, self.fail_create, self.fail_update = {}, False, False

    async def create(self, job_id, kind, source):
        if self.fail_create:
            raise JobStoreError("redis down")
        self.created.append((job_id, kind, source))

    async def update(self, job_id, *, status, error=None):
        if self.fail_update:
            raise JobStoreError("redis down")
        self.updated.append((job_id, status, error))

    async def get(self, job_id):
        self.looked_up.append(job_id)
        return self.records.get(job_id)

    async def list(self, limit):
        self.listed.append(limit)
        return list(self.records.values())


class FakePublisher:
    def __init__(self):
        self.published, self.error = [], None

    async def __call__(self, settings, job_id, kind, source):
        if self.error:
            raise self.error
        self.published.append((job_id, kind, source))


@pytest.fixture
def store(dependency_overrides):
    fake = FakeStore()
    dependency_overrides[get_settings] = lambda: Settings()
    dependency_overrides[get_job_store] = lambda: fake
    return fake


@pytest.fixture
def publisher(dependency_overrides):
    fake = FakePublisher()
    dependency_overrides[get_publisher] = lambda: fake
    dependency_overrides[get_source_validator] = lambda: lambda source: None
    return fake


@pytest.fixture
def client(app):
    return TestClient(app)


def test_ingest_returns_202_and_records_then_publishes_the_job(client, store, publisher):
    response = client.post("/v1/ingest", json={"source": "a.pdf"})

    assert response.status_code == 202
    job_id = response.json()["job_id"]
    uuid.UUID(job_id)
    assert response.json()["status"] == "queued"
    assert store.created == [(job_id, "ingest", "a.pdf")]
    assert publisher.published == [(job_id, "ingest", "a.pdf")]


def test_ingest_marks_the_job_failed_and_returns_503_when_publish_fails(client, store, publisher):
    publisher.error = QueuePublishError("nats down")

    response = client.post("/v1/ingest", json={"source": "a.pdf"})

    assert response.status_code == 503
    assert response.json().keys() == {"error", "request_id"}
    assert response.json()["error"] == "queue_unavailable"
    assert response.headers["Retry-After"] == "1"
    assert [(status, error) for _, status, error in store.updated] == [("failed", "nats down")]


def test_a_publish_failure_is_still_503_when_marking_the_job_failed_also_fails(client, store, publisher):
    publisher.error = QueuePublishError("nats down")
    store.fail_update = True

    assert client.post("/v1/ingest", json={"source": "a.pdf"}).status_code == 503
    assert client.post("/v1/index").status_code == 503


def test_ingest_returns_503_when_the_job_store_write_fails(client, store, publisher):
    store.fail_create = True

    response = client.post("/v1/ingest", json={"source": "a.pdf"})

    assert response.status_code == 503
    assert response.json()["error"] == "unavailable"
    assert response.headers["Retry-After"] == "1"
    assert "redis" not in response.text
    assert publisher.published == []


def test_ingest_rejects_an_empty_source(client, store, publisher):
    assert client.post("/v1/ingest", json={"source": ""}).status_code == 422


@pytest.mark.parametrize(
    "exc_class, code", [(PathSecurityError, "path_not_allowed"), (UrlSecurityError, "url_not_allowed"), (UnsupportedFileTypeError, "unsupported_type")]
)
def test_ingest_returns_400_for_security_and_type_errors_and_enqueues_nothing(client, store, publisher, dependency_overrides, exc_class, code):
    def raise_error(source):
        raise exc_class("bad source")

    dependency_overrides[get_source_validator] = lambda: raise_error

    response = client.post("/v1/ingest", json={"source": "bad"})

    assert response.status_code == 400
    assert response.json()["error"] == code
    assert "bad source" not in response.text
    assert store.created == []


def test_ingest_returns_404_for_a_missing_file(client, store, publisher, dependency_overrides):
    def raise_error(source):
        raise FileNotFoundError(source)

    dependency_overrides[get_source_validator] = lambda: raise_error

    response = client.post("/v1/ingest", json={"source": "missing.pdf"})

    assert response.status_code == 404
    assert response.json()["error"] == "not_found"
    assert "missing.pdf" not in response.text


def test_index_returns_202_with_a_job_that_has_no_source(client, store, publisher):
    response = client.post("/v1/index")

    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert store.created == [(job_id, "index", None)]
    assert publisher.published == [(job_id, "index", None)]


def test_get_job_status_returns_the_job_record(client, store):
    known_id = str(uuid.uuid4())
    store.records[known_id] = {
        "job_id": known_id, "kind": "ingest", "source": "a.pdf", "status": "done",
        "result": {"documents_ingested": 1}, "error": None,
    }

    response = client.get(f"/v1/jobs/{known_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "done"


def test_get_job_status_returns_404_for_an_unknown_job(client, store):
    response = client.get(f"/v1/jobs/{uuid.uuid4()}")

    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_get_job_status_returns_404_for_a_malformed_job_id_without_touching_the_store(client, store):
    response = client.get("/v1/jobs/not-a-uuid")

    assert response.status_code == 404
    assert response.json()["error"] == "not_found"
    assert store.looked_up == []


def _record(job_id, kind, source, status):
    return {
        "job_id": job_id, "kind": kind, "source": source, "status": status, "result": None, "error": None,
        "created_at": "2026-01-02T00:00:00+00:00", "updated_at": "2026-01-02T00:00:00+00:00",
    }


def test_list_jobs_returns_the_stores_jobs_with_the_default_limit(client, store):
    store.records = {"job-2": _record("job-2", "index", None, "queued"), "job-1": _record("job-1", "ingest", "a.pdf", "done")}

    response = client.get("/v1/jobs")

    assert response.status_code == 200
    assert [job["job_id"] for job in response.json()["jobs"]] == ["job-2", "job-1"]
    assert store.listed == [50]


def test_list_jobs_passes_through_a_custom_limit(client, store):
    assert client.get("/v1/jobs?limit=5").status_code == 200
    assert store.listed == [5]


@pytest.mark.parametrize("limit", [201, 0, -1])
def test_list_jobs_rejects_a_limit_outside_1_to_200(client, store, limit):
    response = client.get(f"/v1/jobs?limit={limit}")

    assert response.status_code == 422
    assert (response.json()["error"], response.json()["field"]) == ("invalid", "limit")
    assert store.listed == []


def test_a_body_over_the_json_cap_is_413_before_it_is_parsed(client):
    big = b'{"source": "' + b"a" * (1 << 20) + b'"}'

    response = client.post("/v1/ingest", content=big, headers={"Content-Type": "application/json"})

    assert response.status_code == 413
    assert response.json()["error"] == "too_large"

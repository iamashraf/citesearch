"""The real get_job_store, with only the redis client faked: the dependency must run where the client can find the event loop."""

import pytest
import redis
from fastapi.testclient import TestClient

from citesearch import jobs
from citesearch.deps import get_publisher, get_source_validator

pytestmark = pytest.mark.usefixtures("open_roles")


class FakeAsyncRedis:
    def __init__(self, fail=False):
        self.fail, self.values, self.index = fail, {}, {}

    def _check(self):
        if self.fail:
            raise redis.ConnectionError("down")

    async def set(self, key, value, ex=None):
        self._check()
        self.values[key] = value

    async def get(self, key):
        self._check()
        return self.values.get(key)

    async def zadd(self, key, mapping):
        self._check()
        self.index.update(mapping)

    async def zrevrange(self, key, start, stop):
        self._check()
        return sorted(self.index, key=self.index.get, reverse=True)[start : stop + 1]

    async def zrem(self, key, member):
        self._check()
        self.index.pop(member, None)


class FakePublisher:
    def __init__(self):
        self.published = []

    async def __call__(self, settings, job_id, kind, source):
        self.published.append((job_id, kind, source))


@pytest.fixture
def client(app, monkeypatch):
    monkeypatch.setattr(jobs, "_client", None)
    monkeypatch.setattr(jobs, "_client_key", None)
    app.dependency_overrides[get_publisher] = FakePublisher
    app.dependency_overrides[get_source_validator] = lambda: lambda source: None
    return TestClient(app, raise_server_exceptions=False)


def use_redis(monkeypatch, fake):
    monkeypatch.setattr(jobs.redis.Redis, "from_url", lambda url: fake)


ROUTES = [
    ("post", "/v1/ingest", {"json": {"source": "a.md"}}),
    ("post", "/v1/index", {}),
    ("get", "/v1/jobs", {}),
    ("get", "/v1/jobs/6f1c1a3e-6c0e-4a43-9d57-3a7f1f2b9a11", {}),
]


@pytest.mark.parametrize(("method", "path", "kwargs"), ROUTES)
def test_an_unreachable_redis_is_a_503_json_error_not_a_plain_500(client, monkeypatch, method, path, kwargs):
    use_redis(monkeypatch, FakeAsyncRedis(fail=True))

    response = getattr(client, method)(path, **kwargs)

    assert response.status_code == 503
    assert response.json()["error"] == "unavailable"
    assert response.headers["Retry-After"] == "1"


def test_the_job_routes_work_through_the_real_dependency(client, monkeypatch):
    fake = FakeAsyncRedis()
    use_redis(monkeypatch, fake)

    accepted = client.post("/v1/ingest", json={"source": "a.md"})
    job_id = accepted.json()["job_id"]

    assert accepted.status_code == 202
    assert client.get(f"/v1/jobs/{job_id}").json()["source"] == "a.md"
    assert [job["job_id"] for job in client.get("/v1/jobs").json()["jobs"]] == [job_id]

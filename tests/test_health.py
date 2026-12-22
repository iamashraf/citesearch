import pytest
import requests
from fastapi.testclient import TestClient

from citesearch.api import app
from citesearch.config import Settings, get_settings


class _FakeAsyncRedisClient:
    async def ping(self):
        return True


class _OkEmbeddings:
    def embed_query(self, text):
        return [0.0]


@pytest.fixture
def client(dependency_overrides):
    dependency_overrides[get_settings] = lambda: Settings()
    return TestClient(app)


def _ollama_up(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda url, timeout: type("FakeResponse", (), {"raise_for_status": lambda self: None})())


def test_health_and_healthz_are_open_and_say_only_that_the_process_is_up(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/healthz").json() == {"status": "ok"}


def test_ready_reports_each_dependency_independently(client, monkeypatch):
    def failing_get_chunk_count(settings):
        raise RuntimeError("chroma down")

    monkeypatch.setattr("citesearch.routes.health.get_chunk_count", failing_get_chunk_count)
    monkeypatch.setattr("citesearch.routes.health.get_async_cache_client", lambda settings: _FakeAsyncRedisClient())
    _ollama_up(monkeypatch)

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"chroma": "unreachable", "redis": "ok", "ollama": "ok"}


def test_ready_returns_200_when_all_dependencies_are_reachable(client, monkeypatch):
    monkeypatch.setattr("citesearch.routes.health.get_chunk_count", lambda settings: 0)
    monkeypatch.setattr("citesearch.routes.health.get_async_cache_client", lambda settings: _FakeAsyncRedisClient())
    _ollama_up(monkeypatch)

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"chroma": "ok", "redis": "ok", "ollama": "ok"}


def test_readyz_is_200_when_the_index_and_embedding_backend_work(client, monkeypatch):
    monkeypatch.setattr("citesearch.routes.health.get_chunk_count", lambda settings: 3)
    monkeypatch.setattr("citesearch.routes.health.get_embeddings", lambda settings: _OkEmbeddings())

    assert client.get("/readyz").json() == {"status": "ready"}


@pytest.mark.parametrize("broken", ["index", "embeddings"])
def test_readyz_is_503_when_the_index_or_embedding_backend_is_unusable(client, monkeypatch, broken):
    def down(*args):
        raise ConnectionError("down")

    class DownEmbeddings:
        def embed_query(self, text):
            raise ConnectionError("ollama down")

    monkeypatch.setattr("citesearch.routes.health.get_chunk_count", down if broken == "index" else lambda settings: 3)
    monkeypatch.setattr("citesearch.routes.health.get_embeddings", lambda settings: DownEmbeddings() if broken == "embeddings" else _OkEmbeddings())

    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json() == {"error": "unavailable"}

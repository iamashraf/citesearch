import pytest
import redis

from citesearch import bm25_index, index


@pytest.fixture(autouse=True)
def _clear_process_local_index_caches():
    """Stops cached Chroma/BM25 handles leaking between tests that reuse an index_dir."""

    def clear():
        with index._index_cache_lock:
            index._index_cache.clear()
        with bm25_index._bm25_cache_lock:
            bm25_index._bm25_cache.clear()

    clear()
    yield
    clear()


@pytest.fixture
def dependency_overrides():
    """The app's dependency overrides, cleared after the test."""
    from citesearch.api import app

    yield app.dependency_overrides
    app.dependency_overrides.clear()


@pytest.fixture
def open_roles(dependency_overrides):
    """Skips the bearer check on the app routes, for tests about what those routes do."""
    from citesearch.security import Role, require

    for role in (Role.API, Role.WRITE):
        dependency_overrides[require(role)] = lambda: None


class FakeCache:
    def __init__(self):
        self.store = {}
        self.fail = False

    def get(self, key):
        if self.fail:
            raise redis.ConnectionError("down")
        return self.store.get(key)

    def set(self, key, value, ex=None):
        if self.fail:
            raise redis.ConnectionError("down")
        self.store[key] = value


@pytest.fixture(autouse=True)
def graph_cache(monkeypatch):
    """Keeps graph triplet/summary caching off the real Valkey and lets tests inspect it."""
    fake = FakeCache()
    for module in ("graph_extract", "community"):
        monkeypatch.setattr(f"citesearch.{module}.get_cache_client", lambda settings: fake, raising=False)
    return fake

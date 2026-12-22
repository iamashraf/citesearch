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


@pytest.fixture(autouse=True)
def _forget_token_warnings():
    """The unusable-token warning is logged once per role and state; each test starts with none logged."""
    from citesearch import security

    security._warned.clear()


@pytest.fixture
def app():
    """A full-mode app built from explicit settings, so a SERVE_MODE exported in the shell cannot remove the app routes."""
    from citesearch.app import create_app
    from citesearch.config import Settings

    return create_app(Settings(serve_mode="full"))


@pytest.fixture
def dependency_overrides(app):
    """The app's dependency overrides."""
    return app.dependency_overrides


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

import socket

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
        index._labels_cache[:] = [None, []]

    clear()
    yield
    clear()


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    """Keeps the fast suite network-free: an unfaked boundary fails loudly instead of reaching Ollama, Neo4j or the internet."""
    if request.node.get_closest_marker("allow_network"):
        yield
        return
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    attempts = []

    def blocked(real):
        def guard(self, address):
            if self.family == socket.AF_UNIX:
                return real(self, address)
            attempts.append(address)
            raise RuntimeError(f"{request.node.nodeid} tried to connect to {address!r}; fake that boundary or mark the test allow_network")

        return guard

    monkeypatch.setattr(socket.socket, "connect", blocked(real_connect))
    monkeypatch.setattr(socket.socket, "connect_ex", blocked(real_connect_ex))
    yield
    # code that degrades on errors would swallow the raise above, so the test still fails here
    assert not attempts, f"network connect attempted: {attempts}"


@pytest.fixture(autouse=True)
def _no_real_warmup(monkeypatch):
    """The startup warm-up runs a real retrieval that loads models; a test that wants it passes ground_warmup=True with a fake retriever."""
    monkeypatch.setenv("GROUND_WARMUP", "false")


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

    def sadd(self, name, *values):
        self.sets = getattr(self, "sets", {})
        self.sets.setdefault(name, set()).update(values)

    def expire(self, name, seconds):
        pass

    def scard(self, name):
        return len(getattr(self, "sets", {}).get(name, ()))

    def smembers(self, name):
        return set(getattr(self, "sets", {}).get(name, ()))

    def scan_iter(self, match="*"):
        if self.fail:
            raise redis.ConnectionError("down")
        prefix = match.rstrip("*")
        return iter([name for name in list(getattr(self, "sets", {})) if name.startswith(prefix)])

    def delete(self, *names):
        for name in names:
            self.store.pop(name, None)
            getattr(self, "sets", {}).pop(name, None)


@pytest.fixture(autouse=True)
def graph_cache(monkeypatch):
    """Keeps graph triplet/summary caching off the real Valkey and lets tests inspect it."""
    fake = FakeCache()
    for module in ("graph_extract", "community"):
        monkeypatch.setattr(f"citesearch.{module}.get_cache_client", lambda settings: fake, raising=False)
    return fake


@pytest.fixture
def rail_off(monkeypatch):
    """Turns the ground input rail off, so a test can prove the label gate holds when a hostile query gets past it."""
    monkeypatch.setattr("citesearch.ground_service.ground_rail.check", lambda query: None)

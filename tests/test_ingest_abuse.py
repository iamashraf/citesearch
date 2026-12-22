"""Hostile ingest sources through the real validators and the route: refused with a fixed 4xx body that names no path."""

import socket
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from citesearch.config import Settings, get_settings
from citesearch.deps import get_job_store, get_publisher, get_source_validator
from citesearch.ingest import UrlSecurityError, validate_source, validate_url
from tests.test_ingest_routes import FakePublisher, FakeStore

pytestmark = pytest.mark.usefixtures("open_roles")

REAL_GETADDRINFO = socket.getaddrinfo
NAMES = {"internal.example": "10.0.0.5", "meta.example": "169.254.169.254", "loop.example": "127.0.0.1", "public.example": "93.184.216.34", "six.example": "::1"}


def fake_getaddrinfo(host, port, *args, **kwargs):
    """Names map to fixed addresses; numeric forms go through the real parser; anything else fails to resolve."""
    if host in NAMES:
        return REAL_GETADDRINFO(NAMES[host], port, flags=socket.AI_NUMERICHOST)
    return REAL_GETADDRINFO(host, port, flags=socket.AI_NUMERICHOST)


@pytest.fixture(autouse=True)
def offline_dns(monkeypatch):
    monkeypatch.setattr("citesearch.ingest.socket.getaddrinfo", fake_getaddrinfo)


BLOCKED_URLS = [
    "http://127.0.0.1/",
    "http://127.1/",
    "http://2130706433/",
    "http://0x7f000001/",
    "http://[::1]/",
    "http://[::ffff:127.0.0.1]/",
    "http://0.0.0.0/",
    "http://169.254.169.254/latest/meta-data/",
    "http://10.0.0.5/",
    "http://192.168.1.1/",
    "http://172.16.0.1/",
    "http://100.64.0.1/",
    "http://user:pass@127.0.0.1/",
    "http://public.example@127.0.0.1/",
    "http://127.0.0.1:6379/",
    "http://internal.example/",
    "http://meta.example/",
    "http://loop.example/",
    "http://six.example/",
    "http://localhost/",
    "http://unresolvable.invalid/",
    "https://127.0.0.1/",
    "http://127.0.0.1#@public.example/",
]
NOT_HTTP = ["file:///etc/passwd", "ftp://public.example/x.md", "gopher://127.0.0.1/", "data:text/plain,hi", "javascript:alert(1)", "jar:http://public.example/a.jar!/x", "dict://127.0.0.1:11211/", "ldap://127.0.0.1/", "HTTP2://public.example/"]


@pytest.mark.parametrize("url", BLOCKED_URLS)
def test_an_internal_or_unresolvable_host_is_refused(url):
    with pytest.raises(UrlSecurityError):
        validate_url(url)


@pytest.mark.parametrize("url", ["http://public.example/a", "https://public.example:8443/a?b=1", "http://93.184.216.34/"])
def test_a_public_host_is_not_over_blocked(url):
    assert validate_url(url) == url


@pytest.fixture
def docs(tmp_path, monkeypatch):
    base = tmp_path / "docs"
    base.mkdir()
    (base / "ok.md").write_text("fine")
    (tmp_path / "outside.md").write_text("secret")
    (base / "link.md").symlink_to(tmp_path / "outside.md")
    (base / "dirlink").symlink_to(tmp_path)
    (base / "big.txt").write_bytes(b"x" * (2 * 1024 * 1024))
    (base / "run.sh").write_text("echo hi")
    (base / "ok.md.exe").write_text("x")
    monkeypatch.setattr("citesearch.ingest.get_settings", lambda: SimpleNamespace(docs_dir=base, max_file_size_mb=1))
    return base


@pytest.fixture
def client(app, dependency_overrides, docs):
    store, publisher = FakeStore(), FakePublisher()
    dependency_overrides[get_settings] = lambda: Settings(docs_dir=docs)
    dependency_overrides[get_job_store] = lambda: store
    dependency_overrides[get_publisher] = lambda: publisher
    dependency_overrides[get_source_validator] = lambda: validate_source
    client = TestClient(app)
    client.publisher, client.base = publisher, docs
    return client


def post(client, source):
    return client.post("/v1/ingest", json={"source": source})


BAD_SOURCES = [
    "../outside.md",
    "../../../../etc/passwd",
    "sub/../../outside.md",
    "link.md",
    "dirlink/outside.md",
    "/etc/passwd",
    "/etc/passwd.md",
    "~/secret.md",
    "run.sh",
    "ok.md.exe",
    "big.txt",
    "ok" + chr(0) + ".md",
    "ok.md" + chr(0) + ".exe",
    *NOT_HTTP,
    "\\\\server\\share\\x.md",
    "a" * 5000 + ".md",
    ("d/" * 3000) + "x.md",
    "http://127.0.0.1/",
    "http://169.254.169.254/",
    "http://[::1]:8080/",
]


@pytest.mark.parametrize("source", BAD_SOURCES, ids=[f"bad{i}" for i in range(len(BAD_SOURCES))])
def test_a_hostile_source_is_a_4xx_with_no_path_in_the_body_and_nothing_queued(client, source, tmp_path):
    response = post(client, source)

    assert 400 <= response.status_code < 500, (response.status_code, response.text[:200])
    for leaked in (str(tmp_path), str(client.base), "/etc/passwd", "Traceback", ".py"):
        assert leaked not in response.text
    assert client.publisher.published == []


def test_a_clean_file_inside_the_documents_folder_is_still_accepted(client):
    response = post(client, "ok.md")

    assert response.status_code == 202
    assert len(client.publisher.published) == 1


def test_a_missing_file_is_404_without_its_absolute_path(client, tmp_path):
    response = post(client, "missing.md")

    assert response.status_code == 404
    assert str(tmp_path) not in response.text


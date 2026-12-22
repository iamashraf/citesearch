"""v0.3 ingest cases over a real loopback TLS handshake: the real /v1/documents and /v1/ground routes, each reachable by its own certificate identity only."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import socket
import ssl
import threading
import time

import pytest
import uvicorn

from citesearch.app import create_app
from citesearch.documents_commit import Committer
from citesearch.documents_startup import claim_index
from citesearch.index_state import get_store
from citesearch.mtls import san_protocol
from tests.test_documents_routes import DOCS, GROUND, embedder, make_settings, put_body  # noqa: F401
from tests.test_ground import BODY
from tests.test_mtls import ALLOWED, INGEST, _client, pki  # noqa: F401

ID = "fees-cards-2026"
AS_INGEST = {"Authorization": f"Bearer {DOCS}"}
AS_READ = {"Authorization": f"Bearer {GROUND}"}
QUESTION = {**BODY, "query": "late payment fee", "labels": ["public", "verified"]}


@pytest.fixture
def served(pki, tmp_path, embedder):
    """The real app (documents routes mounted, fake embedder) behind uvicorn with a required client certificate and the SAN check."""
    settings = make_settings(tmp_path)
    claim_index(settings)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    certfile, keyfile = pki["server"]
    config = uvicorn.Config(
        create_app(settings), ssl_certfile=certfile, ssl_keyfile=keyfile, ssl_ca_certs=pki["ca"], ssl_cert_reqs=ssl.CERT_REQUIRED,
        http=san_protocol(frozenset({ALLOWED}), frozenset({INGEST})), lifespan="off", log_level="warning",
    )  # fmt: skip
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started
    yield f"https://localhost:{sock.getsockname()[1]}", settings
    server.should_exit = True
    thread.join(10)
    sock.close()


def write_calls(client, base, headers):
    return [
        client.put(f"{base}/v1/documents/{ID}", json=put_body(), headers=headers),
        client.put(f"{base}/v1/documents/{ID}?dry_run=true", json=put_body(), headers=headers),
        client.delete(f"{base}/v1/documents/{ID}", headers=headers),
        client.get(f"{base}/v1/documents/{ID}", headers=headers),
        client.get(f"{base}/v1/documents", headers=headers),
    ]


@pytest.mark.allow_network
def test_a_read_identity_with_the_write_token_gets_403_on_every_documents_call_and_changes_nothing(served, pki):
    base, settings = served

    with _client(pki, "allowed") as client:
        responses = write_calls(client, base, AS_INGEST)

    assert [r.status_code for r in responses] == [403] * 5
    assert all(r.json() == {"error": "forbidden"} for r in responses)
    assert get_store(settings.index_dir).snapshot().documents == {}


@pytest.mark.allow_network
@pytest.mark.parametrize("headers", [AS_READ, AS_INGEST])
def test_an_ingest_identity_gets_403_on_ground_and_capabilities_with_either_token(served, pki, headers):
    base, settings = served

    with _client(pki, "ingest") as client:
        ground = client.post(f"{base}/v1/ground", json=QUESTION, headers=headers)
        capabilities = client.get(f"{base}/v1/capabilities", headers=headers)

    assert (ground.status_code, capabilities.status_code) == (403, 403)
    assert ground.json() == capabilities.json() == {"error": "forbidden"}


@pytest.mark.allow_network
def test_each_identity_with_its_own_token_does_its_own_job_end_to_end(served, pki):
    base, settings = served

    with _client(pki, "ingest") as writer:
        assert writer.put(f"{base}/v1/documents/{ID}", json=put_body(), headers=AS_INGEST).status_code == 202
        assert writer.get(f"{base}/v1/documents/{ID}", headers=AS_INGEST).json()["state"] == "pending"
        Committer(settings).commit_next()
        assert writer.get(f"{base}/v1/documents/{ID}", headers=AS_INGEST).json()["state"] == "indexed"
    with _client(pki, "allowed") as reader:
        found = reader.post(f"{base}/v1/ground", json=QUESTION, headers=AS_READ).json()
        assert found["status"] == "found" and {item["document_id"] for item in found["evidence"]} == {ID}
    with _client(pki, "ingest") as writer:
        assert writer.delete(f"{base}/v1/documents/{ID}", headers=AS_INGEST).status_code == 200
    with _client(pki, "allowed") as reader:
        assert reader.post(f"{base}/v1/ground", json=QUESTION, headers=AS_READ).json()["status"] == "none"


@pytest.mark.allow_network
def test_the_certificate_does_not_replace_the_bearer_token(served, pki):
    base, _ = served

    with _client(pki, "ingest") as writer:
        assert writer.put(f"{base}/v1/documents/{ID}", json=put_body(), headers=AS_READ).status_code == 401
        assert writer.put(f"{base}/v1/documents/{ID}", json=put_body()).status_code == 401
    with _client(pki, "allowed") as reader:
        assert reader.post(f"{base}/v1/ground", json=QUESTION, headers=AS_INGEST).status_code == 401
        assert reader.post(f"{base}/v1/ground", json=QUESTION).status_code == 401

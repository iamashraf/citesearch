"""The purge token: its own role, its own route, and no other route."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from citesearch.app import create_app
from citesearch.config import Settings
from citesearch.documents_startup import claim_index
from citesearch.mtls import _is_documents
from citesearch.security import assert_distinct_tokens

DOCS, GROUND, PURGE = "documents-token", "ground-token", "purge-token"
REQUEST = {
    "purge_request_id": "pr-7f3a9c01", "expected_record_sha256": "0" * 64, "reason": "retention",
    "dry_run": True, "audit_id": "aud-2291", "approved_by": "jsmith",
}  # fmt: skip


def make_settings(tmp_path, purge: str | None = PURGE, **extra) -> Settings:
    files = {}
    for name, token in (("documents", DOCS), ("ground", GROUND), ("purge", purge)):
        if token is not None:
            files[f"{name}_token_file"] = tmp_path / f"{name}.token"
            files[f"{name}_token_file"].write_text(token + "\n")
    return Settings(serve_mode="full", rerank_enabled=False, index_dir=tmp_path / "index", **files, **extra)


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def client(tmp_path):
    settings = make_settings(tmp_path)
    claim_index(settings)
    return TestClient(create_app(settings))


def test_the_purge_token_opens_the_purge_route(client):
    response = client.post("/v1/documents/runbook-v1/purge", json={}, headers=bearer(PURGE))

    assert response.status_code == 422  # past the token check, refused on the body
    assert response.json()["error"] == "invalid"


def test_the_write_token_is_403_on_the_purge_route(client):
    response = client.post("/v1/documents/runbook-v1/purge", json=REQUEST, headers=bearer(DOCS))

    assert (response.status_code, response.json()["error"]) == (403, "forbidden")


@pytest.mark.parametrize("headers", [{}, bearer("nope"), bearer(GROUND)])
def test_no_token_or_a_wrong_one_is_401_on_the_purge_route(client, headers):
    assert client.post("/v1/documents/runbook-v1/purge", json=REQUEST, headers=headers).status_code == 401


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("put", "/v1/documents/runbook-v1"),
        ("delete", "/v1/documents/runbook-v1"),
        ("get", "/v1/documents"),
        ("post", "/v1/ground"),
        ("get", "/v1/capabilities"),
        ("post", "/v1/ask"),
        ("post", "/v1/ingest"),
        ("get", "/v1/jobs"),
    ],
)
def test_the_purge_token_is_403_on_every_other_route(client, method, path):
    response = getattr(client, method)(path, headers=bearer(PURGE))

    assert (response.status_code, response.json()["error"]) == (403, "forbidden")


def test_the_purge_token_may_read_one_document_to_verify(client):
    response = client.get("/v1/documents/runbook-v1", headers=bearer(PURGE))

    assert (response.status_code, response.json()["error"]) == (404, "not_found")


def test_the_write_token_still_reads_one_document(client):
    assert client.get("/v1/documents/runbook-v1", headers=bearer(DOCS)).status_code == 404


def test_a_purge_token_that_equals_another_role_refuses_the_start(tmp_path):
    settings = make_settings(tmp_path, purge=DOCS)

    with pytest.raises(ValueError, match="same secret"):
        assert_distinct_tokens(settings)


def test_a_purge_token_that_becomes_the_write_token_after_a_rotation_is_503(tmp_path):
    settings = make_settings(tmp_path)
    claim_index(settings)
    client = TestClient(create_app(settings))
    settings.purge_token_file.write_text(DOCS)

    assert client.post("/v1/documents/runbook-v1/purge", json=REQUEST, headers=bearer(DOCS)).status_code == 503


def test_without_a_purge_token_the_purge_route_is_422_unsupported(tmp_path):
    settings = make_settings(tmp_path, purge=None)
    claim_index(settings)
    response = TestClient(create_app(settings)).post("/v1/documents/runbook-v1/purge", json=REQUEST, headers=bearer(DOCS))

    assert (response.status_code, response.json()["error"]) == (422, "unsupported")


def test_a_purge_token_without_a_documents_token_refuses_the_settings(tmp_path):
    (tmp_path / "purge.token").write_text(PURGE)

    with pytest.raises(ValidationError, match="PURGE_TOKEN_FILE"):
        Settings(purge_token_file=tmp_path / "purge.token")


def test_the_retention_default_is_zero_and_negative_is_refused():
    assert Settings().backup_retention_days == 0
    with pytest.raises(ValidationError):
        Settings(backup_retention_days=-1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("purge_request_id", "short"), ("purge_request_id", "x" * 65), ("purge_request_id", "has space!"),
        ("expected_record_sha256", "abc"), ("reason", "boredom"), ("audit_id", ""), ("approved_by", ""),
    ],
)  # fmt: skip
def test_the_request_fields_are_validated(client, field, value):
    response = client.post("/v1/documents/runbook-v1/purge", json={**REQUEST, field: value}, headers=bearer(PURGE))

    assert (response.status_code, response.json()["error"], response.json()["field"]) == (422, "invalid", field)


def test_the_purge_path_is_judged_as_a_documents_route_by_mutual_tls():
    assert _is_documents("/v1/documents/runbook-v1/purge")

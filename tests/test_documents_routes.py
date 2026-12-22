import hashlib
import json
import logging
import time

import pytest
from fastapi.testclient import TestClient

from citesearch.app import create_app
from citesearch.config import Settings
from citesearch.documents_commit import Committer
from citesearch.documents_startup import claim_index
from citesearch.index_state import get_store
from tests.test_app import startup_stubs  # noqa: F401
from tests.test_documents_commit import Embedder
from tests.test_ground import BODY

DOCS, GROUND = "documents-token", "ground-token"
TEXT = "# Card fees\n\nThe late payment fee is £12.\n"
CANARY = "Zanzibar"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def put_body(**overrides) -> dict:
    return {"text": TEXT, "content_sha256": sha(TEXT), "labels": ["verified", "public"], "effective_date": "2026-01-01", **overrides}


@pytest.fixture
def embedder(monkeypatch):
    fake = Embedder()
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: fake)
    return fake


def make_settings(tmp_path, **overrides) -> Settings:
    for name, token in (("documents", DOCS), ("ground", GROUND)):
        (tmp_path / f"{name}.token").write_text(token + "\n")
    return Settings(
        index_dir=tmp_path / "index", documents_token_file=tmp_path / "documents.token", ground_token_file=tmp_path / "ground.token",
        serve_mode="provider", rerank_enabled=False, docs_dir=tmp_path, **overrides,
    )


@pytest.fixture
def settings(tmp_path, embedder):
    settings = make_settings(tmp_path)
    claim_index(settings)
    return settings


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings), headers={"Authorization": f"Bearer {DOCS}"})


def put(client, document_id="fees-cards-2026", params="", **overrides):
    return client.put(f"/v1/documents/{document_id}{params}", json=put_body(**overrides))


def commit(settings):
    return Committer(settings).commit_next()


def error(response) -> dict:
    return {k: v for k, v in response.json().items() if k != "request_id"}


def test_a_put_is_202_pending_with_retry_after_and_the_conformance_record_hash(client, settings):
    response = put(client)

    assert response.status_code == 202
    assert response.headers["retry-after"] == "2"
    body = response.json()
    assert (body["id"], body["revision"], body["state"]) == ("fees-cards-2026", 1, "pending")
    assert body["record_sha256"] == "2e758a3ab774073243b06a686ee5c2896fb6abfb15634525bbf5a906e7aac1cb"
    assert body["content_sha256"] == sha(TEXT)
    assert body["poll_after_ms"] == 2000
    assert body["index_version"] == get_store(settings.index_dir).snapshot().index_version
    assert body["labels"] == ["public", "verified"]


def test_the_same_put_again_while_pending_is_202_with_the_same_record(client):
    first = put(client).json()

    again = put(client)

    assert again.status_code == 202 and again.json() == first


def test_the_same_put_after_the_commit_is_a_200_no_op_with_the_same_index_version(client, settings):
    put(client)
    commit(settings)
    version = client.get("/v1/documents/fees-cards-2026").json()["index_version"]

    repeat = put(client)

    assert repeat.status_code == 200
    assert (repeat.json()["state"], repeat.json()["index_version"]) == ("indexed", version)


def test_get_follows_the_document_from_pending_to_indexed(client, settings):
    assert client.get("/v1/documents/fees-cards-2026").status_code == 404
    put(client)
    assert client.get("/v1/documents/fees-cards-2026").json()["state"] == "pending"

    commit(settings)

    view = client.get("/v1/documents/fees-cards-2026").json()
    assert view["state"] == "indexed" and view["applied_index_version"] == view["index_version"]
    assert "text" not in view


def test_a_missing_document_is_a_404_with_the_shared_error_body(client):
    response = client.get("/v1/documents/nothing-here")

    assert (response.status_code, error(response)) == (404, {"error": "not_found"})
    assert response.json()["request_id"]


@pytest.mark.parametrize(
    "overrides, status, expected",
    [
        ({"content_sha256": "0" * 64}, 422, {"error": "sha_mismatch", "field": "content_sha256"}),
        ({"effective_date": "2099-01-01"}, 422, {"error": "invalid", "field": "effective_date"}),
        ({"labels": []}, 422, {"error": "invalid", "field": "labels"}),
        ({"supersedes": ["fees-cards-2026"]}, 422, {"error": "invalid", "field": "supersedes"}),
        ({"text": "no title"}, 422, {"error": "invalid", "field": "text"}),
    ],
)
def test_a_bad_record_is_refused_before_anything_is_stored(client, settings, overrides, status, expected):
    response = put(client, **overrides)

    assert (response.status_code, error(response)) == (status, expected)
    assert get_store(settings.index_dir).snapshot().documents == {}


def test_a_missing_required_field_names_it_without_echoing_values(client):
    response = client.put("/v1/documents/a", json={"labels": ["public"], "effective_date": "2026-01-01", "content_sha256": "0" * 64})

    assert (response.status_code, error(response)) == (422, {"error": "invalid", "field": "text"})


def test_a_bad_id_in_the_path_is_422_on_id(client):
    assert error(put(client, "Bad_Id")) == {"error": "invalid", "field": "id"}


def test_malformed_json_is_422_on_body(client):
    response = client.put("/v1/documents/a", content=b"{nope", headers={"Content-Type": "application/json"})

    assert (response.status_code, error(response)) == (422, {"error": "invalid", "field": "body"})


def test_a_non_json_content_type_is_415(client):
    response = client.put("/v1/documents/a", content=json.dumps(put_body()).encode(), headers={"Content-Type": "text/plain"})

    assert response.status_code == 415


def test_a_body_over_the_ingest_cap_is_413_before_it_is_read(tmp_path, embedder):
    settings = make_settings(tmp_path, max_document_bytes=10)
    claim_index(settings)
    client = TestClient(create_app(settings), headers={"Authorization": f"Bearer {DOCS}"})
    big = json.dumps(put_body(text="x" * 70000)).encode()

    declared = client.put("/v1/documents/a", content=big, headers={"Content-Type": "application/json"})
    chunked = client.put("/v1/documents/a", content=iter([big[:30000], big[30000:]]), headers={"Content-Type": "application/json"})

    assert declared.status_code == 413 and chunked.status_code == 413


def test_a_text_over_max_document_bytes_is_413_on_text(tmp_path, embedder):
    settings = make_settings(tmp_path, max_document_bytes=len(TEXT.encode()))
    claim_index(settings)
    client = TestClient(create_app(settings), headers={"Authorization": f"Bearer {DOCS}"})
    longer = TEXT + "x"

    assert put(client).status_code == 202
    response = put(client, "other", text=longer, content_sha256=sha(longer))
    assert (response.status_code, error(response)) == (413, {"error": "too_large", "field": "text"})


def test_a_label_outside_the_allowlist_is_403(tmp_path, embedder):
    settings = make_settings(tmp_path, ingest_labels="public")
    claim_index(settings)
    client = TestClient(create_app(settings), headers={"Authorization": f"Bearer {DOCS}"})

    response = put(client)

    assert (response.status_code, error(response)) == (403, {"error": "label_not_allowed", "field": "labels"})


def test_revisions_conflict_and_withdrawn_ids_are_409(client):
    put(client, revision=2)

    assert error(put(client, revision=1)) == {"error": "stale_revision"}
    assert error(put(client, revision=2, labels=["public"])) == {"error": "revision_conflict"}
    client.delete("/v1/documents/fees-cards-2026")
    assert (put(client, revision=9).status_code, error(put(client, revision=9))) == (409, {"error": "withdrawn"})


def test_max_documents_is_413_on_documents(tmp_path, embedder):
    settings = make_settings(tmp_path, max_documents=1)
    claim_index(settings)
    client = TestClient(create_app(settings), headers={"Authorization": f"Bearer {DOCS}"})
    put(client, "one")

    response = put(client, "two")

    assert (response.status_code, error(response)) == (413, {"error": "too_large", "field": "documents"})


def test_dry_run_validates_and_stores_nothing_and_never_embeds(client, settings, embedder):
    embedder.during = lambda: pytest.fail("a dry run must not embed")

    response = put(client, params="?dry_run=true")

    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True and body["record_sha256"].startswith("2e758a3a") and body["content_sha256"] == sha(TEXT)
    assert body["index_version"] == get_store(settings.index_dir).snapshot().index_version
    assert get_store(settings.index_dir).snapshot().documents == {}
    assert not (settings.index_dir / "documents" / "text").exists()


def test_dry_run_runs_the_same_refusals(client):
    assert put(client, params="?dry_run=true", content_sha256="0" * 64).status_code == 422
    client.delete("/v1/documents/fees-cards-2026")
    assert put(client, params="?dry_run=true").status_code == 409


def test_delete_withdraws_and_repeats_with_the_same_state(client, settings):
    put(client)
    commit(settings)

    first = client.delete("/v1/documents/fees-cards-2026")
    again = client.delete("/v1/documents/fees-cards-2026")

    assert first.status_code == again.status_code == 200
    assert first.json() == again.json()
    body = first.json()
    assert body["state"] == "withdrawn" and body["withdrawn_index_version"] == body["index_version"]
    assert client.get("/v1/documents/fees-cards-2026").json() == body


def test_delete_unrouted_keeps_nothing_and_the_id_returns(client):
    put(client)

    body = client.delete("/v1/documents/fees-cards-2026?reason=unrouted").json()

    assert body["state"] == "unrouted"
    assert client.get("/v1/documents/fees-cards-2026").status_code == 404
    assert put(client).status_code == 202


def test_delete_with_an_unknown_reason_or_a_bad_id_is_422(client):
    assert error(client.delete("/v1/documents/a?reason=gone")) == {"error": "invalid", "field": "reason"}
    assert error(client.delete("/v1/documents/Bad_Id")) == {"error": "invalid", "field": "id"}


def test_ground_returns_the_document_under_its_put_id_and_stops_after_the_delete(client, settings):
    put(client)
    commit(settings)
    ground = TestClient(client.app, headers={"Authorization": f"Bearer {GROUND}"})
    body = {**BODY, "query": "late payment fee", "labels": ["public", "verified"], "max_items": 5}

    found = ground.post("/v1/ground", json=body).json()
    assert found["status"] == "found"
    assert {item["document_id"] for item in found["evidence"]} == {"fees-cards-2026"}
    assert found["index_version"] == client.get("/v1/documents/fees-cards-2026").json()["index_version"]
    assert ground.get("/v1/capabilities").json()["labels"] == ["public", "verified"]

    client.delete("/v1/documents/fees-cards-2026")

    assert ground.post("/v1/ground", json=body).json()["status"] == "none"
    assert ground.get("/v1/capabilities").json()["labels"] == []


def test_the_write_token_is_the_only_credential_for_the_documents_routes(client):
    ground = {"Authorization": f"Bearer {GROUND}"}

    assert client.put("/v1/documents/a", json=put_body(), headers=ground).status_code == 401
    assert client.delete("/v1/documents/a", headers=ground).status_code == 401
    assert client.get("/v1/documents/a", headers=ground).status_code == 401
    assert TestClient(client.app).put("/v1/documents/a", json=put_body()).status_code == 401


def test_the_audit_line_has_ids_and_hashes_and_never_text_title_or_label_values(client, settings, caplog):
    text = f"# {CANARY} title\n\nBody words about {CANARY} here.\n"
    traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

    with caplog.at_level(logging.DEBUG):
        client.put(
            "/v1/documents/audit-doc", json=put_body(text=text, content_sha256=sha(text), labels=[f"{CANARY}-label"]), headers={"traceparent": traceparent}
        )
        commit(settings)
        client.delete("/v1/documents/audit-doc")

    assert CANARY not in caplog.text
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("document.write")]
    assert len(lines) == 2
    assert "op=put" in lines[0] and "id=audit-doc" in lines[0] and f"content_sha256={sha(text)[:12]}" in lines[0] and "4bf92f3577b34da6a3ce929d0e0e4736" in lines[0]
    assert "result=accepted" in lines[0] and "version_before=" in lines[0] and "version_after=" in lines[0]
    assert "op=delete" in lines[1] and "result=withdrawn" in lines[1]


def test_a_refused_put_is_audited_with_its_error_code(client, caplog):
    with caplog.at_level(logging.INFO):
        put(client, content_sha256="0" * 64)

    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("document.write")]
    assert "result=sha_mismatch" in line


@pytest.mark.usefixtures("startup_stubs")
def test_a_put_is_committed_by_the_runner_and_get_reaches_indexed(tmp_path, embedder):
    settings = make_settings(tmp_path)
    app = create_app(settings)

    with TestClient(app, headers={"Authorization": f"Bearer {DOCS}"}) as client:
        assert put(client).status_code == 202
        for _ in range(500):
            if client.get("/v1/documents/fees-cards-2026").json()["state"] == "indexed":
                break
            time.sleep(0.02)
        else:
            pytest.fail("never indexed")


def test_before_the_index_is_claimed_the_routes_answer_503_not_a_crash(tmp_path, embedder):
    client = TestClient(create_app(make_settings(tmp_path)), headers={"Authorization": f"Bearer {DOCS}"})

    assert client.get("/v1/documents/a").status_code == 503
    assert put(client).status_code == 503

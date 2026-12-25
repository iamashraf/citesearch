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


def test_a_lone_surrogate_escape_in_text_is_422_on_text_not_body(client):
    raw = ('{"text": "# T' + chr(92) + 'n' + chr(92) + 'nx ' + chr(92) + 'ud800 y", "content_sha256": "' + "0" * 64 + '", "labels": ["public"], "effective_date": "2026-01-01"}').encode()

    response = client.put("/v1/documents/a", content=raw, headers={"Content-Type": "application/json"})

    assert (response.status_code, error(response)) == (422, {"error": "invalid", "field": "text"})


def test_a_lone_surrogate_escape_in_another_field_is_a_422_never_a_5xx(client):
    raw = ('{"text": "# T' + chr(92) + 'n' + chr(92) + 'nx y", "content_sha256": "' + "0" * 64 + '", "labels": ["pub' + chr(92) + 'ud800"], "effective_date": "2026-01-01"}').encode()

    response = client.put("/v1/documents/a", content=raw, headers={"Content-Type": "application/json"})

    assert response.status_code == 422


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


def ids(response) -> list[str]:
    return [item["id"] for item in response.json()["documents"]]


def three(client):
    for name in ("a0", "a-b", "a"):
        put(client, name)


def test_the_list_is_ordered_by_code_point_never_holds_text_and_has_no_next_for_one_page(client):
    three(client)

    response = client.get("/v1/documents")

    assert response.status_code == 200
    assert ids(response) == ["a", "a-b", "a0"]
    assert "next" not in response.json()
    assert all("text" not in item for item in response.json()["documents"])
    assert response.json()["documents"][0]["state"] == "pending"


def test_the_cursor_walks_the_pages_in_order(client, monkeypatch):
    monkeypatch.setattr("citesearch.routes.documents.PAGE_SIZE", 2)
    three(client)

    first = client.get("/v1/documents")
    second = client.get("/v1/documents", params={"cursor": first.json()["next"]})

    assert ids(first) == ["a", "a-b"] and first.json()["next"] == "a-b"
    assert ids(second) == ["a0"] and "next" not in second.json()


def test_the_state_filter_includes_pending_and_withdrawn(client, settings):
    three(client)
    commit(settings)
    client.delete("/v1/documents/a-b")

    assert ids(client.get("/v1/documents", params={"state": "pending"})) == ["a"]
    assert ids(client.get("/v1/documents", params={"state": "indexed"})) == ["a0"]
    assert ids(client.get("/v1/documents", params={"state": "withdrawn"})) == ["a-b"]
    assert ids(client.get("/v1/documents", params={"state": "failed"})) == []
    assert error(client.get("/v1/documents", params={"state": "gone"})) == {"error": "invalid", "field": "state"}


def test_the_state_filter_finds_indexed_documents(client, settings):
    put(client, "only")
    commit(settings)

    assert ids(client.get("/v1/documents", params={"state": "indexed"})) == ["only"]


def test_updated_since_keeps_records_updated_at_or_after_the_time_and_honours_the_offset(client, settings):
    put(client, "early")
    with get_store(settings.index_dir).transaction() as draft:
        draft.documents["early"]["pending"]["updated_at"] = "2026-03-01T10:00:00+00:00"
        draft.mark()
    put(client, "late")
    with get_store(settings.index_dir).transaction() as draft:
        draft.documents["late"]["pending"]["updated_at"] = "2026-03-01T12:00:00+00:00"
        draft.mark()

    assert ids(client.get("/v1/documents", params={"updated_since": "2026-03-01T12:00:00+00:00"})) == ["late"]
    assert ids(client.get("/v1/documents", params={"updated_since": "2026-03-01T13:00:00+01:00"})) == ["late"]  # the same instant, another zone
    assert ids(client.get("/v1/documents", params={"updated_since": "2026-03-01T13:30:00+01:00"})) == []
    assert ids(client.get("/v1/documents", params={"updated_since": "2026-03-01T09:00:00Z"})) == ["early", "late"]


@pytest.mark.parametrize("stamp", ["2026-03-01T12:00:00", "yesterday", "2026-03-01", ""])
def test_a_naive_or_malformed_updated_since_is_422_on_updated_since(client, stamp):
    response = client.get("/v1/documents", params={"updated_since": stamp})

    assert (response.status_code, error(response)) == (422, {"error": "invalid", "field": "updated_since"})


def test_the_list_needs_the_documents_token(client):
    assert client.get("/v1/documents", headers={"Authorization": f"Bearer {GROUND}"}).status_code == 401


def caps(settings, monkeypatch=None):
    return TestClient(create_app(settings), headers={"Authorization": f"Bearer {GROUND}"}).get("/v1/capabilities").json()


def test_capabilities_declare_contract_0_3_with_the_ingest_keys_when_the_token_is_set(settings):
    body = caps(settings)

    assert body["contract"] == "0.6"
    assert body["supports"] == {"draft": False, "as_of": True, "include_superseded": True, "tags": False, "ingest": True, "ingest_async": True, "supersedes_mode": "retain"}
    assert body["limits"]["max_document_bytes"] == 65536
    assert body["limits"]["max_documents"] == 1000
    assert body["limits"]["max_ingest_body_bytes"] == 6 * 65536 + 16384
    assert body["limits"]["document_id_pattern"] == "^[a-z0-9][a-z0-9-]{0,99}$"
    assert body["limits"]["reserved_ids"] == []
    assert body["limits"]["max_deadline_ms"] == 5000
    assert "ingest_labels" not in body


def test_capabilities_list_the_ingest_label_allowlist_when_one_is_set(tmp_path, embedder):
    settings = make_settings(tmp_path, ingest_labels="public, verified")
    claim_index(settings)

    assert caps(settings)["ingest_labels"] == ["public", "verified"]


def test_capabilities_carry_no_ingest_keys_without_the_token(tmp_path):
    (tmp_path / "ground.token").write_text(GROUND)
    body = caps(Settings(index_dir=tmp_path / "index", ground_token_file=tmp_path / "ground.token", serve_mode="provider"))

    assert body["contract"] == "0.6"
    assert "ingest" not in body["supports"] and "ingest_async" not in body["supports"]
    assert "max_document_bytes" not in body["limits"] and "ingest_labels" not in body


def test_the_index_version_changes_on_a_commit_and_a_delete_but_not_on_an_accept_or_a_repeat(client, settings):
    ground = TestClient(client.app, headers={"Authorization": f"Bearer {GROUND}"})

    def version():
        return ground.get("/v1/capabilities").json()["index_version"]

    start = version()
    put(client)
    assert version() == start
    commit(settings)
    committed = version()
    assert committed != start
    put(client)
    assert version() == committed
    client.delete("/v1/documents/fees-cards-2026")
    assert version() not in (start, committed)


def test_two_fresh_indexes_never_share_an_index_version(tmp_path_factory, embedder):
    versions = set()
    for _ in range(2):
        settings = make_settings(tmp_path_factory.mktemp("provider"))
        claim_index(settings)
        versions.add(caps(settings)["index_version"])

    assert len(versions) == 2


def test_capabilities_read_no_rows_and_scan_no_disk_beyond_the_state_file(client, settings, monkeypatch):
    put(client)
    commit(settings)
    monkeypatch.setattr("citesearch.index.load_index", lambda s: pytest.fail("capabilities must not touch the index"))
    monkeypatch.setattr("citesearch.index_state.StateStore._parse", staticmethod(lambda raw: pytest.fail("the state file is parsed once per change")))
    ground = TestClient(client.app, headers={"Authorization": f"Bearer {GROUND}"})
    ground.get("/v1/capabilities")  # may parse once if the cache was cold

    assert ground.get("/v1/capabilities").status_code == 200


@pytest.mark.usefixtures("startup_stubs")
@pytest.mark.parametrize("reason", ["withdrawn", "unrouted"])
def test_a_delete_removes_the_rows_in_the_background_without_a_restart(tmp_path, embedder, reason):
    from citesearch.index import load_index

    settings = make_settings(tmp_path)
    app = create_app(settings)

    def wait(check):
        for _ in range(500):
            if check():
                return
            time.sleep(0.02)
        pytest.fail("timed out")

    with TestClient(app, headers={"Authorization": f"Bearer {DOCS}"}) as client:
        put(client)
        wait(lambda: client.get("/v1/documents/fees-cards-2026").json()["state"] == "indexed")
        assert load_index(settings).get(where={"doc_id": "fees-cards-2026"})["ids"]

        client.delete(f"/v1/documents/fees-cards-2026?reason={reason}")

        wait(lambda: load_index(settings).get(where={"doc_id": "fees-cards-2026"})["ids"] == [])


def test_an_owned_index_never_clears_the_chroma_client_cache_because_it_has_one_writer(client, settings, monkeypatch):
    monkeypatch.setattr("citesearch.index.SharedSystemClient.clear_system_cache", lambda: pytest.fail("one writer: its own client is never stale"))
    put(client)
    commit(settings)
    ground = TestClient(client.app, headers={"Authorization": f"Bearer {GROUND}"})
    body = {**BODY, "query": "late payment fee", "labels": ["public", "verified"]}

    assert ground.post("/v1/ground", json=body).json()["status"] == "found"
    put(client, revision=2, text=TEXT.replace("£12", "£15"), content_sha256=sha(TEXT.replace("£12", "£15")))
    commit(settings)
    assert ground.post("/v1/ground", json=body).json()["status"] == "found"


@pytest.fixture
def capped(tmp_path, embedder):
    """A service that keeps at most three tombstones."""
    settings = make_settings(tmp_path, max_tombstones=3)
    claim_index(settings)
    return settings, TestClient(create_app(settings), headers={"Authorization": f"Bearer {DOCS}"})


def _tombstones(settings) -> int:
    return sum("tombstone" in entry for entry in get_store(settings.index_dir).snapshot().documents.values())


def test_deleting_unknown_ids_stops_writing_tombstones_at_the_cap(capped):
    settings, client = capped

    codes = [client.delete(f"/v1/documents/ghost-{n}").status_code for n in range(300)]

    assert codes == [200] * 3 + [413] * 297
    assert _tombstones(settings) == 3
    assert (get_store(settings.index_dir).path.stat().st_size) < 2000


def test_at_the_cap_a_repeat_delete_and_a_withdrawn_live_document_still_work(capped):
    settings, client = capped
    for n in range(3):
        assert client.delete(f"/v1/documents/ghost-{n}").status_code == 200
    put(client)
    commit(settings)

    assert client.delete("/v1/documents/ghost-0").status_code == 200
    assert client.delete("/v1/documents/fees-cards-2026").status_code == 200
    assert client.delete("/v1/documents/ghost-9?reason=unrouted").status_code == 200


def test_a_supersedes_of_unknown_ids_past_the_cap_is_refused_before_anything_is_stored(capped):
    settings, client = capped

    refused = put(client, supersedes=["a-1", "b-1", "c-1", "d-1"])

    assert (refused.status_code, error(refused)) == (413, {"error": "too_large", "field": "supersedes"})
    assert put(client, supersedes=["a-1", "b-1", "c-1"]).status_code == 202
    assert put(client, "other-doc", supersedes=["e-1"]).status_code == 413  # the pending supersedes already hold the three places


def test_a_newline_in_a_path_id_cannot_forge_a_second_audit_line(client, caplog):
    caplog.set_level(logging.INFO, logger="citesearch.routes.documents")

    response = client.delete("/v1/documents/evil%0Adocument.write%20op=put%20id=forged")

    assert response.status_code == 422
    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith("document.write")]
    assert len(lines) == 1 and "\n" not in lines[0]
    assert " id=invalid " in lines[0] and "forged" not in lines[0]


def test_a_superseded_document_without_keep_superseded_is_gone_even_with_include_superseded(client, settings):
    put(client, "old-fees")
    commit(settings)
    put(client, "new-fees", supersedes=["old-fees"])
    commit(settings)
    ground = TestClient(client.app, headers={"Authorization": f"Bearer {GROUND}"})
    body = {**BODY, "query": "late payment fee", "labels": ["public", "verified"], "max_items": 5, "include_superseded": True}

    shown = {item["document_id"] for item in ground.post("/v1/ground", json=body).json()["evidence"]}

    assert shown == {"new-fees"}
    assert ground.get("/v1/capabilities").json()["supports"]["include_superseded"] is True  # retain is on, but this PUT did not ask for it


def test_supersedes_naming_an_unknown_id_tombstones_it_and_only_unrouted_frees_it(client, settings):
    put(client, "alpha", supersedes=["beta-not-yet"])
    commit(settings)

    assert client.get("/v1/documents/beta-not-yet").json()["state"] == "withdrawn"
    assert error(put(client, "beta-not-yet")) == {"error": "withdrawn"}
    assert client.delete("/v1/documents/beta-not-yet?reason=unrouted").json()["state"] == "unrouted"
    assert put(client, "beta-not-yet").status_code == 202

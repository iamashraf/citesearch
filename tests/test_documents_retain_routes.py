"""The HTTP face of retain: capabilities, error bodies and a request that sees the past."""

import pytest
from fastapi.testclient import TestClient

from tests.test_documents_routes import DOCS, GROUND, caps, commit, embedder, error, put, put_body, sha, settings, client  # noqa: F401

OLD = "# Fees\n\nThe first edition fee is 12 pounds.\n"
NEW = "# Fees\n\nThe second edition fee is 20 pounds.\n"
QUERY = {"query": "edition fee pounds", "labels": ["public", "verified"], "deadline_ms": 2000, "max_items": 5}


def edition(client, document_id, text, **extra):
    return client.put(f"/v1/documents/{document_id}", json=put_body(text=text, content_sha256=sha(text), **extra))


def ground(client, **extra):
    reply = TestClient(client.app, headers={"Authorization": f"Bearer {GROUND}"}).post("/v1/ground", json={**QUERY, **extra})
    return reply


@pytest.fixture
def retained(client, settings):
    assert edition(client, "fees-2025", OLD, effective_date="2025-01-01").status_code == 202
    commit(settings)
    assert edition(client, "fees-2026", NEW, supersedes=["fees-2025"], keep_superseded=True).status_code == 202
    commit(settings)


def test_capabilities_declare_retain_and_still_no_as_of(settings):
    body = caps(settings)

    assert body["contract"] == "0.3"  # S11 is not built, so the provider does not claim 0.4 yet
    assert body["supports"] == {
        "draft": False, "as_of": False, "include_superseded": True, "tags": False, "ingest": True, "ingest_async": True, "supersedes_mode": "retain",
    }


def test_a_read_only_provider_declares_no_retain(tmp_path):
    from citesearch.config import Settings

    (tmp_path / "ground.token").write_text(GROUND)
    body = caps(Settings(index_dir=tmp_path / "index", ground_token_file=tmp_path / "ground.token", serve_mode="provider"))

    assert "supersedes_mode" not in body["supports"]


def test_a_default_request_gets_the_current_edition_and_a_past_request_gets_both(client, retained):  # E-04, E-05
    default = ground(client).json()
    past = ground(client, include_superseded=True).json()

    assert {item["document_id"] for item in default["evidence"]} == {"fees-2026"}
    items = {item["document_id"]: item for item in past["evidence"]}
    assert set(items) == {"fees-2025", "fees-2026"}
    assert (items["fees-2025"]["superseded_by"], items["fees-2025"]["valid_until"]) == ("fees-2026", "2026-01-01")
    assert items["fees-2026"]["superseded_by"] is None


def test_as_of_is_still_422_unsupported_field(client, retained):  # E-06 to E-10 need as_of
    response = ground(client, as_of="2025-06-01")

    assert (response.status_code, error(response)) == (422, {"error": "unsupported_field", "field": "as_of"})


def test_the_get_and_the_list_show_the_edition_fields(client, retained):  # E-35
    assert client.get("/v1/documents/fees-2025").json()["superseded_by"] == "fees-2026"
    listed = {doc["id"]: doc.get("valid_until") for doc in client.get("/v1/documents").json()["documents"]}
    assert listed == {"fees-2025": "2026-01-01", "fees-2026": None}


@pytest.mark.parametrize(
    "extra, status, body",
    [
        ({"keep_superseded": "true", "supersedes": ["a"]}, 422, {"error": "invalid", "field": "keep_superseded"}),  # E-39
        ({"keep_superseded": 1, "supersedes": ["a"]}, 422, {"error": "invalid", "field": "keep_superseded"}),
        ({"keep_superseded": True}, 422, {"error": "invalid", "field": "keep_superseded"}),  # E-25d
        ({"keep_superseded": True, "supersedes": ["nobody"]}, 422, {"error": "invalid", "field": "supersedes"}),  # E-18
    ],
)
def test_error_bodies_name_the_field(client, extra, status, body):
    response = put(client, **extra)

    assert (response.status_code, error(response)) == (status, body)


def test_the_409_bodies(client, retained):
    again = edition(client, "fees-2025", OLD + "\nMore.\n", effective_date="2025-01-01", revision=2)
    fork = edition(client, "fees-x", NEW, supersedes=["fees-2025"], keep_superseded=True)
    tombstone = edition(client, "fees-y", NEW, supersedes=["fees-2025"])

    assert (again.status_code, error(again)) == (409, {"error": "superseded"})
    assert (fork.status_code, error(fork)) == (409, {"error": "superseded", "field": "supersedes"})
    assert (tombstone.status_code, error(tombstone)) == (409, {"error": "superseded", "field": "supersedes"})


def test_the_purge_over_http_removes_the_edition_from_every_answer(client, settings, retained):
    assert client.delete("/v1/documents/fees-2025").json()["state"] == "withdrawn"
    Committer = __import__("citesearch.documents_commit", fromlist=["Committer"]).Committer
    Committer(settings).clean("fees-2025")

    for extra in ({}, {"include_superseded": True}):
        texts = [item["text"] for item in ground(client, **extra).json()["evidence"]]
        assert texts and all("first edition" not in text for text in texts)

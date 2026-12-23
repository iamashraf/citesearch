"""What a purged id means afterwards: GET 410, PUT 409 purged, listed as withdrawn and purged, never grounded, still nameable in supersedes."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import pytest
from fastapi.testclient import TestClient

from citesearch.app import create_app
from tests.test_documents_crash import GROUND, body, embedder, state_of  # noqa: F401
from tests.test_ground import BODY
from tests.test_purge_auth import DOCS, PURGE, bearer
from tests.test_purge_dry_run import V1, V2, V3, stack  # noqa: F401
from tests.test_purge_real import MARKER, purge_v1

ID = "runbook-v1"


@pytest.fixture
def purged(stack):
    stack.retain_v1()
    stack.receipt = purge_v1(stack).json()
    return stack


def put(stack, document_id, text, dry_run=False, **extra):
    return stack.client.put(f"/v1/documents/{document_id}{'?dry_run=true' if dry_run else ''}", json=body(text, **extra), headers=bearer(DOCS))


def ground(stack, **extra):
    client = TestClient(create_app(stack.settings), headers={"Authorization": f"Bearer {GROUND}"})
    return client.post("/v1/ground", json={**BODY, "query": "restart worker script", "labels": ["public"], "max_items": 10, **extra})


@pytest.mark.parametrize("token", [DOCS, PURGE])
def test_get_of_a_purged_id_is_410_with_the_receipt_fields(purged, token):
    response = purged.client.get(f"/v1/documents/{ID}", headers=bearer(token))

    receipt = purged.receipt
    assert response.status_code == 410
    assert response.json() == {
        "error": "purged", "id": ID, "purge_id": receipt["purge_id"], "purged_at": receipt["purged_at"],
        "index_version": receipt["index_version"], "stores": receipt["stores"],
    }  # fmt: skip


@pytest.mark.parametrize("text", [V1, V3])
@pytest.mark.parametrize("dry_run", [False, True])
def test_put_of_a_purged_id_is_409_purged_whatever_its_content(purged, text, dry_run):
    before = (purged.settings.index_dir / "documents" / "state.json").read_bytes()

    response = put(purged, ID, text, dry_run=dry_run)

    assert (response.status_code, response.json()["error"]) == (409, "purged")
    assert (purged.settings.index_dir / "documents" / "state.json").read_bytes() == before


def test_a_retain_record_that_names_the_purged_id_does_not_restore_it(purged):
    assert "runbook-v1" in state_of(purged.settings)["runbook-v2"]["live"]["supersedes"]

    assert put(purged, ID, V1).json()["error"] == "purged"  # E17 would restore a named id: not a purged one


def test_the_list_shows_it_as_withdrawn_and_purged(purged):
    listed = {row["id"]: row for row in purged.client.get("/v1/documents", headers=bearer(DOCS)).json()["documents"]}

    assert listed[ID]["state"] == "withdrawn" and listed[ID]["purged"] is True
    assert "purged" not in listed["runbook-v2"]
    assert listed[ID]["effective_date"] == "2026-01-01"  # dates stay


@pytest.mark.parametrize("reason", ["withdrawn", "unrouted"])
def test_delete_of_a_purged_id_is_a_no_op_200_and_never_frees_the_id(purged, reason):
    before = (purged.settings.index_dir / "documents" / "state.json").read_bytes()

    response = purged.client.delete(f"/v1/documents/{ID}?reason={reason}", headers=bearer(DOCS))

    assert response.status_code == 200 and response.json()["state"] == "withdrawn" and response.json()["purged"] is True
    assert (purged.settings.index_dir / "documents" / "state.json").read_bytes() == before
    assert put(purged, ID, V1).json()["error"] == "purged"


@pytest.mark.parametrize("extra", [{}, {"include_superseded": True}, {"as_of": "2026-01-02"}, {"include_superseded": True, "as_of": "2026-01-02"}])
def test_a_canary_query_for_the_purged_text_misses_and_the_successor_still_answers(purged, extra):
    reply = ground(purged, **extra)

    assert reply.status_code == 200
    assert MARKER not in reply.text and ID not in {item["document_id"] for item in reply.json().get("evidence", [])}
    assert "new script" in ground(purged).text


def test_a_purged_id_may_stay_in_the_supersedes_of_a_later_revision_and_of_a_new_edition(purged):
    again = put(purged, "runbook-v2", V2, revision=2, supersedes=["runbook-v1"], keep_superseded=True)
    assert again.status_code == 202

    from citesearch.documents_commit import Committer

    assert Committer(purged.settings).commit_next().outcome == "committed"
    third = put(purged, "runbook-v3", V3, supersedes=["runbook-v1", "runbook-v2"], keep_superseded=True)
    assert third.status_code == 202
    assert Committer(purged.settings).commit_next().outcome == "committed"
    documents = state_of(purged.settings)
    assert documents["runbook-v3"]["live"]["supersedes"] == ["runbook-v1", "runbook-v2"]
    assert documents["runbook-v2"]["live"]["superseded_by"] == "runbook-v3"
    assert "purged" in documents["runbook-v1"]


def test_an_unknown_id_is_still_404(purged):
    assert purged.client.get("/v1/documents/never-held", headers=bearer(DOCS)).status_code == 404

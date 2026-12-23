"""A dry run reports what a purge would remove and changes nothing."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import pytest
from fastapi.testclient import TestClient

from citesearch.app import create_app
from citesearch.cache import cache_set
from citesearch.documents_commit import Committer
from citesearch.documents_startup import claim_index
from citesearch.documents_store import DocumentStore
from citesearch.index import load_index
from citesearch.routes.purge import get_purger
from tests.conftest import FakeCache
from tests.test_documents_crash import embedder, live, record, state_of  # noqa: F401
from tests.test_purge_auth import DOCS, PURGE, REQUEST, bearer, make_settings

V1 = "# Runbook\n\nRestart the worker with the old script.\n"
V2 = "# Runbook\n\nRestart the worker with the new script.\n"
V3 = "# Runbook\n\nRestart the worker with the third script.\n"
ZEROS = "0" * 64


class Stack:
    def __init__(self, tmp_path, **extra):
        self.settings = make_settings(tmp_path, **extra)
        claim_index(self.settings)
        self.cache = FakeCache()
        self.app = create_app(self.settings)
        from citesearch.documents_purge import Purger

        self.app.dependency_overrides[get_purger] = lambda: Purger(self.settings, cache=lambda: self.cache)
        self.client = TestClient(self.app)

    def retain_v1(self):
        """v1 is held as a superseded edition, v2 is current."""
        live(self.settings, "runbook-v1", V1)
        DocumentStore(self.settings).accept(record("runbook-v2", V2, supersedes=["runbook-v1"], keep_superseded=True))
        assert Committer(self.settings).commit_next().outcome == "committed"
        self.v1_sha = state_of(self.settings)["runbook-v1"]["live"]["record_sha256"]

    def withdraw(self, document_id):
        DocumentStore(self.settings).withdraw(document_id, "withdrawn")

    def purge(self, document_id="runbook-v1", token=PURGE, **fields):
        body = {**REQUEST, **fields}
        return self.client.post(f"/v1/documents/{document_id}/purge", json=body, headers=bearer(token))


@pytest.fixture
def stack(tmp_path, embedder):
    return Stack(tmp_path)


def sha_of(stack, document_id):
    return state_of(stack.settings)[document_id]["live"]["record_sha256"]


def test_a_dry_run_of_a_retained_edition_counts_its_artifacts_and_changes_nothing(stack):
    stack.retain_v1()
    cache_set(stack.cache, "k1", b"{}", 60, answer_version="iv-1")
    cache_set(stack.cache, "k2", b"{}", 60, answer_version="iv-2")
    rows = load_index(stack.settings).get(include=["metadatas"])["ids"]
    state = (stack.settings.index_dir / "documents" / "state.json").read_bytes()

    response = stack.purge(expected_record_sha256=sha_of(stack, "runbook-v1"))

    assert response.status_code == 200
    body = response.json()
    mine = len(load_index(stack.settings).get(where={"doc_id": "runbook-v1"})["ids"])
    assert mine >= 1
    assert body == {
        "purge_request_id": "pr-7f3a9c01", "id": "runbook-v1", "state": "superseded",
        "artifacts": [{"store": "index", "count": mine}, {"store": "text", "count": 1}, {"store": "vectors", "count": mine}, {"store": "derived", "count": mine}],
        "editions": ["runbook-v1"], "caches": [{"store": "answer_cache", "count": 2}], "backup_retention_days": 0,
        "ledger_outside_index": False,
    }  # fmt: skip
    assert (stack.settings.index_dir / "documents" / "state.json").read_bytes() == state
    assert load_index(stack.settings).get(include=["metadatas"])["ids"] == rows
    assert stack.cache.store["k1"] == b"{}" and stack.cache.smembers("answers:iv-1") == {"k1"}
    assert stack.client.get("/v1/documents/runbook-v1", headers=bearer(PURGE)).json()["state"] == "indexed"


def test_a_dry_run_of_a_withdrawn_document_says_withdrawn(stack):
    live(stack.settings, "runbook-v1", V1)
    sha = sha_of(stack, "runbook-v1")
    stack.withdraw("runbook-v1")

    assert stack.purge(expected_record_sha256=sha).json()["state"] == "withdrawn"


def test_the_retention_setting_is_reported(tmp_path, embedder):
    stack = Stack(tmp_path, backup_retention_days=35)

    assert stack.purge("never-held", expected_record_sha256=ZEROS).json()["backup_retention_days"] == 35


def test_a_withdrawn_id_is_not_hash_checked_because_its_tombstone_keeps_no_hash(stack):
    live(stack.settings, "runbook-v1", V1)
    stack.withdraw("runbook-v1")

    assert stack.purge(expected_record_sha256="f" * 64).status_code == 200


def test_a_current_edition_is_409_current_edition(stack):
    stack.retain_v1()

    response = stack.purge("runbook-v2", expected_record_sha256=sha_of(stack, "runbook-v2"))

    assert (response.status_code, response.json()["error"]) == (409, "current_edition")


def test_a_pending_only_document_is_409_current_edition(stack):
    DocumentStore(stack.settings).accept(record("runbook-v1", V1))

    assert stack.purge().json()["error"] == "current_edition"


def test_another_record_hash_is_409_sha_mismatch(stack):
    stack.retain_v1()

    response = stack.purge(expected_record_sha256="f" * 64)

    assert (response.status_code, response.json()["error"], response.json()["field"]) == (409, "sha_mismatch", "expected_record_sha256")


def test_an_unknown_id_dry_runs_as_a_tombstone_that_holds_nothing(stack):
    response = stack.purge("never-held", expected_record_sha256=ZEROS)

    assert response.status_code == 200
    assert response.json()["state"] == "unknown" and response.json()["editions"] == []
    assert all(item["count"] == 0 for item in response.json()["artifacts"])
    assert "never-held" not in state_of(stack.settings)


def test_an_unknown_id_with_a_real_looking_hash_is_a_mismatch(stack):
    assert stack.purge("never-held", expected_record_sha256="a" * 64).json()["error"] == "sha_mismatch"


def test_an_unknown_id_over_the_tombstone_bound_is_413_documents(tmp_path, embedder):
    stack = Stack(tmp_path, max_tombstones=1)
    stack.client.delete("/v1/documents/first-ghost", headers=bearer(DOCS))

    response = stack.purge("never-held", expected_record_sha256=ZEROS)

    assert (response.status_code, response.json()["error"], response.json()["field"]) == (413, "too_large", "documents")


def test_with_the_cache_down_the_dry_run_is_503_not_a_count_of_zero(stack):
    stack.cache.fail = True

    assert stack.purge("never-held", expected_record_sha256=ZEROS).status_code == 503


def test_a_provider_process_reports_no_cache_entries_and_opens_no_connection(tmp_path, embedder):
    settings = make_settings(tmp_path)
    claim_index(settings)
    client = TestClient(create_app(settings.model_copy(update={"serve_mode": "provider"})))

    response = client.post("/v1/documents/never-held/purge", json={**REQUEST, "expected_record_sha256": ZEROS}, headers=bearer(PURGE))

    assert response.json()["caches"] == [{"store": "answer_cache", "count": 0}]


def test_the_answer_cache_registers_what_it_writes():
    cache = FakeCache()

    cache_set(cache, "a-hash", b"{}", 60, answer_version="iv-9")

    assert cache.smembers("answers:iv-9") == {"a-hash"}

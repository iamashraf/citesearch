"""A kill at every stage boundary of a purge: the start finishes it, nothing is served after the hide, and a retry returns the receipt."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import pytest
from fastapi.testclient import TestClient

from citesearch.app import create_app
from citesearch.documents_ledger import read_all
from citesearch.documents_rebuild import _forget_open_clients
from citesearch.documents_startup import claim_index
from citesearch.documents_sweep import sweep
from citesearch.index import load_index
from citesearch.index_state import StateStore
from tests.test_documents_crash import GROUND, Killed, embedder, state_of  # noqa: F401
from tests.test_ground import BODY
from tests.test_purge_dry_run import stack  # noqa: F401
from tests.test_purge_real import ERASED, MARKER, disk_bytes, purge_v1, rows_of

POINTS = [
    ("citesearch.documents_purge._stage", "ledger"),
    ("citesearch.index_state._step", "written"),
    ("citesearch.index_state._step", "synced"),
    ("citesearch.index_state._step", "renamed"),
    ("citesearch.documents_purge._stage", "hidden"),
    ("citesearch.documents_rebuild._step", "built"),
    ("citesearch.documents_rebuild._step", "journal"),
    ("citesearch.documents_rebuild._step", "old_moved"),
    ("citesearch.documents_rebuild._step", "installed"),
    ("citesearch.documents_rebuild._step", "verified"),
    ("citesearch.documents_purge._stage", "rows"),
    ("citesearch.documents_purge._stage", "text"),
    ("citesearch.documents_purge._stage", "cache"),
]
AFTER_HIDE = POINTS[3:]


def served_with_history(stack) -> str:
    client = TestClient(create_app(stack.settings), headers={"Authorization": f"Bearer {GROUND}"})
    reply = client.post("/v1/ground", json={**BODY, "query": "restart worker script", "labels": ["public"], "max_items": 10, "include_superseded": True})
    return reply.text


def start(stack) -> None:
    """What a new process does: forget every open store, then claim_index (swap recovery, ledger replay) and the sweep."""
    _forget_open_clients()
    StateStore(stack.settings.index_dir)._cached = None
    claim_index(stack.settings)
    sweep(stack.settings, StateStore(stack.settings.index_dir), cache=lambda: stack.cache)


@pytest.mark.parametrize(("target", "name"), POINTS, ids=[name for _, name in POINTS])
def test_a_kill_at_each_boundary_is_finished_by_the_start_and_a_retry_gets_the_receipt(stack, monkeypatch, target, name):
    stack.retain_v1()
    survivors = {row: value for row, value in rows_of(stack).items() if row.startswith("doc:runbook-v2:")}
    assert MARKER in served_with_history(stack)  # the check below can see the retained text

    def die(step):
        if step == name:
            raise Killed

    with monkeypatch.context() as patch:
        patch.setattr(target, die)
        with pytest.raises(Killed):
            purge_v1(stack)
        if (target, name) in AFTER_HIDE and "citesearch.documents_rebuild" not in target:
            assert MARKER not in served_with_history(stack)  # hidden the moment the state says purged

    start(stack)

    purged = state_of(stack.settings)["runbook-v1"]["purged"]
    assert purged["stores"] == ERASED
    assert MARKER.encode() not in disk_bytes(stack)
    assert rows_of(stack) == survivors
    assert MARKER not in served_with_history(stack)
    retry = purge_v1(stack)
    assert retry.status_code == 200
    assert retry.json()["purge_id"] == purged["purge_id"] and retry.json()["stores"] == ERASED
    assert len(read_all(stack.settings)) == 1


def test_a_rebuilt_store_that_fails_its_check_is_undone_and_the_purge_stays_hidden_until_a_retry(stack, monkeypatch):
    stack.retain_v1()
    survivors = {row: value for row, value in rows_of(stack).items() if row.startswith("doc:runbook-v2:")}
    monkeypatch.setattr("citesearch.documents_rebuild._count", lambda directory, name: -1)

    first = purge_v1(stack)

    assert first.status_code == 202 and first.json()["stores"]["index"] == "hidden"
    assert survivors.items() <= rows_of(stack).items()  # the old store is back and whole
    assert MARKER not in served_with_history(stack)  # still hidden by the state
    monkeypatch.undo()
    second = purge_v1(stack)
    assert second.status_code == 200 and second.json()["purge_id"] == first.json()["purge_id"]
    assert MARKER.encode() not in disk_bytes(stack)
    assert rows_of(stack) == survivors


def test_a_restore_of_the_state_from_before_the_purge_is_purged_again_at_start(stack):
    stack.retain_v1()
    path = stack.settings.index_dir / "documents" / "state.json"
    before = path.read_bytes()
    receipt = purge_v1(stack).json()
    path.write_bytes(before)  # the state file comes back from a backup: v1 is live (retained) again, and its rows are in a restored store
    _forget_open_clients()
    StateStore(stack.settings.index_dir)._cached = None
    assert "live" in state_of(stack.settings)["runbook-v1"]

    start(stack)

    assert state_of(stack.settings)["runbook-v1"]["purged"]["purge_id"] == receipt["purge_id"]
    assert MARKER not in served_with_history(stack)
    assert load_index(stack.settings).get(where={"doc_id": "runbook-v1"})["ids"] == []

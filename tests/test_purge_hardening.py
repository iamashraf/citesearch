"""Fixes from the purge review: each test failed before its fix."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import pytest

from citesearch.documents_commit import Committer
from citesearch.documents_store import DocumentStore
from citesearch.index import load_index
from tests.test_documents_crash import embedder, live, record, state_of  # noqa: F401
from tests.test_purge_dry_run import V1, Stack, stack  # noqa: F401
from tests.test_purge_real import MARKER, disk_bytes, purge_v1, rows_of

FRESH = "# Runbook\n\nRestart the worker with the fresh marker script.\n"


def test_a_revision_the_committer_had_read_is_not_written_after_its_id_was_withdrawn_and_purged(stack, monkeypatch):
    live(stack.settings, "runbook-v1", V1)
    DocumentStore(stack.settings).accept(record("runbook-v1", FRESH, revision=2))
    from citesearch import documents_commit

    real = documents_commit.row_documents

    def read_then_purge(*args):
        made = real(*args)  # the committer has read and chunked the text, and not yet taken the lock
        stack.withdraw("runbook-v1")
        assert stack.purge(dry_run=False, expected_record_sha256="f" * 64).status_code == 200
        return made

    monkeypatch.setattr(documents_commit, "row_documents", read_then_purge)
    monkeypatch.setattr(Committer, "clean", lambda self, *ids: None)  # clean-up would hide the rows this test looks for
    outcome = Committer(stack.settings).commit_next()

    assert outcome.outcome == "skipped"
    assert load_index(stack.settings).get(where={"doc_id": "runbook-v1"})["ids"] == []
    assert b"fresh marker" not in disk_bytes(stack)


def test_a_purge_that_still_finds_a_row_of_the_id_after_the_swap_stays_hidden(stack, monkeypatch):
    stack.retain_v1()
    monkeypatch.setattr("citesearch.documents_purge.rebuild_without", lambda settings, document_id: 0)  # a rebuild that removed nothing

    response = purge_v1(stack)

    assert response.status_code == 202
    assert response.json()["stores"]["index"] == "hidden"


def test_a_ground_query_during_the_swap_waits_and_never_opens_an_empty_store(stack, monkeypatch):
    import threading
    import time

    from citesearch.documents_rebuild import _chroma_entries
    from tests.test_purge_crash import served_with_history

    stack.retain_v1()
    seen = {}

    def during(step):
        if step == "old_moved":  # the old store is out of INDEX_DIR and the new one is not in yet
            reader = threading.Thread(target=lambda: seen.update(reply=served_with_history(stack)))
            reader.start()
            time.sleep(0.5)
            seen.update(alive=reader.is_alive(), entries=_chroma_entries(stack.settings.index_dir), thread=reader)

    monkeypatch.setattr("citesearch.documents_rebuild._step", during)
    assert purge_v1(stack).status_code == 200
    seen["thread"].join(10)

    assert seen["alive"] and seen["entries"] == []  # the reader waited: nothing created a store in the gap
    assert "new script" in seen["reply"] and MARKER not in seen["reply"]

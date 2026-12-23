"""Fixes from the purge review: each test failed before its fix."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import pytest

from citesearch.documents_commit import Committer
from citesearch.documents_store import DocumentStore
from citesearch.index import load_index
from tests.test_documents_crash import embedder, live, record, settings, state_of  # noqa: F401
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


UNDO_POINTS = ["undo_journal", "undo_new_removed", "undo_old_back", "undo_cleaned"]


@pytest.mark.parametrize("name", UNDO_POINTS)
def test_a_kill_inside_the_undo_of_a_failed_swap_does_not_stop_the_next_start(stack, monkeypatch, name):
    from tests.test_purge_crash import Killed, served_with_history, start
    from tests.test_purge_real import ERASED

    stack.retain_v1()
    survivors = {row: value for row, value in rows_of(stack).items() if row.startswith("doc:runbook-v2:")}

    def die(step):
        if step == name:
            raise Killed

    with monkeypatch.context() as patch:
        patch.setattr("citesearch.documents_rebuild._count", lambda directory, collection: -1)  # the check fails, so the swap is undone
        patch.setattr("citesearch.documents_rebuild._step", die)
        with pytest.raises(Killed):
            purge_v1(stack)

    start(stack)

    assert survivors.items() <= rows_of(stack).items()
    assert state_of(stack.settings)["runbook-v1"]["purged"]["stores"] == ERASED
    assert MARKER.encode() not in disk_bytes(stack)
    assert "new script" in served_with_history(stack)
    assert not (stack.settings.index_dir / "documents" / "swap.json").exists()


@pytest.mark.parametrize("error", [ValueError, OSError])
def test_a_swap_that_fails_for_any_reason_leaves_the_old_store_whole_and_serving_and_a_retry_erases(stack, monkeypatch, error):
    from tests.test_purge_crash import served_with_history

    stack.retain_v1()
    survivors = {row: value for row, value in rows_of(stack).items() if row.startswith("doc:runbook-v2:")}

    def broken(directory, collection):
        raise error("disk")

    monkeypatch.setattr("citesearch.documents_rebuild._count", broken)
    first = purge_v1(stack)

    assert first.status_code == 202
    assert survivors.items() <= rows_of(stack).items()
    assert "new script" in served_with_history(stack)
    assert not (stack.settings.index_dir / "documents" / "swap.json").exists()
    monkeypatch.undo()
    second = purge_v1(stack)
    assert second.status_code == 200 and MARKER.encode() not in disk_bytes(stack)
    assert rows_of(stack) == survivors


def test_a_retry_after_a_kill_mid_swap_finishes_the_swap_first_and_does_not_overwrite_its_journal(stack, monkeypatch):
    from tests.test_purge_crash import Killed

    stack.retain_v1()
    survivors = {row: value for row, value in rows_of(stack).items() if row.startswith("doc:runbook-v2:")}

    def die(step):
        if step == "old_moved":
            raise Killed

    with monkeypatch.context() as patch:
        patch.setattr("citesearch.documents_rebuild._step", die)
        with pytest.raises(Killed):
            purge_v1(stack)

    retry = purge_v1(stack)  # the same process, no restart: the journal is still on disk

    assert retry.status_code == 200
    assert rows_of(stack) == survivors
    assert MARKER.encode() not in disk_bytes(stack)


def failing_rmtree(monkeypatch, failing):
    """A delete of old-chroma that fails the way a read-only file does: the real rmtree swallows it under ignore_errors, else raises."""
    import shutil
    from pathlib import Path

    real = shutil.rmtree

    def rmtree(path, *args, **kwargs):
        if failing[0] and Path(path).name == "old-chroma":
            if kwargs.get("ignore_errors"):
                return
            raise PermissionError("read-only file")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", rmtree)


def test_an_old_store_that_cannot_be_deleted_keeps_the_purge_hidden_and_a_retry_deletes_it(stack, monkeypatch):
    from tests.test_purge_crash import served_with_history

    stack.retain_v1()
    failing = [True]
    failing_rmtree(monkeypatch, failing)

    first = purge_v1(stack)

    assert first.status_code == 202 and first.json()["stores"]["index"] == "hidden"
    assert MARKER.encode() in disk_bytes(stack)  # the bytes are still there, and the reply says so
    assert MARKER not in served_with_history(stack)
    failing[0] = False
    second = purge_v1(stack)
    assert second.status_code == 200 and MARKER.encode() not in disk_bytes(stack)


def test_an_old_store_that_cannot_be_deleted_is_deleted_again_at_the_next_start_even_if_it_fails_again(stack, monkeypatch):
    from tests.test_purge_crash import start
    from tests.test_purge_real import ERASED

    stack.retain_v1()
    failing = [True]
    failing_rmtree(monkeypatch, failing)
    purge_v1(stack)

    start(stack)  # still failing: the start goes on and the purge stays hidden
    assert state_of(stack.settings)["runbook-v1"]["purged"]["stores"]["index"] == "hidden"
    failing[0] = False
    start(stack)

    assert state_of(stack.settings)["runbook-v1"]["purged"]["stores"] == ERASED
    assert MARKER.encode() not in disk_bytes(stack)


def test_a_cache_key_is_registered_before_its_value_is_written(stack):
    from citesearch.cache import cache_set

    class Spy:
        def __init__(self, inner):
            self.inner, self.registered_at_write = inner, None

        def set(self, key, value, ex=None):
            self.registered_at_write = key in self.inner.smembers("answers:iv-1")
            self.inner.set(key, value, ex=ex)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    spy = Spy(stack.cache)
    cache_set(spy, "k1", b"{}", 60, answer_version="iv-1")

    assert spy.registered_at_write is True


def test_the_answer_cache_is_flushed_after_the_hide_and_again_after_the_swap(stack, monkeypatch):
    from citesearch import documents_purge
    from citesearch.cache import cache_set

    stack.retain_v1()
    cache_set(stack.cache, "before", b"{}", 60, answer_version="iv-1")
    flushes = []
    real_flush, real_rebuild = documents_purge.flush_answer_entries, documents_purge.rebuild_without

    def flush(client):
        flushes.append(sorted(client.store))
        return real_flush(client)

    def rebuild(settings, document_id):
        cache_set(stack.cache, "during", b"{}", 60, answer_version="iv-1")  # an ask that began before the hide ends now
        return real_rebuild(settings, document_id)

    monkeypatch.setattr(documents_purge, "flush_answer_entries", flush)
    monkeypatch.setattr(documents_purge, "rebuild_without", rebuild)

    assert purge_v1(stack).status_code == 200

    assert flushes == [["before"], ["during"]]
    assert stack.cache.store == {}


def test_an_erasure_purge_keeps_no_hash_that_is_derived_from_the_text(stack):
    import hashlib
    import json

    from citesearch.documents_ledger import read_all

    stack.retain_v1()
    assert purge_v1(stack, reason="erasure").status_code == 200

    stored = state_of(stack.settings)["runbook-v1"]["purged"]
    line = read_all(stack.settings)[0]
    from tests.test_purge_auth import REQUEST

    with_text_hash = {**REQUEST, "reason": "erasure", "expected_record_sha256": stack.v1_sha}
    candidate = hashlib.sha256(json.dumps({key: with_text_hash[key] for key in ("expected_record_sha256", "reason", "audit_id", "approved_by")}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert stored["request_sha256"] == line["request_sha256"] != candidate  # a guessed text and its record hash cannot be confirmed from it
    assert not {"record_sha256", "content_sha256"} & (stored.keys() | line.keys())


def test_a_retention_purge_still_binds_its_request_hash_to_the_expected_record_hash(stack):
    from citesearch.documents_ledger import read_all

    stack.retain_v1()
    assert purge_v1(stack, reason="retention").status_code == 200
    first = read_all(stack.settings)[0]["request_sha256"]

    other = stack.purge(dry_run=False, expected_record_sha256="f" * 64, reason="retention")

    assert other.status_code == 409 and other.json()["error"] == "purge_conflict"
    assert first


def test_hidden_backups_are_erased_by_the_first_finish_after_they_expire(tmp_path, embedder):
    from datetime import UTC, datetime, timedelta

    from citesearch.documents_purge import Purger

    stack = Stack(tmp_path, backup_retention_days=35)
    stack.retain_v1()
    purged_at = datetime.fromisoformat(purge_v1(stack).json()["purged_at"])

    def finish(now):
        Purger(stack.settings, cache=lambda: stack.cache, clock=lambda: now).finish("runbook-v1")
        return state_of(stack.settings)["runbook-v1"]["purged"]["stores"]["backups"]

    assert finish(purged_at + timedelta(days=34)) == "hidden"
    assert finish(purged_at + timedelta(days=36)) == "erased"
    assert stack.purge(dry_run=False, expected_record_sha256=stack.v1_sha).status_code == 200  # the retry now reads every store erased
    assert UTC


def test_the_default_ledger_inside_index_dir_warns_at_start_and_shows_in_the_dry_run(tmp_path, embedder, caplog):
    import logging

    caplog.set_level(logging.WARNING)
    stack = Stack(tmp_path)

    assert any("purge ledger" in r.message and "INDEX_DIR" in r.message and r.levelno == logging.WARNING for r in caplog.records)
    body = stack.purge("never-held", expected_record_sha256="0" * 64).json()
    assert body["ledger_outside_index"] is False


def test_a_ledger_outside_index_dir_has_no_warning_and_the_dry_run_says_so(tmp_path, embedder, caplog):
    import logging

    caplog.set_level(logging.WARNING)
    stack = Stack(tmp_path, purge_ledger_file=tmp_path / "elsewhere" / "ledger.jsonl")

    assert not any("purge ledger" in r.message for r in caplog.records)
    assert stack.purge("never-held", expected_record_sha256="0" * 64).json()["ledger_outside_index"] is True


def test_two_ledger_lines_for_one_id_do_not_re_run_the_purge_at_every_start(settings):
    from citesearch.documents_ledger import append, replay
    from tests.test_purge_ledger import line_for, withdraw

    live(settings, "runbook-v1", V1)
    withdraw(settings, "runbook-v1")
    append(settings, line_for(settings, purge_id="pg-0001"))
    append(settings, line_for(settings, purge_id="pg-0002"))  # a retry after a failed state write appends a second line

    first = replay(settings)
    second = replay(settings)

    assert first == 1 and second == 0
    assert state_of(settings)["runbook-v1"]["purged"]["purge_id"] == "pg-0002"


def test_a_torn_tail_that_parses_gets_its_newline_so_the_next_append_does_not_join_it(settings):
    from citesearch.documents_ledger import append, ledger_path, read_all
    from tests.test_purge_ledger import line_for

    live(settings, "runbook-v1", V1)
    append(settings, line_for(settings, purge_id="pg-0001"))
    path = ledger_path(settings)
    path.write_bytes(path.read_bytes().rstrip(b"\n"))  # a kill after the bytes and before the newline

    assert len(read_all(settings)) == 1
    append(settings, line_for(settings, document_id="runbook-v1", purge_id="pg-0002"))

    assert [line["purge_id"] for line in read_all(settings)] == ["pg-0001", "pg-0002"]

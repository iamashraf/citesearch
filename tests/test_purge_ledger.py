"""The purge ledger: appended before the state, replayed at every start, loud when damaged."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import json
import os
import shutil

import pytest

from citesearch.config import Settings
from citesearch.documents_ledger import LedgerCorrupt, append, kept_fields, ledger_path, read_all, replay, purge_record
from citesearch.documents_startup import claim_index
from citesearch.index_state import StateStore
from tests.test_documents_crash import OLD, embedder, live, settings, state_of  # noqa: F401

NOW = "2026-12-23T10:00:00+00:00"


def line_for(settings, document_id="runbook-v1", reason="retention", purge_id="pg-0001", **extra):
    entry = state_of(settings).get(document_id, {})
    return {"id": document_id, **purge_record(entry, reason, purge_id=purge_id, purge_request_id="pr-7f3a9c01", request_sha256="a" * 64, purged_at=NOW, audit_id="aud-1", approved_by="jsmith"), **extra}


def withdraw(settings, document_id):
    from citesearch.documents_store import DocumentStore

    DocumentStore(settings).withdraw(document_id, "withdrawn")


def test_an_append_is_one_fsynced_line_ending_in_a_newline(settings, monkeypatch):
    synced = []
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(fd))

    line = line_for(settings)
    append(settings, line)

    assert ledger_path(settings).read_bytes().endswith(b"\n")
    assert synced  # the file itself, and the directory when the file is new
    assert read_all(settings) == [{"v": 1, **line}]


def test_a_missing_ledger_reads_as_empty(settings):
    assert read_all(settings) == []


def test_replay_puts_a_purge_back_into_a_state_restored_from_before_it(settings):
    live(settings, "runbook-v1", OLD)
    before = (settings.index_dir / "documents" / "state.json").read_bytes()
    withdraw(settings, "runbook-v1")
    append(settings, line_for(settings))
    (settings.index_dir / "documents" / "state.json").write_bytes(before)  # a restore of the state file
    assert "live" in state_of(settings)["runbook-v1"]
    version = StateStore(settings.index_dir).snapshot().index_version

    replay(settings)

    entry = state_of(settings)["runbook-v1"]
    assert "live" not in entry
    assert entry["purged"]["purge_id"] == "pg-0001"
    assert entry["purged"]["stores"]["index"] == "hidden"
    assert StateStore(settings.index_dir).snapshot().index_version != version


def test_replay_of_a_purge_the_state_already_holds_changes_nothing(settings):
    live(settings, "runbook-v1", OLD)
    withdraw(settings, "runbook-v1")
    append(settings, line_for(settings))
    replay(settings)
    snapshot = (settings.index_dir / "documents" / "state.json").read_bytes()

    replay(settings)

    assert (settings.index_dir / "documents" / "state.json").read_bytes() == snapshot


def test_a_start_replays_the_ledger_before_serving(settings):
    live(settings, "runbook-v1", OLD)
    append(settings, line_for(settings))

    claim_index(settings)  # what the app does first at start

    assert state_of(settings)["runbook-v1"]["purged"]["purge_id"] == "pg-0001"


def test_a_ledger_outside_the_index_dir_survives_a_restore_of_the_whole_directory(tmp_path, embedder):
    ledger = tmp_path / "outside" / "purge-ledger.jsonl"
    owned = Settings(index_dir=tmp_path / "index", docs_dir=tmp_path, purge_ledger_file=ledger)
    claim_index(owned)
    live(owned, "runbook-v1", OLD)
    shutil.copytree(owned.index_dir, tmp_path / "backup")
    withdraw(owned, "runbook-v1")
    append(owned, line_for(owned))
    shutil.rmtree(owned.index_dir)
    shutil.copytree(tmp_path / "backup", owned.index_dir)
    from citesearch.index_state import get_store

    get_store(owned.index_dir)._cached = None

    claim_index(owned)

    assert "purged" in state_of(owned)["runbook-v1"]
    assert "live" not in state_of(owned)["runbook-v1"]


def test_an_unknown_id_in_the_ledger_becomes_a_purge_tombstone(settings):
    append(settings, line_for(settings, document_id="never-held"))

    replay(settings)

    assert state_of(settings)["never-held"]["purged"]["reason"] == "retention"
    assert "tombstone" in state_of(settings)["never-held"]


@pytest.mark.parametrize(
    "damage",
    [b"{not json}\n", b"[1, 2]\n", b'{"id": "runbook-v1"}\n', b'{"v": 2, "id": "runbook-v1"}\n'],
    ids=["garbage", "not an object", "missing fields", "unknown version"],
)
def test_a_damaged_line_refuses_the_start_and_names_the_line(settings, damage):
    append(settings, line_for(settings, document_id="a-first-one"))
    with open(ledger_path(settings), "ab") as out:
        out.write(damage)

    with pytest.raises(LedgerCorrupt, match="line 2"):
        claim_index(settings)


def test_a_torn_last_line_is_dropped_with_a_warning_and_the_next_append_starts_clean(settings, caplog):
    append(settings, line_for(settings, document_id="a-first-one"))
    with open(ledger_path(settings), "ab") as out:
        out.write(b'{"v": 1, "id": "ha')  # a kill in the middle of an append: no newline, no purge was acknowledged

    claim_index(settings)

    assert "torn" in caplog.text
    append(settings, line_for(settings, document_id="a-second-one", purge_id="pg-0002"))
    assert [row["id"] for row in read_all(settings)] == ["a-first-one", "a-second-one"]


def test_erasure_keeps_no_text_hash_and_no_record_holds_text(settings):
    live(settings, "runbook-v1", OLD)
    entry = state_of(settings)["runbook-v1"]
    assert entry["live"]["record_sha256"]

    kept = purge_record(entry, "erasure", purge_id="pg-0001", purge_request_id="pr-7f3a9c01", request_sha256="a" * 64, purged_at=NOW, audit_id="a", approved_by="b")
    other = purge_record(entry, "retention", purge_id="pg-0001", purge_request_id="pr-7f3a9c01", request_sha256="a" * 64, purged_at=NOW, audit_id="a", approved_by="b")

    assert "record_sha256" not in json.dumps(kept) and "content_sha256" not in json.dumps(kept)
    assert other["record_sha256"] == entry["live"]["record_sha256"]
    assert "12 pounds" not in json.dumps(other)


def test_kept_fields_keep_the_dates_and_links_of_a_retained_edition():
    entry = {"live": {"revision": 3, "effective_date": "2026-01-01", "supersedes": [], "superseded_by": "runbook-v3", "valid_until": "2026-06-01", "record_sha256": "r" * 64, "content_sha256": "c" * 64}}

    assert kept_fields(entry, "retention") == {
        "revision": 3, "effective_date": "2026-01-01", "superseded_by": "runbook-v3", "valid_until": "2026-06-01",
        "record_sha256": "r" * 64, "content_sha256": "c" * 64,
    }  # fmt: skip

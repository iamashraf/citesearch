"""A real purge: hidden at once, erased store by store, safe to retry."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import gc
import logging
import re

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient

from citesearch.cache import cache_set
from citesearch.documents_ledger import ledger_path, read_all
from citesearch.documents_scrub import HEADER
from citesearch.documents_startup import claim_index
from citesearch.documents_texts import text_dir
from citesearch.index import load_index
from tests.test_documents_crash import embedder, live, state_of  # noqa: F401
from tests.test_purge_dry_run import V1, V2, ZEROS, Stack, sha_of, stack  # noqa: F401

MARKER = "old script"  # only in V1
ERASED = {"index": "erased", "text": "erased", "vectors": "erased", "derived": "erased", "cache": "erased", "backups": "erased"}


def purge_v1(stack, **fields):
    return stack.purge(dry_run=False, expected_record_sha256=stack.v1_sha, **fields)


def disk_bytes(stack) -> bytes:
    return b"".join(path.read_bytes() for path in sorted(stack.settings.index_dir.rglob("*")) if path.is_file() and path.name != "purge-ledger.jsonl")


def segment_dirs(stack) -> set[str]:
    return {p.name for p in stack.settings.index_dir.iterdir() if re.fullmatch(r"[0-9a-f-]{36}", p.name)}


def rows_of(stack) -> dict:
    found = load_index(stack.settings).get(include=["metadatas", "documents", "embeddings"])
    return {row: (doc, [float(x) for x in vec]) for row, doc, vec in zip(found["ids"], found["documents"], found["embeddings"], strict=True)}


def test_a_real_purge_erases_every_store_and_answers_200_with_the_receipt(stack):
    stack.retain_v1()
    cache_set(stack.cache, "k1", b"{}", 60, answer_version="iv-1")
    before = state_of(stack.settings)["runbook-v2"]
    version = stack.client.get("/v1/documents/runbook-v2", headers={"Authorization": "Bearer documents-token"}).json()["index_version"]

    response = purge_v1(stack)

    assert response.status_code == 200
    receipt = response.json()
    assert re.fullmatch(r"pg-[0-9a-f]{8}", receipt["purge_id"])
    assert receipt["id"] == "runbook-v1" and receipt["purge_request_id"] == "pr-7f3a9c01"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", receipt["purged_at"])
    assert receipt["stores"] == ERASED and "backups_expire_on" not in receipt
    assert receipt["index_version"] != version
    assert load_index(stack.settings).get(where={"doc_id": "runbook-v1"})["ids"] == []
    assert not list(text_dir(stack.settings.index_dir).glob("runbook-v1.*"))
    assert stack.cache.store == {} and stack.cache.smembers("answers:iv-1") == set()
    assert state_of(stack.settings)["runbook-v2"] == before  # the successor is untouched


def test_the_other_documents_rows_and_vectors_survive_the_rebuild_unchanged(stack):
    stack.retain_v1()
    kept = {row: value for row, value in rows_of(stack).items() if row.startswith("doc:runbook-v2:")}
    assert kept

    purge_v1(stack)

    assert rows_of(stack) == kept


def test_after_the_purge_no_file_holds_the_text_or_the_vector_and_the_old_segment_is_gone(stack):
    stack.retain_v1()
    mine = {row: value for row, value in rows_of(stack).items() if row.startswith("doc:runbook-v1:")}
    as_bytes = lambda vec: __import__("numpy").array(vec, dtype="float32").tobytes()  # noqa: E731
    kept_bytes = {as_bytes(vec) for row, (_, vec) in rows_of(stack).items() if row not in mine}  # the fake embedder has few distinct vectors
    vectors = [vector for vector in (as_bytes(vec) for _, vec in mine.values()) if vector not in kept_bytes]
    first = disk_bytes(stack)
    assert MARKER.encode() in first  # the scan can see the text
    assert any(vector in first for vector in vectors)  # and the vectors
    old_segments = segment_dirs(stack)

    purge_v1(stack)

    after = disk_bytes(stack)
    assert MARKER.encode() not in after
    assert not any(vector in after for vector in vectors)
    assert not (old_segments & segment_dirs(stack))  # orphaned vector files are pruned with the old store
    assert not (stack.settings.index_dir / "documents" / "old-chroma").exists()
    assert not (stack.settings.index_dir / "documents" / "rebuild").exists()
    assert not (stack.settings.index_dir / "documents" / "swap.json").exists()


def test_the_rebuilt_store_holds_no_freed_bytes_of_an_earlier_store_in_this_process(stack, tmp_path):
    stack.retain_v1()
    mine = [vec for row, (_, vec) in rows_of(stack).items() if row.startswith("doc:runbook-v1:")]
    as_bytes = lambda vec: __import__("numpy").array(vec, dtype="float32").tobytes()  # noqa: E731
    kept_bytes = {as_bytes(vec) for row, (_, vec) in rows_of(stack).items() if not row.startswith("doc:runbook-v1:")}
    vectors = [as_bytes(vec) for vec in mine if as_bytes(vec) not in kept_bytes]
    assert vectors
    for n in range(5):  # freed: Chroma writes unused HNSW slots from malloc, so the next store of this size can inherit these bytes
        residue = chromadb.PersistentClient(path=str(tmp_path / f"residue-{n}")).get_or_create_collection("residue", embedding_function=None)
        residue.add(ids=[f"r{i}" for i in range(len(mine))], embeddings=mine)
    SharedSystemClient.clear_system_cache()
    gc.collect()

    purge_v1(stack)

    assert not any(vector in disk_bytes(stack) for vector in vectors)


def test_a_purged_vector_found_outside_the_unused_slots_keeps_the_rows_hidden_and_a_retry_finishes(stack, monkeypatch):
    stack.retain_v1()
    mine = [vec for row, (_, vec) in rows_of(stack).items() if row.startswith("doc:runbook-v1:")]
    kept = {tuple(vec) for row, (_, vec) in rows_of(stack).items() if not row.startswith("doc:runbook-v1:")}
    vector = __import__("numpy").array(next(vec for vec in mine if tuple(vec) not in kept), dtype="float32").tobytes()
    stray = stack.settings.index_dir / "stray.bin"
    rebuild = __import__("citesearch.documents_purge", fromlist=["rebuild_without"]).rebuild_without

    def rebuild_and_leave_a_copy(settings, document_id):
        kept_rows = rebuild(settings, document_id)
        stray.write_bytes(b"..." + vector)  # a file the scrub may not touch
        return kept_rows

    monkeypatch.setattr("citesearch.documents_purge.rebuild_without", rebuild_and_leave_a_copy)

    first = purge_v1(stack)

    assert first.status_code == 202
    assert {first.json()["stores"][name] for name in ("index", "vectors", "derived")} == {"hidden"}
    assert stray.read_bytes().endswith(vector)  # refused, not rewritten
    monkeypatch.undo()
    assert purge_v1(stack).status_code == 202  # the rows are gone, so the retry cannot search for the vector: the file it was found in still holds
    assert vector not in (stack.settings.index_dir / "documents" / "state.json").read_bytes()
    stray.unlink()
    second = purge_v1(stack)
    assert second.status_code == 200 and second.json()["stores"] == ERASED


def test_the_next_start_zeroes_residue_a_later_load_wrote_after_the_purge(stack):
    stack.retain_v1()
    purge_v1(stack)
    SharedSystemClient.clear_system_cache()
    (header,) = stack.settings.index_dir.glob("*/header.bin")
    _, offset, most, count, size = HEADER.unpack_from(header.read_bytes())
    data = header.parent / "data_level0.bin"
    residue = b"\xab" * size
    with open(data, "r+b") as out:  # what a load in the purging process can write into a free slot
        out.seek(offset + (most - 1) * size)
        out.write(residue)
    assert residue in disk_bytes(stack)

    claim_index(stack.settings)

    assert residue not in disk_bytes(stack)


def test_the_purge_is_hidden_in_the_state_the_moment_it_commits(stack, monkeypatch):
    stack.retain_v1()
    seen = []
    monkeypatch.setattr("citesearch.documents_purge.rebuild_without", lambda settings, document_id: seen.append(state_of(settings)["runbook-v1"]))

    purge_v1(stack)

    assert "live" not in seen[0] and seen[0]["purged"]["stores"]["index"] == "hidden"


def test_the_state_and_the_ledger_hold_ids_and_no_text(stack):
    stack.retain_v1()

    receipt = purge_v1(stack, reason="legal", audit_id="aud-9", approved_by="jsmith").json()

    ledger = read_all(stack.settings)
    assert [(row["id"], row["purge_id"], row["audit_id"], row["approved_by"], row["reason"]) for row in ledger] == [("runbook-v1", receipt["purge_id"], "aud-9", "jsmith", "legal")]
    state = (stack.settings.index_dir / "documents" / "state.json").read_text()
    for held in (state, ledger_path(stack.settings).read_text()):
        assert MARKER not in held and "Runbook" not in held
    assert "record_sha256" in ledger[0]  # kept: the reason is not erasure


def test_reason_erasure_keeps_no_text_hash_anywhere(stack):
    stack.retain_v1()
    entry = state_of(stack.settings)["runbook-v1"]["live"]

    purge_v1(stack, reason="erasure")

    held = (stack.settings.index_dir / "documents" / "state.json").read_text() + ledger_path(stack.settings).read_text()
    assert entry["record_sha256"] not in held and entry["content_sha256"] not in held


def test_a_withdrawn_document_is_purged_too(stack):
    live(stack.settings, "runbook-v1", V1)
    stack.withdraw("runbook-v1")

    response = stack.purge(dry_run=False)

    assert response.status_code == 200 and response.json()["stores"] == ERASED
    assert MARKER.encode() not in disk_bytes(stack)


def test_the_index_version_changes_once_and_a_retry_does_not_move_it(stack):
    stack.retain_v1()

    first = purge_v1(stack).json()
    again = purge_v1(stack).json()

    assert again == first
    assert state_of(stack.settings)["runbook-v1"]["purged"]["index_version"] == first["index_version"]
    assert len(read_all(stack.settings)) == 1


def test_a_retry_with_the_same_id_and_a_different_body_is_409_purge_conflict(stack):
    stack.retain_v1()
    purge_v1(stack)

    response = purge_v1(stack, reason="legal")

    assert (response.status_code, response.json()["error"]) == (409, "purge_conflict")


def test_the_same_request_id_for_another_document_is_409_purge_conflict(stack):
    stack.retain_v1()
    purge_v1(stack)

    assert stack.purge("never-held", dry_run=False, expected_record_sha256=ZEROS).json()["error"] == "purge_conflict"


def test_a_new_request_id_for_a_purged_document_is_409_purged(stack):
    stack.retain_v1()
    purge_v1(stack)

    response = purge_v1(stack, purge_request_id="pr-another-1")

    assert (response.status_code, response.json()["error"]) == (409, "purged")


def test_a_retry_as_a_dry_run_returns_the_receipt(stack):
    stack.retain_v1()
    receipt = purge_v1(stack).json()

    assert stack.purge(dry_run=True, expected_record_sha256=stack.v1_sha).json() == receipt


def test_a_current_edition_is_refused_and_leaves_no_trace(stack):
    stack.retain_v1()

    response = stack.purge("runbook-v2", dry_run=False, expected_record_sha256=sha_of(stack, "runbook-v2"))

    assert response.status_code == 409
    assert read_all(stack.settings) == [] and "purged" not in state_of(stack.settings)["runbook-v2"]


def test_with_backups_kept_the_purge_is_202_and_the_receipt_says_when_they_expire(tmp_path, embedder):
    stack = Stack(tmp_path, backup_retention_days=35)
    stack.retain_v1()

    response = purge_v1(stack)

    assert response.status_code == 202  # rev 8: 200 means every store is erased
    assert response.json()["stores"] == {**ERASED, "backups": "hidden"}
    assert re.fullmatch(r"\d{4}-\d\d-\d\d", response.json()["backups_expire_on"])


def test_with_the_cache_down_the_purge_is_202_and_a_retry_finishes_it(stack):
    stack.retain_v1()
    cache_set(stack.cache, "k1", b"{}", 60, answer_version="iv-1")
    stack.cache.fail = True

    first = purge_v1(stack)

    assert first.status_code == 202
    assert first.json()["stores"]["cache"] == "hidden" and first.json()["stores"]["index"] == "erased"
    stack.cache.fail = False
    second = purge_v1(stack)
    assert second.status_code == 200 and second.json()["stores"]["cache"] == "erased"
    assert second.json()["purge_id"] == first.json()["purge_id"]
    assert stack.cache.store == {}


def test_an_unknown_id_becomes_a_purge_tombstone_and_counts_against_the_bound(tmp_path, embedder):
    stack = Stack(tmp_path, max_tombstones=1)

    first = stack.purge("never-held", dry_run=False, expected_record_sha256=ZEROS)
    second = stack.purge("another-ghost", dry_run=False, expected_record_sha256=ZEROS, purge_request_id="pr-second-01")

    assert first.status_code == 200 and first.json()["stores"] == ERASED
    entry = state_of(stack.settings)["never-held"]
    assert "tombstone" in entry and entry["purged"]["reason"] == "retention"
    assert (second.status_code, second.json()["error"], second.json()["field"]) == (413, "too_large", "documents")
    assert "another-ghost" not in state_of(stack.settings)


def test_each_purge_logs_one_line_with_ids_and_never_text(stack, caplog):
    stack.retain_v1()
    caplog.set_level(logging.INFO)

    receipt = purge_v1(stack, audit_id="aud-1\nforged", approved_by="jsmith").json()

    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("document.purge")]
    assert len(lines) == 1 and "\n" not in lines[0]
    assert f"purge_id={receipt['purge_id']}" in lines[0] and 'audit_id="aud-1\\nforged"' in lines[0] and "approved_by=\"jsmith\"" in lines[0]
    assert MARKER not in " ".join(lines)

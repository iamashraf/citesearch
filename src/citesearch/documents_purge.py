"""Purge: the checks, the dry run, and the staged real purge.

Stages: the ledger line is fsynced, then the state write hides the id (rows, texts and BM25 stop serving at once). Then the rows leave Chroma by a rebuild, the texts are removed, the answer cache is flushed, and each store flips to erased in the state as it goes. A kill between two stages is finished by the sweep at the next start, or by a retry of the same request."""

import hashlib
import json
import logging
import secrets
from array import array
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

import redis

from citesearch import index
from citesearch.cache import count_answer_entries, flush_answer_entries
from citesearch.config import Settings
from citesearch.documents_ledger import append, ledger_outside_index, ledger_path, purge_record, purged_entry
from citesearch.documents_rebuild import _clear_clients, rebuild_without, rows_lock
from citesearch.documents_scrub import found, scrub
from citesearch.documents_record import check_id
from citesearch.documents_store import _tombstone_load
from citesearch.documents_texts import remove_texts, stored_tokens, text_dir
from citesearch.errors_http import HttpError
from citesearch.index import load_index
from citesearch.index_state import Busy, StateStore, get_store

logger = logging.getLogger(__name__)
UNKNOWN_SHA = "0" * 64
ROW_STORES = ("index", "vectors", "derived")


def _stage(name: str) -> None:
    """A seam the crash tests replace to kill a purge between two stages."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


def body_hash(request) -> str:
    """Identifies a request body for a retry. The id is the key and dry_run only changes the reply, so neither is in it. An erasure leaves the record hash out: it comes from the text, and the other fields are stored in clear beside this hash."""
    keys = ("reason", "audit_id", "approved_by") + (() if request.reason == "erasure" else ("expected_record_sha256",))
    fields = {key: getattr(request, key) for key in keys}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def classify(entry: dict) -> str:
    """withdrawn, superseded or unknown are purgeable. Anything else is a current edition (a live, pending or failed record nobody has withdrawn)."""
    if not entry:
        return "unknown"
    if "purged" in entry:
        return "purged"
    if "tombstone" in entry:
        return "withdrawn"
    if (entry.get("live") or {}).get("superseded_by"):
        return "superseded"
    raise HttpError(409, "current_edition")


def _purged_bytes(collection, rows: dict) -> list[bytes]:
    """The purged rows' texts and float32 vectors, less any a kept row also holds. A kept twin the nearest-neighbour query misses stays a needle: the scan then finds it and the purge stays hidden until a retry."""
    needles = []
    for text, vector in zip(rows["documents"] if rows["ids"] else [], rows["embeddings"] if rows["ids"] else [], strict=True):
        if text and not collection.get(where_document={"$contains": text}, limit=1, include=[])["ids"]:
            needles.append(text.encode())
        mine = array("f", vector).tobytes()
        near = collection.query(query_embeddings=[vector], n_results=min(collection.count(), 10), include=["embeddings"])["embeddings"][0] if collection.count() else []
        if mine.strip(b"\0") and all(array("f", other).tobytes() != mine for other in near):  # zeros match every scrubbed slot
            needles.append(mine)
    return needles


class Purger:
    def __init__(self, settings: Settings, state: StateStore | None = None, cache: Callable[[], object | None] = lambda: None, clock: Callable[[], datetime] = _utc_now):
        self._settings = settings
        self._clock = clock
        self._state = state or get_store(settings.index_dir)
        self._cache = cache  # the answer cache client, None when this process does not use one

    def _check(self, documents: dict, document_id: str, expected_sha: str) -> str:
        check_id(document_id)
        entry = documents.get(document_id) or {}
        kind = classify(entry)
        if kind == "unknown":
            if expected_sha != UNKNOWN_SHA:
                raise HttpError(409, "sha_mismatch", field="expected_record_sha256")
            if _tombstone_load(documents) >= self._settings.max_tombstones:
                raise HttpError(413, "too_large", field="documents")
        elif (stored := (entry.get("live") or {}).get("record_sha256")) and stored != expected_sha:  # a tombstone keeps no hash (v0.3 shape): a withdrawn id is not checked
            raise HttpError(409, "sha_mismatch", field="expected_record_sha256")
        return kind

    def _snapshot(self):
        if (snapshot := self._state.snapshot()) is None:
            raise HttpError(503, "unavailable")
        return snapshot

    def _answer_entries(self) -> int:
        if (client := self._cache()) is None:
            return 0
        try:
            return count_answer_entries(client)
        except redis.RedisError:
            raise HttpError(503, "unavailable") from None

    @staticmethod
    def _earlier(documents: dict, document_id: str, request) -> dict | None:
        """The purge this request id already made, for a retry; a different body or another id's request id is a conflict."""
        entry = (documents.get(document_id) or {}).get("purged")
        if entry:
            if entry["purge_request_id"] != request.purge_request_id:
                raise HttpError(409, "purged")
            if entry["request_sha256"] != body_hash(request):
                raise HttpError(409, "purge_conflict")
            return entry
        if any(other_id != document_id and (other.get("purged") or {}).get("purge_request_id") == request.purge_request_id for other_id, other in documents.items()):
            raise HttpError(409, "purge_conflict")
        return None

    def dry_run(self, document_id: str, request) -> dict:
        """What a purge would remove. Nothing changes. A retry of a purge already made answers with its receipt."""
        snapshot = self._snapshot()
        if self._earlier(snapshot.documents, document_id, request):
            return self.purge(document_id, request)
        kind = self._check(snapshot.documents, document_id, request.expected_record_sha256)
        rows = len(load_index(self._settings).get(where={"doc_id": document_id}, include=[])["ids"])
        texts = len(stored_tokens(self._settings.index_dir).get(document_id, ()))
        return {
            "purge_request_id": request.purge_request_id, "id": document_id, "state": kind,
            "artifacts": [{"store": "index", "count": rows}, {"store": "text", "count": texts}, {"store": "vectors", "count": rows}, {"store": "derived", "count": rows}],
            "editions": [document_id] if kind != "unknown" else [],
            "caches": [{"store": "answer_cache", "count": self._answer_entries()}],
            "backup_retention_days": self._settings.backup_retention_days, "ledger_outside_index": ledger_outside_index(self._settings),
        }  # fmt: skip

    def _receipt(self, document_id: str) -> dict:
        purged = self._snapshot().documents[document_id]["purged"]
        receipt = {"purge_id": purged["purge_id"], "id": document_id, **{key: purged[key] for key in ("purge_request_id", "purged_at", "index_version")}}
        if days := self._settings.backup_retention_days:
            receipt["backups_expire_on"] = (date.fromisoformat(purged["purged_at"][:10]) + timedelta(days=days)).isoformat()
        return {**receipt, "stores": dict(purged["stores"])}

    def purge(self, document_id: str, request) -> dict:
        """Hides the id, erases what can be erased now, and returns the receipt with each store's current status."""
        try:
            with self._state.transaction() as draft:
                if self._earlier(draft.documents, document_id, request) is None:
                    self._hide(draft, document_id, request)
        except Busy:
            raise HttpError(503, "busy") from None
        _stage("hidden")
        self._flush_early(document_id)
        self.finish(document_id)
        return self._receipt(document_id)

    def _hide(self, draft, document_id: str, request) -> None:
        self._check(draft.documents, document_id, request.expected_record_sha256)
        stamp = self._clock().strftime("%Y-%m-%dT%H:%M:%SZ")
        record = purge_record(
            draft.documents.get(document_id) or {}, request.reason, purge_id=f"pg-{secrets.token_hex(4)}", purge_request_id=request.purge_request_id,
            request_sha256=body_hash(request), purged_at=stamp, audit_id=request.audit_id, approved_by=request.approved_by,
        )  # fmt: skip
        append(self._settings, {"id": document_id, **record})  # durable before the state: a kill between the two is replayed at the next start
        _stage("ledger")
        draft.bump()
        draft.documents[document_id] = purged_entry(record, draft.index_version, self._settings)

    def _set_stores(self, document_id: str, **status: str) -> None:
        if not status:
            return
        with self._state.transaction() as draft:
            draft.documents[document_id]["purged"]["stores"].update(status)
            draft.mark()

    def finish(self, document_id: str) -> None:
        """Runs the stages that are not yet erased, each safe to repeat. A stage that fails stays hidden: the receipt says so and a retry or the sweep tries again."""
        for stage, stores, work in (("rows", ROW_STORES, self._erase_rows), ("text", ("text",), self._erase_text), ("cache", ("cache",), self._erase_cache), ("backups", ("backups",), self._expire_backups)):
            current = self._snapshot().documents[document_id]["purged"]["stores"]
            if all(current[name] == "erased" for name in stores):
                continue
            try:
                self._set_stores(document_id, **work(document_id))
            except Exception as error:
                logger.warning("purge %s stage %s failed: %s", document_id, stage, type(error).__name__)
                continue
            _stage(stage)

    def _erase_rows(self, document_id: str) -> dict:
        """Erased only when no row of the id is left and no file holds its bytes. A retry rebuilds again. The text files are skipped: the next stage removes them.

        A retry has no rows left to read, so the files a scan found bytes in are recorded by name and inode, and stay a hit until they are gone or replaced."""
        directory = self._settings.index_dir
        with rows_lock:
            mine = load_index(self._settings).get(where={"doc_id": document_id}, include=["documents", "embeddings"])  # in memory only, never stored
            rebuild_without(self._settings, document_id)
            store = load_index(self._settings)
            if store.get(where={"doc_id": document_id}, include=[])["ids"]:
                raise OSError("rows of the id remain after the rebuild")
            needles = _purged_bytes(store._collection, mine)
            with index._index_cache_lock:
                _clear_clients()  # no open client keeps a buffer with the old bytes for a later write
                scrub(directory)
                hits = found(directory, needles, skip=(text_dir(directory), ledger_path(self._settings)))
        recorded = self._snapshot().documents[document_id]["purged"].get("residue", [])
        left = {str(path.relative_to(directory)): path.stat().st_ino for path in hits}
        left.update({name: inode for name, inode in recorded if (directory / name).exists() and (directory / name).stat().st_ino == inode})
        if sorted(map(list, left.items())) != sorted(recorded):
            with self._state.transaction() as draft:
                purged = draft.documents[document_id]["purged"]
                purged.pop("residue", None)
                if left:
                    purged["residue"] = sorted(map(list, left.items()))
                draft.mark()
        if left:
            raise OSError(f"bytes of the purged rows remain in {len(left)} file(s)")
        return dict.fromkeys(ROW_STORES, "erased")

    def _erase_text(self, document_id: str) -> dict:
        remove_texts(self._settings.index_dir, document_id, set())
        if stored_tokens(self._settings.index_dir).get(document_id):
            raise OSError("text files remain")
        return {"text": "erased"}

    def _expire_backups(self, document_id: str) -> dict:
        """Backups hold the text until the operator's retention ends: hidden before that date, erased on and after it."""
        purged = self._snapshot().documents[document_id]["purged"]
        expires = date.fromisoformat(purged["purged_at"][:10]) + timedelta(days=self._settings.backup_retention_days)
        return {"backups": "erased"} if self._clock().date() >= expires else {}

    def _flush_early(self, document_id: str) -> None:
        """Entries cached before the hide go now. The flush after the swap catches an answer that was still being made. A failure here is left to that second flush, which reports it."""
        try:
            if (client := self._cache()) is not None:
                flush_answer_entries(client)
        except Exception as error:
            logger.warning("purge %s early cache flush failed: %s", document_id, type(error).__name__)

    def _erase_cache(self, document_id: str) -> dict:
        if (client := self._cache()) is not None:
            flush_answer_entries(client)
        return {"cache": "erased"}

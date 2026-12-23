"""Purge: the checks, the dry run and the counts. The write side is in this module too (later slices)."""

import logging
from collections.abc import Callable

import redis

from citesearch.cache import count_answer_entries
from citesearch.config import Settings
from citesearch.documents_record import check_id
from citesearch.documents_store import _tombstone_load
from citesearch.documents_texts import stored_tokens
from citesearch.errors_http import HttpError
from citesearch.index import load_index
from citesearch.index_state import StateStore, get_store

logger = logging.getLogger(__name__)
UNKNOWN_SHA = "0" * 64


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


class Purger:
    def __init__(self, settings: Settings, state: StateStore | None = None, cache: Callable[[], object | None] = lambda: None):
        self._settings = settings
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

    def dry_run(self, document_id: str, request) -> dict:
        """What a purge would remove. Nothing changes."""
        snapshot = self._snapshot()
        kind = self._check(snapshot.documents, document_id, request.expected_record_sha256)
        rows = len(load_index(self._settings).get(where={"doc_id": document_id}, include=[])["ids"])
        texts = len(stored_tokens(self._settings.index_dir).get(document_id, ()))
        return {
            "purge_request_id": request.purge_request_id, "id": document_id, "state": kind,
            "artifacts": [{"store": "index", "count": rows}, {"store": "text", "count": texts}, {"store": "vectors", "count": rows}, {"store": "derived", "count": rows}],
            "editions": [document_id] if kind != "unknown" else [],
            "caches": [{"store": "answer_cache", "count": self._answer_entries()}],
            "backup_retention_days": self._settings.backup_retention_days,
        }  # fmt: skip

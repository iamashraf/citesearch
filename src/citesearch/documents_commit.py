"""Makes an accepted revision live: embed and store its rows, then flip the state file in one commit. Runs in a worker thread, one document at a time."""

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from citesearch.bm25_index import drop_cache as drop_bm25_cache
from citesearch.config import Settings
from citesearch.documents_editions import check_labels, check_retain_targets, check_tombstone_targets, restore_links, successor, tombstone
from citesearch.documents_record import DocumentRecord
from citesearch.errors_http import HttpError
from citesearch.documents_rebuild import rows_lock
from citesearch.documents_rows import row_documents
from citesearch.documents_texts import read_text, tidy_on_commit
from citesearch.index import INDEX_WRITE_BATCH_SIZE, embedding_model_name, load_index
from citesearch.index_state import Draft, StateStore, get_store

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 6
MAX_PENDING_SECONDS = 600
BACKOFF_FIRST_SECONDS, BACKOFF_CAP_SECONDS = 5, 120


class _Permanent(Exception):
    """A revision that can never be committed: retrying cannot help."""


@dataclass(frozen=True)
class CommitResult:
    document_id: str
    outcome: str  # committed, skipped, retry or failed


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Committer:
    def __init__(self, settings: Settings, state: StateStore | None = None, clock: Callable[[], datetime] = _utc_now):
        self._settings = settings
        self._state = state or get_store(settings.index_dir)
        self._clock = clock

    @staticmethod
    def backoff(attempts: int) -> int:
        """Seconds to wait after this many failed attempts: 5, doubling, capped."""
        return min(BACKOFF_FIRST_SECONDS * 2 ** (attempts - 1), BACKOFF_CAP_SECONDS)

    def _pending(self) -> list[tuple[str, dict]]:
        documents = self._state.snapshot().documents
        return sorted(((doc_id, entry["pending"]) for doc_id, entry in documents.items() if entry.get("pending")), key=lambda item: item[1]["next_attempt_at"])

    def next_due_at(self) -> float | None:
        """When the next pending record is due, for the runner to sleep until; None when nothing is pending."""
        pending = self._pending()
        return pending[0][1]["next_attempt_at"] if pending else None

    def commit_next(self) -> CommitResult | None:
        """Works on the oldest due pending record, or returns None when none is due."""
        due = [(doc_id, pending) for doc_id, pending in self._pending() if pending["next_attempt_at"] <= self._clock().timestamp()]
        if not due:
            return None
        document_id, pending = due[0]
        token, short = pending["token"], pending["content_sha256"][:12]
        try:
            self._write_rows(document_id, pending)
        except _Permanent as error:
            logger.warning("document %s sha=%s cannot be committed: %s", document_id, short, error)
            result = self._fail(document_id, token, "internal")
        except Exception as error:
            logger.warning("document %s sha=%s attempt %d failed: %s", document_id, short, pending["attempts"] + 1, type(error).__name__)
            result = self._retry(document_id, token)
        else:
            result = self._commit(document_id, token)
        logger.info("document %s sha=%s revision=%d: %s", document_id, short, pending["revision"], result.outcome)
        self.clean(document_id, *pending["supersedes"])
        return result

    def _write_rows(self, document_id: str, pending: dict) -> None:
        try:
            text = read_text(self._settings.index_dir, document_id, pending["token"])
        except OSError:
            raise _Permanent("text file missing") from None
        if hashlib.sha256(text).hexdigest() != pending["content_sha256"]:
            raise _Permanent("text does not match its hash")
        try:
            record = DocumentRecord(
                id=document_id, text=text.decode(), approved_by=pending["approved_by"], source=pending["source"],
                **{key: pending[key] for key in ("revision", "content_sha256", "record_sha256", "effective_date")},
                **{key: tuple(pending[key]) for key in ("labels", "tags", "supersedes")},
                keep_superseded=pending.get("keep_superseded", False),
            )  # fmt: skip
            ids, chunks = row_documents(record, pending["token"], embedding_model_name(self._settings))
        except Exception:
            raise _Permanent("text cannot be chunked") from None
        with rows_lock:  # a purge copies the rows into a fresh store: it must not miss one
            if self._mine(self._state.snapshot(), document_id, pending["token"]) is None:  # withdrawn or purged while the text was read: write nothing
                return
            index = load_index(self._settings)
            for start in range(0, len(chunks), INDEX_WRITE_BATCH_SIZE):
                index.add_documents(chunks[start : start + INDEX_WRITE_BATCH_SIZE], ids=ids[start : start + INDEX_WRITE_BATCH_SIZE])

    def _mine(self, draft: Draft, document_id: str, token: str) -> dict | None:
        """The pending record when it is still the one this run worked on, else None."""
        entry = draft.documents.get(document_id, {})
        pending = entry.get("pending")
        return pending if pending and pending["token"] == token and "tombstone" not in entry else None

    def _commit(self, document_id: str, token: str) -> CommitResult:
        """One state write: the revision goes live, the documents it supersedes are tombstoned or (keep_superseded) marked superseded, and the version moves once."""
        with self._state.transaction() as draft:
            pending = self._mine(draft, document_id, token)
            if pending is None:
                return CommitResult(document_id, "skipped")
            now = self._clock().isoformat()
            entry = draft.documents[document_id]
            if (entry.get("live") or {}).get("superseded_by"):  # a later edition replaced it after this revision was accepted
                return self._give_up(draft, document_id, "superseded")
            retained, restored = [], None
            try:
                if not entry.get("live") and draft.naming.get(document_id):  # E17 from the state, not the pending flag
                    restored = successor(draft.documents, draft.naming, document_id)
                elif pending.get("keep_superseded"):
                    retained, withdrawn = check_retain_targets(draft.documents, document_id, pending["supersedes"], at_commit=True)
                    check_labels(draft.documents, document_id, pending["labels"], pending["supersedes"])
                    if withdrawn:
                        logger.info("document %s retain_target_withdrawn=%d", document_id, withdrawn)
                elif pending["supersedes"]:
                    check_tombstone_targets(draft.documents, draft.naming, pending["supersedes"])
            except HttpError as error:
                return self._give_up(draft, document_id, error.error, error.field)
            draft.bump()
            for old in pending["supersedes"] if not pending.get("keep_superseded") else ():
                last = (draft.documents.get(old, {}).get("live") or {}).get("revision", 0)
                if "tombstone" not in draft.documents.get(old, {}):
                    draft.documents[old] = tombstone(draft.documents.get(old, {}), now, draft.index_version, last)
            for target in retained:
                self._retain(draft, target, document_id, pending["effective_date"], now)
            entry["live"] = {
                **{key: value for key, value in entry.pop("pending").items() if key not in ("attempts", "next_attempt_at", "accepted_at", "restore")},
                "applied_index_version": draft.index_version, "updated_at": now,
            }  # fmt: skip
            if restored:
                for held, (successor_id, until) in restore_links(draft.documents, document_id, pending["effective_date"], restored[0], restored[1]).items():
                    target = entry["live"] if held == document_id else draft.documents[held]["live"]
                    if held == document_id or (target.get("superseded_by"), target.get("valid_until")) != (successor_id, until):
                        target.update(superseded_by=successor_id, valid_until=until, superseded_index_version=draft.index_version, updated_at=now)
            if retained:
                logger.info("document %s keep_superseded retained=%d superseded_index_version=%s", document_id, len(retained), draft.index_version)
            entry.pop("failed", None)
            tidy_on_commit(self._settings.index_dir, draft, document_id, *pending["supersedes"])
        return CommitResult(document_id, "committed")

    def _retain(self, draft: Draft, target: str, successor_id: str, valid_until: str, now: str) -> None:
        """E3: the target keeps its revision, hash, labels and text; only the fields that say what replaced it change. A newer pending revision of it fails (E8)."""
        entry = draft.documents[target]
        entry["live"].update(superseded_by=successor_id, valid_until=valid_until, superseded_index_version=draft.index_version, updated_at=now)
        if entry.get("pending"):
            self._give_up(draft, target, "superseded")

    def _retry(self, document_id: str, token: str) -> CommitResult:
        """A transient failure: back off, or give up after six attempts or ten minutes."""
        with self._state.transaction() as draft:
            pending = self._mine(draft, document_id, token)
            if pending is None:
                return CommitResult(document_id, "skipped")
            now = self._clock()
            pending["attempts"] += 1
            age = now.timestamp() - datetime.fromisoformat(pending["accepted_at"]).timestamp()
            if pending["attempts"] >= MAX_ATTEMPTS or age >= MAX_PENDING_SECONDS:
                return self._give_up(draft, document_id, "unavailable")
            pending["next_attempt_at"] = now.timestamp() + self.backoff(pending["attempts"])
            draft.mark()
        return CommitResult(document_id, "retry")

    def _fail(self, document_id: str, token: str, code: str) -> CommitResult:
        with self._state.transaction() as draft:
            if self._mine(draft, document_id, token) is None:
                return CommitResult(document_id, "skipped")
            return self._give_up(draft, document_id, code)

    def _give_up(self, draft: Draft, document_id: str, code: str, field: str | None = None) -> CommitResult:
        """The revision becomes failed. The live revision, if any, keeps serving."""
        entry = draft.documents[document_id]
        pending = entry.pop("pending")
        error = {"code": code, **({"field": field} if field else {})}
        entry["failed"] = {**{key: value for key, value in pending.items() if key not in ("attempts", "next_attempt_at", "accepted_at", "restore")}, "error": error, "updated_at": self._clock().isoformat()}
        draft.mark()
        tidy_on_commit(self._settings.index_dir, draft, document_id)
        return CommitResult(document_id, "failed")

    def clean(self, *document_ids: str) -> None:
        """Deletes rows of these ids whose token is neither live nor pending. Only this committer writes rows, so a token it has not written yet has none to lose."""
        documents = self._state.snapshot().documents
        with rows_lock:
            self._clean_rows(documents, document_ids)

    def _clean_rows(self, documents: dict, document_ids: tuple[str, ...]) -> None:
        index = load_index(self._settings)
        for document_id in dict.fromkeys(document_ids):
            entry = documents.get(document_id, {})
            keep = {kind["token"] for kind in (entry.get("live"), entry.get("pending")) if kind}
            found = index.get(where={"doc_id": document_id}, include=["metadatas"])
            stale = [row for row, meta in zip(found["ids"], found["metadatas"], strict=True) if meta.get("doc_token") not in keep]
            if stale:
                index.delete(ids=stale)
                drop_bm25_cache()  # the keyword index holds the text of the rows just deleted

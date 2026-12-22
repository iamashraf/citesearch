"""Accepting and withdrawing documents: the state-file side of the document API. It never touches the index or the embedder."""

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from citesearch.config import Settings
from citesearch.documents_record import DocumentRecord, check_id
from citesearch.documents_texts import remove_texts, write_text
from citesearch.documents_view import describe, document_state
from citesearch.errors_http import HttpError
from citesearch.index_state import Busy, Draft, StateStore, get_store


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Accepted:
    status: int
    state: dict


def _utc_now() -> datetime:
    return datetime.now(UTC)


class DocumentStore:
    def __init__(self, settings: Settings, state: StateStore | None = None, clock: Callable[[], datetime] = _utc_now):
        self._settings = settings
        self._state = state or get_store(settings.index_dir)
        self._clock = clock

    def index_version(self) -> str:
        return self._state.snapshot().index_version

    def get(self, document_id: str) -> dict | None:
        snapshot = self._state.snapshot()
        entry = snapshot.documents.get(document_id)
        return document_state(document_id, entry, snapshot.index_version) if entry else None

    def accept(self, record: DocumentRecord) -> Accepted:
        """Checks the record against the newest accepted revision (pending, else live), stores its text and records it as pending. Nothing here embeds."""
        try:
            with self._state.transaction() as draft:
                accepted = self._accept(draft, record)
        except Busy:
            raise HttpError(503, "busy") from None
        self._tidy(record.id, self._state.snapshot().documents.get(record.id, {}))
        return accepted

    def _accept(self, draft: Draft, record: DocumentRecord) -> Accepted:
        entry = draft.documents.get(record.id, {})
        if "tombstone" in entry:
            raise HttpError(409, "withdrawn")
        live, pending = entry.get("live"), entry.get("pending")
        if head := pending or live:
            if record.revision < head["revision"]:
                raise HttpError(409, "stale_revision")
            if record.revision == head["revision"]:
                if record.record_sha256 != head["record_sha256"]:
                    raise HttpError(409, "revision_conflict")
                return Accepted(202 if pending else 200, document_state(record.id, entry, draft.index_version))
        elif sum(1 for other in draft.documents.values() if other.get("live") or other.get("pending")) >= self._settings.max_documents:
            raise HttpError(413, "too_large", field="documents")
        now = self._clock()
        token = uuid.uuid4().hex
        write_text(self._settings.index_dir, record.id, token, record.text)
        entry = draft.documents.setdefault(record.id, {})
        entry.pop("failed", None)
        entry["pending"] = {
            **describe(record), "token": token, "accepted_at": now.isoformat(), "updated_at": now.isoformat(),
            "attempts": 0, "next_attempt_at": now.timestamp(),
        }  # fmt: skip
        draft.mark()
        return Accepted(202, document_state(record.id, entry, draft.index_version))

    def withdraw(self, document_id: str, reason: str) -> dict:
        """Unconditional and safe to repeat. withdrawn leaves a final tombstone, unrouted keeps nothing. A pending revision is cancelled."""
        check_id(document_id)
        try:
            with self._state.transaction() as draft:
                view = self._withdraw(draft, document_id, reason)
        except Busy:
            raise HttpError(503, "busy") from None
        self._tidy(document_id, self._state.snapshot().documents.get(document_id, {}))
        return view

    def _withdraw(self, draft: Draft, document_id: str, reason: str) -> dict:
        entry = draft.documents.get(document_id, {})
        if reason == "withdrawn" and "tombstone" in entry:
            return document_state(document_id, entry, draft.index_version)
        live = entry.get("live")
        revision = live["revision"] if live else 0
        if live:
            draft.bump()  # readers saw it, so the version moves
        elif entry or reason == "withdrawn":
            draft.mark()
        if reason == "unrouted":
            draft.documents.pop(document_id, None)
            return {"id": document_id, "revision": revision, "state": "unrouted", "index_version": draft.index_version, "updated_at": self._clock().isoformat()}
        stamp = self._clock().isoformat()
        draft.documents[document_id] = {"tombstone": {"withdrawn_at": stamp, "withdrawn_index_version": draft.index_version, "revision": revision}}
        return document_state(document_id, draft.documents[document_id], draft.index_version)

    def _tidy(self, document_id: str, entry: dict) -> None:
        """Drops text files no record names. A failure leaves them for the startup sweep."""
        keep = {kind["token"] for kind in (entry.get("live"), entry.get("pending")) if kind}
        try:
            remove_texts(self._settings.index_dir, document_id, keep)
        except OSError as error:
            logger.warning("document %s: stale text files kept (%s)", document_id, type(error).__name__)

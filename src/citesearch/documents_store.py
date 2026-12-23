"""Accepting and withdrawing documents: the state-file side of the document API. It never touches the index or the embedder."""

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from citesearch.config import Settings
from citesearch.documents_editions import check_labels, check_retain_targets, check_tombstone_targets, successor, tombstone
from citesearch.documents_record import DocumentRecord, check_id
from citesearch.documents_rows import row_documents
from citesearch.documents_texts import tidy_on_commit, write_text
from citesearch.documents_view import describe, document_state
from citesearch.errors_http import HttpError
from citesearch.index import embedding_model_name
from citesearch.index_state import Busy, Draft, StateStore, get_store


@dataclass(frozen=True)
class Accepted:
    status: int
    state: dict
    created: bool = True  # False for an exact repeat: no new work was stored


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _tombstone_load(documents: dict) -> int:
    """Tombstones in the state plus the unknown ids that pending revisions will tombstone on commit."""
    reserved = {old for entry in documents.values() for old in (entry.get("pending") or {}).get("supersedes", ()) if old not in documents}
    return sum("tombstone" in entry for entry in documents.values()) + len(reserved)


class DocumentStore:
    def __init__(self, settings: Settings, state: StateStore | None = None, clock: Callable[[], datetime] = _utc_now):
        self._settings = settings
        self._state = state or get_store(settings.index_dir)
        self._clock = clock

    def _snapshot(self):
        """The state file always exists once the app has started; before that the API is not ready."""
        if (snapshot := self._state.snapshot()) is None:
            raise HttpError(503, "unavailable")
        return snapshot

    def index_version(self) -> str:
        return self._snapshot().index_version

    def get(self, document_id: str) -> dict | None:
        snapshot = self._snapshot()
        entry = snapshot.documents.get(document_id)
        return document_state(document_id, entry, snapshot.index_version) if entry else None

    def purge_of(self, document_id: str) -> dict | None:
        """What GET answers for a purged id (410): the receipt fields, with each store's current status."""
        entry = self._snapshot().documents.get(document_id) or {}
        if not (purged := entry.get("purged")):
            return None
        return {"error": "purged", "id": document_id, **{key: purged[key] for key in ("purge_id", "purged_at", "index_version")}, "stores": dict(purged["stores"])}

    def accept(self, record: DocumentRecord) -> Accepted:
        """Checks the record against the newest accepted revision (pending, else live), stores its text and records it as pending. Nothing here embeds."""
        try:
            with self._state.transaction() as draft:
                accepted = self._accept(draft, record)
        except Busy:
            raise HttpError(503, "busy") from None
        return accepted

    def _decide(self, documents: dict, names: dict, record: DocumentRecord, index_version: str) -> Accepted | None:
        """The checks against the newest accepted revision. An exact repeat is answered here; None means the revision is new and should be stored."""
        entry = documents.get(record.id, {})
        if "purged" in entry:  # E17: whatever the content, and before a retain record can restore the id
            raise HttpError(409, "purged")
        if "tombstone" in entry:
            raise HttpError(409, "withdrawn")
        live, pending = entry.get("live"), entry.get("pending")
        if live and live.get("superseded_by"):  # E6 step 3: a superseded edition is final, an exact repeat is a no-op
            if record.revision == live["revision"] and record.record_sha256 == live["record_sha256"]:
                return Accepted(200, document_state(record.id, entry, index_version), created=False)
            raise HttpError(409, "superseded")
        head = pending or live
        if head:
            if record.revision < head["revision"]:
                raise HttpError(409, "stale_revision")
            if record.revision == head["revision"]:
                if record.record_sha256 != head["record_sha256"]:
                    raise HttpError(409, "revision_conflict")
                return Accepted(202 if pending else 200, document_state(record.id, entry, index_version), created=False)
            if head.get("keep_superseded"):  # E7: a held retain record stays one, keeps its targets and its date
                if not record.keep_superseded:
                    raise HttpError(422, "invalid", field="keep_superseded")
                if not set(head["supersedes"]) <= set(record.supersedes):
                    raise HttpError(422, "invalid", field="supersedes")
                if record.effective_date != head["effective_date"]:
                    raise HttpError(422, "invalid", field="effective_date")
        restored = None
        if not live and (restored := successor(documents, names, record.id)):  # E17: an id a retain record names comes back as a retained edition
            if record.supersedes:
                raise HttpError(422, "invalid", field="supersedes")
            if restored[2] is not None and not set(restored[2]["labels"]) <= set(record.labels):
                raise HttpError(422, "invalid", field="labels")
        elif record.keep_superseded:
            check_retain_targets(documents, record.id, record.supersedes)
            check_labels(documents, record.id, record.labels, record.supersedes)
        elif record.supersedes:
            check_tombstone_targets(documents, names, record.supersedes)
        if not head and sum(1 for other in documents.values() if other.get("live") or other.get("pending")) >= self._settings.max_documents:
            raise HttpError(413, "too_large", field="documents")
        unknown = {old for old in record.supersedes if old not in documents}
        if unknown and not record.keep_superseded and _tombstone_load(documents) + len(unknown) > self._settings.max_tombstones:
            raise HttpError(413, "too_large", field="supersedes")
        return None

    def dry_run(self, record: DocumentRecord) -> dict:
        """Every check a PUT would meet, and a scratch chunking. Nothing is stored and nothing is embedded."""
        snapshot = self._snapshot()
        self._decide(snapshot.documents, snapshot.naming, record, snapshot.index_version)
        try:
            row_documents(record, "dry-run", embedding_model_name(self._settings))
        except Exception:
            raise HttpError(422, "invalid", field="text") from None
        return {
            "valid": True, "id": record.id, "revision": record.revision, "record_sha256": record.record_sha256,
            "content_sha256": record.content_sha256, "index_version": snapshot.index_version,
        }  # fmt: skip

    def _accept(self, draft: Draft, record: DocumentRecord) -> Accepted:
        if repeat := self._decide(draft.documents, draft.naming, record, draft.index_version):
            return repeat
        now = self._clock()
        token = uuid.uuid4().hex
        write_text(self._settings.index_dir, record.id, token, record.text)
        restore = not (draft.documents.get(record.id) or {}).get("live") and bool(draft.naming.get(record.id))  # state decides, never entry presence (E17)
        entry = draft.documents.setdefault(record.id, {})
        entry.pop("failed", None)
        entry["pending"] = {
            **describe(record), "token": token, "accepted_at": now.isoformat(), "updated_at": now.isoformat(),
            "attempts": 0, "next_attempt_at": now.timestamp(),
            **({"restore": True} if restore else {}),
        }  # fmt: skip
        draft.mark()
        tidy_on_commit(self._settings.index_dir, draft, record.id)
        return Accepted(202, document_state(record.id, entry, draft.index_version))

    def list(self, cursor: str | None, state: str | None, updated_since: datetime | None, limit: int) -> tuple[list[dict], str | None]:
        """One page of document states ordered by id (code point), and the cursor of the next page when there is one. Reads the snapshot, takes no lock."""
        snapshot = self._snapshot()
        views = (document_state(doc_id, snapshot.documents[doc_id], snapshot.index_version) for doc_id in sorted(snapshot.documents))
        kept = [
            view for view in views
            if view and (cursor is None or view["id"] > cursor) and (state is None or view["state"] == state)
            and (updated_since is None or datetime.fromisoformat(view["updated_at"]) >= updated_since)
        ]  # fmt: skip
        return kept[:limit], kept[limit - 1]["id"] if len(kept) > limit else None

    def withdraw(self, document_id: str, reason: str) -> dict:
        """Unconditional and safe to repeat. withdrawn leaves a final tombstone, unrouted keeps nothing. A pending revision is cancelled."""
        check_id(document_id)
        try:
            with self._state.transaction() as draft:
                view = self._withdraw(draft, document_id, reason)
        except Busy:
            raise HttpError(503, "busy") from None
        return view

    def _withdraw(self, draft: Draft, document_id: str, reason: str) -> dict:
        entry = draft.documents.get(document_id, {})
        if "purged" in entry:  # nothing is left to withdraw, and unrouting would free the id
            return document_state(document_id, entry, draft.index_version)
        if reason == "withdrawn" and "tombstone" in entry:
            return document_state(document_id, entry, draft.index_version)
        if reason == "withdrawn" and not entry and _tombstone_load(draft.documents) >= self._settings.max_tombstones:
            raise HttpError(413, "too_large", field="documents")
        live = entry.get("live")
        revision = live["revision"] if live else 0
        if live:
            draft.bump()  # readers saw it, so the version moves
        elif entry or reason == "withdrawn":
            draft.mark()
        if reason == "unrouted":
            draft.documents.pop(document_id, None)
            tidy_on_commit(self._settings.index_dir, draft, document_id)
            return {"id": document_id, "revision": revision, "state": "unrouted", "index_version": draft.index_version, "updated_at": self._clock().isoformat()}
        tidy_on_commit(self._settings.index_dir, draft, document_id)
        stamp = self._clock().isoformat()
        draft.documents[document_id] = tombstone(entry, stamp, draft.index_version, revision)
        return document_state(document_id, draft.documents[document_id], draft.index_version)

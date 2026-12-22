"""The DocumentState a host reads: what a record is in the state file, never its text."""

POLL_AFTER_MS = 2000
SHARED_FIELDS = ("revision", "content_sha256", "record_sha256", "labels", "tags", "supersedes", "effective_date", "updated_at")


def describe(record) -> dict:
    """The record fields the state file keeps for each revision."""
    return {
        "revision": record.revision, "content_sha256": record.content_sha256, "record_sha256": record.record_sha256,
        "labels": list(record.labels), "tags": list(record.tags), "supersedes": list(record.supersedes),
        "effective_date": record.effective_date, "approved_by": record.approved_by, "source": record.source,
    }  # fmt: skip


def _from(kind: dict, document_id: str, state: str, index_version: str) -> dict:
    view = {"id": document_id, "state": state, "index_version": index_version}
    view.update({key: kind[key] for key in SHARED_FIELDS if key in kind})
    return view


def document_state(document_id: str, entry: dict, index_version: str) -> dict | None:
    """Pending first, then failed, then live, then the tombstone: the newest accepted revision is the one a host polls for."""
    if pending := entry.get("pending"):
        return {**_from(pending, document_id, "pending", index_version), "poll_after_ms": POLL_AFTER_MS}
    if failed := entry.get("failed"):
        return {**_from(failed, document_id, "failed", index_version), "error": failed["error"]}
    if live := entry.get("live"):
        return {**_from(live, document_id, "indexed", index_version), "applied_index_version": live["applied_index_version"]}
    if tombstone := entry.get("tombstone"):
        return {
            "id": document_id, "state": "withdrawn", "revision": tombstone["revision"], "updated_at": tombstone["withdrawn_at"],
            "withdrawn_at": tombstone["withdrawn_at"], "withdrawn_index_version": tombstone["withdrawn_index_version"],
            "index_version": index_version,
        }  # fmt: skip
    return None

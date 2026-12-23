"""Startup clean-up: removes the rows and texts that no live or pending record names, and makes every pending record due now."""

import logging
import time
from collections.abc import Callable

from citesearch.config import Settings
from citesearch.documents_purge import Purger
from citesearch.documents_texts import remove_texts, stored_tokens, text_dir
from citesearch.index import load_index
from citesearch.index_state import StateStore

logger = logging.getLogger(__name__)
DELETE_BATCH = 500


def sweep(settings: Settings, state: StateStore, now: float | None = None, cache: Callable[[], object | None] = lambda: None) -> None:
    """Texts go under the writer lock, so an accept in flight cannot lose its file. Rows go after it: only the committer writes rows, and it has not started yet."""
    now = time.time() if now is None else now
    with state.transaction() as draft:
        for entry in draft.documents.values():
            if (pending := entry.get("pending")) and pending["next_attempt_at"] > now:
                pending["next_attempt_at"] = now
                draft.mark()
        keep = {doc_id: {kind["token"] for kind in (entry.get("live"), entry.get("pending")) if kind} for doc_id, entry in draft.documents.items()}
        for doc_id in stored_tokens(settings.index_dir):
            remove_texts(settings.index_dir, doc_id, keep.get(doc_id, set()))
        for leftover in text_dir(settings.index_dir).glob("*.tmp"):
            leftover.unlink(missing_ok=True)
    index = load_index(settings)
    found = index.get(include=["metadatas"])
    stale = [row for row, meta in zip(found["ids"], found["metadatas"], strict=True) if meta.get("doc_id") and meta.get("doc_token") not in keep.get(meta["doc_id"], set())]
    for start in range(0, len(stale), DELETE_BATCH):
        index.delete(ids=stale[start : start + DELETE_BATCH])
    logger.info("document sweep: %d stale rows removed", len(stale))
    purger = Purger(settings, state, cache)
    for doc_id, entry in state.snapshot().documents.items():
        if any(status != "erased" for store, status in (entry.get("purged") or {}).get("stores", {}).items() if store != "backups"):
            purger.finish(doc_id)  # a purge a kill left half done

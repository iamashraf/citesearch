"""The raw PUT text of each accepted revision, kept for a retry and a rebuild. Files are private and named by id and token."""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def text_dir(index_dir: Path) -> Path:
    return Path(index_dir) / "documents" / "text"


def text_path(index_dir: Path, document_id: str, token: str) -> Path:
    return text_dir(index_dir) / f"{document_id}.{token}.md"


def write_text(index_dir: Path, document_id: str, token: str, text: str) -> None:
    """Temp file, fsync, rename: a crash leaves no half-written text under its final name."""
    path = text_path(index_dir, document_id, token)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(text.encode())
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)


def read_text(index_dir: Path, document_id: str, token: str) -> bytes:
    return text_path(index_dir, document_id, token).read_bytes()


def stored_tokens(index_dir: Path) -> dict[str, set[str]]:
    """Document id to the tokens that have a text file."""
    found: dict[str, set[str]] = {}
    for path in text_dir(index_dir).glob("*.md"):
        document_id, _, token = path.name.removesuffix(".md").rpartition(".")
        found.setdefault(document_id, set()).add(token)
    return found


def tidy_on_commit(index_dir: Path, draft, *document_ids: str) -> None:
    """Once the draft is committed, deletes every text file of these ids that no live or pending record names. A failure is logged and left to the startup sweep."""

    def tidy() -> None:
        for document_id in document_ids:
            entry = draft.documents.get(document_id, {})
            keep = {kind["token"] for kind in (entry.get("live"), entry.get("pending")) if kind}
            try:
                remove_texts(index_dir, document_id, keep)
            except OSError as error:
                logger.warning("document %s: stale text files kept (%s)", document_id, type(error).__name__)

    draft.after_commit(tidy)


def remove_texts(index_dir: Path, document_id: str, keep: set[str]) -> None:
    """Deletes this id's text files except those of the tokens to keep."""
    for token in stored_tokens(index_dir).get(document_id, set()) - keep:
        text_path(index_dir, document_id, token).unlink(missing_ok=True)

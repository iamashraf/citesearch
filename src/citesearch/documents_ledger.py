"""The purge ledger: one JSON line per purge, appended and fsynced before the state file changes, replayed at every start. A restore of the state file cannot bring a purged id back. It never holds text."""

import json
import logging
import os
from pathlib import Path

from citesearch.config import Settings
from citesearch.index_state import get_store

logger = logging.getLogger(__name__)
LEDGER_VERSION = 1
REQUIRED = ("id", "purge_id", "purge_request_id", "request_sha256", "purged_at", "reason", "audit_id", "approved_by", "revision")


class LedgerCorrupt(ValueError):
    """A line that is not a purge record. The start is refused: guessing could serve a purged id."""


def ledger_path(settings: Settings) -> Path:
    return settings.purge_ledger_file or Path(settings.index_dir) / "documents" / "purge-ledger.jsonl"


def ledger_outside_index(settings: Settings) -> bool:
    """False for the default: a restore of the whole INDEX_DIR then takes the ledger back with the state, and a purged id serves again."""
    return not ledger_path(settings).resolve().is_relative_to(Path(settings.index_dir).resolve())


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def append(settings: Settings, line: dict) -> None:
    path = ledger_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "ab") as out:
        out.write(json.dumps({"v": LEDGER_VERSION, **line}, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        out.flush()
        os.fsync(out.fileno())
    if new:
        _fsync_dir(path.parent)


def _check(number: int, raw: bytes) -> dict:
    try:
        line = json.loads(raw)
    except ValueError:
        raise LedgerCorrupt(f"purge ledger line {number} is not JSON") from None
    if not isinstance(line, dict) or line.get("v", LEDGER_VERSION) != LEDGER_VERSION or any(not isinstance(line.get(key), (str, int)) for key in REQUIRED):
        raise LedgerCorrupt(f"purge ledger line {number} is not a version {LEDGER_VERSION} purge record")
    return line


def read_all(settings: Settings) -> list[dict]:
    """Every record. An unterminated last line that does not parse is an append a kill cut short: no purge was acknowledged after it, so it is cut off and logged. Any other damage raises."""
    path = ledger_path(settings)
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    tail = lines.pop()  # empty when the file ends in a newline
    found = [_check(number, line) for number, line in enumerate(lines, 1)]
    if tail:
        try:
            found.append(_check(len(lines) + 1, tail))
            with open(path, "ab") as out:  # a whole line without its newline: end it, or the next append joins it
                out.write(b"\n")
                out.flush()
                os.fsync(out.fileno())
        except LedgerCorrupt:
            logger.warning("purge ledger: torn last line dropped (%d bytes)", len(tail))
            os.truncate(path, len(raw) - len(tail))
    return found


def kept_fields(entry: dict, reason: str) -> dict:
    """What a purged id keeps from its record: its revision, dates and links (E7), and the record hashes unless the reason is erasure."""
    src = entry.get("live") or entry.get("tombstone") or {}
    keys = ("revision", "effective_date", "supersedes", "superseded_by", "valid_until")
    keys += () if reason == "erasure" else ("record_sha256", "content_sha256")
    return {key: src[key] for key in keys if src.get(key) not in (None, "", [])} | ({} if "revision" in src else {"revision": 0})


def purge_record(entry: dict, reason: str, **receipt) -> dict:
    stamp = (entry.get("tombstone") or {}).get("withdrawn_at")
    return {**receipt, "reason": reason, **kept_fields(entry, reason), **({"withdrawn_at": stamp} if stamp else {})}


def initial_stores(settings: Settings) -> dict:
    """Every store is hidden the moment the state says purged. Backups hold the text only while the operator keeps any."""
    return {**dict.fromkeys(("index", "text", "vectors", "derived", "cache"), "hidden"), "backups": "hidden" if settings.backup_retention_days else "erased"}


def purged_entry(record: dict, index_version: str, settings: Settings) -> dict:
    """The state entry of a purged id: a tombstone (so the id is counted, listed as withdrawn and named by nothing new) plus the purge."""
    record = {key: value for key, value in record.items() if key not in ("v", "id")}
    tombstone = {"withdrawn_at": record.get("withdrawn_at", record["purged_at"]), "withdrawn_index_version": index_version, "revision": record["revision"]}
    tombstone.update({key: record[key] for key in ("supersedes", "effective_date") if key in record})
    return {"tombstone": tombstone, "purged": {**record, "index_version": index_version, "stores": initial_stores(settings)}}


def replay(settings: Settings) -> int:
    """Makes the state hold every purge in the ledger, whatever copy of the state file this is. Returns how many it put back."""
    lines = list({line["id"]: line for line in read_all(settings)}.values())  # the last line of an id wins: a retry after a failed state write appends a second one
    with get_store(settings.index_dir).transaction() as draft:
        missing = [line for line in lines if (draft.documents.get(line["id"]) or {}).get("purged", {}).get("purge_id") != line["purge_id"]]
        if missing:
            draft.bump()
        for line in missing:
            draft.documents[line["id"]] = purged_entry(line, draft.index_version, settings)
    if missing:
        logger.warning("purge ledger: %d purge(s) put back into the state", len(missing))
    return len(missing)

"""What a PUT body means: validation, the record and its hash. Pure functions, no files and no index."""

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field

from citesearch.config import Settings
from citesearch.errors_http import HttpError

DOCUMENT_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,99}")
DOCUMENT_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,99}$"
LABEL = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$"
DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
TITLE_BLANK_PARAGRAPH = re.compile(r"# \S.*\n\n\S")
RELATED = "\n# Related\n\n"
BOM = chr(0xFEFF)
MAX_TAGS, MAX_TAG_CHARS, MAX_TEXT_FIELD = 32, 64, 256
BODY_SLACK = 16 * 1024  # the JSON around the text
JSON_ESCAPE = 6  # a control character in ASCII-escaped JSON is six bytes
HASHED = ("id", "text", "labels", "effective_date", "tags", "approved_by", "source", "supersedes", "keep_superseded")


class DocumentPut(BaseModel):
    """The PUT body. Unknown fields are ignored (B1)."""

    model_config = ConfigDict(extra="ignore", strict=True)

    revision: int = Field(default=1, ge=1)
    text: str
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    labels: list[str] = Field(min_length=1, max_length=32)
    effective_date: str
    supersedes: list[str] = Field(default=[], max_length=16)
    tags: list[str] = []
    approved_by: str | None = None
    source: str | None = None
    keep_superseded: bool = False


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    revision: int
    text: str
    content_sha256: str
    record_sha256: str
    labels: tuple[str, ...]
    effective_date: str
    tags: tuple[str, ...]
    supersedes: tuple[str, ...]
    approved_by: str
    source: str
    keep_superseded: bool = False


def max_ingest_body_bytes(settings: Settings) -> int:
    return JSON_ESCAPE * settings.max_document_bytes + BODY_SLACK


def allowed_labels(settings: Settings) -> frozenset[str] | None:
    """None when no allowlist is configured: any label may be written."""
    labels = frozenset(label.strip() for label in settings.ingest_labels.split(",") if label.strip())
    return labels or None


def record_sha256(fields: dict) -> str:
    """sha256 of the canonical JSON (sorted keys, no spaces, no ASCII escapes) of the hashed fields; an absent, null, empty-string or empty-list optional is left out, and so is keep_superseded when it is false (tested by identity: 0 is not false). Not revision, not content_sha256."""
    kept = {key: fields[key] for key in HASHED if fields.get(key) not in (None, "", []) and fields.get(key) is not False}
    return hashlib.sha256(json.dumps(kept, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _invalid(field: str) -> HttpError:
    return HttpError(422, "invalid", field=field)


def _clean(value: str) -> bool:
    """False for a lone surrogate, which cannot be written out."""
    try:
        value.encode()
    except UnicodeEncodeError:
        return False
    return True


def check_id(document_id: str) -> None:
    if not DOCUMENT_ID.fullmatch(document_id):
        raise _invalid("id")


def _check_text(text: str, max_bytes: int) -> bytes:
    if not _clean(text):
        raise _invalid("text")
    raw = text.encode()
    if len(raw) > max_bytes:
        raise HttpError(413, "too_large", field="text")
    if "\r" in text or text.startswith(BOM) or text.startswith("---") or RELATED in text or not TITLE_BLANK_PARAGRAPH.match(text):
        raise _invalid("text")
    return raw


def _check_date(stamp: str, today: date) -> None:
    try:
        if not _clean(stamp) or not DATE.fullmatch(stamp):
            raise ValueError
        day = date.fromisoformat(stamp)
    except ValueError:
        raise _invalid("effective_date") from None
    if day > today + timedelta(days=1):  # a day of slack for the host's clock zone
        raise _invalid("effective_date")


def _check_tags(tags: list[str]) -> None:
    if len(tags) > MAX_TAGS or not all(
        _clean(tag) and 0 < len(tag) <= MAX_TAG_CHARS and not any(c.isspace() or c == "," for c in tag) for tag in tags
    ):
        raise _invalid("tags")


def build_record(document_id: str, put: DocumentPut, settings: Settings, today: date | None = None) -> DocumentRecord:
    """The record a PUT describes, or HttpError 413, 422 or 403 with the field at fault."""
    check_id(document_id)
    raw = _check_text(put.text, settings.max_document_bytes)
    content_sha256 = hashlib.sha256(raw).hexdigest()
    if put.content_sha256 != content_sha256:
        raise HttpError(422, "sha_mismatch", field="content_sha256")
    _check_date(put.effective_date, today or datetime.now(UTC).date())
    supersedes = sorted(set(put.supersedes))
    if document_id in supersedes or not all(DOCUMENT_ID.fullmatch(each) for each in supersedes):
        raise _invalid("supersedes")
    if put.keep_superseded and not supersedes:
        raise _invalid("keep_superseded")
    _check_tags(put.tags)
    for field in ("approved_by", "source"):
        value = getattr(put, field) or ""
        if not _clean(value) or len(value) > MAX_TEXT_FIELD:
            raise _invalid(field)
    labels = sorted(set(put.labels))
    if not all(re.fullmatch(LABEL, label) for label in labels):
        raise _invalid("labels")
    if (allowed := allowed_labels(settings)) is not None and not set(labels) <= allowed:
        raise HttpError(403, "label_not_allowed", field="labels")
    fields = {
        "id": document_id, "text": put.text, "labels": labels, "effective_date": put.effective_date,
        "tags": sorted(set(put.tags)), "approved_by": put.approved_by, "source": put.source, "supersedes": supersedes,
        "keep_superseded": put.keep_superseded,
    }  # fmt: skip
    return DocumentRecord(
        id=document_id, revision=put.revision, text=put.text, content_sha256=content_sha256, record_sha256=record_sha256(fields),
        labels=tuple(labels), effective_date=put.effective_date, tags=tuple(fields["tags"]), supersedes=tuple(supersedes),
        approved_by=put.approved_by or "", source=put.source or "", keep_superseded=put.keep_superseded,
    )  # fmt: skip

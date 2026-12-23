"""Label-based visibility: a chunk is visible only if it has labels and the caller holds all of them."""

from collections.abc import Iterable, Mapping
from datetime import date

from langchain_core.documents import Document

AUDIENCE_LABELS = {"public": frozenset({"public"}), "verified": frozenset({"public", "verified"})}
DEFAULT_CALLER_LABELS = AUDIENCE_LABELS["public"]


def chunk_labels(doc: Document) -> frozenset[str]:
    return frozenset(label for label in str(doc.metadata.get("labels", "")).split("|") if label)


def visible(doc: Document, caller: frozenset[str], include_superseded: bool = False) -> bool:
    """Fails closed: a chunk with no labels is visible to nobody."""
    labels = chunk_labels(doc)
    if not labels or not labels <= caller:
        return False
    return include_superseded or not doc.metadata.get("superseded_by")


def published(doc: Document, live: Mapping[str, str] | None) -> bool:
    """A row of the document API shows only while its token is the live token of its id; rows of other writers always show. live is None when the index has no state file."""
    doc_id = doc.metadata.get("doc_id")
    return not doc_id or (live is not None and live.get(doc_id) == doc.metadata.get("doc_token"))


def _day(value: object) -> str | None:
    """A canonical YYYY-MM-DD string as it is, anything else None, so dates compare as text."""
    try:
        return value if isinstance(value, str) and date.fromisoformat(value).isoformat() == value else None
    except ValueError:
        return None


def in_force(effective_date: object, superseded_by: object, valid_until: object, as_of: str) -> bool:
    """E9: in force on as_of (a UTC date). No effective_date, or superseded without a known end, is never in force; an empty or inverted range never is either."""
    if (start := _day(effective_date)) is None or start > as_of:
        return False
    return not superseded_by or ((end := _day(valid_until)) is not None and as_of < end)


def servable(
    doc: Document,
    caller: frozenset[str] | None,
    live: Mapping[str, str] | None,
    retained: Mapping[str, dict] | None,
    include_superseded: bool = False,
    as_of: str | None = None,
) -> bool:
    """The one place that decides whether a row may be served. Rows of the document API (they carry doc_id) are judged by the state file: their own token must be live, and a retained edition shows only on request. Their row metadata is checked as well and may only hide. Other rows keep the row-metadata rule. With as_of the E9 range decides and include_superseded changes nothing (E11). caller None is the unscoped source listing: no label check, every edition."""
    if caller is not None and (not (labels := chunk_labels(doc)) or not labels <= caller):
        return False
    include_superseded = include_superseded or caller is None
    doc_id = doc.metadata.get("doc_id")
    if not doc_id:
        if as_of is not None:
            return in_force(doc.metadata.get("effective_date"), *edition_of(doc, None), as_of)
        return include_superseded or not doc.metadata.get("superseded_by")
    if live is None or live.get(doc_id) != doc.metadata.get("doc_token"):
        return False
    if as_of is not None:
        return in_force(doc.metadata.get("effective_date"), *edition_of(doc, retained), as_of)
    if include_superseded:
        return True
    return retained is not None and doc_id not in retained and not doc.metadata.get("superseded_by")


def hidden_ids(
    retained: Mapping[str, dict] | None, include_superseded: bool, as_of: str | None = None, effective: Mapping[str, str] | None = None
) -> frozenset[str]:
    """Document ids a search may leave out before ranking, so near-duplicate editions cannot fill its pool. With as_of: every live id of effective (id to effective_date) that servable would not return for that day."""
    if as_of is not None:
        return frozenset(i for i, start in (effective or {}).items() if not in_force(start, *edition_fields(retained, i), as_of))
    return frozenset() if include_superseded else frozenset(retained or ())


def edition_fields(retained: Mapping[str, dict] | None, doc_id: str) -> tuple[str | None, str | None]:
    edition = (retained or {}).get(doc_id) or {}
    return edition.get("superseded_by") or None, edition.get("valid_until") or None


def edition_of(doc: Document, retained: Mapping[str, dict] | None) -> tuple[str | None, str | None]:
    """superseded_by and valid_until to report for a served row: the state file's for an API document, the row's for the rest."""
    edition = (retained or {}).get(doc.metadata.get("doc_id")) or {}
    return edition.get("superseded_by") or doc.metadata.get("superseded_by") or None, edition.get("valid_until") or doc.metadata.get("valid_until") or None


def stamp(doc: Document, retained: Mapping[str, dict] | None) -> Document:
    """A copy whose metadata carries the state's edition fields; the cached original is never changed."""
    superseded_by, valid_until = edition_of(doc, retained)
    if not doc.metadata.get("doc_id") or not (superseded_by or valid_until):
        return doc
    return Document(page_content=doc.page_content, metadata={**doc.metadata, "superseded_by": superseded_by or "", "valid_until": valid_until or ""})


def caller_labels(labels: Iterable[str] | None, audience: str | None) -> frozenset[str]:
    """Explicit labels win; the legacy audience maps at the edge and an unknown one sees nothing."""
    if labels is not None:
        return frozenset(label.strip() for label in labels if label.strip())
    if audience is None:
        return DEFAULT_CALLER_LABELS
    return AUDIENCE_LABELS.get(audience, frozenset())

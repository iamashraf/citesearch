"""Label-based visibility: a chunk is visible only if it has labels and the caller holds all of them."""

from collections.abc import Iterable, Mapping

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


def servable(
    doc: Document,
    caller: frozenset[str] | None,
    live: Mapping[str, str] | None,
    retained: Mapping[str, dict] | None,
    include_superseded: bool = False,
) -> bool:
    """The one place that decides whether a row may be served. Rows of the document API (they carry doc_id) are judged by the state file: their own token must be live, and a retained edition shows only on request. Their row metadata is checked as well and may only hide. Other rows keep the row-metadata rule. caller None is the unscoped source listing: no label check, every edition."""
    if caller is not None and (not (labels := chunk_labels(doc)) or not labels <= caller):
        return False
    include_superseded = include_superseded or caller is None
    doc_id = doc.metadata.get("doc_id")
    if not doc_id:
        return include_superseded or not doc.metadata.get("superseded_by")
    if live is None or live.get(doc_id) != doc.metadata.get("doc_token"):
        return False
    if include_superseded:
        return True
    return retained is not None and doc_id not in retained and not doc.metadata.get("superseded_by")


def hidden_ids(retained: Mapping[str, dict] | None, include_superseded: bool) -> frozenset[str]:
    """Document ids a search may leave out before ranking, so near-duplicate editions cannot fill its pool."""
    return frozenset() if include_superseded else frozenset(retained or ())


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

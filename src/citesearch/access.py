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


def caller_labels(labels: Iterable[str] | None, audience: str | None) -> frozenset[str]:
    """Explicit labels win; the legacy audience maps at the edge and an unknown one sees nothing."""
    if labels is not None:
        return frozenset(label.strip() for label in labels if label.strip())
    if audience is None:
        return DEFAULT_CALLER_LABELS
    return AUDIENCE_LABELS.get(audience, frozenset())

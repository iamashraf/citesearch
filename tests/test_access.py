import pytest
from langchain_core.documents import Document

from citesearch.access import caller_labels, chunk_labels, visible


def _d(labels="", superseded_by=""):
    return Document(page_content="x", metadata={"labels": labels, "superseded_by": superseded_by})


def test_chunk_labels_splits_and_ignores_blanks():
    assert chunk_labels(_d("a|b")) == {"a", "b"}
    assert chunk_labels(_d("")) == frozenset()
    assert chunk_labels(Document(page_content="x", metadata={})) == frozenset()


@pytest.mark.parametrize(
    "doc_labels,caller,expected",
    [
        ("public", {"public"}, True),
        ("public|verified", {"public"}, False),
        ("public|verified", {"public", "verified"}, True),
        ("verified", {"public"}, False),
        ("", {"public", "verified"}, False),
        ("weird", {"public", "verified"}, False),
        ("public", set(), False),
    ],
)
def test_visible_requires_nonempty_labels_all_in_caller_set(doc_labels, caller, expected):
    assert visible(_d(doc_labels), frozenset(caller)) is expected


def test_superseded_hidden_unless_included():
    doc = _d("public", superseded_by="new.md")
    assert visible(doc, frozenset({"public"})) is False
    assert visible(doc, frozenset({"public"}), include_superseded=True) is True


def test_caller_labels_defaults_to_public():
    assert caller_labels(None, None) == {"public"}


def test_caller_labels_prefers_explicit_labels():
    assert caller_labels(["hr", " eu "], "verified") == {"hr", "eu"}


def test_caller_labels_audience_edge_mapping():
    assert caller_labels(None, "public") == {"public"}
    assert caller_labels(None, "verified") == {"public", "verified"}
    assert caller_labels(None, "admin") == frozenset()

"""as_of at the visibility rule (E9 to E12): one function decides, and it fails closed."""

import pytest
from langchain_core.documents import Document

from citesearch.access import hidden_ids, in_force, servable

PUBLIC = frozenset({"public"})
API = {"doc_id": "a", "doc_token": "t"}
LIVE = {"a": "t"}


def row(**meta) -> Document:
    return Document(page_content="x", metadata={"labels": "public", **meta})


@pytest.mark.parametrize(
    "effective, superseded_by, valid_until, as_of, expected",
    [
        ("2025-01-01", None, None, "2025-01-01", True),  # effective_date <= d, inclusive
        ("2025-01-01", None, None, "2024-12-31", False),
        ("2025-01-01", None, None, "2099-01-01", True),  # after today is a normal answer
        ("2025-01-01", "b", "2026-01-01", "2025-12-31", True),
        ("2025-01-01", "b", "2026-01-01", "2026-01-01", False),  # end exclusive
        ("2025-01-01", "b", None, "2025-06-01", False),  # end unknown: fail closed
        ("2025-01-01", "b", "", "2025-06-01", False),
        (None, None, None, "2025-06-01", False),
        ("", None, None, "2025-06-01", False),
        ("garbage", None, None, "2025-06-01", False),
        ("2025-01-01", "b", "garbage", "2025-06-01", False),
        ("2026-01-01", "b", "2026-01-01", "2026-01-01", False),  # empty range (D2, E-26)
        ("2026-06-01", "b", "2026-01-01", "2026-03-01", False),  # inverted range
        ("2026-06-01", "b", "2026-01-01", "2026-06-01", False),
        ("20250101", None, None, "2025-06-01", False),  # a stored date that is not canonical is never in force, not compared as text
        ("20250101", None, None, "2026-01-01", False),
        ("2025-W01-3", None, None, "2025-06-01", False),
        ("2025-W01-3", None, None, "2026-01-01", False),
        ("2025-01-01T00:00", None, None, "2025-06-01", False),
        ("2025-01-01", "b", "20260101", "2025-06-01", False),
        ("2025-01-01", "b", "2026-01-01T00:00", "2025-06-01", False),
    ],
)
def test_in_force_is_the_e9_rule(effective, superseded_by, valid_until, as_of, expected):
    assert in_force(effective, superseded_by, valid_until, as_of) is expected


def test_an_api_row_takes_its_edition_fields_from_the_state_not_the_row():  # E-06 to E-08
    old = row(**API, effective_date="2025-01-01", superseded_by="")
    state = {"a": {"superseded_by": "b", "valid_until": "2026-01-01"}}

    assert servable(old, PUBLIC, LIVE, state, as_of="2025-06-01") is True
    assert servable(old, PUBLIC, LIVE, state, as_of="2026-01-01") is False
    assert servable(old, PUBLIC, LIVE, state, as_of="2024-12-31") is False


def test_a_current_api_row_is_in_force_from_its_effective_date():
    new = row(**API, effective_date="2026-01-01", superseded_by="")

    assert servable(new, PUBLIC, LIVE, {}, as_of="2026-01-01") is True
    assert servable(new, PUBLIC, LIVE, {}, as_of="2025-12-31") is False


def test_include_superseded_changes_nothing_when_as_of_is_present():  # E11, E-10
    old = row(**API, effective_date="2025-01-01")
    state = {"a": {"superseded_by": "b", "valid_until": "2026-01-01"}}

    for flag in (False, True):
        assert servable(old, PUBLIC, LIVE, state, flag, as_of="2025-06-01") is True
        assert servable(old, PUBLIC, LIVE, state, flag, as_of="2026-06-01") is False


def test_labels_and_the_live_token_come_before_as_of():  # E12
    new = row(**API, effective_date="2025-01-01")

    assert servable(new, frozenset({"other"}), LIVE, {}, as_of="2025-06-01") is False
    assert servable(new, PUBLIC, {"a": "other"}, {}, as_of="2025-06-01") is False
    assert servable(new, PUBLIC, None, None, as_of="2025-06-01") is False
    assert servable(row(effective_date="2025-01-01", **{"labels": ""}), PUBLIC, None, None, as_of="2025-06-01") is False


def test_a_row_that_says_superseded_cannot_be_shown_by_a_current_state():
    liar = row(**API, effective_date="2025-01-01", superseded_by="b")

    assert servable(liar, PUBLIC, LIVE, {}, as_of="2025-06-01") is False


def test_a_folder_row_is_judged_by_its_own_metadata():  # E-38, E-59 provider half
    folder = row(effective_date="2025-03-01", superseded_by="new.md")
    with_end = row(effective_date="2025-03-01", superseded_by="new.md", valid_until="2026-01-01")

    assert servable(folder, PUBLIC, None, None, True, as_of="2025-06-01") is False
    assert servable(folder, PUBLIC, None, None, True) is True  # include_superseded still returns it
    assert servable(with_end, PUBLIC, None, None, as_of="2025-06-01") is True
    assert servable(row(effective_date="2025-03-01"), PUBLIC, None, None, as_of="2025-06-01") is True
    assert servable(row(), PUBLIC, None, None, as_of="2025-06-01") is False  # no effective_date


def test_an_empty_range_never_returns_for_as_of_but_still_for_include_superseded():  # D2
    gone = row(**API, effective_date="2026-01-01")
    state = {"a": {"superseded_by": "b", "valid_until": "2026-01-01"}}

    assert servable(gone, PUBLIC, LIVE, state, as_of="2026-01-01") is False
    assert servable(gone, PUBLIC, LIVE, state, True) is True


def test_hidden_ids_names_what_as_of_cannot_return_before_ranking():
    retained = {"old": {"superseded_by": "new", "valid_until": "2026-01-01"}, "dangling": {"superseded_by": "x", "valid_until": None}}
    dates = {"old": "2025-01-01", "new": "2026-01-01", "future": "2027-01-01", "dangling": "2025-01-01", "undated": ""}

    assert hidden_ids(retained, False, "2025-06-01", dates) == {"new", "future", "dangling", "undated"}
    assert hidden_ids(retained, True, "2025-06-01", dates) == {"new", "future", "dangling", "undated"}  # E11
    assert hidden_ids(retained, False, "2026-06-01", dates) == {"old", "future", "dangling", "undated"}
    assert hidden_ids(retained, True, None, dates) == frozenset()
    assert hidden_ids(retained, False, None, dates) == {"old", "dangling"}

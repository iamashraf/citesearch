"""as_of over HTTP (contract v0.4, E9 to E12): editions are built with real PUTs and commits, never hand-made state."""

from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from citesearch.app import create_app
from tests.test_documents_routes import GROUND, caps, client, commit, embedder, settings  # noqa: F401
from tests.test_documents_retain_routes import NEW, OLD, edition, ground, retained  # noqa: F401

THIRD = "# Fees\n\nThe third edition fee is 30 pounds.\n"
TODAY = datetime.now(UTC).date()  # E19: UTC calendar dates


def seen(client, **extra) -> list[str]:
    return [item["document_id"] for item in ground(client, **extra).json()["evidence"]]


def put_live(client, settings, document_id, text, **extra):
    assert edition(client, document_id, text, **extra).status_code == 202
    commit(settings)


def test_capabilities_declare_as_of(settings):
    assert caps(settings)["supports"]["as_of"] is True


def test_as_of_returns_the_edition_in_force_on_that_day(client, retained):  # E-06, E-07, E-08
    assert seen(client, as_of="2025-01-01") == ["fees-2025"]
    assert seen(client, as_of="2025-12-31") == ["fees-2025"]
    assert seen(client, as_of="2026-01-01") == ["fees-2026"]  # end exclusive: the day of the successor is the successor's


def test_as_of_before_the_first_edition_is_an_empty_answer_not_an_error(client, retained):  # E-09
    reply = ground(client, as_of="2024-12-31")

    assert reply.status_code == 200
    assert (reply.json()["status"], reply.json()["evidence"]) == ("none", [])


def test_as_of_after_today_is_a_normal_answer(client, retained):
    assert seen(client, as_of="2099-12-31") == ["fees-2026"]


def test_include_superseded_changes_nothing_with_as_of(client, retained):  # E-10, E11
    assert seen(client, as_of="2025-06-01", include_superseded=True) == ["fees-2025"]
    assert seen(client, as_of="2026-06-01", include_superseded=True) == ["fees-2026"]
    assert seen(client, as_of="2026-06-01", include_superseded=False) == ["fees-2026"]


def test_a_three_edition_chain_answers_each_day(client, settings, retained):  # E-15
    put_live(client, settings, "fees-2027", THIRD, effective_date="2026-12-01", supersedes=["fees-2026"], keep_superseded=True)

    assert seen(client) == ["fees-2027"]
    assert seen(client, as_of="2026-06-01") == ["fees-2026"]
    assert seen(client, as_of="2026-12-01") == ["fees-2027"]
    assert sorted(seen(client, include_superseded=True)) == ["fees-2025", "fees-2026", "fees-2027"]


def test_a_withdrawn_successor_leaves_the_old_edition_for_its_own_days_only(client, retained):  # E-22
    assert client.delete("/v1/documents/fees-2026").json()["state"] == "withdrawn"

    assert seen(client) == []
    assert seen(client, as_of="2025-06-01") == ["fees-2025"]
    assert seen(client, as_of="2026-06-01") == []


def test_a_withdrawn_edition_is_never_reached_by_as_of(client, retained):  # E12, E-21
    assert client.delete("/v1/documents/fees-2025").json()["state"] == "withdrawn"

    assert seen(client, as_of="2025-06-01") == []
    assert seen(client, as_of="2025-06-01", include_superseded=True) == []


def test_an_unrouted_edition_is_never_reached_by_as_of(client, retained):  # E12
    assert client.delete("/v1/documents/fees-2025?reason=unrouted").json()["state"] == "unrouted"

    assert seen(client, as_of="2025-06-01") == []
    assert seen(client, as_of="2025-06-01", include_superseded=True) == []


def test_the_edition_with_an_empty_range_is_never_returned_for_as_of(client, settings):  # E-26, D2
    put_live(client, settings, "fees-2025", OLD, effective_date=TODAY.isoformat())
    put_live(client, settings, "fees-2026", NEW, effective_date=TODAY.isoformat(), supersedes=["fees-2025"], keep_superseded=True)

    assert seen(client, as_of=TODAY.isoformat()) == ["fees-2026"]
    assert sorted(seen(client, include_superseded=True)) == ["fees-2025", "fees-2026"]


def test_a_successor_dated_tomorrow_leaves_today_to_the_old_edition(client, settings):  # E-27
    put_live(client, settings, "fees-2025", OLD, effective_date=(TODAY - timedelta(days=30)).isoformat())
    put_live(client, settings, "fees-2026", NEW, effective_date=(TODAY + timedelta(days=1)).isoformat(), supersedes=["fees-2025"], keep_superseded=True)

    assert seen(client) == ["fees-2026"]
    assert seen(client, as_of=TODAY.isoformat()) == ["fees-2025"]
    assert seen(client, as_of=(TODAY + timedelta(days=1)).isoformat()) == ["fees-2026"]


def test_a_merge_answers_both_sources_before_and_the_merge_once_after(client, settings):  # E-46
    put_live(client, settings, "fees-a1", OLD, effective_date="2025-01-01")
    put_live(client, settings, "fees-a2", THIRD, effective_date="2025-01-01")
    put_live(client, settings, "fees-b", NEW, effective_date="2026-01-01", supersedes=["fees-a1", "fees-a2"], keep_superseded=True)

    assert sorted(seen(client, as_of="2025-06-01")) == ["fees-a1", "fees-a2"]
    assert seen(client, as_of="2026-06-01") == ["fees-b"]


def test_as_of_answers_the_same_after_a_restart(client, settings, retained):  # E-45
    from citesearch.bm25_index import _bm25_cache
    from citesearch.index_state import _store_for

    before = {day: seen(client, as_of=day) for day in ("2024-12-31", "2025-06-01", "2026-06-01")}
    _store_for.cache_clear()
    _bm25_cache.clear()
    fresh = TestClient(create_app(settings), headers={"Authorization": f"Bearer {GROUND}"})

    assert {day: seen(fresh, as_of=day) for day in before} == before == {"2024-12-31": [], "2025-06-01": ["fees-2025"], "2026-06-01": ["fees-2026"]}

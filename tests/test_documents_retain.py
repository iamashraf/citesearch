"""Contract v0.4 retain: one PUT with keep_superseded keeps the old editions (cases E-xx are the amendment's ids)."""

import logging

import pytest

from citesearch.documents_store import DocumentStore
from citesearch.errors_http import HttpError
from citesearch.index import get_index_version
from citesearch.index_state import StateStore
from citesearch.retrieve import retrieve
from tests.test_documents_commit import clock, committer, embedder, record, rows, settings, state, store  # noqa: F401

TA, TA2, TB, TC = (f"# Fees\n\nThe {w} edition fee is {n} pounds.\n" for w, n in (("first", 12), ("second", 13), ("third", 20), ("fourth", 25)))
A, B, C = "fees-a", "fees-b", "fees-c"


def put(document_id, text, revision=1, effective_date="2026-01-01", **extra):
    return record(document_id, revision, text, effective_date=effective_date, **extra)


def land(store, committer, rec):
    store.accept(rec)
    return committer.commit_next()


def retain(supersedes, text=TB, document_id=B, **extra):
    return put(document_id, text, supersedes=supersedes, keep_superseded=True, **extra)


def refused(store, rec):
    with pytest.raises(HttpError) as caught:
        store.accept(rec)
    return caught.value.status, caught.value.error, caught.value.field


def live(state, document_id):
    return state.snapshot().documents[document_id]["live"]


@pytest.fixture
def a_live(store, committer):
    land(store, committer, put(A, TA, effective_date="2025-01-01"))


@pytest.fixture
def b_retains_a(a_live, store, committer):
    assert land(store, committer, retain([A])).outcome == "committed"


def seen(settings, include_superseded=False, query="edition fee pounds"):
    return {c.metadata["doc_id"] for c in retrieve(query, settings.model_copy(update={"rerank_enabled": False}), k=10, include_superseded=include_superseded)}


def test_the_tombstone_path_is_unchanged_without_keep_superseded(a_live, store, committer, state):  # E-01
    land(store, committer, put(B, TB, supersedes=[A]))

    assert store.get(A)["state"] == "withdrawn"
    assert "superseded_by" not in store.get(A)
    assert refused(store, put(A, TA, effective_date="2025-01-01")) == (409, "withdrawn", None)


def test_a_false_keep_superseded_is_the_tombstone_path(a_live, store, committer):
    land(store, committer, put(B, TB, supersedes=[A], keep_superseded=False))

    assert store.get(A)["state"] == "withdrawn"


def test_a_retain_put_keeps_the_target_whole_and_marks_it_in_one_swap(a_live, store, committer, state, settings):  # E-03, E-11
    before, kept = state.snapshot(), live(state, A)

    land(store, committer, retain([A]))

    after = state.snapshot()
    assert after.generation == before.generation + 1
    now = live(state, A)
    assert (now["superseded_by"], now["valid_until"]) == (B, "2026-01-01")
    assert now["superseded_index_version"] == after.index_version == live(state, B)["applied_index_version"]
    for key in ("token", "revision", "record_sha256", "labels", "content_sha256", "tags", "effective_date"):
        assert now[key] == kept[key]
    assert rows(settings, A) and set(rows(settings, A).values()) == {kept["token"]}
    view = store.get(A)
    assert (view["state"], view["superseded_by"], view["valid_until"]) == ("indexed", B, "2026-01-01")
    assert "superseded_by" not in store.get(B)


def test_a_default_search_after_the_swap_never_returns_the_retained_edition(b_retains_a, settings):  # E-04
    assert seen(settings) == {B}
    assert seen(settings, include_superseded=True) == {A, B}


def test_a_repeat_of_either_put_is_a_no_op_and_a_new_revision_of_the_target_is_409(b_retains_a, store, state):  # E-12, E-13, E-14
    version = state.snapshot().index_version

    assert store.accept(retain([A])).status == 200
    again = store.accept(put(A, TA, effective_date="2025-01-01"))
    assert (again.status, again.created) == (200, False)
    assert state.snapshot().index_version == version
    assert refused(store, put(A, TA2, 2, effective_date="2025-01-01")) == (409, "superseded", None)
    assert refused(store, put(A, TA2, 1, effective_date="2025-01-01")) == (409, "superseded", None)


def test_chains_and_forks(b_retains_a, store, committer, state):  # E-15, E-16, E-17, E-40
    land(store, committer, retain([B], TC, C, effective_date="2026-02-01"))
    assert (live(state, B)["superseded_by"], live(state, B)["valid_until"]) == (C, "2026-02-01")
    assert live(state, A)["superseded_by"] == B

    assert refused(store, retain([A], TA2, "fees-d")) == (409, "superseded", "supersedes")  # a fork
    assert refused(store, put(A, TA, supersedes=[B], keep_superseded=True, effective_date="2025-01-01")) == (409, "superseded", None)
    with pytest.raises(HttpError) as own:
        put(B, TB, 2, supersedes=[B], keep_superseded=True)
    assert (own.value.status, own.value.error, own.value.field) == (422, "invalid", "supersedes")


def test_a_flattened_chain_leaves_the_middle_link_alone(b_retains_a, store, committer, state):  # E-40
    land(store, committer, retain([A, B], TC, C, effective_date="2026-02-01"))

    assert live(state, A)["superseded_by"] == B
    assert live(state, B)["superseded_by"] == C


def test_a_merge_retains_every_target(store, committer, state):  # E-46
    land(store, committer, put("fees-a1", TA, effective_date="2025-01-01"))
    land(store, committer, put("fees-a2", TA2, effective_date="2025-01-01"))

    land(store, committer, retain(["fees-a1", "fees-a2"]))

    assert {live(state, name)["superseded_by"] for name in ("fees-a1", "fees-a2")} == {B}


def test_an_unknown_target_is_422_for_retain_and_a_tombstone_for_v03(store, committer, state):  # E-18, E-19
    assert refused(store, retain(["nobody"])) == (422, "invalid", "supersedes")
    land(store, committer, put(B, TB, supersedes=["nobody"]))
    assert store.get("nobody")["state"] == "withdrawn"


def test_a_withdrawn_target_stays_withdrawn_and_is_logged(a_live, store, committer, state, caplog):  # E-20
    store.withdraw(A, "withdrawn")
    with caplog.at_level(logging.INFO):
        land(store, committer, retain([A]))

    assert store.get(A)["state"] == "withdrawn"
    assert "retain_target_withdrawn=1" in caplog.text


def test_a_retain_put_may_not_narrow_the_audience(store, committer, state):  # E-24a, E-24b, E-52, (i)
    land(store, committer, put(A, TA, effective_date="2025-01-01", labels=["public", "verified"]))
    assert refused(store, retain([A], labels=["public", "verified", "partner"])) == (422, "invalid", "labels")
    assert "superseded_by" not in live(state, A)
    land(store, committer, retain([A], labels=["public"]))
    assert live(state, A)["superseded_by"] == B
    assert refused(store, retain([A], TB + "\nMore.\n", revision=2, labels=["public", "partner"])) == (422, "invalid", "labels")
    assert state.snapshot().documents[B]["live"]["revision"] == 1


def test_later_revisions_of_a_retain_record(b_retains_a, store, committer, state):  # E-25, E-25b, E-39, E-54
    assert refused(store, put(B, TB, 2, supersedes=[A])) == (422, "invalid", "keep_superseded")  # E-39 row 1
    assert refused(store, put(B, TB, 2, supersedes=[])) == (422, "invalid", "keep_superseded")  # E-54
    assert refused(store, put(B, TB, 2, effective_date="2026-02-01", supersedes=[A], keep_superseded=True)) == (422, "invalid", "effective_date")
    assert refused(store, put(B, TB, 2, supersedes=["fees-x"], keep_superseded=True)) == (422, "invalid", "supersedes")  # drops A, adds an unknown
    assert refused(store, put(B, TB, 2, effective_date="2026-02-01", supersedes=["fees-x"], keep_superseded=True)) == (422, "invalid", "supersedes")  # supersedes before effective_date
    before = dict(live(state, A))

    land(store, committer, retain([A], TB + "\nMore.\n", revision=2))  # E-25c

    assert live(state, B)["revision"] == 2
    assert live(state, A) == before


def test_a_later_revision_that_drops_one_of_two_targets_is_422(store, committer):  # E-25a
    land(store, committer, put("fees-a1", TA, effective_date="2025-01-01"))
    land(store, committer, put("fees-a2", TA2, effective_date="2025-01-01"))
    land(store, committer, retain(["fees-a1", "fees-a2"]))

    assert refused(store, retain(["fees-a1"], revision=2)) == (422, "invalid", "supersedes")


def test_a_retained_edition_counts_toward_max_documents(a_live, settings, state, committer, clock):  # E-28
    capped = DocumentStore(settings.model_copy(update={"max_documents": 2}), state, clock)
    land(capped, committer, retain([A]))

    assert refused(capped, put("fees-z", TC)) == (413, "too_large", "documents")


def test_a_tombstone_put_cannot_erase_a_retained_edition(b_retains_a, store):  # E-36
    assert refused(store, put("fees-d", TC, supersedes=[A])) == (409, "superseded", "supersedes")


def test_list_and_get_show_the_edition_fields(b_retains_a, store):  # E-35
    views, _ = store.list(None, None, None, 10)

    assert {view["id"]: view.get("superseded_by") for view in views} == {A: B, B: None}
    assert {view["id"]: view["state"] for view in views} == {A: "indexed", B: "indexed"}


def test_the_swap_survives_a_restart(b_retains_a, settings, state):  # E-45
    fresh = StateStore(settings.index_dir)
    fresh.snapshot()

    assert fresh.snapshot().retained == {A: {"superseded_by": B, "valid_until": "2026-01-01"}}
    assert live(fresh, A)["superseded_index_version"] == live(state, B)["applied_index_version"]
    assert get_index_version(settings) == fresh.snapshot().index_version


def test_the_startup_sweep_keeps_the_rows_and_text_of_a_retained_edition(b_retains_a, settings, state):
    from citesearch.documents_sweep import sweep
    from citesearch.documents_texts import text_path

    sweep(settings, state)

    assert rows(settings, A)
    assert text_path(settings.index_dir, A, live(state, A)["token"]).exists()


def test_async_a_target_with_only_a_pending_revision_fails_the_retain_put(a_live, store, committer, state):  # E-31
    store.accept(put("fees-p", TA2, effective_date="2025-01-01"))
    store.accept(retain(["fees-p"]))
    with state.transaction() as draft:
        draft.documents["fees-p"]["pending"]["next_attempt_at"] = 4e9
        draft.mark()

    assert committer.commit_next().outcome == "failed"

    view = store.get(B)
    assert (view["state"], view["error"]) == ("failed", {"code": "invalid", "field": "supersedes"})


def test_async_a_pending_newer_revision_of_the_target_fails_and_the_live_one_is_kept(a_live, store, committer, state, settings):  # E-37, (3)
    store.accept(put(A, TA2, 2, effective_date="2025-01-01"))
    store.accept(retain([A]))
    with state.transaction() as draft:
        draft.documents[A]["pending"]["next_attempt_at"] = 4e9
        draft.mark()

    assert committer.commit_next().outcome == "committed"

    entry = state.snapshot().documents[A]
    assert "pending" not in entry and entry["live"]["revision"] == 1 and entry["live"]["superseded_by"] == B
    assert entry["failed"]["error"] == {"code": "superseded"}
    assert committer.commit_next() is None  # nothing left that could bring revision 2 back
    assert seen(settings) == {B}
    view = store.get(A)
    assert view["state"] == "failed" and view["superseded_by"] == B and view["valid_until"] == "2026-01-01"


def test_a_pending_revision_never_commits_over_an_edition_that_was_superseded(a_live, store, committer, state):  # (3)
    store.accept(put(A, TA2, 2, effective_date="2025-01-01"))
    with state.transaction() as draft:  # a swap that did not clear the pending record
        draft.documents[A]["live"].update(superseded_by=B, valid_until="2026-01-01")
        draft.mark()

    assert committer.commit_next().outcome == "failed"

    assert live(state, A)["revision"] == 1 and store.get(A)["error"] == {"code": "superseded"}


def test_a_tombstone_commit_cannot_erase_an_edition_retained_after_it_was_accepted(a_live, store, committer, state):  # E5 at commit
    store.accept(put("fees-d", TC, supersedes=[A]))
    with state.transaction() as draft:
        draft.documents[A]["live"].update(superseded_by=B, valid_until="2026-01-01")
        draft.mark()

    assert committer.commit_next().outcome == "failed"

    assert "live" in state.snapshot().documents[A] and store.get("fees-d")["error"] == {"code": "superseded", "field": "supersedes"}


def test_a_target_superseded_by_another_id_before_the_commit_fails_the_put(a_live, store, committer, state):  # E4 at commit
    store.accept(retain([A]))
    with state.transaction() as draft:
        draft.documents[A]["live"].update(superseded_by="fees-x", valid_until="2026-01-01")
        draft.mark()

    assert committer.commit_next().outcome == "failed"
    assert store.get(B)["error"] == {"code": "superseded", "field": "supersedes"}


def test_a_target_unrouted_between_accept_and_commit_fails_the_retain_put(a_live, store, committer, state):  # E8, M2
    store.accept(retain([A]))
    store.withdraw(A, "unrouted")

    assert committer.commit_next().outcome == "failed"

    assert store.get(B)["error"] == {"code": "invalid", "field": "supersedes"}
    assert "live" not in state.snapshot().documents[B]


def test_before_the_retain_put_is_indexed_ground_serves_the_old_edition_and_after_it_only_the_new_one(a_live, store, committer, settings):  # E-30
    assert store.accept(retain([A])).status == 202
    assert seen(settings) == {A}

    assert committer.commit_next().outcome == "committed"

    assert seen(settings) == {B}
    assert seen(settings, include_superseded=True) == {A, B}


def test_an_exact_repeat_of_the_retain_put_at_the_document_cap_is_a_no_op(b_retains_a, store, state, settings):  # E-48
    with state.transaction() as draft:
        for n in range(settings.max_documents - 2):
            draft.documents[f"filler-{n}"] = {"live": {"revision": 1, "labels": ["public"], "token": f"t{n}"}}
        draft.mark()
    assert refused(store, put("fees-new", TC)) == (413, "too_large", "documents")

    again = store.accept(retain([A]))

    assert (again.status, again.created) == (200, False)

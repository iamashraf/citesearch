"""Unrouting, withdrawing and restoring around retained editions (E17 and its neighbours), and the purge: DELETE of a retained edition erases it."""

import json
from datetime import timedelta

import pytest

from citesearch import bm25_index
from citesearch.documents_sweep import sweep
from citesearch.documents_texts import text_dir
from citesearch.index import load_index
from citesearch.retrieve import retrieve
from tests.test_documents_commit import clock, committer, embedder, record, rows, settings, state, store  # noqa: F401
from tests.test_documents_retain import A, B, C, TA, TA2, TB, TC, a_live, b_retains_a, land, live, put, refused, retain, seen  # noqa: F401


def unroute_a(store, committer):
    store.withdraw(A, "unrouted")
    committer.clean(A)


def restore_a(store, committer, **extra):
    return land(store, committer, put(A, TA, effective_date="2025-01-01", **extra))


def test_delete_of_the_target_withdraws_it_for_good(b_retains_a, store, committer, settings):  # E-21
    store.withdraw(A, "withdrawn")
    committer.clean(A)

    assert seen(settings, include_superseded=True) == {B}
    assert refused(store, put(A, TA, effective_date="2025-01-01")) == (409, "withdrawn", None)


def test_the_purge_erases_the_text_from_state_rows_keyword_index_and_disk(b_retains_a, store, committer, settings, state):
    token = live(state, A)["token"]
    assert seen(settings, include_superseded=True) == {A, B}  # warms the keyword index with the text of A

    version = state.snapshot().index_version
    store.withdraw(A, "withdrawn")
    assert state.snapshot().index_version != version
    assert seen(settings, include_superseded=True) == {B}  # hidden at once, before the rows are cleaned
    committer.clean(A)

    assert load_index(settings).get(where={"doc_id": A})["ids"] == []
    assert not any("first edition" in chunk.page_content for chunk in bm25_index.get_bm25_index(settings)[1])
    assert not list(text_dir(settings.index_dir).glob(f"{A}.*"))
    assert "first edition" not in (settings.index_dir / "documents" / "state.json").read_text()
    assert token not in json.dumps(dict(state.snapshot().documents))


def test_a_purged_edition_is_not_found_after_a_restart(b_retains_a, store, committer, settings):
    store.withdraw(A, "withdrawn")  # the process dies before the row clean-up

    from citesearch import index

    with index._index_cache_lock:
        index._index_cache.clear()
    bm25_index.drop_cache()
    sweep(settings, committer._state)  # what the next start does

    assert load_index(settings).get(where={"doc_id": A})["ids"] == []
    for include_superseded in (False, True):
        assert seen(settings, include_superseded) == {B}
        assert seen(settings, include_superseded, query="first edition fee") == {B}


def test_the_successor_withdrawn_leaves_the_old_edition_retained(b_retains_a, store, committer, state, settings):  # E-22
    store.withdraw(B, "withdrawn")

    view = store.get(A)
    assert (view["superseded_by"], view["valid_until"]) == (B, "2026-01-01")
    assert seen(settings) == set()
    assert seen(settings, include_superseded=True) == {A}
    assert store.get(B)["supersedes"] == [A] and store.get(B)["effective_date"] == "2026-01-01"  # the tombstone keeps what it named


def test_the_naming_index_is_built_once_per_snapshot_and_correct_at_max_documents(settings, state, store):
    with state.transaction() as draft:
        for n in range(1000):  # max_documents: a thousand retain records, each naming one absent id
            draft.documents[f"rec-{n}"] = {"live": {"keep_superseded": True, "supersedes": [f"gone-{n}"], "effective_date": "2026-01-01", "labels": ["public"], "token": f"t{n}", "revision": 1}}
        draft.mark()
    snapshot = state.snapshot()

    assert snapshot.naming is state.snapshot().naming  # not rebuilt per call
    assert len(snapshot.naming) == 1000 and snapshot.naming["gone-7"] == {"rec-7"}
    assert refused(store, put("fees-d", TC, supersedes=["gone-999"])) == (409, "superseded", "supersedes")  # E5 against the last record
    assert refused(store, put("gone-500", TA, effective_date="2025-01-01", supersedes=[B])) == (422, "invalid", "supersedes")  # E17 restore that names something


def test_a_v03_tombstone_gains_no_fields(a_live, store, state):
    store.withdraw(A, "withdrawn")

    assert set(state.snapshot().documents[A]["tombstone"]) == {"withdrawn_at", "withdrawn_index_version", "revision"}


def test_unrouting_and_putting_back_restores_a_retained_edition_never_current(b_retains_a, store, committer, state, settings):  # E-23
    unroute_a(store, committer)
    assert A not in state.snapshot().documents

    assert restore_a(store, committer).outcome == "committed"

    kept = live(state, A)
    assert (kept["superseded_by"], kept["valid_until"], kept["superseded_index_version"]) == (B, "2026-01-01", state.snapshot().index_version)
    assert seen(settings) == {B} and seen(settings, include_superseded=True) == {A, B}


def test_a_restore_is_not_served_while_it_is_pending(b_retains_a, store, committer, settings):
    unroute_a(store, committer)
    store.accept(put(A, TA, effective_date="2025-01-01"))

    assert seen(settings, include_superseded=True) == {B}
    assert store.get(A)["state"] == "pending"


def test_a_restore_after_the_successor_was_withdrawn_is_still_retained(b_retains_a, store, committer, state, settings):  # E-49
    store.withdraw(B, "withdrawn")
    unroute_a(store, committer)

    restore_a(store, committer)

    assert live(state, A)["superseded_by"] == B and live(state, A)["valid_until"] == "2026-01-01"
    assert seen(settings) == set()


def test_a_restore_with_labels_the_successor_cannot_cover_is_422(store, committer, state):  # E-50
    land(store, committer, put(A, TA, effective_date="2025-01-01", labels=["public", "verified"]))
    land(store, committer, retain([A], labels=["public"]))
    unroute_a(store, committer)

    assert refused(store, put(A, TA, effective_date="2025-01-01", labels=["verified"])) == (422, "invalid", "labels")
    assert A not in state.snapshot().documents


def test_a_rev2_of_the_successor_after_the_target_was_unrouted_is_accepted(b_retains_a, store, committer, state):  # E-51
    unroute_a(store, committer)

    assert land(store, committer, retain([A], TB + "\nMore.\n", revision=2)).outcome == "committed"

    assert A not in state.snapshot().documents
    restore_a(store, committer)
    assert live(state, A)["superseded_by"] == B


def test_a_tombstone_put_cannot_take_the_id_of_an_unrouted_retained_edition(b_retains_a, store, committer, state):  # E-53
    unroute_a(store, committer)

    assert refused(store, put("fees-d", TC, supersedes=[A])) == (409, "superseded", "supersedes")
    assert A not in state.snapshot().documents
    restore_a(store, committer)
    assert live(state, A)["superseded_by"] == B


@pytest.mark.parametrize("extra", [{"supersedes": [B], "keep_superseded": True}, {"supersedes": [C]}])
def test_a_restore_that_names_anything_is_422_and_stores_nothing(extra, b_retains_a, store, committer, state):  # E-62
    land(store, committer, put(C, TC, effective_date="2026-02-01"))
    unroute_a(store, committer)

    assert refused(store, put(A, TA, effective_date="2025-01-01", **extra)) == (422, "invalid", "supersedes")

    assert A not in state.snapshot().documents
    assert "superseded_by" not in live(state, C) and live(state, B)["revision"] == 1


def test_the_immediate_successor_wins_when_several_records_name_the_id(b_retains_a, store, committer, state):  # E-63
    land(store, committer, retain([A, B], TC, C, effective_date="2026-02-01"))
    unroute_a(store, committer)

    restore_a(store, committer)

    assert (live(state, A)["superseded_by"], live(state, A)["valid_until"]) == (B, "2026-01-01")


def test_a_flattened_list_replayed_after_an_unroute_is_accepted(b_retains_a, store, committer, state):  # E-65
    unroute_a(store, committer)

    land(store, committer, retain([A, B], TC, C, effective_date="2026-02-01"))

    assert A not in state.snapshot().documents and live(state, B)["superseded_by"] == C


def test_unrouting_the_successor_leaves_a_dangling_edition_that_still_hides(b_retains_a, store, committer, state, settings):  # E-66
    store.withdraw(B, "unrouted")
    committer.clean(B)

    assert store.get(A)["superseded_by"] == B and seen(settings) == set()
    unroute_a(store, committer)
    restore_a(store, committer)  # nothing names A any more: stored current, as in v0.3
    assert "superseded_by" not in live(state, A) and seen(settings) == {A}


def test_a_restore_whose_successor_vanishes_before_the_commit_is_an_ordinary_document(b_retains_a, store, committer, state, settings):  # R5: nothing names the id any more
    unroute_a(store, committer)
    store.accept(put(A, TA, effective_date="2025-01-01"))
    store.withdraw(B, "unrouted")

    assert committer.commit_next().outcome == "committed"

    assert "superseded_by" not in live(state, A) and seen(settings) == {A}


def test_a_target_that_names_an_id_holds_the_retain_record_across_a_later_withdrawal_of_the_target(b_retains_a, store, committer, state):
    store.withdraw(A, "withdrawn")
    committer.clean(A)

    assert land(store, committer, retain([A], TB + "\nMore.\n", revision=2)).outcome == "committed"  # E7 still holds, A stays withdrawn
    assert store.get(A)["state"] == "withdrawn"


def fail_the_restore(store, committer, settings, embedder, clock, how):
    store.accept(put(A, TA, effective_date="2025-01-01"))
    if how == "text_missing":
        for path in text_dir(settings.index_dir).glob(f"{A}.*"):
            path.unlink()
        assert committer.commit_next().outcome == "failed"
    else:
        embedder.down = True
        for _ in range(6):
            committer.commit_next()
            clock.now += timedelta(seconds=120)
        embedder.down = False


def test_a_second_revision_replacing_a_pending_restore_stays_a_restore(b_retains_a, store, committer, state, settings):  # B1
    unroute_a(store, committer)
    store.accept(put(A, TA, effective_date="2025-01-01"))
    store.accept(put(A, TA2, 2, effective_date="2025-01-01"))
    assert state.snapshot().documents[A]["pending"]["restore"] is True

    assert committer.commit_next().outcome == "committed"

    assert (live(state, A)["superseded_by"], live(state, A)["revision"]) == (B, 2)
    assert seen(settings) == {B}


@pytest.mark.parametrize("how", ["text_missing", "embeds_fail"])
def test_a_retry_of_a_failed_restore_stays_a_restore(how, b_retains_a, store, committer, state, settings, embedder, clock):  # B2
    unroute_a(store, committer)
    fail_the_restore(store, committer, settings, embedder, clock, how)
    assert set(state.snapshot().documents[A]) == {"failed"}

    store.accept(put(A, TA, effective_date="2025-01-01"))
    assert state.snapshot().documents[A]["pending"]["restore"] is True
    assert committer.commit_next().outcome == "committed"

    assert live(state, A)["superseded_by"] == B
    assert seen(settings) == {B}


def test_an_ordinary_put_of_an_id_nothing_names_is_never_a_restore(store, state):
    store.accept(put(A, TA, effective_date="2025-01-01"))

    assert "restore" not in state.snapshot().documents[A]["pending"]


def test_a_tombstone_put_cannot_take_an_id_a_failed_restore_left_behind(b_retains_a, store, committer, state, settings, embedder, clock):  # M1, E5
    unroute_a(store, committer)
    fail_the_restore(store, committer, settings, embedder, clock, "text_missing")

    assert refused(store, put("fees-d", TC, supersedes=[A])) == (409, "superseded", "supersedes")
    assert "tombstone" not in state.snapshot().documents[A]


def test_the_successor_cannot_change_labels_while_a_restore_is_pending(b_retains_a, store, committer, state):  # M4: why the restore needs no E18 check at commit
    unroute_a(store, committer)
    store.accept(put(A, TA, effective_date="2025-01-01"))

    assert refused(store, retain([A], TB + "x", revision=2, labels=["public", "staff"])) == (422, "invalid", "supersedes")  # E4 at accept: A has no live revision yet

    assert live(state, B)["revision"] == 1


def test_a_purge_leaves_no_text_only_the_withdrawn_edition_had_when_two_editions_share_a_section(a_live, store, committer, settings):  # E-34
    shared = "# Terms\n\nRefunds take thirty days to arrive.\n\n"
    old, new = shared + "# Fees\n\nThe zebra edition fee is 12 pounds.\n", shared + "# Fees\n\nThe giraffe edition fee is 20 pounds.\n"
    store.withdraw(A, "unrouted")
    committer.clean(A)
    land(store, committer, put(A, old, effective_date="2025-01-01"))
    assert land(store, committer, retain([A], new)).outcome == "committed"

    store.withdraw(A, "withdrawn")
    committer.clean(A)

    got = retrieve("zebra giraffe edition fee refunds", settings.model_copy(update={"rerank_enabled": False}), k=10, include_superseded=True)
    assert {c.metadata["doc_id"] for c in got} == {B}
    assert not any("zebra" in c.page_content for c in got)
    assert any("Refunds take thirty days" in c.page_content for c in got)


def restore_that_failed(store, committer, settings):
    unroute_a(store, committer)
    store.accept(put(A, TA, effective_date="2025-01-01"))
    for path in text_dir(settings.index_dir).glob(f"{A}.*"):
        path.unlink()
    assert committer.commit_next().outcome == "failed"


def test_a_second_revision_over_a_pending_restore_cannot_name_another_edition(b_retains_a, store, committer):  # R1: the restore branch would tombstone C
    unroute_a(store, committer)
    store.accept(put(A, TA, effective_date="2025-01-01"))

    assert refused(store, put(A, TA2, 2, effective_date="2025-01-01", supersedes=[C])) == (422, "invalid", "supersedes")


def test_a_second_revision_over_a_pending_restore_cannot_narrow_the_labels(b_retains_a, store, committer):  # E18
    unroute_a(store, committer)
    store.accept(put(A, TA, effective_date="2025-01-01"))

    assert refused(store, put(A, TA2, 2, effective_date="2025-01-01", labels=["verified"])) == (422, "invalid", "labels")


def test_a_second_revision_over_a_failed_restore_cannot_name_another_edition(b_retains_a, store, committer, settings):
    restore_that_failed(store, committer, settings)

    assert refused(store, put(A, TA2, 2, effective_date="2025-01-01", supersedes=[C])) == (422, "invalid", "supersedes")


def test_a_second_revision_over_a_failed_restore_cannot_narrow_the_labels(b_retains_a, store, committer, settings):
    restore_that_failed(store, committer, settings)

    assert refused(store, put(A, TA2, 2, effective_date="2025-01-01", labels=["verified"])) == (422, "invalid", "labels")


def test_b_r2_fails_on_a_target_whose_restore_has_not_committed(b_retains_a, store, committer, state, clock):  # E8, documented in GROUND.md
    unroute_a(store, committer)
    store.accept(retain([A], TB + "\nMore.\n", revision=2))  # E-51: A is absent and in B's own stored supersedes, so accepted
    clock.now += timedelta(seconds=1)
    store.accept(put(A, TA, effective_date="2025-01-01"))
    clock.now += timedelta(seconds=1)

    first, second = committer.commit_next(), committer.commit_next()

    assert [(first.document_id, first.outcome), (second.document_id, second.outcome)] == [(B, "failed"), (A, "committed")]
    assert store.get(B)["error"] == {"code": "invalid", "field": "supersedes"}
    assert store.get(A)["state"] == "indexed"
    store.accept(retain([A], TB + "\nMore.\n", revision=2))  # the host waits until the target GETs indexed, then sends B again
    assert (committer.commit_next().document_id, store.get(B)["state"]) == (B, "indexed")
    assert live(state, A)["superseded_by"] == B


def test_a_retain_put_naming_a_target_that_is_only_pending_is_422(store):  # E-31, E4
    store.accept(put(A, TA, effective_date="2025-01-01"))

    assert refused(store, retain([A])) == (422, "invalid", "supersedes")


def test_a_retain_put_naming_a_restore_that_is_still_pending_is_422_until_it_commits(b_retains_a, store, committer):  # E-72
    unroute_a(store, committer)
    store.accept(put(A, TA, effective_date="2025-01-01"))

    assert refused(store, retain([A], TC, B, revision=2)) == (422, "invalid", "supersedes")

    assert committer.commit_next().outcome == "committed"
    assert store.accept(retain([A], TC, B, revision=2)).state["state"] == "pending"


@pytest.mark.parametrize("a_first", [True, False])
def test_a_restore_never_overlaps_two_editions_whatever_the_order(a_first, b_retains_a, store, committer, state, settings):  # E-71
    land(store, committer, retain([A, B], TC, C, effective_date="2026-02-01"))
    for gone in (B, A):
        store.withdraw(gone, "unrouted")
        committer.clean(gone)
    plain_b, plain_a = put(B, TB), put(A, TA, effective_date="2025-01-01")

    for rec in (plain_a, plain_b) if a_first else (plain_b, plain_a):
        assert land(store, committer, rec).outcome == "committed"

    assert (live(state, A)["superseded_by"], live(state, A)["valid_until"]) == (B, "2026-01-01")
    assert (live(state, B)["superseded_by"], live(state, B)["valid_until"]) == (C, "2026-02-01")
    assert "superseded_by" not in live(state, C)

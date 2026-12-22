import os
import stat
import threading
from datetime import UTC, datetime, timedelta

import pytest

from citesearch.config import Settings
from citesearch.documents_record import DocumentPut, build_record
from citesearch.documents_store import DocumentStore
from citesearch.errors_http import HttpError
from citesearch.index_state import StateStore
from tests.test_documents_record import body as put_body
from tests.test_documents_record import sha

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def settings(tmp_path):
    return Settings(index_dir=tmp_path / "index", max_documents=3)


@pytest.fixture
def state(settings):
    store = StateStore(settings.index_dir, lock_timeout=0.3)
    with store.transaction() as draft:
        draft.mark()  # the state file the app creates at startup
    return store


@pytest.fixture
def store(settings, state, clock):
    return DocumentStore(settings, state, clock)


def record(document_id="fees", revision=1, text="# Fees\n\nThe fee is 12 pounds.\n", **overrides):
    put = DocumentPut.model_validate({**put_body(), "text": text, "content_sha256": sha(text), "labels": ["public"], "revision": revision, **overrides})
    return build_record(document_id, put, Settings(), T0.date())


def make_live(state, rec, row_key="live1", **extra):
    with state.transaction() as draft:
        entry = draft.documents.setdefault(rec.id, {})
        entry["live"] = {"token": row_key, "revision": rec.revision, "record_sha256": rec.record_sha256, "content_sha256": rec.content_sha256, "labels": list(rec.labels), "applied_index_version": "v1", "updated_at": T0.isoformat(), **extra}
        draft.bump()


def refusal(call) -> tuple[int, str, str | None]:
    with pytest.raises(HttpError) as caught:
        call()
    return caught.value.status, caught.value.error, caught.value.field


def text_files(settings):
    folder = settings.index_dir / "documents" / "text"
    return sorted(p.name for p in folder.glob("*")) if folder.exists() else []


def test_a_new_document_is_accepted_pending_without_a_new_index_version(store, state, settings):
    before = store.index_version()
    outcome = store.accept(record())

    assert outcome.status == 202
    view = outcome.state
    assert (view["id"], view["revision"], view["state"]) == ("fees", 1, "pending")
    assert view["record_sha256"] == record().record_sha256 and view["content_sha256"] == record().content_sha256
    assert view["labels"] == ["public"] and view["effective_date"] == "2026-01-01"
    assert view["poll_after_ms"] == 2000
    assert view["index_version"] == before == store.index_version()
    assert state.snapshot().documents["fees"]["pending"]["attempts"] == 0


def test_the_raw_text_is_stored_in_a_private_file_named_by_id_and_token(store, state, settings):
    rec = record(text="# Fees\n\nZero" + chr(0x200B) + "width and £ kept.\n")
    store.accept(rec)

    token = state.snapshot().documents["fees"]["pending"]["token"]
    path = settings.index_dir / "documents" / "text" / f"fees.{token}.md"
    assert path.read_bytes() == rec.text.encode()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_the_same_record_while_pending_is_202_with_no_new_work(store, state, settings):
    store.accept(record())
    token = state.snapshot().documents["fees"]["pending"]["token"]

    again = store.accept(record())

    assert again.status == 202 and again.state["state"] == "pending"
    assert state.snapshot().documents["fees"]["pending"]["token"] == token
    assert len(text_files(settings)) == 1


def test_a_higher_revision_replaces_the_pending_one_and_drops_its_text(store, state, settings):
    store.accept(record())
    first = state.snapshot().documents["fees"]["pending"]["token"]

    store.accept(record(revision=2, text="# Fees\n\nThe fee is 15 pounds.\n"))

    pending = state.snapshot().documents["fees"]["pending"]
    assert pending["revision"] == 2 and pending["token"] != first
    assert text_files(settings) == [f"fees.{pending['token']}.md"]


def test_a_second_put_is_compared_with_the_pending_revision(store):
    store.accept(record(revision=3))

    assert refusal(lambda: store.accept(record(revision=2))) == (409, "stale_revision", None)
    assert refusal(lambda: store.accept(record(revision=3, text="# Fees\n\nOther words here.\n"))) == (409, "revision_conflict", None)


def test_against_a_live_document_lower_is_stale_and_equal_with_another_record_conflicts(store, state):
    make_live(state, record(revision=2))

    assert refusal(lambda: store.accept(record(revision=1))) == (409, "stale_revision", None)
    assert refusal(lambda: store.accept(record(revision=2, labels=["public", "verified"]))) == (409, "revision_conflict", None)


def test_an_exact_repeat_of_the_live_record_is_a_200_no_op_with_the_same_index_version(store, state, settings):
    rec = record(revision=2)
    make_live(state, rec, applied_index_version="v")
    before = state.snapshot()

    outcome = store.accept(rec)

    assert outcome.status == 200 and outcome.state["state"] == "indexed"
    assert outcome.state["index_version"] == before.index_version
    assert state.snapshot() is before or state.snapshot().documents == before.documents
    assert text_files(settings) == []


def test_a_late_retry_of_the_live_revision_while_a_newer_one_is_pending_is_refused(store, state):
    live = record(revision=2)
    make_live(state, live)
    store.accept(record(revision=3, text="# Fees\n\nThe fee is 15 pounds.\n"))

    assert refusal(lambda: store.accept(live)) == (409, "stale_revision", None)


def test_a_failed_revision_is_accepted_again_as_pending(store, state):
    store.accept(record())
    with state.transaction() as draft:
        entry = draft.documents["fees"]
        entry["failed"] = {**entry.pop("pending"), "error": {"code": "unavailable"}}
        draft.mark()
    assert store.get("fees")["state"] == "failed"

    outcome = store.accept(record())

    assert outcome.status == 202 and outcome.state["state"] == "pending"
    assert "failed" not in state.snapshot().documents["fees"]


def test_a_failed_revision_does_not_hide_the_live_one_from_the_comparison(store, state):
    make_live(state, record(revision=2))
    with state.transaction() as draft:
        draft.documents["fees"]["failed"] = {"revision": 3, "error": {"code": "unavailable"}}
        draft.mark()

    assert store.accept(record(revision=2)).status == 200


@pytest.mark.parametrize("revision", [1, 5])
def test_a_withdrawn_id_is_409_withdrawn_at_any_revision(store, revision):
    store.accept(record())
    store.withdraw("fees", "withdrawn")

    assert refusal(lambda: store.accept(record(revision=revision))) == (409, "withdrawn", None)


def test_a_new_id_past_max_documents_is_413_on_documents_counting_live_and_pending(store, state):
    make_live(state, record("a"))
    store.accept(record("b"))
    store.accept(record("c"))

    assert refusal(lambda: store.accept(record("d"))) == (413, "too_large", "documents")
    assert store.accept(record("b", revision=2, text="# Fees\n\nChanged words here.\n")).status == 202
    assert store.accept(record("a")).status == 200


def test_withdrawn_ids_do_not_count_toward_max_documents(store, state):
    for name in ("a", "b", "c"):
        store.accept(record(name))
    store.withdraw("a", "withdrawn")

    assert store.accept(record("d")).status == 202


def test_a_busy_writer_lock_is_503_busy(store, state):
    inside, release = threading.Event(), threading.Event()

    def hold():
        with state.transaction():
            inside.set()
            release.wait(5)

    thread = threading.Thread(target=hold)
    thread.start()
    inside.wait(5)
    try:
        assert refusal(lambda: store.accept(record())) == (503, "busy", None)
        assert refusal(lambda: store.withdraw("fees", "withdrawn")) == (503, "busy", None)
    finally:
        release.set()
        thread.join()


def test_get_reports_pending_before_failed_before_live_before_the_tombstone(store, state):
    assert store.get("fees") is None
    make_live(state, record(revision=1))
    assert store.get("fees")["state"] == "indexed"
    with state.transaction() as draft:
        draft.documents["fees"]["failed"] = {"revision": 2, "error": {"code": "invalid", "field": "text"}, "updated_at": "x"}
        draft.mark()
    assert store.get("fees")["state"] == "failed" and store.get("fees")["error"] == {"code": "invalid", "field": "text"}
    store.accept(record(revision=2, text="# Fees\n\nNew words arrive now.\n"))
    assert store.get("fees")["state"] == "pending"


def test_delete_writes_a_final_tombstone_and_a_new_index_version_when_the_document_was_live(store, state, clock, settings):
    make_live(state, record(revision=4), "t1")
    before = store.index_version()
    clock.now += timedelta(minutes=5)

    view = store.withdraw("fees", "withdrawn")

    assert (view["state"], view["revision"]) == ("withdrawn", 4)
    assert view["withdrawn_at"] == (T0 + timedelta(minutes=5)).isoformat()
    assert view["withdrawn_index_version"] == view["index_version"] == store.index_version() != before
    assert store.get("fees") == view


def test_delete_twice_returns_the_same_state_and_changes_nothing_the_second_time(store, state):
    make_live(state, record(), "t1")
    first = store.withdraw("fees", "withdrawn")

    assert store.withdraw("fees", "withdrawn") == first


def test_delete_of_an_unknown_id_is_a_tombstone_at_revision_zero(store):
    view = store.withdraw("never-seen", "withdrawn")

    assert (view["state"], view["revision"]) == ("withdrawn", 0)
    assert refusal(lambda: store.accept(record("never-seen"))) == (409, "withdrawn", None)


def test_delete_cancels_a_pending_revision_and_removes_every_text_file(store, state, settings):
    store.accept(record())
    assert len(text_files(settings)) == 1

    view = store.withdraw("fees", "withdrawn")

    assert "pending" not in state.snapshot().documents["fees"] and view["state"] == "withdrawn"
    assert text_files(settings) == []


def test_unrouted_keeps_nothing_and_the_id_may_return(store, state):
    store.accept(record())
    view = store.withdraw("fees", "unrouted")

    assert (view["state"], view["id"]) == ("unrouted", "fees")
    assert "fees" not in state.snapshot().documents
    assert store.accept(record()).status == 202


def test_unrouted_lifts_a_tombstone(store, state):
    store.withdraw("fees", "withdrawn")
    store.withdraw("fees", "unrouted")

    assert store.accept(record()).status == 202


@pytest.mark.parametrize("bad", ["Fees", "a/b", ""])
def test_delete_with_a_bad_id_is_422(store, bad):
    assert refusal(lambda: store.withdraw(bad, "withdrawn")) == (422, "invalid", "id")

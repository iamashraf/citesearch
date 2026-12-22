import logging
from datetime import UTC, datetime, timedelta

import pytest

from citesearch.config import Settings
from citesearch.documents_commit import Committer
from citesearch.documents_record import DocumentPut, build_record
from citesearch.documents_store import DocumentStore
from citesearch.documents_texts import text_path
from citesearch.index import load_index
from citesearch.index_state import StateStore
from citesearch.llm import OllamaUnavailableError
from tests.test_documents_record import body as put_body
from tests.test_documents_record import sha
from tests.test_ground_index import HashEmbeddings

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
CANARY = "canary-secret-words"


class Clock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now


class Embedder(HashEmbeddings):
    """Hash vectors, with a hook that runs during an embed and a switch that makes Ollama unavailable."""

    def __init__(self):
        self.down = False
        self.during = None

    def embed_documents(self, texts):
        if self.during:
            hook, self.during = self.during, None
            hook()
        if self.down:
            raise OllamaUnavailableError(f"Could not reach Ollama {CANARY}")
        return super().embed_documents(texts)


@pytest.fixture
def embedder(monkeypatch):
    fake = Embedder()
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: fake)
    return fake


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def settings(tmp_path):
    return Settings(index_dir=tmp_path / "index")


@pytest.fixture
def state(settings):
    state = StateStore(settings.index_dir)
    with state.transaction() as draft:
        draft.mark()
    return state


@pytest.fixture
def store(settings, state, clock):
    return DocumentStore(settings, state, clock)


@pytest.fixture
def committer(settings, state, clock, embedder):
    return Committer(settings, state, clock)


def record(document_id="fees", revision=1, text="# Fees\n\nThe fee is 12 pounds.\n", **overrides):
    put = DocumentPut.model_validate({**put_body(), "text": text, "content_sha256": sha(text), "labels": ["public"], "revision": revision, **overrides})
    return build_record(document_id, put, Settings(), T0.date())


def rows(settings, document_id="fees") -> dict[str, str]:
    """Row id to the token its metadata carries."""
    got = load_index(settings).get(where={"doc_id": document_id}, include=["metadatas"])
    return {row_id: meta["doc_token"] for row_id, meta in zip(got["ids"], got["metadatas"], strict=True)}


def land(store, committer, rec):
    store.accept(rec)
    return committer.commit_next()


def test_nothing_due_is_none(committer, store, clock):
    assert committer.commit_next() is None
    store.accept(record())
    with committer._state.transaction() as draft:
        draft.documents["fees"]["pending"]["next_attempt_at"] = clock.now.timestamp() + 60
        draft.mark()

    assert committer.commit_next() is None
    assert committer.next_due_at() == clock.now.timestamp() + 60


def test_a_commit_makes_the_revision_live_with_one_new_index_version(store, committer, state, settings):
    store.accept(record())
    before = state.snapshot()

    result = committer.commit_next()

    assert (result.document_id, result.outcome) == ("fees", "committed")
    after = state.snapshot()
    assert after.generation == before.generation + 1
    view = store.get("fees")
    assert view["state"] == "indexed" and view["applied_index_version"] == after.index_version
    entry = after.documents["fees"]
    assert "pending" not in entry
    assert set(rows(settings).values()) == {entry["live"]["token"]}
    assert text_path(settings.index_dir, "fees", entry["live"]["token"]).exists()


def test_the_rows_carry_the_title_labels_and_revision(store, committer, settings):
    store.accept(record(labels=["public", "verified"], effective_date="2026-02-02"))
    committer.commit_next()

    meta = load_index(settings).get(where={"doc_id": "fees"}, include=["metadatas"])["metadatas"][0]

    assert (meta["title"], meta["labels"], meta["effective_date"], meta["doc_revision"], meta["source_doc_id"]) == ("Fees", "public|verified", "2026-02-02", 1, "fees")


def test_a_new_revision_goes_live_and_the_old_rows_and_text_are_cleaned_up(store, committer, state, settings):
    land(store, committer, record())
    old = state.snapshot().documents["fees"]["live"]["token"]
    land(store, committer, record(revision=2, text="# Fees\n\nThe fee is 15 pounds.\n"))

    new = state.snapshot().documents["fees"]["live"]["token"]
    assert new != old
    assert set(rows(settings).values()) == {new}
    assert not text_path(settings.index_dir, "fees", old).exists()


def test_a_revert_to_an_earlier_record_keeps_its_new_rows_after_clean_up(store, committer, state, settings):
    first = "# Fees\n\nThe fee is 12 pounds.\n"
    land(store, committer, record(text=first))
    land(store, committer, record(revision=2, text="# Fees\n\nThe fee is 15 pounds.\n"))
    land(store, committer, record(revision=3, text=first))

    live = state.snapshot().documents["fees"]["live"]
    assert live["revision"] == 3
    assert rows(settings) and set(rows(settings).values()) == {live["token"]}


def test_an_id_that_returns_after_unrouted_keeps_its_new_rows(store, committer, state, settings):
    land(store, committer, record())
    store.withdraw("fees", "unrouted")
    committer.clean("fees")
    assert rows(settings) == {}

    land(store, committer, record())

    live = state.snapshot().documents["fees"]["live"]
    assert set(rows(settings).values()) == {live["token"]}


def test_supersedes_tombstones_the_old_documents_in_the_same_commit_and_version(store, committer, state, settings):
    land(store, committer, record("old-edition"))
    before = state.snapshot()

    land(store, committer, record("new-edition", text="# Fees\n\nThe new edition text.\n", supersedes=["old-edition", "never-seen"]))

    after = state.snapshot()
    assert after.generation == before.generation + 1
    assert after.documents["old-edition"]["tombstone"]["withdrawn_index_version"] == after.index_version
    assert after.documents["old-edition"]["tombstone"]["revision"] == 1
    assert after.documents["never-seen"]["tombstone"]["revision"] == 0
    assert after.documents["new-edition"]["live"]["applied_index_version"] == after.index_version
    assert rows(settings, "old-edition") == {}
    assert store.get("old-edition")["state"] == "withdrawn"


def test_superseding_a_pending_document_cancels_it(store, committer, state, settings):
    store.accept(record("old-edition"))
    store.accept(record("new-edition", text="# Fees\n\nThe new edition text.\n", supersedes=["old-edition"]))
    with state.transaction() as draft:  # the new one is the older due record
        draft.documents["new-edition"]["pending"]["next_attempt_at"] = 0
        draft.mark()

    committer.commit_next()

    assert "pending" not in state.snapshot().documents["old-edition"]
    assert store.get("old-edition")["state"] == "withdrawn"


def test_a_record_replaced_while_it_embeds_is_skipped_and_its_rows_are_removed(store, committer, embedder, state, settings):
    store.accept(record())
    embedder.during = lambda: store.accept(record(revision=2, text="# Fees\n\nThe fee is 15 pounds.\n"))

    result = committer.commit_next()

    assert result.outcome == "skipped"
    entry = state.snapshot().documents["fees"]
    assert entry["pending"]["revision"] == 2 and "live" not in entry
    assert rows(settings) == {}


def test_a_record_withdrawn_while_it_embeds_is_never_made_live(store, committer, embedder, state, settings):
    store.accept(record())
    embedder.during = lambda: store.withdraw("fees", "withdrawn")

    assert committer.commit_next().outcome == "skipped"

    assert "live" not in state.snapshot().documents["fees"] and rows(settings) == {}


def test_ollama_down_keeps_the_record_pending_and_backs_off_five_seconds_doubling_to_a_cap(store, committer, embedder, clock, state):
    store.accept(record())
    embedder.down = True
    waits = []
    for _ in range(5):
        assert committer.commit_next().outcome == "retry"
        pending = state.snapshot().documents["fees"]["pending"]
        waits.append(pending["next_attempt_at"] - clock.now.timestamp())
        clock.now += timedelta(seconds=waits[-1])

    assert waits == [5, 10, 20, 40, 80]
    assert pending["attempts"] == 5
    assert store.get("fees")["state"] == "pending"


def test_the_backoff_is_capped_at_120_seconds(committer):
    assert [committer.backoff(n) for n in (1, 2, 5, 6, 9)] == [5, 10, 80, 120, 120]


def test_six_failed_attempts_mark_it_failed_with_unavailable_and_keep_the_old_revision(store, committer, embedder, clock, state):
    land(store, committer, record())
    live_version = state.snapshot().index_version
    store.accept(record(revision=2, text="# Fees\n\nThe fee is 15 pounds.\n"))
    embedder.down = True
    outcomes = []
    for _ in range(6):
        outcomes.append(committer.commit_next().outcome)
        clock.now += timedelta(seconds=120)

    assert outcomes == ["retry"] * 5 + ["failed"]
    view = store.get("fees")
    assert (view["state"], view["error"], view["revision"]) == ("failed", {"code": "unavailable"}, 2)
    assert state.snapshot().index_version == live_version
    assert state.snapshot().documents["fees"]["live"]["revision"] == 1


def test_ten_minutes_after_accept_the_next_failure_is_final(store, committer, embedder, clock):
    store.accept(record())
    embedder.down = True
    clock.now += timedelta(minutes=10)

    assert committer.commit_next().outcome == "failed"
    assert store.get("fees")["error"] == {"code": "unavailable"}


def test_a_failed_revision_leaves_no_rows_or_text_behind(store, committer, embedder, clock, state, settings):
    store.accept(record())
    embedder.down = True
    clock.now += timedelta(minutes=11)
    committer.commit_next()

    assert rows(settings) == {}
    assert not list((settings.index_dir / "documents" / "text").glob("*.md"))


def test_a_missing_text_file_fails_at_once_as_internal(store, committer, state, settings):
    store.accept(record())
    token = state.snapshot().documents["fees"]["pending"]["token"]
    text_path(settings.index_dir, "fees", token).unlink()

    assert committer.commit_next().outcome == "failed"
    assert store.get("fees")["error"] == {"code": "internal"}


def test_a_text_that_no_longer_matches_its_hash_fails_at_once_as_internal(store, committer, state, settings):
    store.accept(record())
    token = state.snapshot().documents["fees"]["pending"]["token"]
    text_path(settings.index_dir, "fees", token).write_text("# Fees\n\nTampered words.\n")

    assert committer.commit_next().outcome == "failed"
    assert store.get("fees")["error"] == {"code": "internal"}


def test_a_failed_record_is_not_picked_again(store, committer, state, settings):
    store.accept(record())
    token = state.snapshot().documents["fees"]["pending"]["token"]
    text_path(settings.index_dir, "fees", token).unlink()
    committer.commit_next()

    assert committer.commit_next() is None


def test_the_log_names_the_id_and_hash_prefix_but_never_text_or_exception_messages(store, committer, embedder, caplog):
    rec = record(text=f"# Fees\n\n{CANARY} appears in the text.\n")
    store.accept(rec)
    embedder.down = True

    with caplog.at_level(logging.INFO):
        committer.commit_next()

    assert "fees" in caplog.text and rec.content_sha256[:12] in caplog.text
    assert CANARY not in caplog.text and "Could not reach" not in caplog.text


def test_the_oldest_due_record_goes_first(store, committer, clock):
    store.accept(record("b-doc", text="# B\n\nSecond doc text.\n"))
    clock.now += timedelta(seconds=1)
    store.accept(record("a-doc", text="# A\n\nFirst doc text.\n"))

    assert committer.commit_next().document_id == "b-doc"

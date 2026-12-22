import asyncio
import threading
import time

import pytest
from fastapi.testclient import TestClient

from citesearch.app import create_app
from citesearch.config import Settings
from citesearch.documents_commit import Committer
from citesearch.documents_record import DocumentPut, build_record
from citesearch.documents_runner import Runner
from citesearch.documents_store import DocumentStore
from citesearch.documents_sweep import sweep
from citesearch.documents_texts import text_dir
from citesearch.index import load_index
from citesearch.index_state import StateStore
from tests.test_app import startup_stubs  # noqa: F401
from tests.test_documents_commit import Embedder
from tests.test_documents_record import body as put_body
from tests.test_documents_record import sha
from tests.test_documents_record import TODAY


@pytest.fixture
def embedder(monkeypatch):
    fake = Embedder()
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: fake)
    return fake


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
def store(settings, state):
    return DocumentStore(settings, state)


def record(document_id="fees", revision=1, text="# Fees\n\nThe fee is 12 pounds.\n"):
    put = DocumentPut.model_validate({**put_body(), "text": text, "content_sha256": sha(text), "labels": ["public"], "revision": revision})
    return build_record(document_id, put, Settings(), TODAY)


async def until(check, seconds=10):
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.02)


async def test_an_accept_followed_by_a_wake_is_committed_without_a_restart(settings, state, store, embedder):
    runner = Runner(settings, Committer(settings, state))
    await runner.start()
    try:
        store.accept(record())
        runner.wake()
        await until(lambda: store.get("fees")["state"] == "indexed")
    finally:
        await runner.stop()


async def test_start_re_drives_a_pending_record_even_when_its_backoff_has_not_run_out(settings, state, store, embedder):
    store.accept(record())
    with state.transaction() as draft:
        draft.documents["fees"]["pending"]["next_attempt_at"] = time.time() + 3600
        draft.mark()
    runner = Runner(settings, Committer(settings, state))
    await runner.start()
    try:
        await until(lambda: store.get("fees")["state"] == "indexed")
    finally:
        await runner.stop()


async def test_a_record_that_falls_due_later_is_committed_without_a_wake(settings, state, store, embedder):
    runner = Runner(settings, Committer(settings, state))
    await runner.start()
    try:
        store.accept(record())
        with state.transaction() as draft:
            draft.documents["fees"]["pending"]["next_attempt_at"] = time.time() + 0.3
            draft.mark()
        runner.wake()
        await until(lambda: store.get("fees")["state"] == "indexed")
    finally:
        await runner.stop()


async def test_stop_ends_the_task_cleanly(settings, state, embedder):
    runner = Runner(settings, Committer(settings, state))
    await runner.start()
    task = runner._task

    await runner.stop()

    assert task.done()
    assert runner._task is None


async def test_a_slow_commit_does_not_block_the_event_loop(settings, state, store, embedder):
    entered, release = threading.Event(), threading.Event()

    def slow():
        entered.set()
        release.wait(10)

    embedder.during = slow
    runner = Runner(settings, Committer(settings, state))
    await runner.start()
    try:
        store.accept(record())
        runner.wake()
        await until(entered.is_set)
        ticks = 0
        for _ in range(5):
            await asyncio.sleep(0.01)
            ticks += 1
        assert ticks == 5 and store.get("fees")["state"] == "pending"
    finally:
        release.set()
        await until(lambda: store.get("fees")["state"] == "indexed")
        await runner.stop()


async def test_an_error_inside_the_committer_is_logged_and_the_loop_keeps_going(settings, state, store, embedder, caplog):
    committer = Committer(settings, state)
    real, calls = committer.commit_next, []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("chroma exploded with a secret words")
        return real()

    committer.commit_next = flaky
    runner = Runner(settings, committer, error_pause=0.05)
    await runner.start()
    try:
        store.accept(record())
        runner.wake()
        await until(lambda: store.get("fees")["state"] == "indexed")
    finally:
        await runner.stop()
    assert "RuntimeError" in caplog.text and "secret words" not in caplog.text


def test_the_sweep_removes_stray_rows_and_texts_and_keeps_live_and_pending_ones(settings, state, store, embedder):
    committer = Committer(settings, state)
    store.accept(record("live-doc", text="# L\n\nLive doc words.\n"))
    committer.commit_next()
    store.accept(record("live-doc", revision=2, text="# L\n\nNewer doc words.\n"))
    store.accept(record("other", text="# O\n\nOther doc words.\n"))
    index = load_index(settings)
    from citesearch.documents_rows import row_documents

    stray = record("ghost", text="# G\n\nGhost doc words.\n")
    ids, docs = row_documents(stray, "deadbeef", "nomic-embed-text")
    index.add_documents(docs, ids=ids)
    (text_dir(settings.index_dir) / "ghost.deadbeef.md").write_text("# G\n\nGhost doc words.\n")
    (text_dir(settings.index_dir) / "other.leftover.tmp").write_text("x")
    live_rows = {row for row in index.get(where={"doc_id": "live-doc"})["ids"]}
    before_texts = sorted(p.name for p in text_dir(settings.index_dir).glob("*.md"))

    sweep(settings, state)

    assert index.get(where={"doc_id": "ghost"})["ids"] == []
    assert set(index.get(where={"doc_id": "live-doc"})["ids"]) == live_rows
    after = sorted(p.name for p in text_dir(settings.index_dir).glob("*.*"))
    assert "ghost.deadbeef.md" not in after and "other.leftover.tmp" not in after
    assert len(after) == len(before_texts) - 1


def test_the_sweep_deletes_the_rows_of_a_withdrawn_document(settings, state, store, embedder):
    Committer(settings, state)
    store.accept(record())
    Committer(settings, state).commit_next()
    store.withdraw("fees", "withdrawn")
    assert load_index(settings).get(where={"doc_id": "fees"})["ids"]

    sweep(settings, state)

    assert load_index(settings).get(where={"doc_id": "fees"})["ids"] == []


@pytest.mark.usefixtures("startup_stubs", "embedder")
def test_the_app_starts_the_runner_when_a_documents_token_is_set_and_stops_it_at_shutdown(tmp_path):
    token = tmp_path / "documents.token"
    token.write_text("t\n")
    settings = Settings(index_dir=tmp_path / "index", documents_token_file=token, serve_mode="provider", rerank_enabled=False)
    app = create_app(settings)

    with TestClient(app):
        runner = app.state.documents_runner
        assert runner._task is not None

    assert runner._task is None


@pytest.mark.usefixtures("startup_stubs")
def test_the_app_has_no_runner_without_a_documents_token(tmp_path):
    app = create_app(Settings(index_dir=tmp_path / "index", serve_mode="provider", rerank_enabled=False))

    with TestClient(app):
        assert not hasattr(app.state, "documents_runner")


async def test_wake_with_an_id_cleans_that_documents_rows_when_nothing_is_pending(settings, state, store, embedder):
    from citesearch.index import load_index

    runner = Runner(settings, Committer(settings, state))
    await runner.start()
    try:
        store.accept(record())
        runner.wake()
        await until(lambda: store.get("fees")["state"] == "indexed")
        store.withdraw("fees", "withdrawn")
        runner.wake("fees")
        await until(lambda: load_index(settings).get(where={"doc_id": "fees"})["ids"] == [])
    finally:
        await runner.stop()

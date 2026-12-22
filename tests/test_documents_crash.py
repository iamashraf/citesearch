import errno
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from citesearch.app import create_app
from citesearch.config import Settings
from citesearch.documents_commit import Committer
from citesearch.documents_record import DocumentPut, build_record
from citesearch.documents_startup import claim_index
from citesearch.documents_store import DocumentStore
from citesearch.documents_sweep import sweep
from citesearch.documents_texts import text_dir
from citesearch.index import load_index
from citesearch.index_state import StateStore
from tests.test_documents_commit import Embedder
from tests.test_ground import BODY

ROOT = Path(__file__).resolve().parent.parent
GROUND = "ground-token"
OLD, NEW = "# Fees\n\nThe fee is 12 pounds.\n", "# Fees\n\nThe fee is 15 pounds.\n"
EDITION = "# Fees\n\nThe new edition fee is 20 pounds.\n"

CHILD = """
import json, os, sys
from citesearch import index_state
from citesearch.config import Settings
from citesearch.documents_commit import Committer
from citesearch.documents_record import DocumentPut, build_record
from citesearch.documents_store import DocumentStore
import citesearch.index as index
from tests.test_ground_index import HashEmbeddings

action, point, index_dir, payload = sys.argv[1:5]
index.get_embeddings = lambda settings: HashEmbeddings()
settings = Settings(index_dir=index_dir)
if point == "rows":
    Committer._commit = lambda self, *args: os._exit(7)
else:
    index_state._step = lambda step: os._exit(7) if step == point else None
data = json.loads(payload)
if action == "put":
    record = build_record(data["id"], DocumentPut.model_validate(data["body"]), settings)
    DocumentStore(settings).accept(record)
elif action == "commit":
    Committer(settings).commit_next()
elif action == "delete":
    DocumentStore(settings).withdraw(data["id"], "withdrawn")
sys.exit(0)
"""


def body(text: str, revision: int = 1, **extra) -> dict:
    import hashlib

    return {"text": text, "content_sha256": hashlib.sha256(text.encode()).hexdigest(), "labels": ["public"], "effective_date": "2026-01-01", "revision": revision, **extra}


@pytest.fixture
def embedder(monkeypatch):
    fake = Embedder()
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: fake)
    return fake


@pytest.fixture
def settings(tmp_path, embedder):
    (tmp_path / "ground.token").write_text(GROUND)
    settings = Settings(index_dir=tmp_path / "index", ground_token_file=tmp_path / "ground.token", serve_mode="provider", rerank_enabled=False, docs_dir=tmp_path)
    claim_index(settings)
    return settings


def record(document_id, text, revision=1, **extra):
    return build_record(document_id, DocumentPut.model_validate(body(text, revision, **extra)), Settings(), date(2026, 6, 1))


def live(settings, document_id, text):
    """A document already served, made in this process."""
    DocumentStore(settings).accept(record(document_id, text))
    assert Committer(settings).commit_next().outcome == "committed"


class Killed(BaseException):
    """Stands for a process that dies at a step: not an Exception, so no retry or error path runs, as after a kill."""


def run_action(settings, action, **payload):
    if action == "put":
        DocumentStore(settings).accept(build_record(payload["id"], DocumentPut.model_validate(payload["body"]), settings, date(2026, 6, 1)))
    elif action == "commit":
        Committer(settings).commit_next()
    else:
        DocumentStore(settings).withdraw(payload["id"], "withdrawn")


@pytest.fixture
def crash(monkeypatch):
    """Runs an action that dies at a state-write step, or after the rows are stored and before the commit ("rows")."""

    def kill(settings, action, point, **payload):
        def die(*args):
            raise Killed

        with monkeypatch.context() as patch:
            if point == "rows":
                patch.setattr(Committer, "_commit", die)
            else:
                patch.setattr("citesearch.index_state._step", lambda step: die() if step == point else None)
            with pytest.raises(Killed):
                run_action(settings, action, **payload)

    return kill


def real_kill(settings, action, point, **payload):
    done = subprocess.run([sys.executable, "-c", CHILD, action, point, str(settings.index_dir), json.dumps(payload)], cwd=ROOT, check=False, capture_output=True)  # noqa: S603
    assert done.returncode == 7, done.stderr.decode()[-600:]


def restart(settings):
    """What the app does at start: the sweep, then the committer works through whatever is pending."""
    state = StateStore(settings.index_dir)
    sweep(settings, state)
    committer = Committer(settings, state)
    while committer.commit_next():
        pass


def served(settings) -> set[str]:
    client = TestClient(create_app(settings), headers={"Authorization": f"Bearer {GROUND}"})
    reply = client.post("/v1/ground", json={**BODY, "query": "fee pounds", "labels": ["public"], "max_items": 10}).json()
    return {(item["document_id"], item["text"]) for item in reply["evidence"]}


def state_of(settings):
    return StateStore(settings.index_dir).snapshot().documents


def no_strays(settings):
    documents = state_of(settings)
    keep = {entry[k]["token"] for entry in documents.values() for k in ("live", "pending") if entry.get(k)}
    found = load_index(settings).get(include=["metadatas"])
    assert {meta["doc_token"] for meta in found["metadatas"]} <= keep
    texts = {p.name.removesuffix(".md").rpartition(".")[2] for p in text_dir(settings.index_dir).glob("*")}
    assert texts <= keep


@pytest.mark.parametrize("point, before_commit", [("written", True), ("renamed", False)])
def test_a_kill_during_the_accept_of_a_new_revision_leaves_the_old_or_the_new_one_never_both(settings, crash, point, before_commit):
    live(settings, "fees", OLD)

    crash(settings, "put", point, id="fees", body=body(NEW, 2))

    entry = state_of(settings)["fees"]
    assert ("pending" not in entry) == before_commit
    assert served(settings) == {("fees", "The fee is 12 pounds.")}  # until the restart commits, the old one serves
    restart(settings)
    assert served(settings) == ({("fees", "The fee is 12 pounds.")} if before_commit else {("fees", "The fee is 15 pounds.")})
    no_strays(settings)


@pytest.mark.parametrize("point", ["rows", "written", "renamed"])
def test_a_kill_during_the_commit_serves_one_revision_and_the_restart_finishes_it(settings, crash, point):
    live(settings, "fees", OLD)
    DocumentStore(settings).accept(record("fees", NEW, 2))

    crash(settings, "commit", point)

    assert len(served(settings)) == 1
    restart(settings)
    assert served(settings) == {("fees", "The fee is 15 pounds.")}
    assert state_of(settings)["fees"]["live"]["revision"] == 2
    no_strays(settings)


@pytest.mark.parametrize("point", ["written", "renamed"])
def test_a_kill_during_a_delete_either_keeps_or_withdraws_the_document_and_the_sweep_cleans_up(settings, crash, point):
    live(settings, "fees", OLD)

    crash(settings, "delete", point, id="fees")

    withdrawn = "tombstone" in state_of(settings)["fees"]
    assert withdrawn == (point == "renamed")
    assert served(settings) == (set() if withdrawn else {("fees", "The fee is 12 pounds.")})
    restart(settings)
    assert served(settings) == (set() if withdrawn else {("fees", "The fee is 12 pounds.")})
    no_strays(settings)
    if withdrawn:
        assert load_index(settings).get(where={"doc_id": "fees"})["ids"] == []


@pytest.mark.parametrize("point", ["rows", "written", "renamed"])
def test_a_kill_during_a_supersedes_commit_never_serves_the_old_and_the_new_edition_together(settings, crash, point):
    live(settings, "old-edition", OLD)
    DocumentStore(settings).accept(record("new-edition", EDITION, supersedes=["old-edition"]))

    crash(settings, "commit", point)

    both = {("old-edition", "The fee is 12 pounds."), ("new-edition", "The new edition fee is 20 pounds.")}
    assert served(settings) != both and len(served(settings)) == 1
    restart(settings)
    assert served(settings) == {("new-edition", "The new edition fee is 20 pounds.")}
    assert "tombstone" in state_of(settings)["old-edition"]
    no_strays(settings)


def test_a_full_disk_while_accepting_leaves_the_old_state_and_the_next_accept_works(settings, monkeypatch):
    live(settings, "fees", OLD)
    store = DocumentStore(settings)
    real = __import__("os").fsync
    calls = []

    def no_space(fd):
        calls.append(fd)
        if len(calls) == 2:  # the text file was written and synced; the state file is not
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(fd)

    with monkeypatch.context() as patch:
        patch.setattr("citesearch.index_state.os.fsync", no_space)
        patch.setattr("citesearch.documents_texts.os.fsync", no_space)
        with pytest.raises(OSError):
            store.accept(record("fees", NEW, 2))

    assert "pending" not in state_of(settings)["fees"]
    assert store.get("fees")["state"] == "indexed"
    restart(settings)
    no_strays(settings)
    assert store.accept(record("fees", NEW, 2)).status == 202


def test_a_full_disk_while_committing_leaves_the_revision_pending_and_the_old_one_serving(settings, monkeypatch, embedder):
    live(settings, "fees", OLD)
    DocumentStore(settings).accept(record("fees", NEW, 2))

    def no_space(fd):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr("citesearch.index_state.os.fsync", no_space)
        with pytest.raises(OSError):
            Committer(settings).commit_next()

    assert state_of(settings)["fees"]["pending"]["revision"] == 2
    assert served(settings) == {("fees", "The fee is 12 pounds.")}
    restart(settings)
    assert served(settings) == {("fees", "The fee is 15 pounds.")}
    no_strays(settings)


def test_a_real_process_kill_after_the_rows_are_stored_and_before_the_commit_is_finished_by_the_restart(settings):
    live(settings, "fees", OLD)
    DocumentStore(settings).accept(record("fees", NEW, 2))

    real_kill(settings, "commit", "rows")

    assert served(settings) == {("fees", "The fee is 12 pounds.")}
    restart(settings)
    assert served(settings) == {("fees", "The fee is 15 pounds.")}
    no_strays(settings)

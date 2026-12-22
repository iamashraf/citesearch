import json
import subprocess
import sys
import time

import pytest

from citesearch import index_state
from citesearch.index_state import Busy, StateStore


def store(tmp_path, **kwargs) -> StateStore:
    return StateStore(tmp_path / "index", **kwargs)


def bump(s: StateStore) -> None:
    with s.transaction() as draft:
        draft.bump()


def test_a_missing_state_file_reads_as_no_snapshot(tmp_path):
    assert store(tmp_path).snapshot() is None


def test_the_first_transaction_creates_the_file_with_an_epoch_and_generation_zero(tmp_path):
    s = store(tmp_path)
    with s.transaction() as draft:
        draft.mark()

    snap = s.snapshot()
    assert snap.generation == 0
    assert len(snap.epoch) == 16 and int(snap.epoch, 16) >= 0
    assert snap.index_version == f"{snap.epoch}-0"


def test_a_transaction_that_changes_nothing_writes_nothing(tmp_path):
    s = store(tmp_path)
    with s.transaction():
        pass

    assert s.snapshot() is None
    assert not (tmp_path / "index" / "documents" / "state.json").exists()


def test_bump_raises_the_generation_and_changes_the_index_version(tmp_path):
    s = store(tmp_path)
    bump(s)
    first = s.snapshot().index_version
    bump(s)

    assert s.snapshot().generation == 2
    assert s.snapshot().index_version != first


def test_mark_keeps_the_index_version(tmp_path):
    s = store(tmp_path)
    bump(s)
    before = s.snapshot().index_version
    with s.transaction() as draft:
        draft.documents["a"] = {"pending": {"revision": 1}}
        draft.mark()

    assert s.snapshot().index_version == before
    assert s.snapshot().documents["a"] == {"pending": {"revision": 1}}


def test_a_new_directory_gets_a_new_epoch_so_a_version_never_repeats(tmp_path):
    one, two = StateStore(tmp_path / "a"), StateStore(tmp_path / "b")
    bump(one)
    bump(two)

    assert one.snapshot().index_version != two.snapshot().index_version


def test_an_exception_inside_the_transaction_commits_nothing(tmp_path):
    s = store(tmp_path)
    bump(s)
    with pytest.raises(RuntimeError):
        with s.transaction() as draft:
            draft.bump()
            raise RuntimeError

    assert s.snapshot().generation == 1


def test_the_snapshot_is_parsed_once_until_the_file_changes(tmp_path, monkeypatch):
    s = store(tmp_path)
    bump(s)
    s.snapshot()
    calls = []
    real = json.loads
    monkeypatch.setattr(index_state.json, "loads", lambda raw: calls.append(1) or real(raw))

    s.snapshot()
    s.snapshot()
    assert calls == []

    bump(StateStore(tmp_path / "index"))  # another writer, as another process would be
    calls.clear()
    assert s.snapshot().generation == 2
    assert calls == [1]


def test_a_failed_write_leaves_the_old_file_and_no_temp_file(tmp_path, monkeypatch):
    s = store(tmp_path)
    bump(s)

    def no_space(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(index_state.os, "fsync", no_space)
    with pytest.raises(OSError):
        bump(s)
    monkeypatch.undo()

    assert s.snapshot().generation == 1
    assert sorted(p.name for p in (tmp_path / "index" / "documents").iterdir()) == [".lock", "state.json"]


CHILD = """
import os, sys
from citesearch import index_state
from citesearch.index_state import StateStore

def hook(step):
    if step == sys.argv[2]:
        os._exit(7)

index_state._step = hook
s = StateStore(sys.argv[1])
with s.transaction() as draft:
    draft.bump()
"""


@pytest.mark.parametrize("step, generation", [("written", 1), ("synced", 1), ("renamed", 2), ("dir_synced", 2)])
def test_a_process_killed_at_each_write_step_leaves_the_old_or_the_new_file_never_a_partial_one(tmp_path, step, generation):
    s = store(tmp_path)
    bump(s)
    child = subprocess.run([sys.executable, "-c", CHILD, str(tmp_path / "index"), step], check=False)  # noqa: S603

    assert child.returncode == 7
    assert s.snapshot().generation == generation
    json.loads((tmp_path / "index" / "documents" / "state.json").read_text())
    bump(s)  # the next write sweeps what the dead one left behind
    assert [p.name for p in (tmp_path / "index" / "documents").glob("*.tmp")] == []


HOLDER = """
import sys, time
from citesearch.index_state import StateStore

s = StateStore(sys.argv[1])
with s.transaction() as draft:
    open(sys.argv[2], "w").close()
    time.sleep(30)
"""


def test_a_second_process_waits_on_the_lock_and_gives_up_with_busy(tmp_path):
    ready = tmp_path / "ready"
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(tmp_path / "index"), str(ready)])  # noqa: S603
    try:
        deadline = time.monotonic() + 20
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.exists()
        started = time.monotonic()
        with pytest.raises(Busy):
            bump(StateStore(tmp_path / "index", lock_timeout=0.3))
        assert time.monotonic() - started < 5
    finally:
        holder.kill()
        holder.wait()
    bump(StateStore(tmp_path / "index"))  # the dead holder's flock is gone


def test_two_threads_in_one_process_serialise_and_the_second_can_time_out(tmp_path):
    import threading

    s = store(tmp_path, lock_timeout=0.2)
    inside, release = threading.Event(), threading.Event()

    def hold():
        with s.transaction():
            inside.set()
            release.wait(5)

    thread = threading.Thread(target=hold)
    thread.start()
    inside.wait(5)
    try:
        with pytest.raises(Busy):
            bump(s)
    finally:
        release.set()
        thread.join()
    bump(s)
    assert s.snapshot().generation == 1


def test_the_store_for_a_directory_is_shared_in_one_process(tmp_path):
    assert index_state.get_store(tmp_path) is index_state.get_store(tmp_path)


def test_an_unreadable_state_file_raises_instead_of_reading_as_empty(tmp_path):
    s = store(tmp_path)
    bump(s)
    (tmp_path / "index" / "documents" / "state.json").write_text("{not json")

    with pytest.raises(ValueError):
        s.snapshot()


def settings_for(tmp_path):
    from citesearch.config import Settings

    return Settings(index_dir=tmp_path / "index")


def test_the_generation_and_version_come_from_the_state_file_when_there_is_one(tmp_path):
    from citesearch.index import get_index_generation, get_index_version

    settings = settings_for(tmp_path)
    (tmp_path / "index").mkdir()
    (tmp_path / "index" / ".generation").write_text("41")
    bump(StateStore(tmp_path / "index"))
    bump(StateStore(tmp_path / "index"))

    snap = StateStore(tmp_path / "index").snapshot()
    assert get_index_generation(settings) == 2
    assert get_index_version(settings) == snap.index_version


def test_without_a_state_file_the_version_is_the_legacy_counter(tmp_path):
    from citesearch.index import get_index_generation, get_index_version

    settings = settings_for(tmp_path)
    assert get_index_version(settings) == "0"
    (tmp_path / "index").mkdir()
    (tmp_path / "index" / ".generation").write_text("5")

    assert (get_index_generation(settings), get_index_version(settings)) == (5, "5")


def test_after_commit_actions_run_after_the_file_is_durable_and_never_after_a_failure(tmp_path):
    s = store(tmp_path)
    seen = []
    with s.transaction() as draft:
        draft.bump()
        draft.after_commit(lambda: seen.append(s.snapshot().generation))
    with pytest.raises(RuntimeError):
        with s.transaction() as draft:
            draft.bump()
            draft.after_commit(lambda: seen.append("failed run"))
            raise RuntimeError
    with s.transaction() as draft:
        draft.after_commit(lambda: seen.append("unchanged"))

    assert seen == [1]

"""The durable commit point of the document API: one state.json holding the epoch, the generation and every document record.

It imports no index or model code, so a test can kill a child process at each write step cheaply."""

import fcntl
import json
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from citesearch.documents_editions import naming

LOCK_TIMEOUT_SECONDS = 10
STATE_VERSION = 1


class Busy(Exception):
    """The writer lock was not free within the timeout."""


def _step(name: str) -> None:
    """A seam the crash tests replace to kill the process between two write steps."""


@dataclass(frozen=True)
class Snapshot:
    epoch: str
    generation: int
    documents: Mapping[str, dict]
    embeddings: Mapping[str, str]
    live_tokens: Mapping[str, str] = field(init=False)
    retained: Mapping[str, dict] = field(init=False)
    naming: Mapping[str, set[str]] = field(init=False)  # id to the records that name it in a retain supersedes
    effective: Mapping[str, str] = field(init=False)  # id to the effective_date of its served revision, for the as_of pre-rank filter

    def __post_init__(self) -> None:
        live = {doc_id: entry["live"]["token"] for doc_id, entry in self.documents.items() if entry.get("live")}
        object.__setattr__(self, "live_tokens", live)
        retained = {
            doc_id: {key: entry["live"].get(key) for key in ("superseded_by", "valid_until")}
            for doc_id, entry in self.documents.items()
            if entry.get("live", {}).get("superseded_by")
        }
        object.__setattr__(self, "retained", retained)
        object.__setattr__(self, "naming", naming(self.documents))
        object.__setattr__(self, "effective", {doc_id: entry["live"].get("effective_date") or "" for doc_id, entry in self.documents.items() if entry.get("live")})

    @property
    def index_version(self) -> str:
        """Opaque to hosts. The epoch is new with each state file, so a rebuilt directory never repeats a value."""
        return f"{self.epoch}-{self.generation}"


class Draft:
    """The mutable copy a transaction edits. Nothing is written unless it was marked or bumped."""

    def __init__(self, snapshot: Snapshot):
        self.epoch, self.generation = snapshot.epoch, snapshot.generation
        self.naming = snapshot.naming  # as of the start of the transaction: every check runs before the draft changes
        self.documents: dict[str, dict] = deepcopy(dict(snapshot.documents))
        self.embeddings: dict[str, str] = dict(snapshot.embeddings)
        self.changed = False
        self._after_commit: list[Callable[[], None]] = []

    def after_commit(self, action: Callable[[], None]) -> None:
        """Runs once the new file is durable and the lock is still held: the place to delete what the old state alone named."""
        self._after_commit.append(action)

    def mark(self) -> None:
        """A change that readers cannot see yet: the version stays."""
        self.changed = True

    def bump(self) -> None:
        """A change readers can see: a new index_version."""
        self.generation += 1
        self.changed = True

    @property
    def index_version(self) -> str:
        return f"{self.epoch}-{self.generation}"

    def encode(self) -> bytes:
        body = {"version": STATE_VERSION, "epoch": self.epoch, "generation": self.generation, "embeddings": self.embeddings, "documents": self.documents}
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


class StateStore:
    def __init__(self, index_dir: Path, lock_timeout: float = LOCK_TIMEOUT_SECONDS):
        self.directory = Path(index_dir) / "documents"
        self.path = self.directory / "state.json"
        self._lock_timeout = lock_timeout
        self._thread_lock = threading.Lock()
        self._cached: tuple[tuple[int, int, int], Snapshot] | None = None

    def snapshot(self) -> Snapshot | None:
        """None when the directory has no state file. Parsed again only when the file's inode, mtime or size changes."""
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        key = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        cached = self._cached
        if cached and cached[0] == key:
            return cached[1]
        parsed = self._parse(self.path.read_bytes())
        self._cached = (key, parsed)
        return parsed

    @staticmethod
    def _parse(raw: bytes) -> Snapshot:
        body = json.loads(raw)
        return Snapshot(body["epoch"], body["generation"], body["documents"], body.get("embeddings", {}))

    @contextmanager
    def transaction(self) -> Iterator[Draft]:
        """Holds the thread lock and the file lock, so other threads and processes wait. The commit happens as the block ends."""
        deadline = time.monotonic() + self._lock_timeout
        if not self._thread_lock.acquire(timeout=self._lock_timeout):
            raise Busy
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with open(self.directory / ".lock", "a") as lock_file:
                self._flock(lock_file, deadline)
                for leftover in self.directory.glob("*.tmp"):
                    leftover.unlink(missing_ok=True)
                current = self.snapshot() or Snapshot(secrets.token_hex(8), 0, {}, {})
                draft = Draft(current)
                yield draft
                if draft.changed:
                    self._commit(draft)
                    for action in draft._after_commit:
                        action()
        finally:
            self._thread_lock.release()

    @staticmethod
    def _flock(lock_file, deadline: float) -> None:
        while True:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise Busy from None
                time.sleep(0.02)

    def _commit(self, draft: Draft) -> None:
        """Temp file, fsync, rename, fsync of the directory: a reader sees the old file or the new one."""
        temp = self.directory / f"state.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        try:
            with open(temp, "wb") as out:
                out.write(draft.encode())
                out.flush()
                _step("written")
                os.fsync(out.fileno())
            _step("synced")
            os.replace(temp, self.path)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        _step("renamed")
        fd = os.open(self.directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        _step("dir_synced")
        self._cached = None


@lru_cache
def _store_for(index_dir: str) -> StateStore:
    return StateStore(Path(index_dir))


def get_store(index_dir: Path) -> StateStore:
    """One store per directory in this process, so its thread lock and snapshot cache are shared."""
    return _store_for(str(index_dir))


def live_tokens(index_dir: Path) -> Mapping[str, str] | None:
    """Document id to the token of its served revision; None when the directory has no state file."""
    snapshot = get_store(index_dir).snapshot()
    return snapshot.live_tokens if snapshot else None


def retained_editions(index_dir: Path) -> Mapping[str, dict] | None:
    """Document id to its superseded_by and valid_until, for every served edition a later one replaced; None when there is no state file."""
    snapshot = get_store(index_dir).snapshot()
    return snapshot.retained if snapshot else None

"""Erasing Chroma bytes. collection.delete and VACUUM leave the text (sqlite embeddings_queue) and the vectors (hnsw data files) on disk. Only a copy of the surviving rows into a fresh store, then removal of the old store, erases them.

The swap moves Chroma's own entries in and out of INDEX_DIR. A journal says how far it got, so a start after a kill finishes or undoes it (recover_swap)."""

import json
import logging
import os
import re
import shutil
import threading
from pathlib import Path

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient

from citesearch import bm25_index, index
from citesearch.config import Settings

logger = logging.getLogger(__name__)
PAGE = 500
UUID_DIR = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
rows_lock = threading.Lock()  # held by whoever writes or removes rows, so a copy never misses a write


def _step(name: str) -> None:
    """A seam the crash tests replace to kill the swap between two steps."""


def _work(index_dir: Path) -> Path:
    return Path(index_dir) / "documents"


def _chroma_entries(directory: Path) -> list[str]:
    """Chroma's own files and segment directories: the rest of INDEX_DIR (the state, the texts) is ours."""
    return sorted(p.name for p in directory.iterdir() if p.name.startswith("chroma.sqlite3") or (p.is_dir() and UUID_DIR.fullmatch(p.name)))


def _clear_clients() -> None:
    """The caller holds the index cache lock."""
    index._index_cache.clear()
    SharedSystemClient.clear_system_cache()


def _forget_open_clients() -> None:
    with index._index_cache_lock:
        _clear_clients()
    bm25_index.drop_cache()


def _journal(work: Path, body: dict | None) -> None:
    path = work / "swap.json"
    if body is None:
        path.unlink(missing_ok=True)
    else:
        temp = path.with_suffix(".tmp")
        with open(temp, "wb") as out:
            out.write(json.dumps(body).encode())
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
    fd = os.open(work, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _count(directory: Path, name: str) -> int:
    SharedSystemClient.clear_system_cache()
    try:
        return chromadb.PersistentClient(path=str(directory)).get_collection(name, embedding_function=None).count()
    finally:
        SharedSystemClient.clear_system_cache()


def _move(names: list[str], source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (source / name).exists():
            os.replace(source / name, target / name)


def _undo(directory: Path, work: Path, journal: dict) -> None:
    """Puts the old store back: the new entries leave INDEX_DIR, the old ones return."""
    _clear_clients()
    old = work / "old-chroma"
    for name in journal["new"]:  # the old entries were moved out first, so what bears these names in INDEX_DIR is the new store
        path = directory / name
        shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
    _move(journal["old"], old, directory)
    shutil.rmtree(work / "rebuild", ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)
    _journal(work, None)


def _install(directory: Path, work: Path, journal: dict) -> None:
    """Holds the index cache lock from the first move to the check, so a reader that needs the store waits instead of creating an empty one in the gap. The BM25 lock is taken before it by a reader, so it is not taken inside."""
    bm25_index.drop_cache()
    try:
        with index._index_cache_lock:
            _install_locked(directory, work, journal)
    finally:
        bm25_index.drop_cache()


def _install_locked(directory: Path, work: Path, journal: dict) -> None:
    """From the phase the journal names: move the old store aside, move the new one in, check it, delete the old. Safe to repeat."""
    old, new = work / "old-chroma", work / "rebuild"
    if journal["phase"] == "moving_old":
        _clear_clients()
        _move(journal["old"], directory, old)
        _step("old_moved")
        journal["phase"] = "installing"
        _journal(work, journal)
    _move(journal["new"], new, directory)
    _step("installed")
    if _count(directory, journal["collection"]) != journal["expected"]:
        logger.error("purge: the rebuilt store does not hold the %d rows it should; the old store is put back", journal["expected"])
        _undo(directory, work, journal)
        raise RuntimeError("rebuilt store failed its check")
    _step("verified")
    shutil.rmtree(old, ignore_errors=True)
    shutil.rmtree(new, ignore_errors=True)
    _journal(work, None)
    _clear_clients()  # a reader opens the new store, not a handle to the old one


def recover_swap(settings: Settings) -> None:
    """At start, before anything opens Chroma: finishes a swap a kill cut short, or removes a copy that was never installed."""
    directory, work = Path(settings.index_dir), _work(settings.index_dir)
    path = work / "swap.json"
    if not path.exists():
        shutil.rmtree(work / "rebuild", ignore_errors=True)  # a copy killed before its journal: the old store never moved
        return
    journal = json.loads(path.read_bytes())
    logger.warning("purge: finishing a store swap that a kill interrupted (phase %s)", journal["phase"])
    try:
        _install(directory, work, journal)
    except RuntimeError:
        pass  # undone and logged: the purge stays hidden and the sweep tries again


def rebuild_without(settings: Settings, document_id: str) -> int:
    """Copies every row except this id's into a fresh store, swaps it in and deletes the old one. The caller holds rows_lock. Returns the rows kept."""
    directory, work = Path(settings.index_dir), _work(settings.index_dir)
    source = index.load_index(settings)._collection
    shutil.rmtree(work / "rebuild", ignore_errors=True)
    client = chromadb.PersistentClient(path=str(work / "rebuild"))
    target = client.get_or_create_collection(source.name, metadata=source.metadata, configuration=source.configuration, embedding_function=None)
    kept = offset = 0
    while True:
        page = source.get(include=["embeddings", "documents", "metadatas"], limit=PAGE, offset=offset)
        if not page["ids"]:
            break
        offset += len(page["ids"])
        keep = [i for i, meta in enumerate(page["metadatas"]) if (meta or {}).get("doc_id") != document_id]
        if keep:
            target.add(
                ids=[page["ids"][i] for i in keep], embeddings=[page["embeddings"][i] for i in keep],
                documents=[page["documents"][i] for i in keep], metadatas=[page["metadatas"][i] for i in keep],
            )  # fmt: skip
            kept += len(keep)
    SharedSystemClient.clear_system_cache()
    _step("built")
    journal = {"phase": "moving_old", "old": _chroma_entries(directory), "new": _chroma_entries(work / "rebuild"), "collection": source.name, "expected": kept}
    _journal(work, journal)
    _step("journal")
    _install(directory, work, journal)
    return kept

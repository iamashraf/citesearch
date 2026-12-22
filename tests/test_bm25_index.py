import logging
import pickle
import re
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from citesearch.bm25_index import ChromaReadError, get_bm25_index, score
from citesearch.config import ProviderConfig, Settings

SRC_DIR = Path(__file__).resolve().parent.parent / "src"

FIXTURE_CHUNKS = [
    Document(
        page_content="transformer attention mechanism explained in detail",
        metadata={"source": "a.pdf", "source_doc_id": "a", "chunk_index": 0},
    ),
    Document(
        page_content="gardening tips for spring flowers and soil",
        metadata={"source": "b.pdf", "source_doc_id": "b", "chunk_index": 0},
    ),
    # Third, unrelated doc: with only 2 docs, BM25's IDF formula degenerates
    # to exactly 0 when a term's document frequency is precisely half the
    # corpus (log(1.5) - log(1.5) == 0) -- this breaks that tie.
    Document(
        page_content="recipe for baking sourdough bread at home",
        metadata={"source": "c.pdf", "source_doc_id": "c", "chunk_index": 0},
    ),
]


def make_settings(tmp_path) -> Settings:
    return Settings(
        generator=ProviderConfig(provider="ollama", model="llama3.1:8b"),
        judge=ProviderConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="x"),
        index_dir=tmp_path / "index",
    )


def test_score_matches_keyword_despite_surrounding_punctuation(tmp_path, monkeypatch):
    chunks = [
        Document(
            page_content="LoRA: Low-Rank Adaptation of Large Language Models.",
            metadata={"source": "lora.pdf", "source_doc_id": "lora", "chunk_index": 0},
        ),
        Document(
            page_content="recipe for baking sourdough bread at home",
            metadata={"source": "c.pdf", "source_doc_id": "c", "chunk_index": 0},
        ),
        Document(
            page_content="gardening tips for spring flowers and soil",
            metadata={"source": "b.pdf", "source_doc_id": "b", "chunk_index": 0},
        ),
    ]
    settings = make_settings(tmp_path)
    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", lambda s: chunks)
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: len(chunks))

    scores = score("What is LoRA?", settings, k=10)

    by_source = {doc.metadata["source"]: s for doc, s in scores}
    assert by_source["lora.pdf"] > by_source["c.pdf"]
    assert by_source["lora.pdf"] > by_source["b.pdf"]


def test_score_ranks_keyword_matches_higher(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", lambda s: FIXTURE_CHUNKS)
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: len(FIXTURE_CHUNKS))

    scores = score("transformer attention", settings, k=10)

    by_source = {doc.metadata["source"]: s for doc, s in scores}
    assert by_source["a.pdf"] > by_source["b.pdf"]


EXECUTED = []


class _Poison:
    def __reduce__(self):
        return (EXECUTED.append, ("poison ran",))


def test_a_poisoned_valkey_value_is_never_read_or_executed(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    reads = []

    class PoisonedCache:
        def get(self, key):
            reads.append(key)
            return pickle.dumps(_Poison())

        def set(self, key, value, ex=None):
            reads.append(key)

    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", lambda s: FIXTURE_CHUNKS)
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: 5)
    monkeypatch.setattr("redis.Redis.from_url", lambda *a, **k: PoisonedCache())

    _, chunks = get_bm25_index(settings)

    assert chunks == FIXTURE_CHUNKS
    assert EXECUTED == []
    assert reads == []


def test_no_module_under_src_uses_pickle():
    offenders = [p.name for p in SRC_DIR.rglob("*.py") if re.search(r"\bpickle\b", p.read_text())]
    assert offenders == []


def test_score_returns_empty_list_for_an_empty_corpus(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", lambda s: [])
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: 0)

    assert score("anything", settings, k=10) == []


def test_score_clamps_k_to_corpus_size(tmp_path, monkeypatch):
    """bm25s.BM25.retrieve() raises ValueError if k exceeds the corpus size
    -- score() must clamp instead of propagating that crash."""
    settings = make_settings(tmp_path)
    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", lambda s: FIXTURE_CHUNKS)
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: 1)

    results = score("transformer attention", settings, k=1000)

    assert len(results) == len(FIXTURE_CHUNKS)


def test_score_respects_k(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", lambda s: FIXTURE_CHUNKS)
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: 1)

    results = score("transformer attention", settings, k=1)

    assert len(results) == 1


def test_score_returns_empty_list_for_an_empty_corpus_with_bm25s(tmp_path, monkeypatch):
    """bm25s.BM25().index([]) raises ValueError (verified) -- the empty-
    corpus guard must run before .index() is ever called, not rely on the
    library degrading gracefully."""
    settings = make_settings(tmp_path)
    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", lambda s: [])
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: 0)

    assert score("anything", settings, k=10) == []


def test_get_bm25_index_rebuilds_when_index_generation_changes_even_with_same_chunk_count(tmp_path, monkeypatch):
    """A content change that happens to produce the same number of chunks
    (e.g. a same-length edit) must still bust this cache -- chunk count
    alone can't distinguish it, which is why the cache key uses the
    index generation (bumped on every real write) instead."""
    settings = make_settings(tmp_path)
    calls = {"count": 0}
    generations = [2, 3]

    def fake_get_all_chunks(s):
        calls["count"] += 1
        return FIXTURE_CHUNKS

    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", fake_get_all_chunks)
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: generations.pop(0))

    get_bm25_index(settings)
    get_bm25_index(settings)

    assert calls["count"] == 2


def test_get_bm25_index_is_resident_in_process_across_calls(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    mock_get_all_chunks = Mock(return_value=FIXTURE_CHUNKS)
    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", mock_get_all_chunks)
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: 1)

    get_bm25_index(settings)
    get_bm25_index(settings)

    assert mock_get_all_chunks.call_count == 1


def test_get_bm25_index_does_not_collide_across_different_index_dirs_at_the_same_generation(tmp_path, monkeypatch):
    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", lambda s: FIXTURE_CHUNKS)
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: 0)
    settings_a = make_settings(tmp_path / "a")
    settings_b = make_settings(tmp_path / "b")

    first_bm25, _ = get_bm25_index(settings_a)
    second_bm25, _ = get_bm25_index(settings_b)

    assert first_bm25 is not second_bm25


def test_get_bm25_index_degrades_to_no_results_when_chroma_fails(tmp_path, monkeypatch, caplog):
    # Deliberately does not mock get_index_generation: the cache key must
    # be computable (it reads a local file, not Chroma) without going near
    # the broken get_all_chunks below, so this proves the fail-open fires
    # for a real Chroma outage, not just a mocked-around one.

    def boom(settings):
        raise RuntimeError("chroma unavailable")

    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", boom)

    with caplog.at_level(logging.WARNING):
        bm25, chunks = get_bm25_index(make_settings(tmp_path))

    assert bm25 is None
    assert chunks == []
    assert any("chroma" in record.message.lower() or "bm25" in record.message.lower() for record in caplog.records)


def test_score_raises_chroma_read_error_so_retrieve_can_flag_degradation(tmp_path, monkeypatch):

    def boom(settings):
        raise RuntimeError("chroma unavailable")

    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", boom)

    with pytest.raises(ChromaReadError):
        score("anything", make_settings(tmp_path), k=3)


def test_get_bm25_index_rebuilds_only_once_under_concurrent_misses(tmp_path, monkeypatch):
    """Two threads missing on the same generation at the same time must
    not each independently rebuild -- the second should block on the
    first's rebuild (the lock) and then reuse its result. Thread 1 is
    held inside the rebuild until thread 2 has had time to reach and
    block on the same lock; a broken (unlocked) implementation would let
    thread 2's rebuild run to completion immediately instead of blocking,
    so it would count 2 rebuilds and finish before thread 1 is released."""
    settings = make_settings(tmp_path)
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: 1)

    rebuild_count = {"n": 0}
    thread1_in_rebuild = threading.Event()
    release_thread1 = threading.Event()

    def slow_get_all_chunks(s):
        rebuild_count["n"] += 1
        thread1_in_rebuild.set()
        release_thread1.wait(timeout=5)
        return FIXTURE_CHUNKS

    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", slow_get_all_chunks)

    results = []

    def call():
        results.append(get_bm25_index(settings))

    t1 = threading.Thread(target=call)
    t1.start()
    assert thread1_in_rebuild.wait(timeout=5), "thread 1 never reached the rebuild"

    t2 = threading.Thread(target=call)
    t2.start()
    time.sleep(0.2)  # give thread 2 time to reach and block on the lock

    release_thread1.set()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert rebuild_count["n"] == 1
    assert results[0] is results[1]


def test_get_bm25_index_does_not_cache_a_transient_chroma_failure(tmp_path, monkeypatch):
    """A failure to read Chroma must not be cached in the resident cache --
    the next call should retry and succeed once Chroma recovers, not be
    stuck returning (None, []) for the rest of this generation (a real
    empty corpus -- no exception, just zero chunks -- is still cached
    correctly; only the failure path isn't). Found by this branch's own
    live smoke test: the in-process cache added in Task 1 caches whatever
    _rebuild_bm25_index returns unconditionally, including a degraded
    failure result."""
    settings = make_settings(tmp_path)
    monkeypatch.setattr("citesearch.bm25_index.get_index_generation", lambda s: 1)

    calls = {"n": 0}

    def flaky_get_all_chunks(s):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("chroma unavailable")
        return FIXTURE_CHUNKS

    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", flaky_get_all_chunks)

    first_bm25, first_chunks = get_bm25_index(settings)
    second_bm25, second_chunks = get_bm25_index(settings)

    assert first_bm25 is None
    assert first_chunks == []
    assert second_bm25 is not None
    assert second_chunks == FIXTURE_CHUNKS

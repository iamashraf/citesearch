"""Hybrid retrieval orchestration: vector + BM25 search merged by a
weighted blend, optional cross-encoder rerank."""

import logging
import time
from contextvars import ContextVar

from langchain_core.documents import Document
from opentelemetry import trace

from citesearch import metrics
from citesearch.access import DEFAULT_CALLER_LABELS, hidden_ids, servable, stamp
from citesearch.bm25_index import ChromaReadError
from citesearch.bm25_index import score as bm25_score
from citesearch.config import Settings
from citesearch.graph_retrieve import local_search
from citesearch.index import load_index
from citesearch.index_state import get_store
from citesearch.query_analyzer import QueryClassification, classify_query
from citesearch.reranker import DEFAULT_RERANKER_MODEL, get_reranker

logger = logging.getLogger(__name__)
# Candidates are filtered by label after search, so the pool is oversampled to keep restricted chunks from starving it.
OVERSAMPLE = 3
tracer = trace.get_tracer(__name__)
class VectorSearchFailed(Exception):
    """Raised, not swallowed, when fail_fast is set and the vector side fails."""


fail_fast: ContextVar[bool] = ContextVar("fail_fast", default=False)  # /v1/ground sets it: a vector failure raises, not a BM25-only fallback


class RetrievedChunks(list):
    """List of chunks; degraded is True when a retrieval side failed, so callers must not cache the result. scores holds each chunk's rerank score when reranking ran."""

    def __init__(self, chunks=(), degraded: bool = False, scores: list[float] | None = None):
        super().__init__(chunks)
        self.degraded = degraded
        self.scores = scores


def _doc_key(doc: Document) -> tuple[str, int]:
    return (doc.metadata["source_doc_id"], doc.metadata["chunk_index"])


def _normalize(hits: list[tuple[Document, float]]) -> dict[tuple[str, int], float]:
    """Min-max normalize one side's raw scores to [0, 1]; an all-equal pool
    normalizes to 1.0 for everyone rather than dividing by zero."""
    if not hits:
        return {}
    scores = [s for _, s in hits]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return {_doc_key(doc): 1.0 for doc, _ in hits}
    return {_doc_key(doc): (s - lo) / (hi - lo) for doc, s in hits}


def hybrid_merge(
    vector_hits: list[tuple[Document, float]],
    bm25_hits: list[tuple[Document, float]],
    alpha: float,
) -> list[tuple[Document, float]]:
    """Union of both sides (nothing found by only one side is dropped),
    blended as alpha*vector + (1-alpha)*bm25 after independent normalization,
    sorted descending."""
    vector_norm = _normalize(vector_hits)
    bm25_norm = _normalize(bm25_hits)

    docs_by_key: dict[tuple[str, int], Document] = {}
    for doc, _ in vector_hits:
        docs_by_key[_doc_key(doc)] = doc
    for doc, _ in bm25_hits:
        docs_by_key[_doc_key(doc)] = doc

    merged = [
        (doc, alpha * vector_norm.get(key, 0.0) + (1 - alpha) * bm25_norm.get(key, 0.0))
        for key, doc in docs_by_key.items()
    ]
    merged.sort(key=lambda pair: pair[1], reverse=True)
    return merged


def retrieve(
    query: str,
    settings: Settings,
    k: int = 5,
    search_query: str | None = None,
    labels: frozenset[str] = DEFAULT_CALLER_LABELS,
    include_superseded: bool = False,
    as_of: str | None = None,
) -> list[Document]:
    """Up to k chunks visible to the caller's labels (and in force on as_of, a UTC date, when given; filtered before merge and rerank) via hybrid (vector + BM25) search using search_query (falls back to query), optional rerank and classification/local graph search using query; [] if the index is empty. Global graph search is skipped: community summaries carry no labels."""

    snapshot = get_store(settings.index_dir).snapshot()  # read once: one request sees one set of live revisions and editions
    live, retained = (snapshot.live_tokens, snapshot.retained) if snapshot else (None, None)
    hidden = hidden_ids(retained, include_superseded, as_of, snapshot.effective if snapshot else None)

    def allowed(doc: Document) -> bool:
        return servable(doc, labels, live, retained, include_superseded, as_of)

    effective_search_query = search_query if search_query is not None else query
    classification = QueryClassification(label="local", entities=[])
    if settings.graph_enabled:
        try:
            classification = classify_query(query, settings)
        except Exception:
            logger.warning("Query classification failed; defaulting to local search.", exc_info=True)

    hybrid_start = time.monotonic()
    degraded = False
    with tracer.start_as_current_span("hybrid_retrieve"):
        with tracer.start_as_current_span("vector_search"):
            try:
                index = load_index(settings)
                # Chroma's distance is "lower = more similar"; negate so that, after
                # min-max normalization, the closest match ends up near 1.0 like BM25's
                # "higher = more relevant" scores, instead of inverting the ranking.
                vector_hits = [
                    (doc, -distance)
                    for doc, distance in index.similarity_search_with_score(
                        effective_search_query,
                        k=settings.candidate_pool_size * OVERSAMPLE,
                        **({"filter": {"doc_id": {"$nin": sorted(hidden)}}} if hidden else {}),  # before ranking: near-duplicate editions must not fill the pool
                    )
                    if allowed(doc)
                ][: settings.candidate_pool_size]
            except Exception:
                logger.warning("Vector search failed; falling back to BM25-only results.", exc_info=True)
                if fail_fast.get():
                    raise VectorSearchFailed from None
                vector_hits = []
                degraded = True
        with tracer.start_as_current_span("bm25_search"):
            # A score of 0 means "no keyword overlap at all" (e.g. an out-of-vocabulary
            # query) -- excluding it keeps that chunk from tying every other
            # zero-score chunk at normalized score 1.0 ("all equal" rule) and
            # crowding out real vector matches.
            try:
                bm25_hits = [
                    hit
                    for hit in sorted(
                        bm25_score(effective_search_query, settings, k=settings.candidate_pool_size * OVERSAMPLE, **({"exclude_ids": hidden} if hidden else {})),
                        key=lambda pair: pair[1],
                        reverse=True,
                    )
                    if hit[1] > 0 and allowed(hit[0])
                ][: settings.candidate_pool_size]
            except ChromaReadError:
                bm25_hits = []
                degraded = True

        candidates = [stamp(doc, retained) for doc, _ in hybrid_merge(vector_hits, bm25_hits, settings.hybrid_alpha)][
            : settings.candidate_pool_size
        ]
        if classification.entities:
            # Merged after the pool-size truncation, not before: vector_hits alone
            # already fills candidate_pool_size on any corpus of that size or larger,
            # so truncating after the union would silently drop every graph-only
            # match almost always. Prepended rather than appended so they also
            # survive candidates[:k] when rerank is off; the reranker scores each
            # candidate independently, so order doesn't matter to it.
            try:
                local_results = [doc for doc in local_search(classification.entities, settings) if allowed(doc)]
            except Exception:
                logger.warning("Local search failed; continuing with hybrid candidates only.", exc_info=True)
                local_results = []
            seen = {_doc_key(doc) for doc in candidates}
            candidates = [doc for doc in local_results if _doc_key(doc) not in seen] + candidates
        logger.info("Hybrid retrieve succeeded: %d candidates", len(candidates))
    metrics.retrieve_latency_seconds.record(time.monotonic() - hybrid_start)

    if settings.rerank_enabled:
        rerank_start = time.monotonic()
        with tracer.start_as_current_span("rerank"):
            reranked = get_reranker(DEFAULT_RERANKER_MODEL).rerank_scored(query, candidates, k)
            logger.info("Rerank succeeded: %d results", len(reranked))
        metrics.rerank_latency_seconds.record(time.monotonic() - rerank_start)
        return RetrievedChunks([doc for doc, _ in reranked], degraded, [score for _, score in reranked])
    return RetrievedChunks(candidates[:k], degraded)

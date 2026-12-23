"""as_of in the search itself: ids whose range misses the day are left out before ranking, and rows outside the document API fail closed."""

from langchain_core.documents import Document

from citesearch import retrieve as retrieve_module
from citesearch.index import load_index
from citesearch.retrieve import retrieve
from tests.test_documents_read import go_live, put_rows, record
from tests.test_editions_visibility import Pool, owned  # noqa: F401


def folder_row(text, **meta):
    return Document(page_content=text, metadata={"source": "f.md", "source_doc_id": "f", "chunk_index": 0, "labels": "public", **meta})


def test_sixty_editions_outside_the_range_cannot_crowd_out_the_one_inside(owned, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: Pool())
    settings = owned.model_copy(update={"candidate_pool_size": 5})
    current = record("fees-now", "# Fees\n\nThe late payment fee is 20 pounds.\n", effective_date="2025-01-01")
    put_rows(settings, current, "tc")
    go_live(settings, current, "tc", effective_date="2025-01-01")
    outside = set()
    for n in range(60):
        # 30 ended before the day and 30 start after it; all outrank the current edition for the query
        ended = n < 30
        old = record(f"fees-{n}", f"# Fees\n\nOLDEDITION late payment fee late payment fee {n}.\n", effective_date="2020-01-01" if ended else "2026-01-01")
        put_rows(settings, old, f"t{n}")
        extra = {"superseded_by": "fees-now", "valid_until": "2021-01-01"} if ended else {}
        go_live(settings, old, f"t{n}", effective_date=old.effective_date, **extra)
        outside.add(f"fees-{n}")
    seen = []
    real = retrieve_module.hybrid_merge

    def spy(vector_hits, bm25_hits, alpha):
        seen.extend(doc.metadata.get("doc_id") for doc, _ in [*vector_hits, *bm25_hits])
        return real(vector_hits, bm25_hits, alpha)

    monkeypatch.setattr(retrieve_module, "hybrid_merge", spy)

    got = retrieve("late payment fee", settings, k=3, as_of="2025-06-01")

    assert not outside & set(seen), "an edition outside the range reached the ranker"
    assert [c.metadata["doc_id"] for c in got] == ["fees-now"]
    assert seen, "the in-range edition never reached the ranker"


def test_the_pre_rank_filter_is_given_every_id_the_day_excludes(owned, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: Pool())
    old, new = record("fees-old", "# Fees\n\nOLDEDITION fee.\n", effective_date="2020-01-01"), record("fees-new", "# Fees\n\nThe fee.\n", effective_date="2025-01-01")
    put_rows(owned, old, "t1")
    put_rows(owned, new, "t2")
    go_live(owned, old, "t1", effective_date="2020-01-01", superseded_by="fees-new", valid_until="2021-01-01")
    go_live(owned, new, "t2", effective_date="2025-01-01")
    filters = []
    real = retrieve_module.load_index

    def spy_index(settings):
        index = real(settings)
        search = index.similarity_search_with_score
        index.similarity_search_with_score = lambda *a, **k: (filters.append(k.get("filter")), search(*a, **k))[1]
        return index

    monkeypatch.setattr(retrieve_module, "load_index", spy_index)

    retrieve("fee", owned, k=3, as_of="2025-06-01")
    retrieve("fee", owned, k=3, as_of="2025-06-01", include_superseded=True)

    assert filters and all(f == {"doc_id": {"$nin": ["fees-old"]}} for f in filters)  # include_superseded leaves it alone (E11)


def test_a_row_outside_the_document_api_is_never_returned_without_an_end_date(owned):  # E-38, E-59 provider half
    load_index(owned).add_documents(
        [folder_row("# Folder\n\nlate payment fee in a folder", effective_date="2025-03-01", superseded_by="new.md")], ids=["f:0"]
    )

    assert retrieve("late payment fee folder", owned, k=5, as_of="2025-06-01") == []
    (kept,) = retrieve("late payment fee folder", owned, k=5, include_superseded=True)
    assert kept.metadata["source_doc_id"] == "f"

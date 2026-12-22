import pytest
from langchain_core.documents import Document

from citesearch.index import build_index
from citesearch.retrieve import retrieve
from tests.test_retrieve import FakeCache, FakeEmbeddings, make_settings

PUBLIC = frozenset({"public"})
VERIFIED = frozenset({"public", "verified"})


def _doc(text, doc_id, labels, superseded_by=""):
    return Document(
        page_content=text,
        metadata={"source": f"{doc_id}.md", "source_doc_id": doc_id, "labels": labels, "superseded_by": superseded_by},
    )


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: FakeEmbeddings())
    monkeypatch.setattr("citesearch.bm25_index.get_cache_client", lambda settings: FakeCache())
    s = make_settings(tmp_path)
    build_index(
        [
            _doc("apples are red fruit", "pub", "public"),
            _doc("bananas are yellow fruit", "sec", "verified"),
            _doc("rockets launch into space", "old", "public", superseded_by="new.md"),
        ],
        s,
    )
    return s


def _ids(docs):
    return {d.metadata["source_doc_id"] for d in docs}


def test_public_caller_never_sees_verified_or_superseded(settings):
    assert _ids(retrieve("bananas are yellow fruit", settings, k=5)) == {"pub"}


def test_verified_caller_sees_verified_but_not_superseded(settings):
    assert _ids(retrieve("bananas are yellow fruit", settings, k=5, labels=VERIFIED)) == {"pub", "sec"}


def test_include_superseded_shows_superseded(settings):
    got = retrieve("rockets launch into space", settings, k=5, labels=PUBLIC, include_superseded=True)
    assert "old" in _ids(got)


def test_caller_with_no_labels_sees_nothing(settings):
    assert list(retrieve("apples are red fruit", settings, k=5, labels=frozenset())) == []


def test_unlabelled_chunk_is_hidden_from_everyone(tmp_path, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: FakeEmbeddings())
    monkeypatch.setattr("citesearch.bm25_index.get_cache_client", lambda settings: FakeCache())
    s = make_settings(tmp_path)
    build_index([_doc("apples are red fruit", "x", "")], s)
    assert list(retrieve("apples are red fruit", s, k=5, labels=VERIFIED)) == []


def test_restricted_chunks_cannot_crowd_out_visible_ones(tmp_path, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: FakeEmbeddings())
    monkeypatch.setattr("citesearch.bm25_index.get_cache_client", lambda settings: FakeCache())
    s = make_settings(tmp_path).model_copy(update={"candidate_pool_size": 2})
    build_index(
        [
            _doc("apples are red fruit", "s1", "verified"),
            _doc("bananas are yellow fruit", "s2", "verified"),
            _doc("rockets launch into space", "p", "public"),
        ],
        s,
    )
    assert _ids(retrieve("apples are red fruit", s, k=2)) == {"p"}


def test_local_graph_results_are_filtered(tmp_path, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: FakeEmbeddings())
    monkeypatch.setattr("citesearch.bm25_index.get_cache_client", lambda settings: FakeCache())
    from citesearch.query_analyzer import QueryClassification

    s = make_settings(tmp_path).model_copy(update={"graph_enabled": True, "neo4j_password": "pw-unique-123"})
    leak = Document(
        page_content="secret", metadata={"source": "s.md", "source_doc_id": "s", "chunk_index": 0, "labels": "verified"}
    )
    monkeypatch.setattr("citesearch.retrieve.classify_query", lambda q, st: QueryClassification(label="local", entities=["e"]))
    monkeypatch.setattr("citesearch.retrieve.local_search", lambda e, st: [leak])
    assert list(retrieve("apples are red fruit", s, k=5)) == []


def test_global_classification_falls_through_to_labelled_hybrid(tmp_path, monkeypatch):
    from citesearch.query_analyzer import QueryClassification

    s = make_settings(tmp_path).model_copy(update={"graph_enabled": True, "neo4j_password": "pw-unique-123"})
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: FakeEmbeddings())
    monkeypatch.setattr("citesearch.bm25_index.get_cache_client", lambda settings: FakeCache())
    monkeypatch.setattr("citesearch.retrieve.classify_query", lambda q, st: QueryClassification(label="global", entities=[]))
    build_index([_doc("apples are red fruit", "p", "public")], s)
    assert _ids(retrieve("apples are red fruit", s, k=5)) == {"p"}

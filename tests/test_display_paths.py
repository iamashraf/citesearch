from langchain_core.documents import Document

from citesearch.answer import _compute_answer, _dispatch, format_context
from citesearch.config import ProviderConfig, Settings
from citesearch.index import build_index, list_sources
from citesearch.ingest import display_source
from citesearch.router import Route
from tests.test_retrieve import FakeCache, FakeEmbeddings


def test_display_source_relative_to_docs_dir(tmp_path):
    docs = tmp_path / "docs"
    assert display_source(str(docs / "sub" / "a.md"), docs) == "sub/a.md"


def test_display_source_basename_outside_docs_dir(tmp_path):
    assert display_source("/Users/someone/private/a.md", tmp_path / "docs") == "a.md"
    assert display_source("/Users/someone/private/a.md") == "a.md"


def test_display_source_leaves_urls_and_plain_names_alone(tmp_path):
    assert display_source("https://example.com/a/b.pdf", tmp_path) == "https://example.com/a/b.pdf"
    assert display_source("community-0", tmp_path) == "community-0"
    assert display_source("a.pdf", tmp_path) == "a.pdf"


def _settings(tmp_path):
    return Settings(
        generator=ProviderConfig(provider="ollama", model="llama3.1:8b"),
        judge=ProviderConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="x"),
        index_dir=tmp_path / "index",
        docs_dir=tmp_path / "docs",
    )


def test_format_context_hides_absolute_paths(tmp_path):
    chunk = Document(page_content="t", metadata={"source": str(tmp_path / "docs" / "a.md")})
    out = format_context([chunk], tmp_path / "docs")
    assert "(source: a.md)" in out and str(tmp_path) not in out


def test_citations_are_display_paths(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    chunk = Document(page_content="c", metadata={"source": "/Users/me/secret/docs/a.md"})
    monkeypatch.setattr("citesearch.answer.retrieve", lambda *a, **k: [chunk])

    class FakeClient:
        def generate_structured(self, prompt, schema, system=None):
            from citesearch.llm import StructuredJSONResult

            return StructuredJSONResult(
                data={"grounded": True, "answer": "x [1]", "citations": [1]}, input_tokens=None, output_tokens=None
            )

    monkeypatch.setattr("citesearch.answer.get_llm_client", lambda config: FakeClient())
    result = _compute_answer("q", settings, 5)
    assert result.citations == ["a.md"]
    assert "/Users/" not in result.context


def test_meta_reply_hides_absolute_paths(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    monkeypatch.setattr(
        "citesearch.answer.route", lambda q, h, s: Route("meta", "", "", "rules")
    )
    monkeypatch.setattr(
        "citesearch.answer.list_sources",
        lambda s, *a, **kw: [str(tmp_path / "docs" / "a.md"), "/Users/me/x/b.md", "https://e.com/c.pdf"],
    )
    result = _dispatch("what docs?", [], settings, 5, use_cache=False)
    assert "/Users/" not in result.text and str(tmp_path) not in result.text
    assert "- a.md" in result.text and "- b.md" in result.text and "https://e.com/c.pdf" in result.text


def test_list_sources_only_lists_visible_documents(tmp_path, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: FakeEmbeddings())
    monkeypatch.setattr("citesearch.bm25_index.get_cache_client", lambda settings: FakeCache())
    settings = _settings(tmp_path)

    def d(text, doc_id, labels, sup=""):
        return Document(
            page_content=text,
            metadata={"source": f"{doc_id}.md", "source_doc_id": doc_id, "labels": labels, "superseded_by": sup},
        )

    build_index(
        [
            d("apples are red fruit", "pub", "public"),
            d("bananas are yellow fruit", "sec", "verified"),
            d("rockets launch into space", "old", "public", "new.md"),
        ],
        settings,
    )
    assert list_sources(settings, frozenset({"public"})) == ["pub.md"]
    assert list_sources(settings, frozenset({"public", "verified"})) == ["pub.md", "sec.md"]
    assert list_sources(settings, frozenset({"public"}), include_superseded=True) == ["old.md", "pub.md"]
    assert list_sources(settings) == ["old.md", "pub.md", "sec.md"]

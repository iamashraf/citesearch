import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from citesearch.api import app
from citesearch.config import get_settings
from citesearch.index import build_index
from tests.test_ground import AUTH, BODY, TOKEN, make_settings
from tests.test_retrieve import FakeCache


class HashEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return [float(len(text) % 7 + 1), float(sum(map(ord, text)) % 5 + 1), 1.0]


def _doc(text, doc_id, labels, **meta):
    return Document(
        page_content=text,
        metadata={"source": f"{doc_id}.md", "source_doc_id": doc_id, "labels": labels, "content_format": "markdown", **meta},
    )


@pytest.fixture
def indexed(tmp_path, monkeypatch, dependency_overrides):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: HashEmbeddings())
    monkeypatch.setattr("citesearch.bm25_index.get_cache_client", lambda settings: FakeCache())
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN)
    settings = make_settings(index_dir=tmp_path / "index", rerank_enabled=False, docs_dir=tmp_path, ground_token_file=token_file)
    dependency_overrides[get_settings] = lambda: settings
    build_index(
        [
            _doc("# Policy\n\n## Refunds\n\nRefunds are paid within 14 days.", "pub", "public", effective_date="2026-01-15"),
            _doc("# Staff\n\nSalary bands are internal.", "sec", "hr"),
            _doc("# Old\n\nRefunds took 30 days.", "old", "public", superseded_by="pub.md"),
        ],
        settings,
    )
    return settings


def test_real_index_returns_heading_stripped_evidence_and_hides_the_rest(indexed):
    body = TestClient(app, headers=AUTH).post("/v1/ground", json={**BODY, "query": "refunds paid days", "max_items": 5}).json()

    assert body["status"] == "found"
    assert [item["document_id"] for item in body["evidence"]] == ["pub.md"]
    (item,) = body["evidence"]
    assert item["text"] == "Refunds are paid within 14 days."
    assert item["heading_path"] == "Policy > Refunds"
    assert item["effective_date"] == "2026-01-15"
    assert body["index_version"] == "1"


def test_capabilities_list_the_labels_present_in_the_index(indexed):
    body = TestClient(app, headers=AUTH).get("/v1/capabilities").json()

    assert body["labels"] == ["hr", "public"]
    assert body["index_version"] == "1"

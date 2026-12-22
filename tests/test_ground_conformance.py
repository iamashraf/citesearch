"""The host-side rules of the grounding contract, checked against a real tiny index."""

import asyncio
import hashlib
import logging
import threading
import unicodedata
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from citesearch import ground
from citesearch.api import app
from citesearch.index import build_index
from citesearch.retrieve import RetrievedChunks
from tests.test_ground import AUTH, BODY, TOKEN, chunk, error_body, make_settings
from tests.test_ground_index import HashEmbeddings
from tests.test_retrieve import FakeCache

SECRET_QUERY = "zebra-quartz-secret refunds paid days"
SOURCES = {
    "pub": ("public", "# Policy\n\n## Refunds\n\nRefunds are paid within 14 days.", {"effective_date": "2026-01-15"}),
    "hr_eu": ("hr|eu", "# Leave\n\nParental   leave is\n26 weeks in the EU.", {"effective_date": "2025-06-01"}),
    "nolabels": ("", "# Memo\n\nRefunds memo nobody may read.", {}),
    "old": ("public", "# Old\n\nRefunds took 30 days.", {"superseded_by": "pub.md", "effective_date": "2024-01-01"}),
    "dateless": ("public", "# Shipping\n\nShipping takes five days.", {}),
}


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: HashEmbeddings())
    monkeypatch.setattr("citesearch.bm25_index.get_cache_client", lambda settings: FakeCache())
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN)
    settings = make_settings(
        index_dir=tmp_path / "index", rerank_enabled=False, docs_dir=tmp_path, ground_token_file=token_file
    )
    monkeypatch.setattr("citesearch.ground.get_settings", lambda: settings)
    ground._slots.cache_clear()
    build_index(
        [
            Document(
                page_content=text,
                metadata={"source": f"{name}.md", "source_doc_id": name, "labels": labels, "content_format": "markdown", **meta},
            )
            for name, (labels, text, meta) in SOURCES.items()
        ],
        settings,
    )
    return settings


@pytest.fixture
def client(indexed):
    return TestClient(app, headers=AUTH)


def ground_call(client, labels, **overrides):
    return client.post("/v1/ground", json={**BODY, "query": "refunds paid days", "labels": labels, "max_items": 10, **overrides})


def visible_docs(client, labels, **overrides):
    return {item["document_id"] for item in ground_call(client, labels, **overrides).json()["evidence"]}


def host_norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def test_unlabelled_documents_are_visible_to_nobody(client):
    for labels in (["public"], ["public", "hr", "eu"], [""], ["unlabelled"]):
        assert "nolabels.md" not in visible_docs(client, labels)


def test_a_document_needs_all_its_labels_in_the_request(client):
    assert "hr_eu.md" not in visible_docs(client, ["hr"])
    assert "hr_eu.md" not in visible_docs(client, ["eu", "public"])
    assert "hr_eu.md" in visible_docs(client, ["hr", "eu"])
    assert "hr_eu.md" in visible_docs(client, ["eu", "public", "hr"])


def test_unknown_labels_grant_nothing(client):
    response = ground_call(client, ["no-such-label"])

    assert response.status_code == 200
    assert (response.json()["status"], response.json()["evidence"]) == ("none", [])


def test_labels_order_and_duplicates_do_not_change_the_answer(client):
    assert visible_docs(client, ["hr", "eu", "public"]) == visible_docs(client, ["public", "eu", "hr", "hr"])


def test_superseded_documents_are_hidden_unless_asked_for(client):
    assert "old.md" not in visible_docs(client, ["public"])
    assert "old.md" in visible_docs(client, ["public"], include_superseded=True)


def test_evidence_text_is_verbatim_and_its_sha256_is_recomputable_by_the_host(client):
    evidence = ground_call(client, ["public", "hr", "eu"], include_superseded=True).json()["evidence"]

    assert evidence
    for item in evidence:
        source = host_norm(SOURCES[item["document_id"].removesuffix(".md")][1])
        assert item["text"] == host_norm(item["text"])
        assert item["text"] in source
        assert item["sha256"] == hashlib.sha256(host_norm(item["text"]).encode()).hexdigest()


def test_every_evidence_item_has_the_contract_keys_and_a_date_or_null(client):
    evidence = ground_call(client, ["public", "hr", "eu"], include_superseded=True).json()["evidence"]

    for item in evidence:
        assert {"id", "text", "document_id", "labels", "sha256", "effective_date", "superseded_by"} <= item.keys()
        assert item["effective_date"] is None or len(item["effective_date"]) == 10
        assert not Path(item["document_id"]).is_absolute()
    assert next(i for i in evidence if i["document_id"] == "dateless.md")["effective_date"] is None


def test_none_is_a_final_200_and_carries_a_reason(client):
    body = ground_call(client, ["no-such-label"]).json()

    assert body["status"] == "none"
    assert body["reason"] == "not_in_corpus"
    assert body["evidence"] == []


def test_a_down_index_is_5xx_never_a_200_none(client, monkeypatch):
    def down(*args, **kwargs):
        raise ConnectionError("chroma down")

    monkeypatch.setattr("citesearch.retrieve.load_index", down)
    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", down)

    response = ground_call(client, ["public"])

    assert response.status_code == 503
    assert error_body(response) == {"error": "unavailable"}


def test_the_503_body_is_the_same_for_every_cause(client, indexed, monkeypatch):
    bodies = []

    def boom(*args, **kwargs):
        raise RuntimeError("secret internals " + SECRET_QUERY)

    monkeypatch.setattr("citesearch.ground.retrieve", boom)
    bodies.append(ground_call(client, ["public"]))
    monkeypatch.setattr("citesearch.ground.retrieve", lambda *a, **k: RetrievedChunks([chunk()], degraded=True))
    bodies.append(ground_call(client, ["public"]))
    indexed.ground_token_file = None
    bodies.append(ground_call(client, ["public"]))

    assert {response.status_code for response in bodies} == {503}
    assert {response.json()["error"] for response in bodies} == {"unavailable"}
    assert all(set(response.json()) == {"error", "request_id"} for response in bodies)


def test_an_over_long_query_is_422_not_a_200(client):
    assert ground_call(client, ["public"], query="q" * 301).status_code == 422


def test_no_query_text_or_token_reaches_the_logs(client, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    wrong = "wrong-token-value"
    ground_call(client, ["public"], query=SECRET_QUERY)
    ground_call(client, ["no-such-label"], query=SECRET_QUERY)
    ground_call(client, ["public"], query=SECRET_QUERY + "x" * 300)
    client.post("/v1/ground", json={**BODY, "query": SECRET_QUERY}, headers={"Authorization": f"Bearer {wrong}"})
    client.get("/v1/capabilities")

    def down(*args, **kwargs):
        raise ConnectionError("chroma down")

    monkeypatch.setattr("citesearch.retrieve.load_index", down)
    monkeypatch.setattr("citesearch.bm25_index.get_all_chunks", down)
    ground_call(client, ["public"], query=SECRET_QUERY)

    assert "zebra-quartz" not in caplog.text
    assert wrong not in caplog.text
    assert TOKEN not in caplog.text


async def test_over_capacity_is_429_with_retry_after(indexed, monkeypatch):
    indexed.ground_max_concurrency = 1
    ground._slots.cache_clear()
    gate, started = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        started.set()
        gate.wait(5)
        return RetrievedChunks([])

    monkeypatch.setattr("citesearch.ground.retrieve", slow)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test", headers=AUTH) as aclient:
        first = asyncio.ensure_future(aclient.post("/v1/ground", json=BODY))
        assert await asyncio.to_thread(started.wait, 5)

        response = await aclient.post("/v1/ground", json=BODY)

        assert response.status_code == 429
        assert int(response.headers["Retry-After"]) >= 1
        gate.set()
        assert (await first).status_code == 200
    ground._slots.cache_clear()

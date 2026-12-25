"""The rules of the grounding contract (v0.2 CASES.md provider checks), checked against a real tiny index."""

import asyncio
import hashlib
import logging
import re
import threading
import time
import unicodedata
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from citesearch import ground_service
from citesearch.config import get_settings
from citesearch.deps import get_retriever
from citesearch.index import build_index
from citesearch.ingest import make_source_doc_id
from citesearch.retrieve import RetrievedChunks
from tests.test_ground import AUTH, BODY, FINAL_REASONS, ID_PATTERN, TOKEN, TRACE_ID, TRACEPARENT, TRANSIENT_REASONS, call_logs, chunk, error_body, make_settings
from tests.test_ground_index import HashEmbeddings

ERROR_KEYS = {"error", "field", "retry_after_ms", "request_id"}
SECRET_QUERY = "zebra-quartz-secret refunds paid days"
SOURCES = {
    "pub": ("public", "# Policy\n\n## Refunds\n\nRefunds are paid within 14 days.", {"effective_date": "2026-01-15"}),
    "hr_eu": ("hr|eu", "# Leave\n\nParental   leave is\n26 weeks in the EU.", {"effective_date": "2025-06-01"}),
    "nolabels": ("", "# Memo\n\nRefunds memo nobody may read.", {}),
    "old": ("public", "# Old\n\nRefunds took 30 days.", {"superseded_by": "pub.md", "effective_date": "2024-01-01"}),
    "dateless": ("public", "# Shipping\n\nShipping takes five days.", {}),
}


@pytest.fixture
def indexed(tmp_path, monkeypatch, dependency_overrides):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: HashEmbeddings())
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN)
    settings = make_settings(
        index_dir=tmp_path / "index", rerank_enabled=False, docs_dir=tmp_path, ground_token_file=token_file
    )
    dependency_overrides[get_settings] = lambda: settings
    ground_service._slots.cache_clear()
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
def client(app, indexed):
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


def test_the_503_body_is_the_same_for_every_cause(client, indexed, monkeypatch, dependency_overrides):
    bodies = []

    def boom(*args, **kwargs):
        raise RuntimeError("secret internals " + SECRET_QUERY)

    dependency_overrides[get_retriever] = lambda: boom
    bodies.append(ground_call(client, ["public"]))
    dependency_overrides[get_retriever] = lambda: lambda *a, **k: RetrievedChunks([chunk()], degraded=True)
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


async def test_over_capacity_is_503_overloaded_with_retry_after(app, indexed, monkeypatch, dependency_overrides):  # E-47
    indexed.ground_max_concurrency = 1
    ground_service._slots.cache_clear()
    gate, started = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        started.set()
        gate.wait(5)
        return RetrievedChunks([])

    dependency_overrides[get_retriever] = lambda: slow
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test", headers=AUTH) as aclient:
        first = asyncio.ensure_future(aclient.post("/v1/ground", json=BODY))
        assert await asyncio.to_thread(started.wait, 5)

        response = await aclient.post("/v1/ground", json=BODY)

        assert (response.status_code, response.json()["error"]) == (503, "overloaded")
        assert int(response.headers["Retry-After"]) >= 1
        assert set(response.json()) <= ERROR_KEYS
        gate.set()
        assert (await first).status_code == 200
    ground_service._slots.cache_clear()


def test_b1_unknown_fields_are_ignored_and_an_unsupported_narrowing_field_is_422(client):
    assert ground_call(client, ["public"], future_field={"x": 1}).status_code == 200

    response = ground_call(client, ["public"], tags=["x"])

    assert response.status_code == 422
    assert error_body(response) == {"error": "unsupported_field", "field": "tags"}
    assert client.get("/v1/capabilities").json()["supports"]["tags"] is False


def test_b1_as_of_is_declared_and_honoured(client):
    assert client.get("/v1/capabilities").json()["supports"]["as_of"] is True
    assert ground_call(client, ["public"], as_of="2026-01-01").status_code == 200


def test_b3_status_is_closed_and_every_none_has_a_reason_from_a_contract_class(client):
    replies = [ground_call(client, ["public"]).json(), ground_call(client, ["no-such-label"]).json()]

    assert {r["status"] for r in replies} == {"found", "none"}
    assert all(r["reason"] in FINAL_REASONS | TRANSIENT_REASONS for r in replies if r["status"] == "none")
    assert all("reason" not in r for r in replies if r["status"] == "found")


def test_b4_ids_match_the_pattern_are_unique_and_stable_across_a_rebuild(client, indexed):
    ids = [i["id"] for i in ground_call(client, ["public", "hr", "eu"]).json()["evidence"]]
    build_index(
        [Document(page_content=text, metadata={"source": f"{n}.md", "source_doc_id": n, "labels": labels, "content_format": "markdown", **meta}) for n, (labels, text, meta) in SOURCES.items()],
        indexed,
    )

    assert len(ids) == len(set(ids)) > 1
    assert all(re.fullmatch(ID_PATTERN, i) for i in ids)
    assert sorted(i["id"] for i in ground_call(client, ["public", "hr", "eu"]).json()["evidence"]) == sorted(ids)


def test_b4_same_file_name_in_two_directories_gives_two_ids(indexed):
    ids = {
        ground_service._evidence(chunk(doc_id=make_source_doc_id(path)), None, indexed)["id"]
        for path in ("cards/fees.md", "loans/fees.md")
    }

    assert len(ids) == 2


def test_b5_contract_is_major_dot_minor_and_the_path_is_v1(client):
    caps = client.get("/v1/capabilities")

    assert re.fullmatch(r"\d+\.\d+", caps.json()["contract"])
    assert caps.json()["contract"] == "0.6"
    assert client.post("/v2/ground", json=BODY).status_code == 404


def test_s1_error_bodies_match_the_schema_and_use_a_listed_status(client, indexed):
    listed = {400, 401, 403, 404, 413, 415, 422, 429, 500, 502, 503, 504}
    unauthorised = client.post("/v1/ground", json=BODY, headers={"Authorization": "Bearer wrong"})
    invalid = ground_call(client, ["public"], deadline_ms=0)
    indexed.ground_token_file = None
    unavailable = ground_call(client, ["public"])

    for response in (unauthorised, invalid, unavailable):
        assert response.status_code in listed
        assert set(response.json()) <= ERROR_KEYS
        assert isinstance(response.json()["error"], str)
    assert int(unavailable.headers["Retry-After"]) >= 1


def test_s2_max_items_above_the_limit_is_clamped_never_rejected(client, indexed):
    indexed.ground_max_items = 2

    response = ground_call(client, ["public"], max_items=500)

    assert response.status_code == 200
    assert len(response.json()["evidence"]) <= client.get("/v1/capabilities").json()["limits"]["max_items"] == 2
    assert "truncated" in response.json()["notes"]


def test_s3_capabilities_and_replies_carry_index_version_and_supports(client):
    caps = client.get("/v1/capabilities").json()

    assert caps["index_version"] == ground_call(client, ["public"]).json()["index_version"]
    assert caps["supports"] == {"draft": False, "as_of": True, "include_superseded": True, "tags": False}


def test_s8_notes_is_a_list_of_strings_and_a_skipped_rerank_is_noted(client):
    notes = ground_call(client, ["public"]).json()["notes"]

    assert notes == ["rerank_skipped"]
    assert all(isinstance(n, str) for n in notes)


async def test_s9_a_longer_deadline_is_clamped_and_the_reply_arrives_by_it(app, indexed, monkeypatch, dependency_overrides):
    indexed.ground_max_deadline_ms = 50
    gate = threading.Event()
    dependency_overrides[get_retriever] = lambda: lambda *a, **k: gate.wait(5) and RetrievedChunks([])
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test", headers=AUTH) as aclient:
        started = time.monotonic()
        response = await aclient.post("/v1/ground", json={**BODY, "deadline_ms": 600_000})

    gate.set()
    assert time.monotonic() - started < 2
    assert (response.status_code, response.json()["status"], response.json()["reason"]) == (200, "none", "deadline")
    assert ground_service.capabilities(indexed)["limits"]["max_deadline_ms"] == 50


def test_s10_trace_id_reaches_the_log_and_request_id_the_reply(client, caplog):
    caplog.set_level(logging.INFO)

    body = client.post("/v1/ground", json=BODY, headers={"traceparent": TRACEPARENT}).json()

    assert TRACE_ID in call_logs(caplog)[0]
    assert body["request_id"] in call_logs(caplog)[0]

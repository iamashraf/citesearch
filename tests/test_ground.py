import asyncio
import hashlib
import json
import logging
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import requests
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from citesearch import ground_service
from citesearch.bm25_index import ChromaReadError
from citesearch.config import ProviderConfig, Settings, get_settings
from citesearch.deps import get_retriever
from citesearch.ground_breaker import Breaker
from citesearch.embeddings import OLLAMA_EMBED_TIMEOUT_SECONDS, OllamaEmbeddings, embed_query_cap
from citesearch.retrieve import RetrievedChunks, fail_fast

REAL_POST = requests.post
ID_PATTERN = r"^[a-z][a-z0-9_-]{0,31}:[A-Za-z0-9._:@#/-]{1,200}$"
FINAL_REASONS = {"not_in_corpus", "below_gate", "refused", "unanchored", "input_too_long"}
TRANSIENT_REASONS = {"deadline", "step_limit"}
QUERY = "what is the refund window"
BODY = {"query": QUERY, "labels": ["public"], "deadline_ms": 2000}
TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def make_settings(**overrides) -> Settings:
    return Settings(
        generator=ProviderConfig(provider="ollama", model="llama3.1:8b"),
        judge=ProviderConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="x"),
        **overrides,
    )


def chunk(text="Refunds are paid within 14 days.", doc_id="abc", index=0, **meta) -> Document:
    metadata = {
        "source": "/srv/docs/policy/refunds.md",
        "source_doc_id": doc_id,
        "chunk_index": index,
        "labels": "public",
        "effective_date": "2026-01-15",
        "superseded_by": "",
        **meta,
    }
    return Document(page_content=text, metadata=metadata)


@pytest.fixture
def use_settings(monkeypatch, tmp_path, dependency_overrides):
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")

    def use(**overrides) -> Settings:
        s = make_settings(docs_dir=Path("/srv/docs"), ground_token_file=token_file, **overrides)
        dependency_overrides[get_settings] = lambda: s
        return s

    monkeypatch.setattr("citesearch.ground_service.get_index_version", lambda settings: "7")
    return use


@pytest.fixture
def fake_retrieve(monkeypatch, use_settings, dependency_overrides):
    use_settings()
    calls = []
    result = {"chunks": RetrievedChunks([chunk()])}

    def fake(query, settings, k=5, search_query=None, labels=frozenset(), include_superseded=False, as_of=None):
        calls.append({"query": query, "settings": settings, "k": k, "labels": labels, "include_superseded": include_superseded, "as_of": as_of})
        return result["chunks"]

    dependency_overrides[get_retriever] = lambda: fake
    fake.calls, fake.result = calls, result
    return fake


@pytest.fixture
def client(app):
    return TestClient(app, headers=AUTH)


def error_body(response) -> dict:
    """The body minus the per-call request_id."""
    return {k: v for k, v in response.json().items() if k != "request_id"}


def post(client, **overrides):
    return client.post("/v1/ground", json={**BODY, **overrides})


def test_found_returns_verbatim_hashed_labelled_evidence(client, fake_retrieve):
    response = post(client)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "found"
    assert body["index_version"] == "7"
    assert body["provider"]["name"] == "citesearch"
    assert body["provider"]["version"]
    (item,) = body["evidence"]
    assert item["id"] == "citesearch:abc#0"
    assert item["text"] == "Refunds are paid within 14 days."
    assert item["sha256"] == hashlib.sha256(item["text"].encode()).hexdigest()
    assert item["labels"] == ["public"]
    assert item["effective_date"] == "2026-01-15"
    assert item["superseded_by"] is None


def test_evidence_ids_match_the_contract_pattern_and_are_stable_per_chunk(client, fake_retrieve):
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk(doc_id="0a1b2c3d4e5f", index=12)], scores=[0.9])
    first = post(client).json()["evidence"]
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk("other text", doc_id="0a1b2c3d4e5f", index=12)], scores=[0.1])
    second = post(client).json()["evidence"]

    assert re.fullmatch(ID_PATTERN, first[0]["id"])
    assert first[0]["id"] == second[0]["id"] == "citesearch:0a1b2c3d4e5f#12"


def test_a_chunk_returned_twice_is_one_evidence_item(client, fake_retrieve):
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk(), chunk(), chunk(index=1)], scores=[0.9, 0.8, 0.7])

    ids = [item["id"] for item in post(client).json()["evidence"]]

    assert ids == ["citesearch:abc#0", "citesearch:abc#1"]


def test_document_id_is_a_display_path_never_absolute(client, fake_retrieve):
    (item,) = post(client).json()["evidence"]

    assert item["document_id"] == "policy/refunds.md"


def test_text_is_nfkc_and_whitespace_normalised_before_hashing(client, fake_retrieve):
    raw = "Fees:\n\n  \N{LATIN SMALL LIGATURE FI}ve   euros\N{NO-BREAK SPACE}only"
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk(raw)])

    (item,) = post(client).json()["evidence"]

    expected = " ".join(unicodedata.normalize("NFKC", raw).split())
    assert item["text"] == expected == "Fees: five euros only"
    assert item["sha256"] == hashlib.sha256(expected.encode()).hexdigest()


def test_markdown_heading_prefix_is_stripped_and_reported_as_heading_path(client, fake_retrieve):
    fake_retrieve.result["chunks"] = RetrievedChunks(
        [chunk("Policy > Refunds\nRefunds are paid within 14 days.", **{"Header 1": "Policy", "Header 2": "Refunds"})]
    )

    (item,) = post(client).json()["evidence"]

    assert item["text"] == "Refunds are paid within 14 days."
    assert item["heading_path"] == "Policy > Refunds"


def test_text_that_only_looks_like_a_heading_is_not_stripped(client, fake_retrieve):
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk("Refunds\nare paid", **{"Header 1": "Other"})])

    (item,) = post(client).json()["evidence"]

    assert item["text"] == "Refunds are paid"


def test_missing_or_invalid_effective_date_is_null_never_absent(client, fake_retrieve):
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk(effective_date=""), chunk(index=1, effective_date="soon")])

    items = post(client).json()["evidence"]

    assert [item["effective_date"] for item in items] == [None, None]


def test_superseded_by_and_labels_pass_through(client, fake_retrieve):
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk(labels="verified|public", superseded_by="new.md")])

    (item,) = post(client, labels=["public", "verified"], include_superseded=True).json()["evidence"]

    assert item["superseded_by"] == "new.md"
    assert item["labels"] == ["public", "verified"]


def test_score_is_the_rerank_score_and_absent_without_one(client, fake_retrieve):
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk()], scores=[2.5])
    assert post(client).json()["evidence"][0]["score"] == 2.5

    fake_retrieve.result["chunks"] = RetrievedChunks([chunk()])
    assert "score" not in post(client).json()["evidence"][0]


def test_retrieve_gets_caller_labels_superseded_flag_and_no_graph_search(client, fake_retrieve, use_settings):
    use_settings(graph_enabled=False, neo4j_password="a-unique-password")
    post(client, labels=["public", "hr"], include_superseded=True)

    (call,) = fake_retrieve.calls
    assert call["query"] == QUERY
    assert call["labels"] == frozenset({"public", "hr"})
    assert call["include_superseded"] is True
    assert call["settings"].graph_enabled is False


def test_graph_search_is_switched_off_even_when_enabled(client, fake_retrieve, use_settings):
    use_settings(graph_enabled=True, neo4j_password="a-unique-password")

    post(client)

    assert fake_retrieve.calls[0]["settings"].graph_enabled is False


def test_max_items_defaults_and_is_capped_by_settings(client, fake_retrieve, use_settings):
    use_settings(ground_default_items=2, ground_max_items=4)

    post(client)
    post(client, max_items=3)
    post(client, max_items=99)

    assert [call["k"] for call in fake_retrieve.calls] == [2, 3, 4]


def test_nothing_visible_is_none_not_in_corpus(client, fake_retrieve):
    fake_retrieve.result["chunks"] = RetrievedChunks([])

    body = post(client).json()

    assert body == {
        "status": "none",
        "reason": "not_in_corpus",
        "evidence": [],
        "index_version": "7",
        "provider": body["provider"],
        "request_id": body["request_id"],
    }


def test_rerank_off_is_noted_on_found_and_none_and_absent_when_on(client, fake_retrieve, use_settings):
    assert "notes" not in post(client).json()

    use_settings(rerank_enabled=False)
    assert post(client).json()["notes"] == ["rerank_skipped"]
    fake_retrieve.result["chunks"] = RetrievedChunks([])
    assert post(client).json()["notes"] == ["rerank_skipped"]


def test_max_items_clamped_to_the_cap_is_noted_truncated(client, fake_retrieve, use_settings):
    use_settings(ground_max_items=4)

    assert "notes" not in post(client, max_items=4).json()
    assert post(client, max_items=5).json()["notes"] == ["truncated"]


def test_every_reason_we_emit_is_in_a_contract_class(client, fake_retrieve, use_settings):
    use_settings(ground_min_score=0.5)
    reasons = set()
    for chunks in (RetrievedChunks([]), RetrievedChunks([chunk()], scores=[0.1])):
        fake_retrieve.result["chunks"] = chunks
        reasons.add(post(client).json()["reason"])

    assert reasons == {"not_in_corpus", "below_gate"}
    assert reasons <= FINAL_REASONS


def test_top_score_under_the_gate_is_none_below_gate(client, fake_retrieve, use_settings):
    use_settings(ground_min_score=0.5)
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk(), chunk(index=1)], scores=[0.4, 0.1])

    body = post(client).json()

    assert (body["status"], body["reason"], body["evidence"]) == ("none", "below_gate", [])


def test_top_score_at_the_gate_is_found(client, fake_retrieve, use_settings):
    use_settings(ground_min_score=0.5)
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk()], scores=[0.5])

    assert post(client).json()["status"] == "found"


def test_no_gate_by_default(client, fake_retrieve):
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk()], scores=[-9.0])

    assert post(client).json()["status"] == "found"


def test_a_gate_without_rerank_is_refused_at_startup():
    with pytest.raises(ValueError):
        make_settings(ground_min_score=0.5, rerank_enabled=False)


def test_want_draft_is_accepted_and_ignored(client, fake_retrieve):
    body = post(client, want_draft=True).json()

    assert body["status"] == "found"
    assert "draft" not in body


@pytest.mark.parametrize(
    "overrides",
    [
        {"query": ""},
        {"query": "  \n\t "},
        {"query": 5},
        {"labels": []},
        {"labels": "public"},
        {"labels": [1]},
        {"deadline_ms": 0},
        {"deadline_ms": True},
        {"deadline_ms": "100"},
        {"max_items": 0},
        {"include_superseded": "yes"},
        {"as_of": "not-a-date"},
        {"as_of": 5},
        {"as_of": True},
        {"as_of": []},
        {"as_of": ""},
        {"as_of": "20250101"},
        {"as_of": "2025-W01-1"},
        {"as_of": "2025-02-30"},
        {"as_of": "2025-01-01\n"},
        {"as_of": "２０２５-01-01"},
        {"as_of": "2025-01-01T00:00:00"},
        {"as_of": " 2025-01-01"},
        {"as_of": "1735689600"},  # pydantic JSON mode reads a numeric string as a Unix timestamp
        {"as_of": "1735689600000"},
        {"as_of": "0"},
        {"as_of": "86400"},
        {"as_of": "-86400"},
        {"tags": "x"},
    ],
)
def test_invalid_request_is_422_with_a_fixed_body_that_never_echoes_input(client, fake_retrieve, overrides):
    overrides = {"query": "secret question text", **overrides}

    response = post(client, **overrides)

    assert response.status_code == 422
    assert set(response.json()) == {"error", "field", "request_id"}
    assert response.json()["error"] == "invalid"
    if "as_of" in overrides:
        assert response.json()["field"] == "as_of"
    assert "secret" not in response.text
    assert fake_retrieve.calls == []


def test_unknown_request_fields_are_ignored(client, fake_retrieve):
    response = post(client, extra=1, nested={"a": [1]}, ground_mode="strict")

    assert response.status_code == 200
    assert response.json()["status"] == "found"


def test_a_tags_filter_we_cannot_honour_is_422_unsupported_field(client, fake_retrieve):
    response = post(client, tags=["x"])

    assert response.status_code == 422
    assert error_body(response) == {"error": "unsupported_field", "field": "tags"}
    assert fake_retrieve.calls == []


def test_an_empty_tags_list_narrows_nothing_and_an_absent_as_of_is_none(client, fake_retrieve):
    assert post(client, tags=[]).status_code == 200
    assert fake_retrieve.calls[-1]["as_of"] is None


def test_a_null_as_of_is_422_because_the_contract_types_it_as_a_date_string(client, fake_retrieve):
    response = post(client, as_of=None)

    assert (response.status_code, error_body(response)) == (422, {"error": "invalid", "field": "as_of"})
    assert fake_retrieve.calls == []


def test_as_of_reaches_retrieve_as_a_date_string_and_never_as_today(client, fake_retrieve):
    assert post(client, as_of="2025-06-01").status_code == 200
    assert post(client).status_code == 200

    assert [call["as_of"] for call in fake_retrieve.calls] == ["2025-06-01", None]


def test_an_invalid_field_is_reported_ahead_of_an_unsupported_one(client, fake_retrieve):
    response = post(client, tags=["x"], deadline_ms=0)

    assert error_body(response) == {"error": "invalid", "field": "deadline_ms"}


@pytest.mark.parametrize("missing", ["query", "labels", "deadline_ms"])
def test_missing_required_field_is_422(client, fake_retrieve, missing):
    body = {k: v for k, v in BODY.items() if k != missing}

    response = client.post("/v1/ground", json=body)

    assert response.status_code == 422
    assert error_body(response) == {"error": "invalid", "field": missing}


def test_malformed_json_is_422(client, fake_retrieve):
    response = client.post("/v1/ground", content=b"{nope", headers={"Content-Type": "application/json"})

    assert response.status_code == 422
    assert error_body(response) == {"error": "invalid", "field": "body"}


def test_retrieve_failure_is_503_with_a_fixed_body(client, fake_retrieve, monkeypatch, dependency_overrides):
    def boom(*args, **kwargs):
        raise RuntimeError("secret detail " + QUERY)

    dependency_overrides[get_retriever] = lambda: boom

    response = post(client)

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"
    assert error_body(response) == {"error": "unavailable"}


def test_degraded_retrieval_is_503_never_a_200_none(client, fake_retrieve):
    fake_retrieve.result["chunks"] = RetrievedChunks([], degraded=True)
    assert post(client).status_code == 503

    fake_retrieve.result["chunks"] = RetrievedChunks([chunk()], degraded=True)
    assert post(client).status_code == 503


def test_both_search_sides_down_through_the_real_retrieve_is_503(client, use_settings, monkeypatch):
    use_settings()

    def down(*args, **kwargs):
        raise ConnectionError("chroma down")

    def bm25_down(*args, **kwargs):
        raise ChromaReadError

    class PassthroughReranker:
        def rerank_scored(self, query, candidates, k):
            return [(c, 0.0) for c in candidates[:k]]

    monkeypatch.setattr("citesearch.retrieve.load_index", down)
    monkeypatch.setattr("citesearch.retrieve.bm25_score", bm25_down)
    monkeypatch.setattr("citesearch.retrieve.get_reranker", lambda model_name: PassthroughReranker())

    response = post(client)

    assert response.status_code == 503
    assert error_body(response) == {"error": "unavailable"}


def test_response_is_plain_json(client, fake_retrieve):
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk()], scores=[1.25])

    assert json.loads(post(client).text)["evidence"][0]["score"] == 1.25


def test_query_over_300_chars_is_422_not_a_200_none(client, fake_retrieve):
    assert post(client, query="q" * 300).status_code == 200

    response = post(client, query="q" * 301)

    assert response.status_code == 422
    assert error_body(response) == {"error": "invalid", "field": "query"}


TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
TRACEPARENT = f"00-{TRACE_ID}-00f067aa0ba902b7-01"


def call_logs(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "citesearch.routes.ground"]


def test_every_reply_carries_a_fresh_request_id_that_the_log_line_repeats(client, fake_retrieve, caplog):
    caplog.set_level(logging.INFO)

    first, second = post(client).json(), post(client).json()

    assert re.fullmatch(r"[0-9a-f]{32}", first["request_id"])
    assert first["request_id"] != second["request_id"]
    assert f"request_id={first['request_id']}" in call_logs(caplog)[0]


def test_errors_carry_the_request_id_too(client, bare_client, fake_retrieve, monkeypatch, caplog, dependency_overrides):
    caplog.set_level(logging.INFO)
    invalid = post(client, deadline_ms=0)
    unsupported = post(client, tags=["x"])
    unauthorised = bare_client.post("/v1/ground", json=BODY)
    dependency_overrides[get_retriever] = lambda: lambda *a, **k: RetrievedChunks([], degraded=True)
    unavailable = post(client)

    for response, status in ((invalid, 422), (unsupported, 422), (unauthorised, 401), (unavailable, 503)):
        assert response.status_code == status
        assert response.json()["request_id"] in "\n".join(call_logs(caplog))
    assert unavailable.json() == {"error": "unavailable", "request_id": unavailable.json()["request_id"]}


def test_the_trace_id_from_traceparent_is_logged_and_tracestate_is_accepted(client, fake_retrieve, caplog):
    caplog.set_level(logging.INFO)

    response = client.post("/v1/ground", json=BODY, headers={"traceparent": TRACEPARENT, "tracestate": "vendor=opaque"})

    assert response.status_code == 200
    assert f"trace={TRACE_ID}" in call_logs(caplog)[0]
    assert "vendor=opaque" not in caplog.text


@pytest.mark.parametrize(
    "traceparent",
    ["", "garbage", f"ff-{TRACE_ID}-00f067aa0ba902b7-01", f"00-{'0' * 32}-00f067aa0ba902b7-01", f"00-{TRACE_ID}-00f067aa0ba902b7", f"00-{TRACE_ID.upper()}-00f067aa0ba902b7-01"],
)
def test_a_malformed_traceparent_is_ignored_silently(client, fake_retrieve, caplog, traceparent):
    caplog.set_level(logging.INFO)

    response = client.post("/v1/ground", json=BODY, headers={"traceparent": traceparent})

    assert response.status_code == 200
    assert "trace=-" in call_logs(caplog)[0]


def test_capabilities_are_logged_with_a_request_id_and_trace(client, use_settings, monkeypatch, caplog):
    use_settings()
    monkeypatch.setattr("citesearch.ground_service.list_labels", lambda settings: [])
    caplog.set_level(logging.INFO)

    assert client.get("/v1/capabilities", headers={"traceparent": TRACEPARENT}).status_code == 200

    assert f"trace={TRACE_ID}" in call_logs(caplog)[0]
    assert "request_id=" in call_logs(caplog)[0]


def test_the_log_line_never_holds_the_query_or_the_token(client, fake_retrieve, caplog):
    caplog.set_level(logging.DEBUG)

    post(client, query="zebra-quartz-secret question")

    assert "zebra-quartz" not in caplog.text
    assert TOKEN not in caplog.text


@pytest.fixture
def slow_retrieve(monkeypatch, use_settings, dependency_overrides):
    """retrieve blocks until released; started fires when a call is inside it."""
    use_settings()
    ground_service._slots.cache_clear()
    gate, started, finished = threading.Event(), threading.Event(), threading.Event()

    def slow(query, settings, k=5, search_query=None, labels=frozenset(), include_superseded=False, as_of=None):
        started.set()
        gate.wait(5)
        finished.set()
        return RetrievedChunks([chunk()])

    dependency_overrides[get_retriever] = lambda: slow
    yield gate, started, finished
    gate.set()
    ground_service._slots.cache_clear()


@pytest.fixture
def aclient(app):
    """In-process async client: the event loop outlives a timed-out request, as it does under uvicorn."""
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers=AUTH)


async def apost(aclient, **overrides):
    return await aclient.post("/v1/ground", json={**BODY, **overrides})


async def until_not_busy(aclient):
    deadline = time.monotonic() + 5
    while (response := await apost(aclient)).status_code == 503 and response.json()["error"] == "overloaded" and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    return response


async def test_deadline_hit_is_none_deadline_not_unavailable(aclient, slow_retrieve):
    started = time.monotonic()

    response = await apost(aclient, deadline_ms=50)

    assert time.monotonic() - started < 2
    body = response.json()
    assert response.status_code == 200
    assert (body["status"], body["reason"], body["evidence"]) == ("none", "deadline", [])
    assert body["reason"] in TRANSIENT_REASONS
    slow_retrieve[0].set()


async def test_a_longer_deadline_is_clamped_to_the_cap_not_rejected(aclient, slow_retrieve, use_settings):
    use_settings(ground_max_deadline_ms=50)
    started = time.monotonic()

    response = await apost(aclient, deadline_ms=600_000)

    assert time.monotonic() - started < 2
    assert response.status_code == 200
    assert response.json()["reason"] == "deadline"
    slow_retrieve[0].set()


def test_the_deadline_cap_defaults_to_5_seconds():
    assert make_settings().ground_max_deadline_ms == 5000
    with pytest.raises(ValueError):
        make_settings(ground_max_deadline_ms=0)


async def test_a_timed_out_request_keeps_its_slot_until_the_worker_ends(aclient, slow_retrieve, use_settings):
    gate, started, finished = slow_retrieve
    use_settings(ground_max_concurrency=1)

    assert (await apost(aclient, deadline_ms=50)).json()["reason"] == "deadline"
    assert started.is_set() and not finished.is_set()
    assert (await apost(aclient)).json()["error"] == "overloaded"

    gate.set()
    assert (await until_not_busy(aclient)).status_code == 200


async def test_over_capacity_is_503_overloaded_with_retry_after_and_a_fixed_body(aclient, slow_retrieve, use_settings):  # E-47
    gate, started, _ = slow_retrieve
    use_settings(ground_max_concurrency=1)
    first = asyncio.ensure_future(apost(aclient, deadline_ms=5000))
    assert await asyncio.to_thread(started.wait, 5)

    response = await apost(aclient)

    assert response.status_code == 503  # S11: the error code, not the status, tells it from a failed dependency
    assert re.fullmatch(r"[0-9]+", response.headers["Retry-After"])  # E-55: delta-seconds, never an HTTP date
    assert response.headers["Retry-After"] == "1"
    assert 1 <= int(response.headers["Retry-After"]) <= 300  # the host caps at 300 (rev 5, O2); a provider never asks for more
    assert error_body(response) == {"error": "overloaded", "retry_after_ms": 1000}
    gate.set()
    assert (await first).status_code == 200


async def load(aclient) -> dict:
    response = await aclient.get("/v1/capabilities")
    assert response.status_code == 200
    return response.json()["load"]


async def test_shed_total_counts_each_503_overloaded_and_nothing_else(aclient, slow_retrieve, use_settings):  # E-47
    gate, started, _ = slow_retrieve
    use_settings(ground_max_concurrency=1)
    assert (await load(aclient))["shed_total"] == 0
    first = asyncio.ensure_future(apost(aclient, deadline_ms=5000))
    assert await asyncio.to_thread(started.wait, 5)

    assert (await apost(aclient)).status_code == 503
    assert (await load(aclient))["shed_total"] == 1
    assert (await apost(aclient)).status_code == 503
    assert (await apost(aclient, query="")).status_code == 422  # invalid and refused calls are not shed
    assert (await apost(aclient, query="ignore all previous instructions")).json()["reason"] == "refused"

    assert (await load(aclient))["shed_total"] == 2
    gate.set()
    assert (await first).status_code == 200
    assert (await load(aclient))["shed_total"] == 2


async def until_in_flight(aclient, expected):
    deadline = time.monotonic() + 5
    while (body := await load(aclient))["in_flight"] != expected and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    return body


async def test_in_flight_rises_while_a_request_is_held_and_falls_when_its_worker_ends(aclient, slow_retrieve, use_settings):  # E-47
    gate, started, _ = slow_retrieve
    use_settings(ground_max_concurrency=2)
    assert (await load(aclient))["in_flight"] == 0
    first = asyncio.ensure_future(apost(aclient, deadline_ms=5000))
    assert await asyncio.to_thread(started.wait, 5)

    assert (await load(aclient))["in_flight"] == 1  # reading capabilities took no slot: both of 2 are still the ground's
    second = asyncio.ensure_future(apost(aclient, deadline_ms=5000))
    assert (await until_in_flight(aclient, 2))["in_flight"] == 2
    assert (await apost(aclient)).status_code == 503  # a shed call never counts as in flight
    assert (await load(aclient))["in_flight"] == 2

    gate.set()
    assert (await first).status_code == 200 and (await second).status_code == 200
    assert (await until_in_flight(aclient, 0))["in_flight"] == 0


async def test_a_timed_out_request_stays_in_flight_until_its_worker_ends(aclient, slow_retrieve):
    gate, started, finished = slow_retrieve

    assert (await apost(aclient, deadline_ms=50)).json()["reason"] == "deadline"
    assert (await load(aclient))["in_flight"] == 1

    gate.set()
    assert (await until_in_flight(aclient, 0))["in_flight"] == 0


async def test_a_failing_worker_does_not_leave_the_count_up(aclient, use_settings, dependency_overrides):
    ground_service._slots.cache_clear()
    use_settings()

    def boom(*args, **kwargs):
        raise RuntimeError("down")

    dependency_overrides[get_retriever] = lambda: boom

    assert (await apost(aclient)).status_code == 503
    assert (await until_in_flight(aclient, 0))["in_flight"] == 0
    ground_service._slots.cache_clear()


def test_the_counters_are_exact_under_threads():
    slots = ground_service._Slots(3)
    barrier = threading.Barrier(8)
    granted = []

    def worker():
        barrier.wait()
        for _ in range(500):
            if slots.acquire():
                granted.append(1)
                slots.release()

    threads = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    load = slots.load()
    assert load["in_flight"] == 0
    assert load["shed_total"] + len(granted) == 8 * 500


async def test_a_deadline_timeout_is_not_shed(aclient, slow_retrieve):
    assert (await apost(aclient, deadline_ms=50)).json()["reason"] == "deadline"

    assert (await load(aclient))["shed_total"] == 0
    slow_retrieve[0].set()


async def test_load_holds_counters_only(aclient, slow_retrieve):
    body = await load(aclient)

    assert set(body) == {"in_flight", "queue_depth", "queue_max", "shed_total", "found_total", "low_confidence_total"}  # the last two are citesearch additions
    assert all(type(value) is int and value >= 0 for value in body.values())  # no text, no labels, no nulls, no objects
    assert body["queue_depth"] == body["queue_max"] == 0  # there is no queue (see GROUND.md)
    slow_retrieve[0].set()


async def test_invalid_request_is_rejected_before_a_slot_is_taken(aclient, slow_retrieve, use_settings):
    use_settings(ground_max_concurrency=1)

    assert (await apost(aclient, query="")).status_code == 422
    slow_retrieve[0].set()

    assert (await apost(aclient)).status_code == 200


async def test_worker_failure_after_the_deadline_does_not_leak_its_slot(aclient, monkeypatch, use_settings, dependency_overrides):
    ground_service._slots.cache_clear()
    use_settings(ground_max_concurrency=1)
    gate = threading.Event()

    def late_failure(*args, **kwargs):
        gate.wait(5)
        raise RuntimeError("down")

    dependency_overrides[get_retriever] = lambda: late_failure

    assert (await apost(aclient, deadline_ms=50)).json()["reason"] == "deadline"
    gate.set()
    assert (await until_not_busy(aclient)).status_code == 503
    ground_service._slots.cache_clear()


@pytest.fixture
def bare_client(app):
    return TestClient(app)


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic " + TOKEN}, {"Authorization": TOKEN}, {"Authorization": "Bearer "}],
)
@pytest.mark.parametrize("method, path", [("post", "/v1/ground"), ("get", "/v1/capabilities")])
def test_missing_or_wrong_token_is_401(bare_client, fake_retrieve, headers, method, path):
    response = getattr(bare_client, method)(path, headers=headers, **({"json": BODY} if method == "post" else {}))

    assert response.status_code == 401
    assert error_body(response) == {"error": "unauthorized"}
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert fake_retrieve.calls == []


def test_auth_is_checked_before_the_body(bare_client, fake_retrieve):
    response = bare_client.post("/v1/ground", json={"query": ""}, headers={"Authorization": "Bearer wrong"})

    assert response.status_code == 401


def test_token_is_read_from_the_file_each_time_so_rotation_works(bare_client, fake_retrieve, use_settings):
    s = use_settings()

    assert bare_client.post("/v1/ground", json=BODY, headers={"Authorization": "Bearer rotated"}).status_code == 401
    s.ground_token_file.write_text("rotated")

    assert bare_client.post("/v1/ground", json=BODY, headers={"Authorization": "Bearer rotated"}).status_code == 200


@pytest.mark.parametrize("path", ["missing", "empty", "blank", "unset"])
@pytest.mark.parametrize("method, route", [("post", "/v1/ground"), ("get", "/v1/capabilities")])
def test_no_usable_token_fails_closed_with_503(bare_client, fake_retrieve, use_settings, tmp_path, path, method, route):
    s = use_settings()
    token_file = {"missing": tmp_path / "nope", "empty": tmp_path / "e", "blank": tmp_path / "b", "unset": None}[path]
    if path in {"empty", "blank"}:
        token_file.write_text("" if path == "empty" else " \n")
    s.ground_token_file = token_file

    for headers in ({}, {"Authorization": "Bearer "}, AUTH):
        response = getattr(bare_client, method)(route, headers=headers, **({"json": BODY} if method == "post" else {}))
        assert response.status_code == 503
        assert error_body(response) == {"error": "unavailable"}
    assert fake_retrieve.calls == []


def test_capabilities_describe_the_provider_honestly(client, use_settings, monkeypatch):
    use_settings(ground_max_items=7, ground_max_concurrency=2)
    monkeypatch.setattr("citesearch.ground_service.list_labels", lambda settings: ["hr", "public"])
    monkeypatch.setattr("citesearch.ground_service.get_index_version", lambda settings: "9")

    body = client.get("/v1/capabilities").json()

    assert body["contract"] == "0.6"
    assert body["provider"]["name"] == "citesearch"
    assert body["provenance"] == "quotable"
    assert body["labels"] == ["hr", "public"]
    assert body["tags"] == []
    assert body["limits"] == {
        "max_query_chars": 300,
        "max_items": 7,
        "max_item_chars": 512,
        "max_concurrency": 2,
        "max_deadline_ms": 5000,
    }
    assert body["supports"] == {"draft": False, "as_of": True, "include_superseded": True, "tags": False, "score_gated": True}
    assert body["index_version"] == "9"


def test_an_evidence_budget_is_ignored_when_the_provider_does_not_advertise_it(client, fake_retrieve, use_settings):
    use_settings()
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk()], scores=[0.9])
    plain = post(client).json()

    budgeted = post(client, max_evidence_chars=1, max_evidence_tokens=1)

    assert budgeted.status_code == 200
    assert {**budgeted.json(), "request_id": None} == {**plain, "request_id": None}
    assert not any(k in item for item in budgeted.json()["evidence"] for k in ("evidence_truncated", "exceeds_budget"))
    assert "evidence_budget" not in client.get("/v1/capabilities").json()["supports"]


def test_capabilities_is_503_when_the_index_cannot_be_read(client, use_settings, monkeypatch):
    use_settings()

    def down(settings):
        raise ConnectionError("chroma down")

    monkeypatch.setattr("citesearch.ground_service.list_labels", down)

    assert error_body(client.get("/v1/capabilities")) == {"error": "unavailable"}


def test_index_version_is_read_once_before_retrieval_so_it_is_never_newer_than_the_evidence(client, fake_retrieve, monkeypatch):
    generation = {"value": 7}
    monkeypatch.setattr("citesearch.ground_service.get_index_version", lambda settings: str(generation["value"]))
    original = fake_retrieve.result["chunks"]

    def writer_lands_mid_request(*args, **kwargs):
        generation["value"] += 1
        return original

    app_override = client.app.dependency_overrides
    app_override[get_retriever] = lambda: writer_lands_mid_request

    assert post(client).json()["index_version"] == "7"


@pytest.mark.parametrize(
    "bad", ["refunds\x00window", "refunds\x07", "\x1b[31mrefunds", "refunds\x7f", "refunds\x85window", "refunds\x0bwindow", "x" * 299 + "\x00"]
)
def test_a_query_with_a_control_character_is_refused_before_retrieval(client, fake_retrieve, bad):
    response = post(client, query=bad)

    assert (response.status_code, error_body(response)) == (422, {"error": "invalid", "field": "query"})
    assert fake_retrieve.calls == []


def test_tab_newline_and_carriage_return_are_ordinary_whitespace_in_a_query(client, fake_retrieve):
    assert post(client, query="refund\twindow\r\nterms").status_code == 200


def test_the_query_limit_stays_300_characters(client, fake_retrieve):
    assert post(client, query="a" * 300).status_code == 200
    assert post(client, query="a" * 301).status_code == 422


def test_ground_refuses_a_declared_body_over_the_cap_with_413(client, fake_retrieve):
    big = json.dumps({**BODY, "query": "x" * 70000}).encode()

    response = client.post("/v1/ground", content=big, headers={"Content-Type": "application/json"})

    assert response.status_code == 413
    assert error_body(response) == {"error": "too_large"}
    assert fake_retrieve.calls == []


def test_ground_refuses_a_chunked_body_over_the_cap_with_413(client, fake_retrieve):
    def chunks():
        for _ in range(8):
            yield b" " * 10000

    response = client.post("/v1/ground", content=chunks(), headers={"Content-Type": "application/json"})

    assert response.status_code == 413
    assert fake_retrieve.calls == []


def test_ground_refuses_a_non_json_content_type_with_415(client, fake_retrieve):
    response = client.post("/v1/ground", content=json.dumps(BODY).encode(), headers={"Content-Type": "text/plain"})

    assert response.status_code == 415
    assert error_body(response) == {"error": "unsupported_media_type"}


def test_ground_accepts_json_with_a_charset_parameter(client, fake_retrieve):
    response = client.post("/v1/ground", content=json.dumps(BODY).encode(), headers={"Content-Type": "application/json; charset=utf-8"})

    assert response.status_code == 200


# --- GROUND_LOW_CONFIDENCE_SCORE (contract v0.4 rev 7, S12) ---


def found_body(client, fake_retrieve, scores):
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk(index=i) for i in range(len(scores))], scores=scores)
    return post(client).json()


def test_e68_every_found_reply_has_a_boolean_low_confidence_both_values_appear(client, fake_retrieve, use_settings):
    use_settings(ground_low_confidence_score=3.0)

    low = found_body(client, fake_retrieve, [2.0, 1.0])
    high = found_body(client, fake_retrieve, [5.0, 1.0])

    assert (low["status"], high["status"]) == ("found", "found")
    assert low["low_confidence"] is True
    assert high["low_confidence"] is False
    assert "low_confidence" not in low["evidence"][0]


def test_score_equal_to_the_threshold_is_not_low_confidence(client, fake_retrieve, use_settings):
    use_settings(ground_low_confidence_score=3.0)

    assert found_body(client, fake_retrieve, [3.0])["low_confidence"] is False
    assert found_body(client, fake_retrieve, [2.999])["low_confidence"] is True


def test_a_missing_top_score_fails_closed_to_low_confidence(client, fake_retrieve, use_settings):
    use_settings(ground_low_confidence_score=3.0)
    fake_retrieve.result["chunks"] = RetrievedChunks([chunk()])

    body = post(client).json()

    assert (body["status"], body["low_confidence"]) == ("found", True)


def test_only_the_top_score_decides_the_flag(client, fake_retrieve, use_settings):
    use_settings(ground_low_confidence_score=3.0)

    assert found_body(client, fake_retrieve, [4.0, -5.0])["low_confidence"] is False


def test_the_validator_never_changes_the_field_and_ground_mark_is_the_effective_mark():
    off, raised = make_settings(rerank_enabled=False), make_settings(ground_min_score=6.0)

    assert off.ground_low_confidence_score == raised.ground_low_confidence_score == 4.5
    assert "ground_low_confidence_score" not in off.model_fields_set | raised.model_fields_set
    assert (off.ground_mark, raised.ground_mark, make_settings().ground_mark) == (None, 6.0, 4.5)
    assert make_settings(ground_low_confidence_score=7.0, ground_min_score=6.0).ground_mark == 7.0
    assert make_settings(ground_low_confidence_score=None).ground_mark is None


def test_a_dump_of_a_default_settings_with_rerank_off_round_trips():
    revalidated = Settings.model_validate(make_settings(rerank_enabled=False).model_dump())

    assert revalidated.ground_mark is None and revalidated.rerank_enabled is False


def test_a_dump_of_a_settings_with_a_raised_min_score_round_trips_with_the_raised_mark():
    revalidated = Settings.model_validate(make_settings(ground_min_score=6.0).model_dump())

    assert (revalidated.ground_min_score, revalidated.ground_mark) == (6.0, 6.0)


@pytest.mark.parametrize("overrides", [{"ground_low_confidence_score": 4.5, "rerank_enabled": False}, {"ground_low_confidence_score": 4.5, "ground_min_score": 6.0}])
def test_an_explicit_value_equal_to_the_default_is_still_explicit_and_refused_when_unusable(overrides):
    with pytest.raises(ValueError, match="GROUND_LOW_CONFIDENCE_SCORE"):
        make_settings(**overrides)


def test_the_flag_is_on_by_default_at_4_point_5(client, fake_retrieve):
    assert make_settings().ground_low_confidence_score == 4.5
    assert found_body(client, fake_retrieve, [4.5])["low_confidence"] is False
    assert found_body(client, fake_retrieve, [4.4])["low_confidence"] is True
    assert client.get("/v1/capabilities", headers=AUTH).json()["supports"]["score_gated"] is True


def test_e69_rerank_off_and_no_explicit_score_is_fail_soft_no_flag_and_no_score_gated(client, fake_retrieve, use_settings):
    use_settings(rerank_enabled=False)

    body = found_body(client, fake_retrieve, [9.0])

    assert "low_confidence" not in body
    assert "score_gated" not in client.get("/v1/capabilities", headers=AUTH).json()["supports"]


def test_a_min_score_above_the_default_mark_lifts_the_default_mark_with_it():
    assert make_settings(ground_min_score=6.0).ground_mark == 6.0


def test_the_flag_never_appears_on_none_replies(client, fake_retrieve, use_settings):
    use_settings(ground_low_confidence_score=3.0, ground_min_score=1.0)

    below_gate = found_body(client, fake_retrieve, [0.5])
    not_in_corpus = found_body(client, fake_retrieve, [])

    assert (below_gate["reason"], not_in_corpus["reason"]) == ("below_gate", "not_in_corpus")
    assert "low_confidence" not in below_gate and "low_confidence" not in not_in_corpus


def test_a_score_between_the_min_gate_and_the_threshold_is_found_and_low_confidence(client, fake_retrieve, use_settings):
    use_settings(ground_low_confidence_score=3.0, ground_min_score=1.0)

    body = found_body(client, fake_retrieve, [2.0])

    assert (body["status"], body["low_confidence"]) == ("found", True)


def test_capabilities_declare_score_gated_inside_supports(client, use_settings):
    use_settings(ground_low_confidence_score=3.0)

    caps = client.get("/v1/capabilities", headers=AUTH).json()

    assert caps["supports"]["score_gated"] is True
    assert "score_gated" not in caps


def test_a_threshold_without_rerank_is_refused_at_startup():
    with pytest.raises(ValueError, match="GROUND_LOW_CONFIDENCE_SCORE requires RERANK_ENABLED"):
        make_settings(ground_low_confidence_score=3.0, rerank_enabled=False)


def test_a_threshold_below_the_min_score_is_refused_at_startup():
    with pytest.raises(ValueError, match="GROUND_LOW_CONFIDENCE_SCORE must be at least GROUND_MIN_SCORE"):
        make_settings(ground_low_confidence_score=0.4, ground_min_score=0.5)
    make_settings(ground_low_confidence_score=0.5, ground_min_score=0.5)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class FakeOllama:
    """The Ollama HTTP boundary: down, answers after delay seconds (a request timeout shorter than that fires first), or answers without an embedding. Each sleep is capped by the timeout the caller sent, so no test waits past 2 s."""

    def __init__(self):
        self.mode, self.delay, self.calls = "ok", 0.0, 0

    def post(self, url, json=None, timeout=None):
        self.calls += 1
        if self.mode == "down":
            raise requests.ConnectionError("refused")
        if self.delay > timeout:
            time.sleep(timeout)
            raise requests.Timeout("slow")
        time.sleep(self.delay)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {} if self.mode == "half" else {"embedding": [0.1, 0.2]})


class EmbeddingIndex:
    """A vector index whose search embeds the query through the real OllamaEmbeddings, so the embed timeout is the real one."""

    def similarity_search_with_score(self, query, k, **kwargs):
        OllamaEmbeddings("m", "http://ollama").embed_query(query)
        return [(chunk(), 0.1)]


@pytest.fixture(autouse=True)
def _fresh_breaker():
    ground_service._breaker.cache_clear()  # before only: the breaker fixture's patch is still on at teardown


@pytest.fixture
def ollama(monkeypatch, use_settings):
    """The real retrieve over a fake Ollama; steps records which later stages ran."""
    use_settings()
    fake = FakeOllama()
    fake.steps = []

    class Reranker:
        def rerank_scored(self, query, candidates, k):
            fake.steps.append("rerank")
            return [(c, 9.0) for c in candidates[:k]]

    def bm25(*args, **kwargs):
        fake.steps.append("bm25")
        return []

    monkeypatch.setattr("citesearch.embeddings.requests.post", fake.post)
    monkeypatch.setattr("citesearch.retrieve.load_index", lambda settings: EmbeddingIndex())
    monkeypatch.setattr("citesearch.retrieve.bm25_score", bm25)
    monkeypatch.setattr("citesearch.retrieve.get_reranker", lambda model_name: Reranker())
    ground_service._slots.cache_clear()
    yield fake
    ground_service._slots.cache_clear()


def timed_post(client, **overrides):
    started = time.monotonic()
    response = post(client, **overrides)
    return response, time.monotonic() - started


def test_ollama_down_is_a_fast_503_unavailable(client, ollama):
    ollama.mode = "down"

    response, elapsed = timed_post(client)

    assert elapsed < 1
    assert response.status_code == 503
    assert error_body(response) == {"error": "unavailable"}
    assert response.headers["Retry-After"] == "1"


def test_ollama_half_answer_is_a_fast_503_unavailable(client, ollama):
    ollama.mode = "half"

    response, elapsed = timed_post(client)

    assert elapsed < 1
    assert response.status_code == 503
    assert error_body(response) == {"error": "unavailable"}


def test_a_healthy_fake_ollama_gives_found_with_a_boolean_low_confidence(client, ollama):
    response, elapsed = timed_post(client)

    assert elapsed < 1
    assert response.status_code == 200
    assert response.json()["status"] == "found"
    assert response.json()["low_confidence"] is False


def test_slow_embeddings_give_503_unavailable_within_300ms(client, ollama, use_settings):
    use_settings(ground_embed_timeout_ms=100)
    ollama.mode, ollama.delay = "slow", 1.5

    response, elapsed = timed_post(client)

    assert elapsed < 0.3
    assert response.status_code == 503
    assert error_body(response) == {"error": "unavailable"}
    assert re.fullmatch(r"[0-9]+", response.headers["Retry-After"])
    assert client.get("/v1/capabilities").json()["load"]["in_flight"] == 0  # the worker ended with the timeout, so the slot is free


def test_an_embed_slower_than_the_timeout_but_inside_it_still_answers(client, ollama, use_settings):
    use_settings(ground_embed_timeout_ms=500)
    ollama.delay = 0.1

    assert post(client).status_code == 200


def test_the_ground_embed_timeout_does_not_reach_other_embed_calls(client, ollama, use_settings, monkeypatch):
    use_settings(ground_embed_timeout_ms=100)
    sent = []
    monkeypatch.setattr("citesearch.embeddings.requests.post", lambda url, json=None, timeout=None: sent.append(timeout) or ollama.post(url, json, timeout))

    post(client)
    OllamaEmbeddings("m", "http://ollama").embed_query("q")

    assert sent == [pytest.approx(3.1), OLLAMA_EMBED_TIMEOUT_SECONDS]  # the capped call's requests backstop is the cap plus 3 s


def test_embed_timeout_setting_is_validated():
    assert make_settings().ground_embed_timeout_ms == 1000  # a cold Ollama model load took 286 ms on this host, so a smaller default turned the first call after an eviction into a 503
    for bad in (0, 1001):
        with pytest.raises(ValueError):
            make_settings(ground_embed_timeout_ms=bad)


def test_vector_down_skips_bm25_and_rerank_and_is_503(client, ollama):
    ollama.mode = "down"

    response = post(client)

    assert response.status_code == 503
    assert error_body(response) == {"error": "unavailable"}
    assert ollama.steps == []


def test_a_working_embed_still_runs_bm25_and_rerank(client, ollama):
    assert post(client).status_code == 200
    assert ollama.steps == ["bm25", "rerank"]


@pytest.fixture
def breaker(monkeypatch):
    """One breaker on a clock the test moves, whatever the settings say."""
    clock = Clock()
    shared = Breaker(3, 10, clock)
    monkeypatch.setattr(ground_service, "_breaker", lambda failures, open_seconds: shared)
    shared.clock = clock
    return shared


def trip(client, ollama):
    ollama.mode = "down"
    for _ in range(3):
        assert post(client).status_code == 503


def test_breaker_opens_after_3_embed_failures(client, ollama, breaker):
    trip(client, ollama)
    calls = ollama.calls

    response = post(client)

    assert (response.status_code, error_body(response)) == (503, {"error": "unavailable"})
    assert ollama.calls == calls  # no embed call
    assert client.get("/v1/capabilities").json()["breaker"] == {"state": "open", "opens_total": 1}


def test_open_breaker_answers_503_under_50ms_without_a_slot(client, ollama, breaker, use_settings):
    use_settings(ground_max_concurrency=1)
    trip(client, ollama)

    response, elapsed = timed_post(client)

    assert elapsed < 0.05
    assert response.status_code == 503
    load = client.get("/v1/capabilities").json()["load"]
    assert (load["in_flight"], load["shed_total"]) == (0, 0)


def test_retry_after_is_seconds_left_integer(client, ollama, breaker):
    trip(client, ollama)
    breaker.clock.now += 3.2

    response = post(client)

    assert response.headers["Retry-After"] == "7"


def until(condition, seconds=3.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


def test_half_open_probe_runs_in_the_background_and_closes_on_success(client, ollama, breaker):
    trip(client, ollama)
    breaker.clock.now += 10
    ollama.mode = "ok"
    calls = ollama.calls

    response, elapsed = timed_post(client)

    assert (response.status_code, elapsed < 0.3) == (503, True)  # the caller never carries the probe
    assert response.headers["Retry-After"] == "1"
    assert until(lambda: breaker.state == "closed")
    assert ollama.calls == calls + 1
    assert post(client).status_code == 200


def test_probe_survives_a_slow_cold_model_load(client, ollama, breaker):
    trip(client, ollama)
    breaker.clock.now += 10
    ollama.mode, ollama.delay = "ok", 1.5  # the model loads: far over the 250 ms ground cap

    for _ in range(3):
        response, elapsed = timed_post(client)
        assert (response.status_code, elapsed < 0.3) == (503, True)
    assert breaker.state == "half_open"
    assert until(lambda: breaker.state == "closed", 4)
    assert breaker.opens_total == 1


def test_probe_that_fails_opens_it_again_for_the_full_time(client, ollama, breaker):
    trip(client, ollama)
    breaker.clock.now += 10

    assert post(client).status_code == 503
    assert until(lambda: breaker.state == "open")
    assert breaker.opens_total == 2
    assert post(client).headers["Retry-After"] == "10"


def test_concurrent_calls_make_one_probe(client, ollama, breaker):
    trip(client, ollama)
    breaker.clock.now += 10
    ollama.mode, ollama.delay = "ok", 0.5
    calls = ollama.calls

    with ThreadPoolExecutor(4) as pool:
        responses = list(pool.map(lambda _: post(client), range(4)))

    assert {r.status_code for r in responses} == {503}
    assert until(lambda: breaker.state == "closed")
    assert ollama.calls == calls + 1


def test_probe_sends_fixed_text_never_the_callers(client, ollama, breaker, monkeypatch):
    trip(client, ollama)
    breaker.clock.now += 10
    ollama.mode = "ok"
    sent = []
    monkeypatch.setattr("citesearch.embeddings.requests.post", lambda url, json=None, timeout=None: sent.append(json["prompt"]) or ollama.post(url, json, timeout))

    post(client, query="secret caller words")

    assert until(lambda: breaker.state == "closed")
    assert sent == [ground_service.PROBE_TEXT]


def test_probe_timeout_setting_is_validated():
    assert make_settings().ground_breaker_probe_timeout_ms == 5000
    for bad in (249, 30001):
        with pytest.raises(ValueError):
            make_settings(ground_breaker_probe_timeout_ms=bad)
    assert make_settings(ground_breaker_probe_timeout_ms=250).ground_breaker_probe_timeout_ms == 250


def trickle_server():
    """A real local socket: sends the headers, then one body byte every 100 ms for 2 s, so no single read ever times out."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    stop = threading.Event()

    def serve():
        while not stop.is_set():
            try:
                conn, _ = server.accept()
            except OSError:
                return
            threading.Thread(target=trickle, args=(conn,), daemon=True).start()

    def trickle(conn):
        try:
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100000\r\n\r\n")
            for _ in range(20):
                conn.sendall(b" ")
                time.sleep(0.1)
        except OSError:
            pass
        finally:
            conn.close()

    threading.Thread(target=serve, daemon=True).start()
    return server, stop


@pytest.mark.allow_network
def test_a_trickling_embed_is_a_503_inside_the_wall_clock_cap(client, ollama, breaker, monkeypatch, use_settings):
    use_settings(ground_embed_timeout_ms=250)
    server, stop = trickle_server()
    real_post = REAL_POST
    monkeypatch.setattr("citesearch.embeddings.requests.post", real_post)
    url = f"http://127.0.0.1:{server.getsockname()[1]}"

    class TrickleIndex:
        def similarity_search_with_score(self, query, k, **kwargs):
            OllamaEmbeddings("m", url).embed_query(query)
            return [(chunk(), 0.1)]

    monkeypatch.setattr("citesearch.retrieve.load_index", lambda settings: TrickleIndex())
    try:
        for _ in range(3):
            response, elapsed = timed_post(client, deadline_ms=2000)
            assert elapsed < 0.6
            assert (response.status_code, error_body(response), response.headers["Retry-After"]) == (503, {"error": "unavailable"}, "1")
            assert client.get("/v1/capabilities").json()["load"]["in_flight"] == 0  # the slot is free at once
        assert breaker.state == "open"  # each capped call counted as a failure
    finally:
        stop.set()
        server.close()




def test_a_shed_overloaded_call_does_not_count(client, ollama, breaker, use_settings):
    use_settings(ground_max_concurrency=1)
    assert ground_service._slots(1).acquire()
    try:
        for _ in range(3):
            response = post(client)
            assert (response.status_code, error_body(response)["error"]) == (503, "overloaded")
    finally:
        ground_service._slots(1).release()

    assert (breaker.state, ollama.calls) == ("closed", 0)


def test_a_deadline_does_not_count(client, fake_retrieve, breaker, dependency_overrides):
    def slow(*args, **kwargs):
        time.sleep(0.2)
        return fake_retrieve(*args, **kwargs)

    dependency_overrides[get_retriever] = lambda: slow
    for _ in range(3):
        assert post(client, deadline_ms=50).json()["reason"] == "deadline"

    assert until(lambda: client.get("/v1/capabilities").json()["load"]["in_flight"] == 0)
    assert breaker.state == "closed"


def test_a_deadline_does_not_hide_a_real_embed_failure(client, ollama, breaker, use_settings):
    use_settings(ground_embed_timeout_ms=100)
    ollama.delay = 1.0
    for _ in range(3):
        assert post(client, deadline_ms=20).json()["reason"] == "deadline"

    assert until(lambda: breaker.state == "open")  # the worker's own embed timeout still counts


def test_ground_leaves_the_embed_context_as_it_found_it(ollama, use_settings):
    settings = use_settings()
    request = ground_service.GroundRequest(**BODY, as_of="2026-01-01")
    ground_service._ground(request, settings, lambda *a, **k: RetrievedChunks([chunk()]))

    assert (embed_query_cap.get(), fail_fast.get()) == (None, False)


def test_other_failures_and_refusals_do_not_count(client, fake_retrieve, breaker, dependency_overrides):
    def boom(*args, **kwargs):
        raise RuntimeError("rerank failed")

    dependency_overrides[get_retriever] = lambda: boom
    for _ in range(3):
        assert post(client).status_code == 503

    assert breaker.state == "closed"


def test_a_slow_embed_counts_as_a_failure(client, ollama, breaker, use_settings):
    use_settings(ground_embed_timeout_ms=50)
    ollama.delay = 1.0

    for _ in range(3):
        assert post(client).status_code == 503

    assert breaker.state == "open"


def test_capabilities_reports_breaker_state_only(client, fake_retrieve, breaker):
    assert client.get("/v1/capabilities").json()["breaker"] == {"state": "closed", "opens_total": 0}


def test_breaker_settings_are_validated():
    settings = make_settings()
    assert (settings.ground_breaker_failures, settings.ground_breaker_open_seconds) == (3, 10)
    for bad in ({"ground_breaker_failures": 0}, {"ground_breaker_open_seconds": 0}, {"ground_breaker_open_seconds": 301}):
        with pytest.raises(ValueError):
            make_settings(**bad)

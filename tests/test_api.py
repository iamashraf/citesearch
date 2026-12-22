import logging

from fastapi.testclient import TestClient

from citesearch.answer import AnswerResult
from citesearch.api import app
from citesearch.config import ProviderConfig, Settings
from citesearch.evaluate import EvalResult, JudgeScore
from citesearch.llm import LLMUnavailableError, OllamaUnavailableError
from citesearch.reranker import DEFAULT_RERANKER_MODEL
from citesearch.router import Turn


def make_settings() -> Settings:
    return Settings(
        generator=ProviderConfig(provider="ollama", model="llama3.1:8b"),
        judge=ProviderConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="x"),
    )


def test_startup_triggers_seeding(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))
    captured = {}
    monkeypatch.setattr(
        "citesearch.api.seed_if_needed", lambda settings: captured.setdefault("called", True)
    )

    with TestClient(app):
        pass

    assert captured.get("called") is True


def test_startup_configures_tracing(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))
    captured = {}
    monkeypatch.setattr(
        "citesearch.api.configure_tracing",
        lambda service_name, settings: captured.setdefault("service_name", service_name),
    )

    with TestClient(app):
        pass

    assert captured["service_name"] == "citesearch-app"


def test_startup_warms_the_reranker_when_rerank_enabled(monkeypatch):
    """The reranker's CrossEncoder model is cached in-process but loaded
    lazily on first use -- without this, the first real user request after
    a restart pays that load cost instead of it happening at startup."""
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))
    captured = {}
    monkeypatch.setattr(
        "citesearch.api.get_reranker", lambda model_name: captured.setdefault("model_name", model_name)
    )

    with TestClient(app):
        pass

    assert captured["model_name"] == DEFAULT_RERANKER_MODEL


def test_startup_warms_the_resident_index_and_bm25_caches(monkeypatch):
    """load_index and get_bm25_index are resident (Chroma reopened / BM25
    rebuilt once per generation, not once per request) -- warming them
    here moves that one-time cost off the first real /v1/ask request,
    same reasoning as the reranker warm-up above."""
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.get_reranker", lambda model_name: None)
    called = []
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: called.append("load_index"))
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: called.append("get_bm25_index") or (None, []))

    with TestClient(app):
        pass

    assert called == ["load_index", "get_bm25_index"]


def test_startup_survives_a_warm_up_failure(monkeypatch):
    """A broken index directory or a cache deserialization failure must
    not crash the whole app at startup -- the warm-up is best-effort, and
    the first real request rebuilds anyway. Reproduces, at the lifespan
    level, the exact live failure this branch's own ledger recorded
    (a stale cache entry crashing app startup) -- this is the guard that
    failure's root-cause fix (bm25_index.py's broadened except) didn't by
    itself add at the call site that invokes it."""
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.get_reranker", lambda model_name: None)

    def broken_load_index(settings):
        raise RuntimeError("index directory is unreadable")

    monkeypatch.setattr("citesearch.api.load_index", broken_load_index)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200


def test_startup_skips_reranker_warmup_when_rerank_disabled(monkeypatch):
    def settings_with_rerank_disabled() -> Settings:
        settings = make_settings()
        settings.rerank_enabled = False
        return settings

    monkeypatch.setattr("citesearch.api.get_settings", settings_with_rerank_disabled)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.configure_tracing", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_logging", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.configure_metrics", lambda service_name, settings: None)
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))
    called = []
    monkeypatch.setattr("citesearch.api.get_reranker", lambda model_name: called.append(model_name))

    with TestClient(app):
        pass

    assert called == []


def test_startup_configures_logging_and_metrics_alongside_tracing(monkeypatch):
    """lifespan must wire up configure_logging/configure_metrics alongside
    configure_tracing -- the app emits logs and records metrics, so both
    need their OTel providers set up before the app starts serving."""
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    monkeypatch.setattr("citesearch.api.seed_if_needed", lambda settings: None)
    monkeypatch.setattr("citesearch.api.load_index", lambda settings: None)
    monkeypatch.setattr("citesearch.api.get_bm25_index", lambda settings: (None, []))
    order = []
    monkeypatch.setattr(
        "citesearch.api.configure_tracing",
        lambda service_name, settings: order.append(("tracing", service_name)),
    )
    monkeypatch.setattr(
        "citesearch.api.configure_logging",
        lambda service_name, settings: order.append(("logging", service_name)),
    )
    monkeypatch.setattr(
        "citesearch.api.configure_metrics",
        lambda service_name, settings: order.append(("metrics", service_name)),
    )

    with TestClient(app):
        pass

    assert order == [
        ("tracing", "citesearch-app"),
        ("logging", "citesearch-app"),
        ("metrics", "citesearch-app"),
    ]


def test_ask_returns_answer_and_citations(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", lambda: object())
    captured = {}

    def fake_answer(query, settings, k, history=None, **_):
        captured["query"] = query
        captured["k"] = k
        return AnswerResult(text="42", citations=["a.pdf"], context="ctx")

    monkeypatch.setattr("citesearch.api.answer", fake_answer)

    response = TestClient(app).post("/v1/ask", json={"query": "What is X?"})

    assert response.status_code == 200
    assert response.json() == {"answer": "42", "citations": ["a.pdf"], "kind": "answer"}
    assert captured["query"] == "What is X?"
    assert captured["k"] == 5


def test_ask_passes_history_to_answer(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", lambda: object())
    captured = {}

    def fake_answer(query, settings, k, history=None, **_):
        captured["history"] = history
        return AnswerResult(text="ok", citations=[])

    monkeypatch.setattr("citesearch.api.answer", fake_answer)

    history = [
        {"role": "user", "content": "What is X?"},
        {"role": "assistant", "content": "X is a thing."},
    ]
    response = TestClient(app).post("/v1/ask", json={"query": "And Y?", "history": history})

    assert response.status_code == 200
    assert captured["history"] == [
        Turn(role="user", content="What is X?"),
        Turn(role="assistant", content="X is a thing."),
    ]
    assert all(isinstance(turn, Turn) for turn in captured["history"])


def test_ask_without_history_passes_empty_list(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", lambda: object())
    captured = {}

    def fake_answer(query, settings, k, history=None, **_):
        captured["history"] = history
        return AnswerResult(text="ok", citations=[])

    monkeypatch.setattr("citesearch.api.answer", fake_answer)

    response = TestClient(app).post("/v1/ask", json={"query": "hi"})

    assert response.status_code == 200
    assert captured["history"] == []


def test_ask_returns_kind_for_chitchat(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", lambda: object())

    def fake_answer(query, settings, k, history=None, **_):
        return AnswerResult(text="Hello!", citations=[], kind="chitchat")

    monkeypatch.setattr("citesearch.api.answer", fake_answer)

    response = TestClient(app).post("/v1/ask", json={"query": "hi there"})

    assert response.status_code == 200
    assert response.json() == {"answer": "Hello!", "citations": [], "kind": "chitchat"}


def test_ask_sets_session_id_span_attribute_when_provided(monkeypatch):
    """Review Focus: session_id is how Tempo groups every trace in one chat
    conversation together (TraceQL `span.session.id = ...`) -- it must land
    on the request's current span, not get silently dropped."""
    monkeypatch.setattr("citesearch.api.get_settings", lambda: object())
    monkeypatch.setattr("citesearch.api.answer", lambda query, settings, k, history=None, **_: AnswerResult(text="ok", citations=[]))

    class FakeSpan:
        def __init__(self):
            self.attributes = {}

        def set_attribute(self, key, value):
            self.attributes[key] = value

    fake_span = FakeSpan()

    class FakeTrace:
        @staticmethod
        def get_current_span():
            return fake_span

    monkeypatch.setattr("citesearch.api.trace", FakeTrace)

    response = TestClient(app).post("/v1/ask", json={"query": "hi", "session_id": "chat-abc-123"})

    assert response.status_code == 200
    assert fake_span.attributes.get("session.id") == "chat-abc-123"


def test_ask_without_session_id_does_not_set_span_attribute(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", lambda: object())
    monkeypatch.setattr("citesearch.api.answer", lambda query, settings, k, history=None, **_: AnswerResult(text="ok", citations=[]))

    class FakeSpan:
        def __init__(self):
            self.attributes = {}

        def set_attribute(self, key, value):
            self.attributes[key] = value

    fake_span = FakeSpan()

    class FakeTrace:
        @staticmethod
        def get_current_span():
            return fake_span

    monkeypatch.setattr("citesearch.api.trace", FakeTrace)

    response = TestClient(app).post("/v1/ask", json={"query": "hi"})

    assert response.status_code == 200
    assert fake_span.attributes == {}


def test_ask_rejects_oversized_history_turn():
    history = [{"role": "user", "content": "x" * 4001}]
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "history": history})
    assert response.status_code == 422


def test_ask_rejects_unknown_history_role():
    history = [{"role": "system", "content": "hi"}]
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "history": history})
    assert response.status_code == 422


def test_ask_rejects_empty_history_content():
    history = [{"role": "user", "content": ""}]
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "history": history})
    assert response.status_code == 422


def test_ask_rejects_oversized_history_list():
    history = [{"role": "user", "content": "hi"}] * 51
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "history": history})
    assert response.status_code == 422


def test_ask_accepts_history_at_the_size_limit(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", lambda: object())

    def fake_answer(query, settings, k, history=None, **_):
        return AnswerResult(text="ok", citations=[], kind="answer")

    monkeypatch.setattr("citesearch.api.answer", fake_answer)

    history = [{"role": "user", "content": "hi"}] * 50
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "history": history})
    assert response.status_code == 200


def test_ask_rejects_empty_query():
    response = TestClient(app).post("/v1/ask", json={"query": ""})
    assert response.status_code == 422


def test_ask_rejects_non_positive_k():
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "k": 0})
    assert response.status_code == 422


def test_ask_rejects_query_over_the_length_cap():
    response = TestClient(app).post("/v1/ask", json={"query": "a" * 4001})
    assert response.status_code == 422


def test_ask_accepts_query_at_the_length_cap(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", lambda: object())
    monkeypatch.setattr(
        "citesearch.api.answer",
        lambda query, settings, k, history=None, **_: AnswerResult(text="ok", citations=[], context=""),
    )

    response = TestClient(app).post("/v1/ask", json={"query": "a" * 4000})
    assert response.status_code == 200


def test_ask_rejects_k_over_the_cap():
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "k": 51})
    assert response.status_code == 422


def test_ask_accepts_k_at_the_cap(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", lambda: object())
    monkeypatch.setattr(
        "citesearch.api.answer",
        lambda query, settings, k, history=None, **_: AnswerResult(text="ok", citations=[], context=""),
    )

    response = TestClient(app).post("/v1/ask", json={"query": "hi", "k": 50})
    assert response.status_code == 200


def test_ask_returns_503_when_ollama_unavailable(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", lambda: object())

    def raise_error(query, settings, k, history=None, **_):
        raise OllamaUnavailableError("could not reach ollama")

    monkeypatch.setattr("citesearch.api.answer", raise_error)

    response = TestClient(app).post("/v1/ask", json={"query": "hi"})

    assert response.status_code == 503


def test_ask_returns_503_when_hosted_llm_unavailable(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", lambda: object())

    def raise_error(query, settings, k, history=None, **_):
        raise LLMUnavailableError("anthropic rate limited")

    monkeypatch.setattr("citesearch.api.answer", raise_error)

    response = TestClient(app).post("/v1/ask", json={"query": "hi"})

    assert response.status_code == 503
    assert "rate limited" in response.json()["detail"]


def test_evaluate_returns_results(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    results = [
        EvalResult(
            question="Q1",
            score=JudgeScore(
                accuracy=1.0,
                answer_relevance=1.0,
                context_relevance=1.0,
                completeness=1.0,
                justification="ok",
            ),
            error=None,
            intent="doc",
            expected_intent="doc",
            latency_seconds=0.5,
        ),
        EvalResult(question="Q2", score=None, error="boom"),
    ]
    monkeypatch.setattr("citesearch.api.run_evaluation", lambda settings, path: results)

    response = TestClient(app).post("/v1/evaluate", json={})

    assert response.status_code == 200
    body = response.json()
    assert body["results"][0]["question"] == "Q1"
    assert body["results"][0]["score"]["accuracy"] == 1.0
    assert body["results"][0]["error"] is None
    assert body["results"][0]["intent"] == "doc"
    assert body["results"][0]["expected_intent"] == "doc"
    assert body["results"][0]["latency_seconds"] == 0.5
    assert body["results"][1]["score"] is None
    assert body["results"][1]["error"] == "boom"
    assert body["results"][1]["intent"] is None
    assert body["summary"] == {
        "intent_accuracy": 1.0,
        "p50_latency_seconds": 0.5,
        "p95_latency_seconds": 0.5,
    }


def test_evaluate_overrides_embeddings_backend(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    captured = {}

    def fake_run_evaluation(settings, path):
        captured["backend"] = settings.embeddings_backend
        return []

    monkeypatch.setattr("citesearch.api.run_evaluation", fake_run_evaluation)

    response = TestClient(app).post("/v1/evaluate", json={"embeddings": "huggingface"})

    assert response.status_code == 200
    assert captured["backend"] == "huggingface"


def test_evaluate_rejects_invalid_embeddings_value():
    response = TestClient(app).post("/v1/evaluate", json={"embeddings": "bogus"})
    assert response.status_code == 422


def test_evaluate_overrides_hybrid_alpha(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    captured = {}

    def fake_run_evaluation(settings, path):
        captured["alpha"] = settings.hybrid_alpha
        return []

    monkeypatch.setattr("citesearch.api.run_evaluation", fake_run_evaluation)

    response = TestClient(app).post("/v1/evaluate", json={"hybrid_alpha": 0.8})

    assert response.status_code == 200
    assert captured["alpha"] == 0.8


def test_evaluate_overrides_rerank_enabled(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    captured = {}

    def fake_run_evaluation(settings, path):
        captured["rerank"] = settings.rerank_enabled
        return []

    monkeypatch.setattr("citesearch.api.run_evaluation", fake_run_evaluation)

    response = TestClient(app).post("/v1/evaluate", json={"rerank_enabled": False})

    assert response.status_code == 200
    assert captured["rerank"] is False


def test_evaluate_overrides_query_rewrite_enabled(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    captured = {}

    def fake_run_evaluation(settings, path):
        captured["rewrite"] = settings.query_rewrite_enabled
        return []

    monkeypatch.setattr("citesearch.api.run_evaluation", fake_run_evaluation)

    response = TestClient(app).post("/v1/evaluate", json={"query_rewrite_enabled": False})

    assert response.status_code == 200
    assert captured["rewrite"] is False


def test_evaluate_rejects_hybrid_alpha_out_of_range():
    response = TestClient(app).post("/v1/evaluate", json={"hybrid_alpha": 1.5})
    assert response.status_code == 422


def test_evaluate_accepts_hybrid_alpha_boundary_values(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    captured = []
    monkeypatch.setattr(
        "citesearch.api.run_evaluation",
        lambda settings, path: captured.append(settings.hybrid_alpha) or [],
    )

    low = TestClient(app).post("/v1/evaluate", json={"hybrid_alpha": 0.0})
    high = TestClient(app).post("/v1/evaluate", json={"hybrid_alpha": 1.0})

    assert low.status_code == 200 and high.status_code == 200
    assert captured == [0.0, 1.0]


def test_evaluate_combines_multiple_overrides_in_one_call(monkeypatch):
    monkeypatch.setattr("citesearch.api.get_settings", make_settings)
    captured = {}

    def fake_run_evaluation(settings, path):
        captured["backend"] = settings.embeddings_backend
        captured["alpha"] = settings.hybrid_alpha
        captured["rerank"] = settings.rerank_enabled
        captured["rewrite"] = settings.query_rewrite_enabled
        return []

    monkeypatch.setattr("citesearch.api.run_evaluation", fake_run_evaluation)

    response = TestClient(app).post(
        "/v1/evaluate",
        json={
            "embeddings": "huggingface",
            "hybrid_alpha": 0.8,
            "rerank_enabled": False,
            "query_rewrite_enabled": False,
        },
    )

    assert response.status_code == 200
    assert captured == {"backend": "huggingface", "alpha": 0.8, "rerank": False, "rewrite": False}


def test_package_logger_configured_for_info_with_a_handler():
    """Importing api.py must configure the citesearch logger so
    INFO-level messages (e.g. seed.py's progress logs) actually reach
    console output -- uvicorn only configures its own loggers, not ours."""
    package_logger = logging.getLogger("citesearch")
    assert package_logger.getEffectiveLevel() <= logging.INFO
    assert len(package_logger.handlers) >= 1

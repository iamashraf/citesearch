import pytest
from fastapi.testclient import TestClient

from citesearch.answer import AnswerResult
from citesearch.config import ProviderConfig, Settings, get_settings
from citesearch.deps import get_answerer, get_evaluator
from citesearch.evaluate import EvalResult, JudgeScore
from citesearch.llm import LLMUnavailableError, OllamaUnavailableError
from citesearch.router import Turn


pytestmark = pytest.mark.usefixtures("open_roles")


def make_settings() -> Settings:
    return Settings(
        generator=ProviderConfig(provider="ollama", model="llama3.1:8b"),
        judge=ProviderConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="x"),
    )


def test_ask_returns_answer_and_citations(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = lambda: object()
    captured = {}

    def fake_answer(query, settings, k, history=None, **_):
        captured["query"] = query
        captured["k"] = k
        return AnswerResult(text="42", citations=["a.pdf"], context="ctx")

    dependency_overrides[get_answerer] = lambda: fake_answer

    response = TestClient(app).post("/v1/ask", json={"query": "What is X?"})

    assert response.status_code == 200
    assert response.json() == {"answer": "42", "citations": ["a.pdf"], "kind": "answer"}
    assert captured["query"] == "What is X?"
    assert captured["k"] == 5


def test_ask_passes_history_to_answer(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = lambda: object()
    captured = {}

    def fake_answer(query, settings, k, history=None, **_):
        captured["history"] = history
        return AnswerResult(text="ok", citations=[])

    dependency_overrides[get_answerer] = lambda: fake_answer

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


def test_ask_without_history_passes_empty_list(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = lambda: object()
    captured = {}

    def fake_answer(query, settings, k, history=None, **_):
        captured["history"] = history
        return AnswerResult(text="ok", citations=[])

    dependency_overrides[get_answerer] = lambda: fake_answer

    response = TestClient(app).post("/v1/ask", json={"query": "hi"})

    assert response.status_code == 200
    assert captured["history"] == []


def test_ask_returns_kind_for_chitchat(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = lambda: object()

    def fake_answer(query, settings, k, history=None, **_):
        return AnswerResult(text="Hello!", citations=[], kind="chitchat")

    dependency_overrides[get_answerer] = lambda: fake_answer

    response = TestClient(app).post("/v1/ask", json={"query": "hi there"})

    assert response.status_code == 200
    assert response.json() == {"answer": "Hello!", "citations": [], "kind": "chitchat"}


def test_ask_sets_session_id_span_attribute_when_provided(app, monkeypatch, dependency_overrides):
    """Review Focus: session_id is how Tempo groups every trace in one chat
    conversation together (TraceQL `span.session.id = ...`) -- it must land
    on the request's current span, not get silently dropped."""
    dependency_overrides[get_settings] = lambda: object()
    dependency_overrides[get_answerer] = lambda: lambda query, settings, k, history=None, **_: AnswerResult(text="ok", citations=[])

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

    monkeypatch.setattr("citesearch.routes.ask.trace", FakeTrace)

    response = TestClient(app).post("/v1/ask", json={"query": "hi", "session_id": "chat-abc-123"})

    assert response.status_code == 200
    assert fake_span.attributes.get("session.id") == "chat-abc-123"


def test_ask_without_session_id_does_not_set_span_attribute(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = lambda: object()
    dependency_overrides[get_answerer] = lambda: lambda query, settings, k, history=None, **_: AnswerResult(text="ok", citations=[])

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

    monkeypatch.setattr("citesearch.routes.ask.trace", FakeTrace)

    response = TestClient(app).post("/v1/ask", json={"query": "hi"})

    assert response.status_code == 200
    assert fake_span.attributes == {}


def test_a_validation_failure_names_the_field_and_never_echoes_the_value(app):
    secret = "x" * 4001
    response = TestClient(app).post("/v1/ask", json={"query": secret})

    assert response.status_code == 422
    assert response.json().keys() == {"error", "field", "request_id"}
    assert (response.json()["error"], response.json()["field"]) == ("invalid", "query")
    assert secret not in response.text


def test_a_nested_failure_names_the_dotted_field(app):
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "history": [{"role": "system", "content": "hi"}]})

    assert response.json()["field"] == "history.0.role"


def test_ask_rejects_oversized_history_turn(app):
    history = [{"role": "user", "content": "x" * 4001}]
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "history": history})
    assert response.status_code == 422


def test_ask_rejects_unknown_history_role(app):
    history = [{"role": "system", "content": "hi"}]
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "history": history})
    assert response.status_code == 422


def test_ask_rejects_empty_history_content(app):
    history = [{"role": "user", "content": ""}]
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "history": history})
    assert response.status_code == 422


def test_ask_rejects_oversized_history_list(app):
    history = [{"role": "user", "content": "hi"}] * 51
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "history": history})
    assert response.status_code == 422


def test_ask_accepts_history_at_the_size_limit(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = lambda: object()

    def fake_answer(query, settings, k, history=None, **_):
        return AnswerResult(text="ok", citations=[], kind="answer")

    dependency_overrides[get_answerer] = lambda: fake_answer

    history = [{"role": "user", "content": "hi"}] * 50
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "history": history})
    assert response.status_code == 200


def test_ask_rejects_empty_query(app):
    response = TestClient(app).post("/v1/ask", json={"query": ""})
    assert response.status_code == 422


def test_ask_rejects_non_positive_k(app):
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "k": 0})
    assert response.status_code == 422


def test_ask_rejects_query_over_the_length_cap(app):
    response = TestClient(app).post("/v1/ask", json={"query": "a" * 4001})
    assert response.status_code == 422


def test_ask_accepts_query_at_the_length_cap(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = lambda: object()
    dependency_overrides[get_answerer] = lambda: (
        lambda query, settings, k, history=None, **_: AnswerResult(text="ok", citations=[], context="")
    )

    response = TestClient(app).post("/v1/ask", json={"query": "a" * 4000})
    assert response.status_code == 200


def test_ask_rejects_k_over_the_cap(app):
    response = TestClient(app).post("/v1/ask", json={"query": "hi", "k": 51})
    assert response.status_code == 422


def test_ask_accepts_k_at_the_cap(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = lambda: object()
    dependency_overrides[get_answerer] = lambda: (
        lambda query, settings, k, history=None, **_: AnswerResult(text="ok", citations=[], context="")
    )

    response = TestClient(app).post("/v1/ask", json={"query": "hi", "k": 50})
    assert response.status_code == 200


def test_ask_returns_503_when_ollama_unavailable(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = lambda: object()

    def raise_error(query, settings, k, history=None, **_):
        raise OllamaUnavailableError("could not reach ollama")

    dependency_overrides[get_answerer] = lambda: raise_error

    response = TestClient(app).post("/v1/ask", json={"query": "hi"})

    assert response.status_code == 503


def test_ask_returns_503_when_hosted_llm_unavailable(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = lambda: object()

    def raise_error(query, settings, k, history=None, **_):
        raise LLMUnavailableError("anthropic rate limited")

    dependency_overrides[get_answerer] = lambda: raise_error

    response = TestClient(app).post("/v1/ask", json={"query": "hi"})

    assert response.status_code == 503
    assert response.json()["error"] == "model_unavailable"
    assert response.headers["Retry-After"] == "1"
    assert "rate limited" not in response.text


def test_evaluate_returns_results(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = make_settings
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
    dependency_overrides[get_evaluator] = lambda: lambda settings, path: results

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


def test_evaluate_overrides_embeddings_backend(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = make_settings
    captured = {}

    def fake_run_evaluation(settings, path):
        captured["backend"] = settings.embeddings_backend
        return []

    dependency_overrides[get_evaluator] = lambda: fake_run_evaluation

    response = TestClient(app).post("/v1/evaluate", json={"embeddings": "huggingface"})

    assert response.status_code == 200
    assert captured["backend"] == "huggingface"


def test_evaluate_rejects_invalid_embeddings_value(app):
    response = TestClient(app).post("/v1/evaluate", json={"embeddings": "bogus"})
    assert response.status_code == 422


def test_evaluate_overrides_hybrid_alpha(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = make_settings
    captured = {}

    def fake_run_evaluation(settings, path):
        captured["alpha"] = settings.hybrid_alpha
        return []

    dependency_overrides[get_evaluator] = lambda: fake_run_evaluation

    response = TestClient(app).post("/v1/evaluate", json={"hybrid_alpha": 0.8})

    assert response.status_code == 200
    assert captured["alpha"] == 0.8


def test_evaluate_overrides_rerank_enabled(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = make_settings
    captured = {}

    def fake_run_evaluation(settings, path):
        captured["rerank"] = settings.rerank_enabled
        return []

    dependency_overrides[get_evaluator] = lambda: fake_run_evaluation

    response = TestClient(app).post("/v1/evaluate", json={"rerank_enabled": False})

    assert response.status_code == 200
    assert captured["rerank"] is False


def test_evaluate_overrides_query_rewrite_enabled(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = make_settings
    captured = {}

    def fake_run_evaluation(settings, path):
        captured["rewrite"] = settings.query_rewrite_enabled
        return []

    dependency_overrides[get_evaluator] = lambda: fake_run_evaluation

    response = TestClient(app).post("/v1/evaluate", json={"query_rewrite_enabled": False})

    assert response.status_code == 200
    assert captured["rewrite"] is False


def test_evaluate_rejects_hybrid_alpha_out_of_range(app):
    response = TestClient(app).post("/v1/evaluate", json={"hybrid_alpha": 1.5})
    assert response.status_code == 422


def test_evaluate_accepts_hybrid_alpha_boundary_values(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = make_settings
    captured = []
    dependency_overrides[get_evaluator] = lambda: (
        lambda settings, path: captured.append(settings.hybrid_alpha) or []
    )

    low = TestClient(app).post("/v1/evaluate", json={"hybrid_alpha": 0.0})
    high = TestClient(app).post("/v1/evaluate", json={"hybrid_alpha": 1.0})

    assert low.status_code == 200 and high.status_code == 200
    assert captured == [0.0, 1.0]


def test_evaluate_combines_multiple_overrides_in_one_call(app, monkeypatch, dependency_overrides):
    dependency_overrides[get_settings] = make_settings
    captured = {}

    def fake_run_evaluation(settings, path):
        captured["backend"] = settings.embeddings_backend
        captured["alpha"] = settings.hybrid_alpha
        captured["rerank"] = settings.rerank_enabled
        captured["rewrite"] = settings.query_rewrite_enabled
        return []

    dependency_overrides[get_evaluator] = lambda: fake_run_evaluation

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

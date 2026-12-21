import importlib.util
from pathlib import Path
from unittest.mock import patch

from ask_the_docs.answer import AnswerResult
from ask_the_docs.router import Turn

spec = importlib.util.spec_from_file_location("promptfoo_provider", Path(__file__).parent.parent / "evals" / "promptfoo_provider.py")
provider = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provider)


def test_call_api_returns_answer_text_and_metadata():
    result = AnswerResult(text="Attention weighs tokens [1].", citations=["src-a"], context="[1] (source: src-a)\nbody", kind="answer")
    with patch.object(provider, "answer", return_value=result) as mock_answer, patch.object(provider, "get_settings", return_value="settings"):
        out = provider.call_api("What is attention?", {}, {"vars": {}})

    mock_answer.assert_called_once_with("What is attention?", "settings", history=None, use_cache=False)
    assert out == {
        "output": "Attention weighs tokens [1].",
        "metadata": {"kind": "answer", "citations": ["src-a"], "context": "[1] (source: src-a)\nbody"},
    }


def test_call_api_passes_history_var_as_turns():
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    with patch.object(provider, "answer", return_value=AnswerResult(text="x", citations=[])) as mock_answer, patch.object(provider, "get_settings"):
        provider.call_api("more simply", {}, {"vars": {"history": history}})

    assert mock_answer.call_args.kwargs["history"] == [Turn(role="user", content="q"), Turn(role="assistant", content="a")]


def test_call_api_reports_exceptions_as_error():
    with patch.object(provider, "answer", side_effect=RuntimeError("boom")), patch.object(provider, "get_settings"):
        out = provider.call_api("q", {}, {"vars": {}})

    assert out == {"error": "RuntimeError: boom"}

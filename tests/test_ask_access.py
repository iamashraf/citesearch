import pytest
from fastapi.testclient import TestClient

from citesearch.answer import AnswerResult, _compute_answer
from citesearch.api import app
from citesearch.cli import build_parser
from citesearch.config import get_settings
from citesearch.deps import get_answerer
from tests.test_cli import make_settings


pytestmark = pytest.mark.usefixtures("open_roles")


def _capture_api(dependency_overrides):
    captured = {}

    def fake_answer(query, settings, k, history=None, labels=None, include_superseded=False):
        captured["labels"] = labels
        captured["include_superseded"] = include_superseded
        return AnswerResult(text="ok", citations=[])

    dependency_overrides[get_settings] = lambda: object()
    dependency_overrides[get_answerer] = lambda: fake_answer
    return captured


@pytest.mark.parametrize(
    "body,expected",
    [
        ({}, {"public"}),
        ({"audience": "public"}, {"public"}),
        ({"audience": "verified"}, {"public", "verified"}),
        ({"audience": "admin"}, set()),
        ({"labels": ["hr", "public"]}, {"hr", "public"}),
        ({"labels": ["hr"], "audience": "verified"}, {"hr"}),
        ({"labels": []}, set()),
    ],
)
def test_ask_maps_labels_and_audience(dependency_overrides, body, expected):
    captured = _capture_api(dependency_overrides)
    response = TestClient(app).post("/v1/ask", json={"query": "q", **body})
    assert response.status_code == 200
    assert captured["labels"] == frozenset(expected)
    assert captured["include_superseded"] is False


def test_ask_passes_include_superseded(dependency_overrides):
    captured = _capture_api(dependency_overrides)
    TestClient(app).post("/v1/ask", json={"query": "q", "include_superseded": True})
    assert captured["include_superseded"] is True


def test_cli_ask_flags(monkeypatch, capsys):
    captured = {}

    def fake_answer(query, settings, k, labels=None, include_superseded=False):
        captured.update(labels=labels, include_superseded=include_superseded)
        return AnswerResult(text="ok", citations=[])

    monkeypatch.setattr("citesearch.cli.answer", fake_answer)
    parser = build_parser()
    args = parser.parse_args(["ask", "q", "--audience", "verified", "--include-superseded"])
    args.func(args, make_settings())
    assert captured == {"labels": frozenset({"public", "verified"}), "include_superseded": True}

    args = parser.parse_args(["ask", "q", "--labels", "hr, eu"])
    args.func(args, make_settings())
    assert captured["labels"] == frozenset({"hr", "eu"})

    args = parser.parse_args(["ask", "q"])
    args.func(args, make_settings())
    assert captured["labels"] == frozenset({"public"})


def test_compute_answer_threads_labels_to_retrieve(monkeypatch):
    seen = {}

    def fake_retrieve(query, settings, k, search_query=None, labels=None, include_superseded=False):
        seen.update(labels=labels, include_superseded=include_superseded)
        return []

    monkeypatch.setattr("citesearch.answer.retrieve", fake_retrieve)
    _compute_answer("q", make_settings(), 5, labels=frozenset({"x"}), include_superseded=True)
    assert seen == {"labels": frozenset({"x"}), "include_superseded": True}

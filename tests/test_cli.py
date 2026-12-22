import ssl

import pytest
from pydantic import ValidationError

from citesearch.answer import AnswerResult
from citesearch.cli import build_parser
from citesearch.config import ProviderConfig, Settings
from citesearch.evaluate import EvalResult, JudgeScore
from citesearch.retrieval_eval import RetrievalCase, RetrievalResult
from citesearch.routing_eval import RoutingCase, RoutingResult


def make_settings(**overrides) -> Settings:
    fields = dict(
        generator=ProviderConfig(provider="ollama", model="llama3.1:8b"),
        judge=ProviderConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="x"),
    )
    fields.update(overrides)
    return Settings(**fields)


def test_ingest_dispatches_each_source_and_builds_index(monkeypatch):
    docs_by_source = {"a.pdf": ["doc-a"], "b.pdf": ["doc-b"]}
    monkeypatch.setattr("citesearch.cli.dispatch", lambda source: docs_by_source[source])
    captured = {}
    monkeypatch.setattr(
        "citesearch.cli.build_index", lambda docs, settings: captured.setdefault("docs", docs)
    )

    parser = build_parser()
    args = parser.parse_args(["ingest", "a.pdf", "b.pdf"])
    args.func(args, make_settings())

    assert captured["docs"] == ["doc-a", "doc-b"]


def test_index_discovers_docs_dir_and_builds_index(tmp_path, monkeypatch):
    settings = make_settings(docs_dir=tmp_path)
    monkeypatch.setattr(
        "citesearch.cli.dispatch_all_under_docs_dir",
        lambda s: (["doc-for-a.pdf", "doc-for-b.pdf"], 2),
    )
    captured = {}
    monkeypatch.setattr(
        "citesearch.cli.build_index", lambda docs, settings, **kw: captured.setdefault("docs", docs)
    )
    monkeypatch.setattr("citesearch.cli.prune_missing_docs_sources", lambda s: captured.setdefault("pruned", s))

    parser = build_parser()
    args = parser.parse_args(["index"])
    args.func(args, settings)

    assert captured["docs"] == ["doc-for-a.pdf", "doc-for-b.pdf"]
    assert captured["pruned"] is settings


def test_index_prunes_vanished_files_even_when_docs_dir_is_empty(tmp_path, monkeypatch):
    settings = make_settings(docs_dir=tmp_path)
    monkeypatch.setattr("citesearch.cli.dispatch_all_under_docs_dir", lambda s: ([], 0))
    pruned = []
    monkeypatch.setattr("citesearch.cli.prune_missing_docs_sources", lambda s: pruned.append(s))

    parser = build_parser()
    args = parser.parse_args(["index"])
    args.func(args, settings)

    assert pruned == [settings]


def test_ask_prints_answer_and_citations(capsys, monkeypatch):
    monkeypatch.setattr(
        "citesearch.cli.answer",
        lambda query, settings, k, **_: AnswerResult(text="42", citations=["a.pdf"], context="ctx"),
    )

    parser = build_parser()
    args = parser.parse_args(["ask", "What is the answer?"])
    args.func(args, make_settings())

    out = capsys.readouterr().out
    assert "42" in out
    assert "a.pdf" in out


def test_evaluate_overrides_embeddings_backend_and_prints_results(capsys, monkeypatch):
    captured_settings = {}

    def fake_run_evaluation(settings, questions_path):
        captured_settings["backend"] = settings.embeddings_backend
        return [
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
            )
        ]

    monkeypatch.setattr("citesearch.cli.run_evaluation", fake_run_evaluation)

    parser = build_parser()
    args = parser.parse_args(["evaluate", "--embeddings", "huggingface"])
    args.func(args, make_settings())

    assert captured_settings["backend"] == "huggingface"
    assert "Q1" in capsys.readouterr().out


def test_evaluate_defaults_to_golden_questions_path(monkeypatch):
    from pathlib import Path

    captured = {}

    def fake_run_evaluation(settings, questions_path):
        captured["questions_path"] = questions_path
        return []

    monkeypatch.setattr("citesearch.cli.run_evaluation", fake_run_evaluation)

    parser = build_parser()
    args = parser.parse_args(["evaluate"])
    args.func(args, make_settings())

    assert captured["questions_path"] == Path("evals/golden_questions.yaml")


def test_evaluate_overrides_questions_path(monkeypatch):
    from pathlib import Path

    captured = {}

    def fake_run_evaluation(settings, questions_path):
        captured["questions_path"] = questions_path
        return []

    monkeypatch.setattr("citesearch.cli.run_evaluation", fake_run_evaluation)

    parser = build_parser()
    args = parser.parse_args(["evaluate", "--questions", "evals/model_comparison_questions.yaml"])
    args.func(args, make_settings())

    assert captured["questions_path"] == Path("evals/model_comparison_questions.yaml")


def test_evaluate_overrides_hybrid_alpha(monkeypatch):
    captured_settings = {}

    def fake_run_evaluation(settings, questions_path):
        captured_settings["alpha"] = settings.hybrid_alpha
        return []

    monkeypatch.setattr("citesearch.cli.run_evaluation", fake_run_evaluation)

    parser = build_parser()
    args = parser.parse_args(["evaluate", "--hybrid-alpha", "0.8"])
    args.func(args, make_settings())

    assert captured_settings["alpha"] == 0.8


def test_evaluate_overrides_rerank_enabled(monkeypatch):
    captured_settings = {}

    def fake_run_evaluation(settings, questions_path):
        captured_settings["rerank"] = settings.rerank_enabled
        return []

    monkeypatch.setattr("citesearch.cli.run_evaluation", fake_run_evaluation)

    parser = build_parser()
    args = parser.parse_args(["evaluate", "--rerank", "false"])
    args.func(args, make_settings())

    assert captured_settings["rerank"] is False


def test_evaluate_overrides_query_rewrite_enabled(monkeypatch):
    captured_settings = {}

    def fake_run_evaluation(settings, questions_path):
        captured_settings["rewrite"] = settings.query_rewrite_enabled
        return []

    monkeypatch.setattr("citesearch.cli.run_evaluation", fake_run_evaluation)

    parser = build_parser()
    args = parser.parse_args(["evaluate", "--query-rewrite", "false"])
    args.func(args, make_settings())

    assert captured_settings["rewrite"] is False


def test_evaluate_overrides_graph_enabled(monkeypatch):
    captured_settings = {}

    def fake_run_evaluation(settings, questions_path):
        captured_settings["graph"] = settings.graph_enabled
        return []

    monkeypatch.setattr("citesearch.cli.run_evaluation", fake_run_evaluation)

    parser = build_parser()
    args = parser.parse_args(["evaluate", "--graph", "true"])
    args.func(args, make_settings(neo4j_password="test-only-secret"))

    assert captured_settings["graph"] is True


def test_evaluate_rejects_hybrid_alpha_out_of_range(monkeypatch):
    monkeypatch.setattr("citesearch.cli.run_evaluation", lambda settings, path: [])
    parser = build_parser()
    args = parser.parse_args(["evaluate", "--hybrid-alpha", "5.0"])

    with pytest.raises(ValidationError):
        args.func(args, make_settings())


def test_evaluate_combines_multiple_overrides_in_one_call(monkeypatch):
    captured_settings = {}

    def fake_run_evaluation(settings, questions_path):
        captured_settings["backend"] = settings.embeddings_backend
        captured_settings["alpha"] = settings.hybrid_alpha
        captured_settings["rerank"] = settings.rerank_enabled
        captured_settings["rewrite"] = settings.query_rewrite_enabled
        return []

    monkeypatch.setattr("citesearch.cli.run_evaluation", fake_run_evaluation)

    parser = build_parser()
    args = parser.parse_args(
        [
            "evaluate",
            "--embeddings",
            "huggingface",
            "--hybrid-alpha",
            "0.8",
            "--rerank",
            "false",
            "--query-rewrite",
            "false",
        ]
    )
    args.func(args, make_settings())

    assert captured_settings == {"backend": "huggingface", "alpha": 0.8, "rerank": False, "rewrite": False}


def test_eval_routing_prints_report(capsys, monkeypatch):
    monkeypatch.setattr("citesearch.cli.run_routing_eval", lambda settings, cases: [])

    parser = build_parser()
    args = parser.parse_args(["eval-routing"])
    args.func(args, make_settings())

    assert "critical: 0" in capsys.readouterr().out


def test_eval_routing_exits_1_when_a_result_is_critical(monkeypatch):
    monkeypatch.setattr(
        "citesearch.cli.run_routing_eval",
        lambda settings, cases: [
            RoutingResult(
                case=RoutingCase(input="what is LoRA?", expected_intent="doc", category="doc"),
                actual_intent="chitchat",
                source="llm",
                critical=True,
            )
        ],
    )

    parser = build_parser()
    args = parser.parse_args(["eval-routing"])

    with pytest.raises(SystemExit) as exc_info:
        args.func(args, make_settings())
    assert exc_info.value.code == 1


def test_eval_routing_does_not_exit_without_a_critical_result(monkeypatch):
    monkeypatch.setattr(
        "citesearch.cli.run_routing_eval",
        lambda settings, cases: [
            RoutingResult(
                case=RoutingCase(input="thanks!", expected_intent="chitchat", category="chitchat"),
                actual_intent="chitchat",
                source="rules",
                critical=False,
            )
        ],
    )

    parser = build_parser()
    args = parser.parse_args(["eval-routing"])

    args.func(args, make_settings())  # does not raise SystemExit


def test_eval_routing_passes_custom_cases_path(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "citesearch.cli.run_routing_eval",
        lambda settings, cases: captured.setdefault("cases", cases) and [],
    )

    parser = build_parser()
    args = parser.parse_args(["eval-routing", "--cases", "custom/cases.yaml"])
    args.func(args, make_settings())

    assert str(captured["cases"]) == "custom/cases.yaml"


def test_eval_retrieval_prints_report(capsys, monkeypatch):
    monkeypatch.setattr("citesearch.cli.run_retrieval_eval", lambda settings, cases, k: [])

    parser = build_parser()
    args = parser.parse_args(["eval-retrieval", "--min-hit-at-k", "0"])
    args.func(args, make_settings())

    assert "hit@1" in capsys.readouterr().out


def test_eval_retrieval_exits_1_below_threshold(monkeypatch):
    monkeypatch.setattr(
        "citesearch.cli.run_retrieval_eval",
        lambda settings, cases, k: [
            RetrievalResult(
                case=RetrievalCase(question="what is LoRA?", expected_source="s1"),
                rank=None,
                returned_sources=["x"],
            )
        ],
    )

    parser = build_parser()
    args = parser.parse_args(["eval-retrieval", "--min-hit-at-k", "0.9"])

    with pytest.raises(SystemExit) as exc_info:
        args.func(args, make_settings())
    assert exc_info.value.code == 1


def test_eval_retrieval_does_not_exit_at_or_above_threshold(monkeypatch):
    monkeypatch.setattr(
        "citesearch.cli.run_retrieval_eval",
        lambda settings, cases, k: [
            RetrievalResult(
                case=RetrievalCase(question="what is LoRA?", expected_source="s1"),
                rank=1,
                returned_sources=["s1"],
            )
        ],
    )

    parser = build_parser()
    args = parser.parse_args(["eval-retrieval", "--min-hit-at-k", "0.9"])

    args.func(args, make_settings())  # does not raise SystemExit


def test_eval_retrieval_does_not_exit_exactly_at_threshold(monkeypatch):
    monkeypatch.setattr(
        "citesearch.cli.run_retrieval_eval",
        lambda settings, cases, k: [
            RetrievalResult(
                case=RetrievalCase(question="q1", expected_source="s1"), rank=1, returned_sources=["s1"]
            ),
            RetrievalResult(
                case=RetrievalCase(question="q2", expected_source="s2"), rank=None, returned_sources=["x"]
            ),
        ],
    )

    parser = build_parser()
    args = parser.parse_args(["eval-retrieval", "--min-hit-at-k", "0.5"])

    args.func(args, make_settings())  # hit_at_k == 0.5 exactly; does not raise SystemExit


def test_eval_retrieval_passes_custom_cases_path_and_k(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "citesearch.cli.run_retrieval_eval",
        lambda settings, cases, k: captured.update(cases=cases, k=k) or [],
    )

    parser = build_parser()
    args = parser.parse_args(
        ["eval-retrieval", "--cases", "custom/cases.yaml", "--k", "3", "--min-hit-at-k", "0"]
    )
    args.func(args, make_settings())

    assert str(captured["cases"]) == "custom/cases.yaml"
    assert captured["k"] == 3


def test_serve_starts_uvicorn(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "citesearch.cli.uvicorn.run",
        lambda app, host, port, log_level: captured.update(
            app=app, host=host, port=port, log_level=log_level
        ),
    )

    parser = build_parser()
    args = parser.parse_args(["serve"])
    args.func(args, make_settings())

    from citesearch.api import app as api_app

    assert captured["app"] is api_app
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8000


def test_serve_uses_the_configured_api_host(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "citesearch.cli.uvicorn.run",
        lambda app, host, port, log_level: captured.update(host=host),
    )

    args = build_parser().parse_args(["serve"])
    args.func(args, make_settings(api_host="192.0.2.1"))

    assert captured["host"] == "192.0.2.1"


def test_serve_uses_the_configured_api_port(monkeypatch):
    captured = {}
    monkeypatch.setattr("citesearch.cli.uvicorn.run", lambda app, **kwargs: captured.update(kwargs))

    args = build_parser().parse_args(["serve"])
    args.func(args, make_settings(api_port=9123))

    assert captured["port"] == 9123


def _serve_kwargs(monkeypatch, *argv, **settings):
    captured = {}
    monkeypatch.setattr("citesearch.cli.uvicorn.run", lambda app, **kwargs: captured.update(kwargs))
    args = build_parser().parse_args(["serve", *argv])
    args.func(args, make_settings(**settings))
    return captured


def test_serve_without_tls_flags_passes_no_tls_options(monkeypatch):
    captured = _serve_kwargs(monkeypatch)

    assert not [key for key in captured if key.startswith("ssl_")]


def test_serve_tls_cert_and_key_enable_tls_without_requiring_client_certs(monkeypatch):
    captured = _serve_kwargs(monkeypatch, "--tls-cert", "s.pem", "--tls-key", "s.key")

    assert captured["ssl_certfile"] == "s.pem"
    assert captured["ssl_keyfile"] == "s.key"
    assert "ssl_ca_certs" not in captured
    assert "ssl_cert_reqs" not in captured


def test_serve_client_ca_requires_a_client_certificate(monkeypatch):
    captured = _serve_kwargs(monkeypatch, "--tls-cert", "s.pem", "--tls-key", "s.key", "--tls-client-ca", "ca.pem")

    assert captured["ssl_ca_certs"] == "ca.pem"
    assert captured["ssl_cert_reqs"] == ssl.CERT_REQUIRED


@pytest.mark.parametrize(
    "argv",
    [["--tls-cert", "s.pem"], ["--tls-key", "s.key"], ["--tls-client-ca", "ca.pem"], ["--tls-key", "s.key", "--tls-client-ca", "ca.pem"]],
)
def test_serve_refuses_a_partial_tls_setup_instead_of_starting_without_it(monkeypatch, argv):
    monkeypatch.setattr("citesearch.cli.uvicorn.run", lambda app, **kwargs: pytest.fail("must not start"))
    args = build_parser().parse_args(["serve", *argv])

    with pytest.raises(SystemExit):
        args.func(args, make_settings())


MTLS = ["--tls-cert", "s.pem", "--tls-key", "s.key", "--tls-client-ca", "ca.pem"]


def test_serve_without_a_san_flag_keeps_the_stock_protocol(monkeypatch):
    assert "http" not in _serve_kwargs(monkeypatch, *MTLS)


def test_serve_san_flags_and_the_setting_share_one_allowed_set(monkeypatch):
    captured = _serve_kwargs(
        monkeypatch, *MTLS, "--tls-client-san", "spiffe://a/x", "--tls-client-san", "spiffe://a/y", tls_client_san=" spiffe://a/z, ,spiffe://a/x"
    )

    assert captured["http"].__name__ == "SanProtocol"
    assert captured["http"].allowed == {"spiffe://a/x", "spiffe://a/y", "spiffe://a/z"}


def test_serve_with_a_san_check_refuses_websocket_upgrades_and_without_one_leaves_them(monkeypatch):
    assert _serve_kwargs(monkeypatch, *MTLS, "--tls-client-san", "spiffe://a/x")["ws"] == "none"
    assert "ws" not in _serve_kwargs(monkeypatch, *MTLS)


def test_serve_san_from_the_setting_alone_turns_the_check_on(monkeypatch):
    captured = _serve_kwargs(monkeypatch, *MTLS, tls_client_san="spiffe://a/x")

    assert captured["http"].allowed == {"spiffe://a/x"}


@pytest.mark.parametrize("argv", [["--tls-client-san", "spiffe://a/x"], ["--tls-cert", "s.pem", "--tls-key", "s.key", "--tls-client-san", "spiffe://a/x"]])
def test_serve_refuses_a_san_without_mutual_tls_because_there_would_be_no_verified_certificate(monkeypatch, argv):
    monkeypatch.setattr("citesearch.cli.uvicorn.run", lambda app, **kwargs: pytest.fail("must not start"))
    args = build_parser().parse_args(["serve", *argv])

    with pytest.raises(SystemExit):
        args.func(args, make_settings())


def test_serve_ingest_san_flags_and_the_setting_form_the_ingest_set(monkeypatch):
    captured = _serve_kwargs(
        monkeypatch, *MTLS, "--tls-client-san", "spiffe://a/x", "--tls-ingest-san", "spiffe://a/i", tls_ingest_san=" spiffe://a/j, ,spiffe://a/i"
    )

    assert captured["http"].allowed == {"spiffe://a/x"}
    assert captured["http"].ingest_allowed == {"spiffe://a/i", "spiffe://a/j"}


def test_serve_ingest_san_alone_turns_the_check_on(monkeypatch):
    assert _serve_kwargs(monkeypatch, *MTLS, tls_ingest_san="spiffe://a/i")["http"].ingest_allowed == {"spiffe://a/i"}


@pytest.mark.parametrize("argv", [["--tls-ingest-san", "spiffe://a/i"], ["--tls-cert", "s.pem", "--tls-key", "s.key", "--tls-ingest-san", "spiffe://a/i"]])
def test_serve_refuses_an_ingest_san_without_mutual_tls(monkeypatch, argv):
    monkeypatch.setattr("citesearch.cli.uvicorn.run", lambda app, **kwargs: pytest.fail("must not start"))
    args = build_parser().parse_args(["serve", *argv])

    with pytest.raises(SystemExit):
        args.func(args, make_settings())


def test_serve_refuses_the_same_san_in_both_sets_because_the_identities_would_not_be_separate(monkeypatch):
    monkeypatch.setattr("citesearch.cli.uvicorn.run", lambda app, **kwargs: pytest.fail("must not start"))
    args = build_parser().parse_args(["serve", *MTLS, "--tls-client-san", "spiffe://a/x", "--tls-ingest-san", "spiffe://a/x"])

    with pytest.raises(SystemExit, match="spiffe://a/x"):
        args.func(args, make_settings())


def test_worker_runs_the_worker_loop(monkeypatch):
    captured = {}

    async def fake_run_worker(settings):
        captured["settings"] = settings

    monkeypatch.setattr("citesearch.worker.run_worker", fake_run_worker)

    parser = build_parser()
    args = parser.parse_args(["worker"])
    settings = make_settings()
    args.func(args, settings)


def test_watch_runs_the_watcher_loop(monkeypatch):
    captured = {}

    async def fake_watch_docs_dir(settings):
        captured["settings"] = settings

    monkeypatch.setattr("citesearch.watcher.watch_docs_dir", fake_watch_docs_dir)

    parser = build_parser()
    args = parser.parse_args(["watch"])
    settings = make_settings()
    args.func(args, settings)

    assert captured["settings"] is settings

    assert captured["settings"] is settings


def test_evaluate_reports_errors(capsys, monkeypatch):
    monkeypatch.setattr(
        "citesearch.cli.run_evaluation",
        lambda settings, questions_path: [EvalResult(question="Q1", score=None, error="boom")],
    )

    parser = build_parser()
    args = parser.parse_args(["evaluate"])
    args.func(args, make_settings())

    out = capsys.readouterr().out
    assert "Q1" in out
    assert "boom" in out


def test_evaluate_prints_intent_and_latency_summary(capsys, monkeypatch):
    monkeypatch.setattr(
        "citesearch.cli.run_evaluation",
        lambda settings, questions_path: [
            EvalResult(
                question="Q1",
                score=JudgeScore(1.0, 1.0, 1.0, 1.0, "ok"),
                error=None,
                intent="doc",
                expected_intent="doc",
                latency_seconds=0.5,
            )
        ],
    )

    parser = build_parser()
    args = parser.parse_args(["evaluate"])
    args.func(args, make_settings())

    out = capsys.readouterr().out
    assert "intent_accuracy=1.00" in out
    assert "p50_latency_seconds=0.50" in out
    assert "p95_latency_seconds=0.50" in out


def test_evaluate_prints_n_a_summary_when_no_results(capsys, monkeypatch):
    monkeypatch.setattr("citesearch.cli.run_evaluation", lambda settings, questions_path: [])

    parser = build_parser()
    args = parser.parse_args(["evaluate"])
    args.func(args, make_settings())

    out = capsys.readouterr().out
    assert "intent_accuracy=n/a" in out
    assert "p50_latency_seconds=n/a" in out
    assert "p95_latency_seconds=n/a" in out


def test_index_rebuild_graph_flag_requests_a_full_graph_rebuild(tmp_path, monkeypatch):
    settings = make_settings(docs_dir=tmp_path)
    monkeypatch.setattr("citesearch.cli.dispatch_all_under_docs_dir", lambda s: (["doc"], 1))
    monkeypatch.setattr("citesearch.cli.prune_missing_docs_sources", lambda s: set())
    calls = []
    monkeypatch.setattr("citesearch.cli.build_index", lambda docs, settings, **kw: calls.append(kw))

    for argv in (["index"], ["index", "--rebuild-graph"]):
        args = build_parser().parse_args(argv)
        args.func(args, settings)

    assert calls == [{"full_graph_rebuild": False}, {"full_graph_rebuild": True}]


def test_serve_refuses_a_documents_token_with_a_client_ca_and_no_ingest_san(monkeypatch, tmp_path):
    monkeypatch.setattr("citesearch.cli.uvicorn.run", lambda app, **kwargs: pytest.fail("must not start"))
    args = build_parser().parse_args(["serve", *MTLS, "--tls-client-san", "spiffe://a/x"])

    with pytest.raises(SystemExit, match="ingest"):
        args.func(args, make_settings(documents_token_file=tmp_path / "documents.token"))

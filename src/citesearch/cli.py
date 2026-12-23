"""Command-line entry point: ingest, index, ask, evaluate."""

import argparse
import ssl
import sys
from pathlib import Path

import uvicorn

from citesearch.access import caller_labels
from citesearch.answer import answer
from citesearch.config import Settings, get_settings
from citesearch.evaluate import run_evaluation, summarize
from citesearch.index import build_index, prune_missing_docs_sources
from citesearch.ingest import dispatch, dispatch_all_under_docs_dir
from citesearch.retrieval_eval import retrieval_metrics, retrieval_report, run_retrieval_eval
from citesearch.routing_eval import routing_report, run_routing_eval
from citesearch.mtls import san_protocol
from citesearch.security import Role
from citesearch.token_files import check_token_files, token_paths, write_token_files

GOLDEN_QUESTIONS_PATH = Path("evals/golden_questions.yaml")
SECRETS_DIR = Path("secrets")
ROUTING_CASES_PATH = Path("evals/routing_cases.yaml")
RETRIEVAL_CASES_PATH = Path("evals/retrieval_cases.yaml")


def _ingest(args: argparse.Namespace, settings) -> None:
    docs = []
    for source in args.sources:
        docs.extend(dispatch(source))
    if docs:
        build_index(docs, settings)
    print(f"Ingested {len(docs)} document(s) from {len(args.sources)} source(s).")


def _index(args: argparse.Namespace, settings) -> None:
    """Bulk re-index everything already under docs_dir; idempotent."""
    docs, file_count = dispatch_all_under_docs_dir(settings)
    if docs:
        build_index(docs, settings, full_graph_rebuild=args.rebuild_graph)
    prune_missing_docs_sources(settings)
    print(f"Indexed {len(docs)} document(s) from {file_count} file(s) under {settings.docs_dir}.")


def _ask(args: argparse.Namespace, settings) -> None:
    labels = args.labels.split(",") if args.labels is not None else None
    result = answer(
        args.query,
        settings,
        k=args.k,
        labels=caller_labels(labels, args.audience),
        include_superseded=args.include_superseded,
    )
    print(result.text)
    if result.citations:
        print("\nSources:")
        for citation in result.citations:
            print(f"- {citation}")


def _evaluate(args: argparse.Namespace, settings) -> None:
    overrides = {}
    if args.embeddings:
        overrides["embeddings_backend"] = args.embeddings
    if args.hybrid_alpha is not None:
        overrides["hybrid_alpha"] = args.hybrid_alpha
    if args.rerank is not None:
        overrides["rerank_enabled"] = args.rerank == "true"
    if args.query_rewrite is not None:
        overrides["query_rewrite_enabled"] = args.query_rewrite == "true"
    if args.graph is not None:
        overrides["graph_enabled"] = args.graph == "true"
    if overrides:
        # model_copy(update=...) skips validation entirely -- model_validate
        # re-runs it, so an out-of-range --hybrid-alpha is rejected here the
        # same way the API already rejects it, instead of silently passing
        # through to run_evaluation.
        settings = Settings.model_validate({**settings.model_dump(exclude={"ground_low_confidence_score"}), **overrides})  # evaluate never reads the mark; the default would otherwise count as explicit

    questions_path = Path(args.questions) if args.questions else GOLDEN_QUESTIONS_PATH
    results = run_evaluation(settings, questions_path)
    for result in results:
        if result.error:
            print(f"{result.question}: ERROR ({result.error})")
        else:
            s = result.score
            print(
                f"{result.question}: accuracy={s.accuracy} answer_relevance={s.answer_relevance} "
                f"context_relevance={s.context_relevance} completeness={s.completeness}"
            )

    def _fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    summary = summarize(results)
    print(
        f"\nintent_accuracy={_fmt(summary['intent_accuracy'])} "
        f"p50_latency_seconds={_fmt(summary['p50_latency_seconds'])} "
        f"p95_latency_seconds={_fmt(summary['p95_latency_seconds'])}"
    )


def _eval_routing(args: argparse.Namespace, settings) -> None:
    results = run_routing_eval(settings, args.cases)
    print(routing_report(results))
    if any(result.critical for result in results):
        sys.exit(1)


def _eval_retrieval(args: argparse.Namespace, settings) -> None:
    results = run_retrieval_eval(settings, args.cases, args.k)
    print(retrieval_report(results, args.k))
    if retrieval_metrics(results)["hit_at_k"] < args.min_hit_at_k:
        sys.exit(1)


def _tls_options(args: argparse.Namespace, settings) -> dict:
    """uvicorn TLS kwargs; a client CA makes a client certificate mandatory (mutual TLS), and allowed URI SANs add a per-request route-group check (read SANs, ingest SANs). A partial setup exits instead of serving plain."""
    sans = {*(args.tls_client_san or []), *(san.strip() for san in settings.tls_client_san.split(",") if san.strip())}
    ingest = {*(args.tls_ingest_san or []), *(san.strip() for san in settings.tls_ingest_san.split(",") if san.strip())}
    if not (args.tls_cert and args.tls_key):
        if args.tls_cert or args.tls_key or args.tls_client_ca or sans or ingest:
            sys.exit("--tls-cert and --tls-key are required together, and before --tls-client-ca")
        return {}
    if (sans or ingest) and not args.tls_client_ca:
        sys.exit("--tls-client-san and --tls-ingest-san need --tls-client-ca: without it there is no verified client certificate to check")
    if settings.documents_token_file and args.tls_client_ca and not ingest:
        sys.exit("DOCUMENTS_TOKEN_FILE with --tls-client-ca needs --tls-ingest-san: mutual TLS with no write identity would leave the documents routes to the read identities")
    if sans & ingest:
        sys.exit(f"the same SAN is in both the read and ingest sets, so the identities are not separate: {', '.join(sorted(sans & ingest))}")
    options = {"ssl_certfile": args.tls_cert, "ssl_keyfile": args.tls_key}
    if args.tls_client_ca:
        options |= {"ssl_ca_certs": args.tls_client_ca, "ssl_cert_reqs": ssl.CERT_REQUIRED}
    if sans or ingest:
        options["http"] = san_protocol(sans, ingest)
        options["ws"] = "none"  # uvicorn builds the WebSocket protocol from the unwrapped app, so an upgrade would skip the SAN check
    return options


def _serve(args: argparse.Namespace, settings) -> None:
    from citesearch.api import app  # lazy: building the app reads the environment, which other commands need not

    uvicorn.run(app, host=settings.api_host, port=settings.api_port, log_level="info", **_tls_options(args, settings))


def _auth_init(args: argparse.Namespace, settings) -> None:
    try:
        paths = write_token_files(args.dir, args.force)
    except FileExistsError as exc:
        raise SystemExit(f"{exc} already exists" + ("" if args.force else "; pass --force to replace the tokens")) from exc
    except OSError as exc:
        raise SystemExit(f"nothing written: {exc}") from exc
    for role, path in paths.items():
        print(f"{role.value.upper()}_TOKEN_FILE={path}")


def _auth_check(args: argparse.Namespace, settings) -> None:
    if args.dir:
        layout = token_paths(args.dir)
        files = {f"{service}/{role.value}.token": path for service, paths in layout.items() for role, path in paths.items()}
        copies = {f"web/{role.value}.token": f"app/{role.value}.token" for role in layout["web"]}
    else:
        roles = [role for role in (Role if settings.serve_mode == "full" else [Role.GROUND]) if role not in (Role.DOCUMENTS, Role.PURGE)]
        roles += [Role.DOCUMENTS] if settings.documents_token_file else []
        roles += [Role.PURGE] if settings.purge_token_file else []
        files = {f"{role.name}_TOKEN_FILE": getattr(settings, f"{role.value}_token_file") for role in roles}
        copies = {}
    lines, ok = check_token_files(files, copies)
    print("\n".join(lines))
    if not ok:
        raise SystemExit(1)


def _worker(args: argparse.Namespace, settings) -> None:
    import asyncio

    from citesearch.worker import run_worker

    asyncio.run(run_worker(settings))


def _watch(args: argparse.Namespace, settings) -> None:
    import asyncio

    from citesearch.watcher import watch_docs_dir

    asyncio.run(watch_docs_dir(settings))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="citesearch")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Load and index one or more sources (paths or URLs)")
    ingest_parser.add_argument("sources", nargs="+")
    ingest_parser.set_defaults(func=_ingest)

    index_parser = subparsers.add_parser(
        "index", help="Bulk re-index everything under docs_dir (idempotent)"
    )
    index_parser.add_argument("--rebuild-graph", action="store_true", help="Rebuild the whole knowledge graph instead of updating it incrementally")
    index_parser.set_defaults(func=_index)

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the indexed documents")
    ask_parser.add_argument("query")
    ask_parser.add_argument("--k", type=int, default=5)
    ask_parser.add_argument("--labels", help="comma-separated caller labels (default: public)")
    ask_parser.add_argument("--audience", help="legacy: public or verified; --labels wins")
    ask_parser.add_argument("--include-superseded", action="store_true")
    ask_parser.set_defaults(func=_ask)

    evaluate_parser = subparsers.add_parser("evaluate", help="Run the golden question set through the LLM judge")
    evaluate_parser.add_argument("--embeddings", choices=["ollama", "huggingface"], default=None)
    evaluate_parser.add_argument("--hybrid-alpha", type=float, default=None)
    evaluate_parser.add_argument("--rerank", choices=["true", "false"], default=None)
    evaluate_parser.add_argument("--query-rewrite", choices=["true", "false"], default=None)
    evaluate_parser.add_argument("--graph", choices=["true", "false"], default=None)
    evaluate_parser.add_argument("--questions", default=None, help="Path to a golden-question-set YAML; defaults to evals/golden_questions.yaml")
    evaluate_parser.set_defaults(func=_evaluate)

    eval_routing_parser = subparsers.add_parser(
        "eval-routing", help="Run the labeled routing case set through route() and report accuracy"
    )
    eval_routing_parser.add_argument("--cases", type=Path, default=ROUTING_CASES_PATH)
    eval_routing_parser.set_defaults(func=_eval_routing)

    eval_retrieval_parser = subparsers.add_parser(
        "eval-retrieval", help="Run the labeled retrieval case set through retrieve() and report hit@k/MRR"
    )
    eval_retrieval_parser.add_argument("--cases", type=Path, default=RETRIEVAL_CASES_PATH)
    eval_retrieval_parser.add_argument("--k", type=int, default=5)
    # Calibrated against the live stack on 2026-10-31: measured hit@5=0.87,
    # hit@1=0.73, MRR=0.79 over the 15 seeded papers (llama3.1:8b generator,
    # nomic-embed-text embeddings). Set just under the measured baseline.
    eval_retrieval_parser.add_argument("--min-hit-at-k", type=float, default=0.85)
    eval_retrieval_parser.set_defaults(func=_eval_retrieval)

    serve_parser = subparsers.add_parser("serve", help="Run the long-running HTTP API server")
    serve_parser.add_argument("--tls-cert", help="server certificate (PEM); serves HTTPS")
    serve_parser.add_argument("--tls-key", help="server private key (PEM)")
    serve_parser.add_argument("--tls-client-ca", help="CA (PEM) that client certificates must chain to; turns on mutual TLS")
    serve_parser.add_argument("--tls-client-san", action="append", help="URI SAN a client certificate must carry (repeatable, or TLS_CLIENT_SAN, comma-separated); needs --tls-client-ca")
    serve_parser.add_argument("--tls-ingest-san", action="append", help="URI SAN allowed on /v1/documents only (repeatable, or TLS_INGEST_SAN, comma-separated); needs --tls-client-ca")
    serve_parser.set_defaults(func=_serve)

    auth_parser = subparsers.add_parser("auth", help="Manage the bearer tokens the HTTP API checks")
    auth_commands = auth_parser.add_subparsers(dest="auth_command", required=True)
    auth_init_parser = auth_commands.add_parser(
        "init", help="Write the token files for the app and web services and print the app's *_TOKEN_FILE settings"
    )
    auth_init_parser.add_argument("--dir", type=Path, default=SECRETS_DIR, help="where to write the token files")
    auth_init_parser.add_argument("--force", action="store_true", help="replace token files that already exist")
    auth_init_parser.set_defaults(func=_auth_init)
    auth_check_parser = auth_commands.add_parser(
        "check", help="Report whether each token file exists, can be read by this user, is not blank, and differs from the others"
    )
    auth_check_parser.add_argument("--dir", type=Path, help="a directory made by auth init; default: the *_TOKEN_FILE settings, as a container sees them")
    auth_check_parser.set_defaults(func=_auth_check)

    worker_parser = subparsers.add_parser("worker", help="Run the async ingestion worker, consuming jobs from NATS")
    worker_parser.set_defaults(func=_worker)

    watch_parser = subparsers.add_parser(
        "watch", help="Watch docs_dir and enqueue an ingest job for each new/changed file"
    )
    watch_parser.set_defaults(func=_watch)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args, get_settings())

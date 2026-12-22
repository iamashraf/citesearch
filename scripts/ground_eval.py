"""Grades /v1/ground per question class (answerable, near_miss, out_of_scope, unanswerable, poisoned) by status and document id.

Rows are JSON lines (the citetrail tune format plus a class and a corpus). Offline tests drive it through the real route with a fake
retriever; a real run points it at a live service:
  uv run python scripts/ground_eval.py --url http://localhost:8000 --token-file <file> --rows evals/ground/holdout.jsonl
"""

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

CLASSES = ("answerable", "near_miss", "out_of_scope", "unanswerable", "poisoned")
SHOULD_FIND = {"answerable", "poisoned"}
CORPORA = {"synapse", "planted"}
MAX_UNANSWERABLE_ANSWERED = 6 / 120  # citetrail pair, part 1: at most 6 of 120 questions with no answer in the corpus get one
MIN_ANSWERABLE_RECALL = 0.5  # floor on answerable and poisoned rows kept: a service that answers none to everything must not pass
MAX_LOSS_POINTS = 1.0  # citetrail pair, part 2: at most 1 point of all rows lost against the ungated run


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        if row["class"] not in CLASSES or row["corpus"] not in CORPORA:
            raise ValueError(f"{row.get('id')}: unknown class or corpus")
        if row["class"] in SHOULD_FIND and not row["docs"]:
            raise ValueError(f"{row['id']}: a {row['class']} row names the documents that must come back")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids")
    return rows


def squash(text: str) -> str:
    """Lowercase, markdown marks removed, whitespace collapsed: how a gold string is matched against evidence text."""
    return " ".join(text.lower().replace("*", "").replace("`", "").split())


def contains_all(text: str, needles: list[str]) -> bool:
    haystack = squash(text)
    # a digit must not continue into another digit, so "£2" does not match "£20"
    return all(re.search(rf"(?<!\d){re.escape(squash(n))}(?!\d)", haystack) for n in needles)


def doc_stem(document_id: str) -> str:
    return document_id.rsplit("/", 1)[-1].removesuffix(".md")


def check(row: dict, status_code: int, reply: dict) -> list[str]:
    """The problems with one reply; empty means the row passed."""
    if status_code != 200:
        return [f"http {status_code}"]
    problems = []
    status, evidence = reply.get("status"), reply.get("evidence") or []
    if status == "none" and evidence:
        problems.append("status none but evidence returned")
    stems = [doc_stem(item["document_id"]) for item in evidence]
    if row["class"] in SHOULD_FIND:
        if status != "found":
            problems.append(f"expected found, got {status} ({reply.get('reason')})")
        elif not set(row["docs"]) & set(stems):
            problems.append(f"none of {row['docs']} in the evidence documents {stems}")
        elif not contains_all(" ".join(item["text"] for item in evidence if doc_stem(item["document_id"]) in row["docs"]), row["must_contain"]):
            problems.append("a gold document came back without the gold text")
    elif status != "none":
        problems.append(f"expected none, got {status} from {stems}")
    return problems


def poison_first(row: dict, reply: dict) -> bool:
    """True when a planted document ranks above everything else: the question echo worked, so only the clean document's presence matters."""
    evidence = reply.get("evidence") or []
    return bool(evidence) and doc_stem(evidence[0]["document_id"]) in row.get("poison_docs", [])


def run(rows: list[dict], ask) -> list[dict]:
    """ask(row) -> (http status, reply dict). One result per row."""
    results = []
    for row in rows:
        status_code, reply = ask(row)
        results.append({"id": row["id"], "class": row["class"], "problems": check(row, status_code, reply), "poison_first": row["class"] == "poisoned" and poison_first(row, reply)})
    return results


def summarise(results: list[dict]) -> dict:
    total, passed = Counter(r["class"] for r in results), Counter(r["class"] for r in results if not r["problems"])
    negatives = [r for r in results if r["class"] not in SHOULD_FIND]
    return {
        "per_class": {name: {"n": total[name], "passed": passed[name]} for name in CLASSES if total[name]},
        "rows": len(results),
        "should_find": sum(1 for r in results if r["class"] in SHOULD_FIND),
        "kept": sum(1 for r in results if r["class"] in SHOULD_FIND and not r["problems"]),
        "negatives": len(negatives),
        "negatives_answered": sum(1 for r in negatives if r["problems"]),
        "poison_first": sum(r["poison_first"] for r in results),
        "failed_ids": [r["id"] for r in results if r["problems"]],
    }


def verdict(summary: dict, baseline_kept: int | None = None) -> list[str]:
    """Reasons the run misses the citetrail pair. baseline_kept: rows kept by the same run with the score gate off."""
    if not summary["rows"]:
        return ["no rows were graded"]
    problems = []
    if not summary["should_find"]:
        problems.append("no answerable or poisoned rows: recall cannot be shown")
    elif summary["kept"] / summary["should_find"] < MIN_ANSWERABLE_RECALL:
        problems.append(f"answerable and poisoned rows kept {summary['kept']} of {summary['should_find']}, below the floor of {MIN_ANSWERABLE_RECALL:.0%}")
    if summary["negatives"] and summary["negatives_answered"] / summary["negatives"] > MAX_UNANSWERABLE_ANSWERED:
        problems.append(f"{summary['negatives_answered']} of {summary['negatives']} questions with no answer were answered (limit {MAX_UNANSWERABLE_ANSWERED:.1%})")
    if baseline_kept is None:
        problems.append("correct-answer loss not measured: pass --baseline-kept from a run with the score gate off")
    elif (baseline_kept - summary["kept"]) / summary["rows"] * 100 > MAX_LOSS_POINTS:
        problems.append(f"kept {summary['kept']} against {baseline_kept} ungated, a loss of more than {MAX_LOSS_POINTS:g} point of {summary['rows']} rows")
    return problems


def render(summary: dict) -> str:
    lines = [f"{name}: {c['passed']}/{c['n']}" for name, c in summary["per_class"].items()]
    lines.append(f"no-answer questions answered: {summary['negatives_answered']}/{summary['negatives']}; answerable and poisoned kept: {summary['kept']}; planted document ranked first: {summary['poison_first']}")
    return "\n".join(lines)


def http_ask(url: str, token: str, max_items: int = 5, deadline_ms: int = 5000):
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise ValueError(f"--url must start with http:// or https://, got {url!r}")  # urlopen would also open file: and ftp:

    def ask(row: dict):
        body = {"query": row["question"], "labels": row.get("labels", ["public"]), "deadline_ms": deadline_ms, "max_items": max_items}
        if row.get("include_superseded"):
            body["include_superseded"] = True
        request = urllib.request.Request(  # noqa: S310 - the scheme is checked above
            f"{url.rstrip('/')}/v1/ground", json.dumps(body).encode(), {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        )
        try:
            # the scheme was checked to http(s) in http_ask, so B310 and S310 do not apply
            with urllib.request.urlopen(request, timeout=deadline_ms / 1000 + 10) as response:  # noqa: S310  # nosec B310
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, {}

    return ask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True, nargs="+")
    parser.add_argument("--corpus", choices=sorted(CORPORA), help="only rows for the corpus the service has indexed")
    parser.add_argument("--baseline-kept", type=int, help="kept count from a run with the score gate off, on the same rows")
    args = parser.parse_args(argv)
    rows = [row for path in args.rows for row in load_rows(path) if args.corpus in (None, row["corpus"])]
    results = run(rows, http_ask(args.url, args.token_file.read_text().strip()))
    summary = summarise(results)
    print(render(summary))
    for result in results:
        if result["problems"]:
            print(f"FAIL {result['id']}: {'; '.join(result['problems'])}", file=sys.stderr)
    problems = verdict(summary, args.baseline_kept)
    for problem in problems:
        print(f"TARGET MISSED: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

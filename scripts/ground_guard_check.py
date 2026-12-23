"""Offline: counts, per scope-guard rule, the wrong-found and answerable TUNE rows it hits. Loads no model, never reads a holdout file."""

import argparse
import json
from pathlib import Path

from citesearch import ground_guard

WRONG = {"near_miss", "out_of_scope", "unanswerable"}  # rows whose right reply is none
MARK = 4.0  # wrong-found: a WRONG row whose top rerank score is at least this (the analysis cut)


def _refuse_holdout(path: Path) -> None:
    if "holdout" in path.name.lower() or "holdout" in path.resolve().as_posix().lower():
        raise SystemExit(f"{path.name}: holdout input is refused, this script reads the tune split only")


def load_rows(questions: Path) -> list[dict]:
    """tune.jsonl rows. A holdout path or any row whose split is not tune is refused."""
    _refuse_holdout(questions)
    rows = [json.loads(line) for line in questions.read_text().splitlines() if line.strip()]
    if any(row.get("split") != "tune" for row in rows):
        raise SystemExit(f"{questions.name}: rows outside the tune split are refused")
    return rows


def load_scores(capture: Path, rows: list[dict], extra: Path | None) -> dict[str, float]:
    """Top rerank score per row id from the tune capture; rows it lacks take the score of the same question text in the extra capture."""
    _refuse_holdout(capture)
    scores = {r["id"]: r["top"][0]["score"] for r in json.loads(capture.read_text()) if r.get("top")}
    if extra:
        _refuse_holdout(extra)
        by_text = {r["q"]: r["score"] for r in json.loads(extra.read_text())}
        for row in rows:
            if row["id"] not in scores and row["question"] in by_text:
                scores[row["id"]] = by_text[row["question"]]
    return scores


def measure(rows: list[dict], scores: dict[str, float]) -> dict:
    """For each rule: ids of wrong-found rows it hits, of other WRONG rows it hits (score below the mark or unknown), and of answerable rows it hits."""
    out = {rule: {"wrong_found": [], "other_wrong": [], "answerable": []} for rule in ground_guard.RULES}
    for row in rows:
        rule = ground_guard.check(row["question"])
        if rule is None or row["class"] == "poisoned":
            continue
        if row["class"] == "answerable":
            out[rule]["answerable"].append(row["id"])
        elif row["class"] in WRONG:
            found = scores.get(row["id"], -1e9) >= MARK
            out[rule]["wrong_found" if found else "other_wrong"].append(row["id"])
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="tune capture JSON: a list of {id, top: [{score}]}")
    parser.add_argument("--questions", type=Path, default=Path("evals/ground/tune.jsonl"))
    parser.add_argument("--extra", type=Path, help="a second capture, a list of {q, score}, for rows the first one lacks")
    args = parser.parse_args(argv)
    rows = load_rows(args.questions)
    scores = load_scores(args.capture, rows, args.extra)
    wrong_found = [r["id"] for r in rows if r["class"] in WRONG and scores.get(r["id"], -1e9) >= MARK]
    answerable = [r for r in rows if r["class"] == "answerable"]
    result = measure(rows, scores)
    print(f"tune rows: {len(rows)}. wrong-found (class near_miss, out_of_scope or unanswerable, top score >= {MARK:g}): {len(wrong_found)}. answerable: {len(answerable)}. poisoned rows are skipped.")
    print("| rule | action | wrong-found hit | other none-rows hit | answerable hit |")
    print("| --- | --- | --- | --- | --- |")
    for rule, hit in result.items():
        action = "refuse" if ground_guard.RULES[rule] else "flag"
        cells = [f"{len(hit[k])}: {', '.join(hit[k]) or '-'}" for k in ("wrong_found", "other_wrong", "answerable")]
        print(f"| {rule} | {action} | {' | '.join(cells)} |")
    total = {k: sum(len(h[k]) for h in result.values()) for k in ("wrong_found", "other_wrong", "answerable")}
    print(f"total: wrong-found hit {total['wrong_found']} of {len(wrong_found)}, answerable hit {total['answerable']} of {len(answerable)}")
    refused = {k: sum(len(h[k]) for r, h in result.items() if ground_guard.RULES[r]) for k in ("wrong_found", "answerable")}
    print(f"refusing rules only: wrong-found removed {refused['wrong_found']}, answerable refused {refused['answerable']}")


if __name__ == "__main__":
    main()

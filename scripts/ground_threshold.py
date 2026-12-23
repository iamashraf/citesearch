"""Offline: picks GROUND_LOW_CONFIDENCE_SCORE from a saved TUNE capture (top-5 chunks with rerank scores per question). Loads no model and refuses holdout input."""

import argparse
import json
import math
from pathlib import Path

ANSWERABLE = {"basic", "constrained", "conflicting", "advice", "past_period", "regulated"}
UNANSWERABLE = {"near_miss", "out_of_scope"}
BUDGET = 0.05


def load_tune(path: Path) -> list[dict]:
    """A JSON list of rows {id, kind, top: [{score, ...}]}. A holdout name, a dict capture or a row marked holdout is refused."""
    if "holdout" in path.name.lower():
        raise SystemExit(f"{path.name}: holdout input is refused, this script reads the tune split only")
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise SystemExit(f"{path.name}: expected a flat list of tune rows (a capture with a holdout key is refused)")
    if any(row.get("split", "tune") != "tune" for row in rows):
        raise SystemExit(f"{path.name}: holdout rows are refused, this script reads the tune split only")
    return rows


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    unknown = {row["kind"] for row in rows} - ANSWERABLE - UNANSWERABLE
    if unknown:
        raise SystemExit(f"unknown kind: {sorted(unknown)}")
    return [r for r in rows if r["kind"] in ANSWERABLE], [r for r in rows if r["kind"] in UNANSWERABLE]


def confident(row: dict, threshold: float) -> bool:
    """found with low_confidence false: a reply exists and its top score is not under the threshold. No chunks is none, never answered."""
    return bool(row["top"]) and row["top"][0]["score"] is not None and row["top"][0]["score"] >= threshold


def measure(answerable: list[dict], unanswerable: list[dict], threshold: float) -> dict:
    answered = {kind: sum(confident(r, threshold) for r in unanswerable if r["kind"] == kind) for kind in sorted(UNANSWERABLE)}
    return {
        "threshold": threshold,
        "recall": sum(confident(r, threshold) for r in answerable),
        "answered": answered,
        "answered_total": sum(answered.values()),
    }


def pick(answerable: list[dict], unanswerable: list[dict], step: float = 0.5, hi: float | None = None) -> tuple[dict | None, list[dict]]:
    """The table over a grid, and the lowest threshold with unanswerable-answered within the budget (None when no grid value meets it)."""
    scores = [r["top"][0]["score"] for r in [*answerable, *unanswerable] if r["top"]]
    lo = math.floor(min(scores) / step) * step
    hi = math.ceil(max(scores) / step) * step if hi is None else hi
    table = [measure(answerable, unanswerable, lo + i * step) for i in range(int(round((hi - lo) / step)) + 1)]
    return next((line for line in table if line["answered_total"] <= BUDGET * len(unanswerable)), None), table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="tune capture JSON")
    parser.add_argument("--step", type=float, default=0.5)
    args = parser.parse_args(argv)
    answerable, unanswerable = split(load_tune(args.capture))
    picked, table = pick(answerable, unanswerable, args.step)
    na, nu = len(answerable), len(unanswerable)
    print(f"tune rows: {na} answerable, {nu} unanswerable. Budget: unanswered-answered <= {BUDGET:.0%} ({math.floor(BUDGET * nu)} of {nu}).")
    print("| threshold | answerable recall | unanswerable answered | near_miss | out_of_scope |")
    print("| --- | --- | --- | --- | --- |")
    for line in table:
        print(
            f"| {line['threshold']:g} | {line['recall']}/{na} = {line['recall'] / na:.0%} | {line['answered_total']}/{nu} = {line['answered_total'] / nu:.1%}"
            f" | {line['answered']['near_miss']} | {line['answered']['out_of_scope']} |"
        )
    if picked:
        print(f"picked: {picked['threshold']:g} (lowest grid value within the budget): recall {picked['recall']}/{na}, unanswerable answered {picked['answered_total']}/{nu}")
        return
    best = min(table, key=lambda line: (line["answered_total"], -line["recall"]))
    print(f"no threshold meets the budget. Best trade-off on the grid: {best['threshold']:g}: recall {best['recall']}/{na}, unanswerable answered {best['answered_total']}/{nu}")


if __name__ == "__main__":
    main()

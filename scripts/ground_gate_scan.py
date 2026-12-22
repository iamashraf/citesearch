"""Prints top rerank score distributions for on-topic and off-topic questions and a suggested GROUND_MIN_SCORE; --questions scans four question classes and tabulates candidate gates."""

import argparse
import math
import statistics
from pathlib import Path

import yaml

from citesearch.access import caller_labels
from citesearch.config import get_settings
from citesearch.retrieve import retrieve


def load_questions(path: Path) -> list[str]:
    """One question per line (blank lines and # comments skipped), or a YAML list of strings."""
    text = path.read_text()
    if path.suffix not in {".yml", ".yaml"}:
        return [
            line.strip()
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    items = yaml.safe_load(text)
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        raise SystemExit(f"{path}: expected a list of questions")
    return items


CLASSES = ("answerable", "near_miss", "out_of_scope", "unanswerable")
BUDGETS = (0.0, 0.05, 0.10, 0.20)


def load_question_sets(path: Path) -> dict[str, list[str]]:
    """A YAML mapping with one non-empty list of question strings per class."""
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or set(data) != set(CLASSES):
        raise SystemExit(f"{path}: expected exactly these keys: {', '.join(CLASSES)}")
    for name in CLASSES:
        if (
            not isinstance(data[name], list)
            or not data[name]
            or not all(isinstance(q, str) and q.strip() for q in data[name])
        ):
            raise SystemExit(f"{path}: {name} must be a non-empty list of questions")
    return {name: data[name] for name in CLASSES}


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between the two nearest ranks of a non-empty list."""
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def class_summary(name: str, scores: list[float | None]) -> str:
    found = [score for score in scores if score is not None]
    line = f"{name}: n={len(scores)} no-result={len(scores) - len(found)}"
    if not found:
        return line
    stats = " ".join(
        f"{label}={percentile(found, q):.3f}"
        for label, q in (
            ("min", 0),
            ("p10", 0.1),
            ("p50", 0.5),
            ("p90", 0.9),
            ("max", 1),
        )
    )
    return f"{line} {stats}"


def found_rate(scores: list[float | None], gate: float) -> tuple[int, int]:
    """(questions answered found, questions): found means a score at or above the gate, as the service gates it."""
    return sum(1 for score in scores if score is not None and score >= gate), len(
        scores
    )


def candidate_gate(negatives: list[float | None], budget: float) -> float | None:
    """The lowest observed score that lets at most budget of the negatives through, or None when none of them scored."""
    scored = sorted({score for score in negatives if score is not None})
    if not scored:
        return None
    candidates = [*scored, math.nextafter(scored[-1], math.inf)]
    return next(
        gate
        for gate in candidates
        if found_rate(negatives, gate)[0] <= budget * len(negatives)
    )


def gate_report(scores: dict[str, list[float | None]], budget: float) -> str:
    negatives = [score for name in CLASSES[1:] for score in scores[name]]
    label = f"false-found<={budget:.0%}"
    gate = candidate_gate(negatives, budget)
    if gate is None:
        return f"{label}: n/a (no negative question returned a score)"
    false_found, total = found_rate(negatives, gate)
    recall, answerable = found_rate(scores["answerable"], gate)
    per_class = " ".join(
        f"{name}={found_rate(scores[name], gate)[0]}/{len(scores[name])}"
        for name in CLASSES[1:]
    )
    return f"{label}: gate={gate!r} false-found={false_found / total:.0%} ({false_found} of {total}) recall={recall / answerable:.0%} ({recall} of {answerable}) {per_class}"


def suggest_gate(off_scores: list[float]) -> float | None:
    """The smallest score that gates every off-topic question, or None without one."""
    return math.nextafter(max(off_scores), math.inf) if off_scores else None


def describe(name: str, scores: list[float | None]) -> str:
    found = sorted(score for score in scores if score is not None)
    line = f"{name}: n={len(scores)} no-result={len(scores) - len(found)}"
    if not found:
        return line
    return (
        f"{line} min={found[0]:.3f} median={statistics.median(found):.3f} max={found[-1]:.3f}\n  scores: "
        + " ".join(f"{s:.3f}" for s in found)
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--on", type=Path, help="on-topic questions (.txt or .yaml)")
    parser.add_argument("--off", type=Path, help="off-topic questions (.txt or .yaml)")
    parser.add_argument(
        "--questions",
        type=Path,
        help="YAML with answerable, near_miss, out_of_scope and unanswerable lists",
    )
    parser.add_argument(
        "--labels", nargs="+", required=True, help="labels the questions are asked with"
    )
    args = parser.parse_args(argv)
    if bool(args.questions) == bool(args.on or args.off) or bool(args.on) != bool(
        args.off
    ):
        raise SystemExit("give either --questions, or both --on and --off")
    settings = get_settings()
    if not settings.rerank_enabled:
        raise SystemExit("RERANK_ENABLED is off: there are no rerank scores to scan")
    labels = caller_labels(args.labels, None)

    def top_score(question: str) -> float | None:
        chunks = retrieve(
            question,
            settings.model_copy(update={"graph_enabled": False}),
            k=1,
            labels=labels,
        )
        if chunks.degraded:
            raise SystemExit("retrieval is degraded: scores would be wrong")
        return chunks.scores[0] if chunks.scores else None

    if args.questions:
        scores = {
            name: [top_score(q) for q in questions]
            for name, questions in load_question_sets(args.questions).items()
        }
        for name in CLASSES:
            print(class_summary(name, scores[name]))
        for budget in BUDGETS:
            print(gate_report(scores, budget))
        return
    on_questions, off_questions = load_questions(args.on), load_questions(args.off)
    if not on_questions or not off_questions:
        raise SystemExit("both question files need at least one question")
    on, off = (
        [top_score(q) for q in on_questions],
        [top_score(q) for q in off_questions],
    )
    print(describe("on-topic", on))
    print(describe("off-topic", off))
    gate = suggest_gate([s for s in off if s is not None])
    if gate is None:
        print("suggested gate: n/a (no off-topic question returned a score)")
        return
    false_none = sum(1 for s in on if s is None or s < gate)
    print(f"suggested gate: {gate!r} (just above the top off-topic score)")
    print(
        f"false-none rate on on-topic: {false_none / len(on):.0%} ({false_none} of {len(on)})"
    )


if __name__ == "__main__":
    main()

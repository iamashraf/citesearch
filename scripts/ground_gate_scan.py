"""Prints top rerank score distributions for on-topic and off-topic questions and a suggested GROUND_MIN_SCORE."""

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
        return [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    items = yaml.safe_load(text)
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        raise SystemExit(f"{path}: expected a list of questions")
    return items


def suggest_gate(off_scores: list[float]) -> float | None:
    """The smallest score that gates every off-topic question, or None without one."""
    return math.nextafter(max(off_scores), math.inf) if off_scores else None


def describe(name: str, scores: list[float | None]) -> str:
    found = sorted(score for score in scores if score is not None)
    line = f"{name}: n={len(scores)} no-result={len(scores) - len(found)}"
    if not found:
        return line
    return f"{line} min={found[0]:.3f} median={statistics.median(found):.3f} max={found[-1]:.3f}\n  scores: " + " ".join(f"{s:.3f}" for s in found)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--on", type=Path, required=True, help="on-topic questions (.txt or .yaml)")
    parser.add_argument("--off", type=Path, required=True, help="off-topic questions (.txt or .yaml)")
    parser.add_argument("--labels", nargs="+", required=True, help="labels the questions are asked with")
    args = parser.parse_args(argv)
    settings = get_settings()
    if not settings.rerank_enabled:
        raise SystemExit("RERANK_ENABLED is off: there are no rerank scores to scan")
    labels = caller_labels(args.labels, None)

    def top_score(question: str) -> float | None:
        chunks = retrieve(question, settings.model_copy(update={"graph_enabled": False}), k=1, labels=labels)
        if chunks.degraded:
            raise SystemExit("retrieval is degraded: scores would be wrong")
        return chunks.scores[0] if chunks.scores else None

    on_questions, off_questions = load_questions(args.on), load_questions(args.off)
    if not on_questions or not off_questions:
        raise SystemExit("both question files need at least one question")
    on, off = [top_score(q) for q in on_questions], [top_score(q) for q in off_questions]
    print(describe("on-topic", on))
    print(describe("off-topic", off))
    gate = suggest_gate([s for s in off if s is not None])
    if gate is None:
        print("suggested gate: n/a (no off-topic question returned a score)")
        return
    false_none = sum(1 for s in on if s is None or s < gate)
    print(f"suggested gate: {gate!r} (just above the top off-topic score)")
    print(f"false-none rate on on-topic: {false_none / len(on):.0%} ({false_none} of {len(on)})")


if __name__ == "__main__":
    main()

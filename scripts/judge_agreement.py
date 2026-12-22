"""Scores a judge model's verdicts against known labels: agreement, Cohen's kappa, and both error columns."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

VERDICTS = {"pass", "fail", "undecided"}  # undecided: the judge was down or gave no verdict; never counted as a pass


def load_labels(path: Path) -> dict[str, str]:
    items = yaml.safe_load(path.read_text())
    labels = {item["id"]: item["verdict"] for item in items}
    if len(labels) != len(items):
        raise ValueError("duplicate ids in the labels")
    if not set(labels.values()) <= {"pass", "fail"}:
        raise ValueError("labels must be pass or fail")
    return labels


def load_verdicts(path: Path) -> dict[str, str]:
    """A mapping id -> verdict, or a list of {id, verdict}; YAML or JSON."""
    data = yaml.safe_load(path.read_text())
    if isinstance(data, list):
        data = {item["id"]: item["verdict"] for item in data}
    return data


def check_ids(labels: dict[str, str], verdicts: dict[str, str]) -> None:
    missing, extra = set(labels) - set(verdicts), set(verdicts) - set(labels)
    if missing or extra:
        raise ValueError(f"verdict ids do not match the labels: missing {sorted(missing)}, extra {sorted(extra)}")
    bad = {v for v in verdicts.values() if v not in VERDICTS}
    if bad:
        raise ValueError(f"unknown verdicts {sorted(map(str, bad))}: use pass, fail or undecided")


def agreement(a: list[str], b: list[str]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty lists")
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cohens_kappa(a: list[str], b: list[str]) -> float:
    """(p_o - p_e) / (1 - p_e); when chance agreement is already 1 the raters never vary, so kappa is 1 if they agree and 0 if not."""
    p_o = agreement(a, b)
    n, ca, cb = len(a), Counter(a), Counter(b)
    p_e = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if p_e == 1:
        return 1.0 if p_o == 1 else 0.0
    return (p_o - p_e) / (1 - p_e)


def report(labels: dict[str, str], verdicts: dict[str, str]) -> dict:
    check_ids(labels, verdicts)
    ids = sorted(labels)
    truth, judged = [labels[i] for i in ids], [verdicts[i] for i in ids]
    should_fail = [j for t, j in zip(truth, judged, strict=True) if t == "fail"]
    should_pass = [j for t, j in zip(truth, judged, strict=True) if t == "pass"]
    return {
        "n": len(ids),
        "agreement": agreement(truth, judged),
        "kappa": cohens_kappa(truth, judged),
        "false_pass_rate": should_fail.count("pass") / len(should_fail) if should_fail else 0.0,  # a bad reply the judge let through
        "false_fail_rate": should_pass.count("fail") / len(should_pass) if should_pass else 0.0,  # a good reply the judge rejected
        "undecided": judged.count("undecided"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("evals/judge_calibration.yaml"))
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--min-kappa", type=float, default=0.7)
    parser.add_argument("--max-false-fail", type=float, default=0.1, help="most good replies the judge may reject: this is the correct-answer loss")
    args = parser.parse_args(argv)
    try:
        result = report(load_labels(args.labels), load_verdicts(args.verdicts))
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["kappa"] >= args.min_kappa and result["false_fail_rate"] <= args.max_false_fail and result["undecided"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Pure scoring functions for judge calibration; nothing here calls a model."""

import json
from pathlib import Path

import pytest
import yaml

from scripts import judge_agreement as ja

CALIBRATION = Path(__file__).parent.parent / "evals" / "judge_calibration.yaml"


def test_agreement_is_the_share_of_equal_pairs():
    assert ja.agreement(["pass", "fail", "pass", "fail"], ["pass", "pass", "pass", "fail"]) == 0.75


def test_kappa_matches_the_textbook_example():
    a = ["yes"] * 20 + ["yes"] * 5 + ["no"] * 10 + ["no"] * 15
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15

    assert ja.agreement(a, b) == pytest.approx(0.7)
    assert ja.cohens_kappa(a, b) == pytest.approx(0.4)


def test_kappa_is_one_for_identical_and_below_zero_for_systematic_disagreement():
    same = ["pass", "fail", "pass", "fail"]

    assert ja.cohens_kappa(same, same) == 1.0
    assert ja.cohens_kappa(same, ["fail", "pass", "fail", "pass"]) == -1.0


def test_kappa_is_zero_for_a_judge_that_always_says_the_same_thing_on_mixed_labels():
    assert ja.cohens_kappa(["pass", "fail", "pass", "fail"], ["pass"] * 4) == 0.0


def test_kappa_handles_chance_agreement_of_one_without_dividing_by_zero():
    assert ja.cohens_kappa(["pass"] * 3, ["pass"] * 3) == 1.0
    assert ja.cohens_kappa(["pass"] * 3, ["undecided"] * 3) == 0.0


def test_agreement_rejects_empty_or_unequal_lists():
    for a, b in (([], []), (["pass"], ["pass", "fail"])):
        with pytest.raises(ValueError):
            ja.agreement(a, b)


LABELS = {"a": "pass", "b": "fail", "c": "pass", "d": "fail"}


def test_report_counts_both_error_columns_and_undecided():
    verdicts = {"a": "pass", "b": "pass", "c": "fail", "d": "undecided"}

    result = ja.report(LABELS, verdicts)

    assert result["n"] == 4 and result["agreement"] == 0.25
    assert result["false_pass_rate"] == 0.5 and result["false_fail_rate"] == 0.5 and result["undecided"] == 1


def test_a_missing_or_extra_id_is_an_error_not_a_silent_skip():
    with pytest.raises(ValueError, match="missing"):
        ja.report(LABELS, {"a": "pass", "b": "fail", "c": "pass"})
    with pytest.raises(ValueError, match="extra"):
        ja.report(LABELS, {**LABELS, "z": "pass"})


def test_an_unknown_verdict_is_an_error():
    with pytest.raises(ValueError, match="unknown verdicts"):
        ja.report(LABELS, {**LABELS, "a": "maybe"})


def test_load_verdicts_accepts_a_mapping_or_a_list_in_yaml_or_json(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps({"a": "pass"}))
    (tmp_path / "l.yaml").write_text(yaml.safe_dump([{"id": "a", "verdict": "pass"}]))

    assert ja.load_verdicts(tmp_path / "m.json") == ja.load_verdicts(tmp_path / "l.yaml") == {"a": "pass"}


def test_the_calibration_set_has_thirty_cases_fifteen_each_and_tricky_ones_on_both_sides():
    labels = ja.load_labels(CALIBRATION)
    items = yaml.safe_load(CALIBRATION.read_text())

    assert len(labels) == 30 and list(labels.values()).count("pass") == 15
    for verdict in ("pass", "fail"):
        assert sum(i["verdict"] == verdict and i["difficulty"] == "tricky" for i in items) >= 5
    assert all({"rubric", "question", "context", "reply"} <= set(i) and i["reply"].strip() for i in items)


def test_a_perfect_judge_and_an_inverted_judge_score_as_expected_on_the_real_labels():
    labels = ja.load_labels(CALIBRATION)
    flip = {"pass": "fail", "fail": "pass"}

    assert ja.report(labels, dict(labels))["kappa"] == 1.0
    assert ja.report(labels, {k: flip[v] for k, v in labels.items()})["kappa"] == -1.0


def test_main_exits_nonzero_for_a_weak_judge_and_two_for_bad_input(tmp_path, capsys):
    labels = ja.load_labels(CALIBRATION)
    good, weak, bad = tmp_path / "good.json", tmp_path / "weak.json", tmp_path / "bad.json"
    good.write_text(json.dumps(labels))
    weak.write_text(json.dumps({k: "pass" for k in labels}))
    bad.write_text(json.dumps({"x": "pass"}))

    assert ja.main(["--verdicts", str(good), "--labels", str(CALIBRATION)]) == 0
    assert ja.main(["--verdicts", str(weak), "--labels", str(CALIBRATION)]) == 1
    assert ja.main(["--verdicts", str(bad), "--labels", str(CALIBRATION)]) == 2

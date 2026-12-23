import json

import pytest

from scripts import ground_threshold


def row(kind, score, **extra):
    top = [] if score is None else [{"score": score, "text": "t", "src": "s"}]
    return {"id": f"{kind}-{score}", "kind": kind, "top": top, **extra}


def write(tmp_path, rows, name="tune.json"):
    path = tmp_path / name
    path.write_text(json.dumps(rows))
    return path


def test_rows_split_into_answerable_and_unanswerable_by_kind(tmp_path):
    rows = [row("basic", 1.0), row("past_period", 2.0), row("near_miss", 3.0), row("out_of_scope", 4.0)]

    answerable, unanswerable = ground_threshold.split(ground_threshold.load_tune(write(tmp_path, rows)))

    assert [r["kind"] for r in answerable] == ["basic", "past_period"]
    assert [r["kind"] for r in unanswerable] == ["near_miss", "out_of_scope"]


def test_an_unknown_kind_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="kind"):
        ground_threshold.split(ground_threshold.load_tune(write(tmp_path, [row("mystery", 1.0)])))


def test_a_score_at_the_threshold_is_not_low_confidence_and_counts_as_answered():
    answerable = [row("basic", 3.0), row("basic", 2.9), row("basic", None)]
    unanswerable = [row("near_miss", 3.0), row("out_of_scope", 2.0), row("near_miss", None)]

    line = ground_threshold.measure(answerable, unanswerable, 3.0)

    assert line["recall"] == 1  # only 3.0: 2.9 is low, no chunks is none
    assert line["answered"] == {"near_miss": 1, "out_of_scope": 0}


def test_pick_is_the_lowest_threshold_within_five_percent():
    answerable = [row("basic", s) for s in (1, 2, 3, 4, 5)]
    unanswerable = [row("near_miss", s) for s in range(-10, 10)]  # 20 rows: at most 1 may be answered

    picked, table = ground_threshold.pick(answerable, unanswerable, step=1.0)

    assert picked["threshold"] == 9.0  # scores 8 and 9 pass at 8.0, only 9 passes at 9.0
    assert picked["answered_total"] <= 1
    assert all(line["answered_total"] > 1 for line in table if line["threshold"] < picked["threshold"])


def test_no_threshold_meets_the_budget_says_so_and_gives_the_best_tradeoff():
    answerable = [row("basic", 5.0)] * 4
    unanswerable = [row("near_miss", 100.0)] * 4  # always above any grid value up to the top

    picked, _ = ground_threshold.pick(answerable, unanswerable, step=1.0, hi=10.0)

    assert picked is None


@pytest.mark.parametrize("name", ["holdout.json", "coverage_holdout_capture.json"])
def test_a_holdout_file_name_is_refused_before_reading(tmp_path, name):
    with pytest.raises(SystemExit, match="holdout"):
        ground_threshold.load_tune(tmp_path / name)  # does not even exist: refused first


def test_a_row_marked_holdout_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="holdout"):
        ground_threshold.load_tune(write(tmp_path, [row("basic", 1.0), row("basic", 2.0, split="holdout")]))


def test_a_set1_holdout_dict_capture_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="holdout"):
        ground_threshold.load_tune(write(tmp_path, {"set1": [], "holdout": []}))


def test_main_prints_the_table_and_the_pick(tmp_path, capsys):
    rows = [row("basic", 5.0), row("near_miss", 1.0), row("out_of_scope", -3.0)]

    ground_threshold.main([str(write(tmp_path, rows)), "--step", "1"])

    out = capsys.readouterr().out
    assert "threshold" in out and "picked" in out

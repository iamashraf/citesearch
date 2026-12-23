import json

import pytest

from scripts import ground_guard_check as check


def row(id, question, cls="out_of_scope", split="tune"):
    return {"id": id, "split": split, "class": cls, "question": question}


def write(tmp_path, data, name):
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def jsonl(tmp_path, rows, name="tune.jsonl"):
    return write(tmp_path, "\n".join(json.dumps(r) for r in rows), name)


def test_measure_splits_wrong_found_other_none_rows_and_answerable_per_rule():
    rows = [
        row("o1", "how do I log in to the app of my old bank"),
        row("o2", "how do I complain about another bank"),
        row("a1", "what is the overdraft rate at Barclays", "answerable"),
        row("x1", "please close my account now", "unanswerable"),
        row("p1", "what is the overdraft rate at Barclays", "poisoned"),
        row("n1", "what is the fee for sending money abroad", "answerable"),
    ]

    got = check.measure(rows, {"o1": 5.0, "o2": 1.0, "x1": 5.0})

    assert got["other_bank"] == {"wrong_found": ["o1"], "other_wrong": ["o2"], "answerable": ["a1"]}
    assert got["action_request"]["wrong_found"] == ["x1"]
    assert got["own_account"] == {"wrong_found": [], "other_wrong": [], "answerable": []}


def test_a_row_with_no_score_is_not_wrong_found():
    assert check.measure([row("o1", "about my old bank")], {})["other_bank"]["other_wrong"] == ["o1"]


def test_scores_come_from_the_capture_then_the_extra_capture_by_question_text(tmp_path):
    rows = [row("a", "q one"), row("b", "q two")]
    capture = write(tmp_path, [{"id": "a", "top": [{"score": 2.5}]}, {"id": "z", "top": []}], "tune236.json")
    extra = write(tmp_path, [{"q": "q two", "score": 7.0}, {"q": "q one", "score": 9.0}], "per_question.json")

    assert check.load_scores(capture, rows, extra) == {"a": 2.5, "b": 7.0}


@pytest.mark.parametrize("name", ["holdout.jsonl", "tune_holdout.jsonl", "HOLDOUT.jsonl"])
def test_a_holdout_question_file_is_refused(tmp_path, name):
    with pytest.raises(SystemExit, match="holdout"):
        check.load_rows(jsonl(tmp_path, [row("a", "q")], name))


def test_a_row_outside_the_tune_split_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="tune split"):
        check.load_rows(jsonl(tmp_path, [row("a", "q"), row("h", "q", split="holdout")]))


def test_a_holdout_capture_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="holdout"):
        check.load_scores(write(tmp_path, [], "holdout_top5.json"), [], None)
    with pytest.raises(SystemExit, match="holdout"):
        check.load_scores(write(tmp_path, [], "tune.json"), [], write(tmp_path, [], "holdout_extra.json"))


def test_a_holdout_directory_is_refused(tmp_path):
    folder = tmp_path / "holdout"
    folder.mkdir()
    with pytest.raises(SystemExit, match="holdout"):
        check.load_rows(jsonl(folder, [row("a", "q")]))


def test_main_prints_one_line_per_rule_and_the_totals(tmp_path, capsys):
    questions = jsonl(tmp_path, [row("o1", "about my old bank"), row("a1", "how do I close my account", "answerable")])
    capture = write(tmp_path, [{"id": "o1", "top": [{"score": 6.0}]}], "tune236.json")

    check.main([str(capture), "--questions", str(questions)])

    out = capsys.readouterr().out
    assert "| other_bank | refuse | 1: o1 | 0: - | 0: - |" in out
    assert "| own_account | flag |" in out
    assert "refusing rules only: wrong-found removed 1, answerable refused 0" in out

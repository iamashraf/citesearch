from pathlib import Path

import pytest

from citesearch.retrieve import RetrievedChunks
from scripts import ground_gate_scan
from tests.test_ground import chunk, make_settings

SCORES = {
    "on a": 3.0,
    "on b": 1.5,
    "on c": -2.0,
    "on d": 4.0,
    "off a": -1.0,
    "off b": 0.5,
    "off none": None,
    "on none": None,
}


@pytest.fixture
def scan(monkeypatch, tmp_path):
    seen = []

    def fake_retrieve(query, settings, k=5, labels=frozenset(), **_):
        seen.append({"k": k, "labels": labels, "graph": settings.graph_enabled})
        score = SCORES[query]
        return RetrievedChunks(
            [chunk()] if score is not None else [],
            scores=[score] if score is not None else None,
        )

    settings = make_settings(rerank_enabled=True)
    monkeypatch.setattr(ground_gate_scan, "retrieve", fake_retrieve)
    monkeypatch.setattr(ground_gate_scan, "get_settings", lambda: settings)

    def run(on, off, *extra, on_name="on.txt", off_name="off.txt"):
        (tmp_path / on_name).write_text(on)
        (tmp_path / off_name).write_text(off)
        return ground_gate_scan.main(
            [
                "--on",
                str(tmp_path / on_name),
                "--off",
                str(tmp_path / off_name),
                "--labels",
                "public",
                *extra,
            ]
        )

    run.seen, run.settings = seen, settings
    return run


def test_gate_is_just_above_the_top_off_topic_score_with_its_false_none_rate(
    scan, capsys
):
    scan("on a\non b\non c\non d\n", "off a\noff b\n")

    out = capsys.readouterr().out
    assert "suggested gate: 0.500000000000" in out
    assert "false-none rate on on-topic: 25% (1 of 4)" in out
    assert "on-topic: n=4" in out and "off-topic: n=2" in out


def test_the_suggested_gate_is_strictly_above_the_top_off_score_and_barely(scan):
    gate = ground_gate_scan.suggest_gate([-1.0, 0.5])

    assert 0.5 < gate < 0.5 + 1e-9


def test_an_on_topic_question_with_no_result_counts_as_a_false_none(scan, capsys):
    scan("on a\non none\n", "off a\n")

    assert "false-none rate on on-topic: 50% (1 of 2)" in capsys.readouterr().out


def test_an_off_topic_question_with_no_result_is_counted_but_cannot_set_the_gate(
    scan, capsys
):
    scan("on a\n", "off none\n")

    out = capsys.readouterr().out
    assert "off-topic: n=1 no-result=1" in out
    assert "suggested gate: n/a" in out


def test_questions_load_from_txt_skipping_blanks_and_comments_and_from_yaml(
    scan, tmp_path, capsys
):
    scan("# comment\n\non a\n  on b  \n", "- off a\n- off b\n", off_name="off.yaml")

    out = capsys.readouterr().out
    assert "on-topic: n=2" in out and "off-topic: n=2" in out


def test_retrieval_is_labelled_vector_hybrid_without_graph_search(scan):
    scan("on a\n", "off a\n")

    assert scan.seen[0] == {"k": 1, "labels": frozenset({"public"}), "graph": False}


def test_a_yaml_file_that_is_not_a_list_of_strings_is_refused(scan):
    with pytest.raises(SystemExit):
        scan("on a\n", "key: value\n", off_name="off.yml")


def test_an_empty_question_file_is_refused(scan):
    with pytest.raises(SystemExit):
        scan("on a\n", "# nothing\n")


def test_a_scan_without_rerank_is_refused_because_there_are_no_scores(scan):
    scan.settings.rerank_enabled = False

    with pytest.raises(SystemExit):
        scan("on a\n", "off a\n")


def test_a_degraded_retrieval_is_refused_not_scored(scan, monkeypatch):
    monkeypatch.setattr(
        ground_gate_scan,
        "retrieve",
        lambda *a, **k: RetrievedChunks([chunk()], degraded=True, scores=[1.0]),
    )

    with pytest.raises(SystemExit):
        scan("on a\n", "off a\n")


QUESTION_SETS = """
answerable: [on a, on b, on c, on d]
near_miss: [off a, off b]
out_of_scope: [off none]
unanswerable: [off a]
"""


def test_percentile_interpolates_between_sorted_scores():
    scores = [1.0, 2.0, 3.0, 4.0, 5.0]

    assert [
        ground_gate_scan.percentile(scores, q) for q in (0, 0.1, 0.5, 0.9, 1)
    ] == pytest.approx([1.0, 1.4, 3.0, 4.6, 5.0])
    assert ground_gate_scan.percentile([2.5], 0.9) == 2.5


def test_class_summary_gives_min_p10_p50_p90_max_and_counts_no_result(scan):
    line = ground_gate_scan.class_summary("near_miss", [1.0, 2.0, 3.0, 4.0, 5.0, None])

    assert (
        line
        == "near_miss: n=6 no-result=1 min=1.000 p10=1.400 p50=3.000 p90=4.600 max=5.000"
    )
    assert (
        ground_gate_scan.class_summary("out_of_scope", [None])
        == "out_of_scope: n=1 no-result=1"
    )


def test_a_question_is_found_at_or_above_the_gate_and_a_no_result_never_is():
    assert ground_gate_scan.found_rate([1.0, 2.0, 3.0, None], 2.0) == (2, 4)
    assert ground_gate_scan.found_rate([], 2.0) == (0, 0)


def test_the_candidate_gate_is_the_lowest_observed_score_within_the_false_found_budget():
    negatives = [1.0, 2.0, 3.0, 4.0, None]

    assert ground_gate_scan.candidate_gate(negatives, 0.0) > 4.0
    assert ground_gate_scan.candidate_gate(negatives, 0.2) == 4.0
    assert ground_gate_scan.candidate_gate(negatives, 0.6) == 2.0
    assert ground_gate_scan.candidate_gate([None, None], 0.0) is None


def test_the_gate_report_gives_false_found_over_all_three_negative_classes_and_recall(
    scan,
):
    scores = {
        "answerable": [5.0, 4.0, 3.0, 1.0],
        "near_miss": [4.5, 0.5],
        "out_of_scope": [-3.0, None],
        "unanswerable": [2.0, -1.0],
    }

    line = ground_gate_scan.gate_report(scores, 0.34)

    assert (
        line
        == "false-found<=34%: gate=2.0 false-found=33% (2 of 6) recall=75% (3 of 4) near_miss=1/2 out_of_scope=0/2 unanswerable=1/2"
    )


def test_question_sets_load_from_one_yaml_file(tmp_path):
    path = tmp_path / "q.yaml"
    path.write_text(QUESTION_SETS)

    assert ground_gate_scan.load_question_sets(path)["near_miss"] == ["off a", "off b"]


@pytest.mark.parametrize(
    "text",
    [
        "answerable: [a]\nnear_miss: [b]\nout_of_scope: [c]\n",
        "answerable: [a]\nnear_miss: []\nout_of_scope: [c]\nunanswerable: [d]\n",
        "[a, b]",
        "answerable: [a]\nnear_miss: [b]\nout_of_scope: [c]\nunanswerable: [1]\n",
    ],
)
def test_a_question_file_without_four_non_empty_lists_of_strings_is_refused(
    tmp_path, text
):
    path = tmp_path / "q.yaml"
    path.write_text(text)

    with pytest.raises(SystemExit):
        ground_gate_scan.load_question_sets(path)


def test_the_scan_prints_each_class_distribution_and_the_gate_table(
    scan, tmp_path, capsys
):
    path = tmp_path / "q.yaml"
    path.write_text(QUESTION_SETS)

    ground_gate_scan.main(["--questions", str(path), "--labels", "public"])

    out = capsys.readouterr().out
    for name in ground_gate_scan.CLASSES:
        assert f"{name}: n=" in out
    assert (
        "answerable: n=4 no-result=0 min=-2.000 p10=-0.950 p50=2.250 p90=3.700 max=4.000"
        in out
    )
    assert "false-found<=0%: gate=" in out and "false-found<=20%: gate=" in out
    assert scan.seen[0] == {"k": 1, "labels": frozenset({"public"}), "graph": False}


def test_questions_cannot_be_mixed_with_the_two_file_form(scan, tmp_path):
    path = tmp_path / "q.yaml"
    path.write_text(QUESTION_SETS)

    with pytest.raises(SystemExit):
        ground_gate_scan.main(
            [
                "--questions",
                str(path),
                "--on",
                str(path),
                "--off",
                str(path),
                "--labels",
                "public",
            ]
        )


def test_the_shipped_synapse_question_file_has_at_least_20_valid_questions_per_class():
    sets = ground_gate_scan.load_question_sets(Path(__file__).parent.parent / "evals" / "ground_questions.yaml")

    every = [q for questions in sets.values() for q in questions]
    assert all(len(questions) >= 20 for questions in sets.values())
    assert len(set(every)) == len(every)
    assert all(len(q) <= 300 and q.isprintable() for q in every)

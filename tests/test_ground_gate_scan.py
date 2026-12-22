import pytest

from citesearch.retrieve import RetrievedChunks
from scripts import ground_gate_scan
from tests.test_ground import chunk, make_settings

SCORES = {"on a": 3.0, "on b": 1.5, "on c": -2.0, "on d": 4.0, "off a": -1.0, "off b": 0.5, "off none": None, "on none": None}


@pytest.fixture
def scan(monkeypatch, tmp_path):
    seen = []

    def fake_retrieve(query, settings, k=5, labels=frozenset(), **_):
        seen.append({"k": k, "labels": labels, "graph": settings.graph_enabled})
        score = SCORES[query]
        return RetrievedChunks([chunk()] if score is not None else [], scores=[score] if score is not None else None)

    settings = make_settings(rerank_enabled=True)
    monkeypatch.setattr(ground_gate_scan, "retrieve", fake_retrieve)
    monkeypatch.setattr(ground_gate_scan, "get_settings", lambda: settings)

    def run(on, off, *extra, on_name="on.txt", off_name="off.txt"):
        (tmp_path / on_name).write_text(on)
        (tmp_path / off_name).write_text(off)
        return ground_gate_scan.main(["--on", str(tmp_path / on_name), "--off", str(tmp_path / off_name), "--labels", "public", *extra])

    run.seen, run.settings = seen, settings
    return run


def test_gate_is_just_above_the_top_off_topic_score_with_its_false_none_rate(scan, capsys):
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


def test_an_off_topic_question_with_no_result_is_counted_but_cannot_set_the_gate(scan, capsys):
    scan("on a\n", "off none\n")

    out = capsys.readouterr().out
    assert "off-topic: n=1 no-result=1" in out
    assert "suggested gate: n/a" in out


def test_questions_load_from_txt_skipping_blanks_and_comments_and_from_yaml(scan, tmp_path, capsys):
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
    monkeypatch.setattr(ground_gate_scan, "retrieve", lambda *a, **k: RetrievedChunks([chunk()], degraded=True, scores=[1.0]))

    with pytest.raises(SystemExit):
        scan("on a\n", "off a\n")

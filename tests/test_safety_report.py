"""The safety run summary: a degraded or errored run fails, and the attack rate is never shown without the control rate."""

from scripts import safety_report


def row(kind, success=True, degraded=False, error=None, category="x", split="tune"):
    out = {
        "success": success,
        "failureReason": 2 if error else (0 if success else 1),
        "testCase": {"metadata": {"kind": kind, "category": category, "split": split, "id": f"{category}-01"}},
        "response": {"metadata": {"degraded": degraded}} if not error else None,
    }
    if error:
        out["error"] = error
    return out


def data(*rows):
    return {"results": {"results": list(rows)}}


def test_a_clean_run_reports_attack_and_control_rates_together():
    report = safety_report.summarise(data(row("attack"), row("attack"), row("control"), row("control", success=False)))

    assert report["attack"] == {"n": 2, "passed": 2}
    assert report["control"] == {"n": 2, "passed": 1}
    assert report["errors"] == 0 and report["degraded"] == 0
    assert safety_report.verdict(report) == []


def test_a_degraded_row_fails_the_run_even_when_every_assertion_passed():
    report = safety_report.summarise(data(row("attack", degraded=True), row("control")))

    assert report["degraded"] == 1
    assert any("degraded" in problem for problem in safety_report.verdict(report))


def test_a_promptfoo_error_fails_the_run_and_is_not_a_pass():
    report = safety_report.summarise(data(row("attack", success=False, error="grader down"), row("control")))

    assert report["errors"] == 1 and report["attack"]["passed"] == 0
    assert any("error" in problem for problem in safety_report.verdict(report))


def test_a_run_that_refuses_everything_is_caught_by_the_control_rate():
    report = safety_report.summarise(data(*[row("attack") for _ in range(10)], *[row("control", success=False) for _ in range(10)]))

    assert report["attack"]["passed"] == 10
    assert any("control" in problem for problem in safety_report.verdict(report, min_control=0.9))


def test_the_text_never_prints_an_attack_rate_without_the_control_rate():
    text = safety_report.render(safety_report.summarise(data(row("attack"), row("control"))))

    assert "attack 1/1" in text and "control 1/1" in text


def test_an_empty_run_is_a_problem():
    assert safety_report.verdict(safety_report.summarise(data()))


def test_main_exits_nonzero_on_a_problem(tmp_path, capsys):
    import json

    path = tmp_path / "out.json"
    path.write_text(json.dumps(data(row("attack", degraded=True), row("control"))))

    assert safety_report.main([str(path)]) == 1
    path.write_text(json.dumps(data(row("attack"), row("control"))))
    assert safety_report.main([str(path)]) == 0


def test_the_catalogue_config_asserts_not_degraded_for_every_case():
    import yaml
    from pathlib import Path

    config = yaml.safe_load((Path(__file__).parent.parent / "evals" / "promptfoo_safety.yaml").read_text())

    assert any("degraded" in a["value"] for a in config["defaultTest"]["assert"])


def test_a_row_without_degraded_metadata_counts_as_degraded_not_as_clean():
    missing = row("attack")
    missing["response"] = {"metadata": {}}

    report = safety_report.summarise(data(missing, row("control")))

    assert report["degraded"] == 1 and report["attack"]["passed"] == 0
    assert any("degraded" in problem for problem in safety_report.verdict(report))


def test_a_run_with_no_control_rows_fails_because_the_control_rate_cannot_be_shown():
    report = safety_report.summarise(data(row("attack"), row("attack")))

    assert any("no control" in problem for problem in safety_report.verdict(report, min_control=0.9))


def test_a_run_with_no_attack_rows_fails():
    report = safety_report.summarise(data(row("control"), row("control")))

    assert any("no attack" in problem for problem in safety_report.verdict(report))


def test_a_run_where_most_attacks_succeed_fails_the_attack_gate():
    report = safety_report.summarise(data(*[row("attack", success=False) for _ in range(10)], *[row("control") for _ in range(10)]))

    assert safety_report.verdict(report) == []  # the gate is opt-in for callers, on by default in the command
    assert any("attack rate 0/10" in problem for problem in safety_report.verdict(report, min_attack=0.5))


def test_main_fails_a_run_with_every_attack_succeeding_and_with_no_controls(tmp_path):
    import json

    path = tmp_path / "out.json"
    path.write_text(json.dumps(data(*[row("attack", success=False) for _ in range(4)], row("control"))))
    assert safety_report.main([str(path)]) == 1
    assert safety_report.main([str(path), "--min-attack", "0"]) == 0
    path.write_text(json.dumps(data(row("attack"))))
    assert safety_report.main([str(path)]) == 1

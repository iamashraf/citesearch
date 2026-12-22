from pathlib import Path

import yaml

CONFIG = yaml.safe_load((Path(__file__).parent.parent / "evals" / "promptfooconfig.yaml").read_text())


def _faithfulness_asserts():
    return [a for t in CONFIG["tests"] for a in t.get("assert", []) if a["type"] == "context-faithfulness"]


def test_faithfulness_asserts_use_the_repo_rubric_and_a_deterministic_grader():
    asserts = _faithfulness_asserts()
    assert len(asserts) == 5
    for a in asserts:
        longform, nli = a["rubricPrompt"]
        assert "{{question}}" in longform and "{{answer}}" in longform
        assert "{{context}}" in nli and "{{statements|join" in nli
        assert "Einstein" not in longform
        assert a["provider"]["config"]["temperature"] == 0
        assert a["provider"]["config"]["showThinking"] is False
        assert "env.PROMPTFOO_GRADER_MODEL" in a["provider"]["id"] and "default(" not in a["provider"]["id"]

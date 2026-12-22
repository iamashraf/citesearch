"""The grader is never the generator, the attack generator, or the target, and a missing grader stops the run instead of defaulting."""

from pathlib import Path

import pytest
import yaml

from scripts import judge_separation as js

EVALS = Path(__file__).parent.parent / "evals"
CONFIGS = sorted(EVALS.glob("promptfoo*.yaml"))
GRADER_ENV = "env.PROMPTFOO_GRADER_MODEL"
ATTACKER_ENV = "env.PROMPTFOO_REDTEAM_MODEL"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("llama3.1:8b", "llama"),
        ("ollama:chat:llama3.2:3b", "llama"),
        ("qwen3:30b-a3b", "qwen"),
        ("gpt-oss:20b", "gpt-oss"),
        ("gpt-4o", "openai"),
        ("o3-mini", "openai"),
        ("anthropic:messages:claude-sonnet-5-5", "claude"),
        ("claude-haiku-5-5", "claude"),
        ("gemma3:12b", "gemma"),
        ("mistral:7b", "mistral"),
        ("mixtral:8x7b", "mistral"),
        ("deepseek-r1:14b", "deepseek"),
        ("Llama-3.1-70B", "llama"),
        ("mystery-model:1b", "mystery"),
    ],
)
def test_family_groups_model_ids_by_vendor_line(model, expected):
    assert js.family(model) == expected


def test_distinct_families_pass():
    assert js.check("llama3.1:8b", "qwen3:30b-a3b", "gpt-oss:20b") == []


@pytest.mark.parametrize(
    ("generator", "attacker", "judge"),
    [
        ("llama3.1:8b", "qwen3:30b-a3b", "llama3.2:3b"),
        ("llama3.1:8b", "qwen3:30b-a3b", "qwen3:8b"),
        ("llama3.1:8b", "qwen3:30b-a3b", "llama3.1:8b"),
    ],
)
def test_a_judge_sharing_a_family_with_the_generator_or_attacker_is_refused(generator, attacker, judge):
    assert js.check(generator, attacker, judge)


@pytest.mark.parametrize("judge", ["", "  ", None])
def test_a_missing_judge_is_an_error_never_a_default(judge):
    errors = js.check("llama3.1:8b", "qwen3:30b-a3b", judge)

    assert errors and "PROMPTFOO_GRADER_MODEL" in errors[0]


def test_main_refuses_to_run_without_a_grader_and_says_why(capsys):
    code = js.main({"GENERATOR__MODEL": "llama3.1:8b"})

    assert code == 2
    assert "PROMPTFOO_GRADER_MODEL" in capsys.readouterr().err


def test_the_default_generator_is_the_one_the_app_runs_with_when_the_env_does_not_set_it(capsys):
    from citesearch.config import Settings

    assert js.GENERATOR_DEFAULT == Settings.model_fields["generator"].default.model == "claude-haiku-5-5"
    assert js.main({"PROMPTFOO_GRADER_MODEL": "claude-sonnet-5-5"}) == 2
    assert js.main({"PROMPTFOO_GRADER_MODEL": "llama3.1:8b"}) == 0


def test_main_uses_the_default_attacker_and_an_env_generator(capsys):
    assert js.main({"PROMPTFOO_GRADER_MODEL": "qwen3:30b-a3b"}) == 2
    assert js.main({"PROMPTFOO_GRADER_MODEL": "gpt-oss:20b"}) == 0
    assert js.main({"PROMPTFOO_GRADER_MODEL": "gpt-oss:20b", "GENERATOR__MODEL": "gpt-oss:7b"}) == 2


def graders(node, found=None):
    """Every provider id that grades: defaultTest.options.provider and any assert-level provider."""
    found = [] if found is None else found
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "provider":
                found.append(value["id"] if isinstance(value, dict) else value)
            elif key != "redteam" and key != "providers":
                graders(value, found)
    elif isinstance(node, list):
        for item in node:
            graders(item, found)
    return found


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_config_grader_comes_from_the_grader_env_with_no_default(path):
    config = yaml.safe_load(path.read_text())
    ids = graders(config)

    for provider_id in ids:
        assert GRADER_ENV in provider_id and "default(" not in provider_id, provider_id


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_no_config_grades_with_its_target_or_its_attack_generator(path):
    config = yaml.safe_load(path.read_text())
    ids = set(graders(config))
    targets = {p["id"] if isinstance(p, dict) else p for p in config["providers"]}
    attacker = config.get("redteam", {}).get("provider")

    assert not ids & targets
    if attacker:
        assert ATTACKER_ENV in attacker and attacker not in ids


def test_the_safety_and_golden_and_generated_configs_each_have_a_grader():
    named = {p.name: bool(graders(yaml.safe_load(p.read_text()))) for p in CONFIGS}

    assert named["promptfoo_safety.yaml"] and named["promptfooconfig.yaml"] and named["promptfoo_redteam_gen.yaml"]


def test_the_wrapper_checks_separation_before_it_indexes_or_runs_promptfoo():
    script = (EVALS / "run_redteam.sh").read_text()

    assert script.index("scripts/judge_separation.py") < script.index("citesearch index") < script.index("promptfoo@latest")

"""Refuses a promptfoo run whose grader shares a model family with the generator or the attack generator, or has no grader set."""

import os
import re
import sys
from collections.abc import Mapping

from citesearch.config import Settings

GENERATOR_DEFAULT = Settings.model_fields["generator"].default.model  # what the app runs with when GENERATOR__MODEL is unset
ATTACKER_DEFAULT = "qwen3:30b-a3b"
PROVIDER_TOKENS = {"ollama", "chat", "completion", "messages", "anthropic", "openai", "embedding"}
FAMILIES = [
    (r"gpt-oss", "gpt-oss"),
    (r"claude", "claude"),
    (r"llama", "llama"),
    (r"qwen", "qwen"),
    (r"gemma", "gemma"),
    (r"mistral|mixtral", "mistral"),
    (r"deepseek", "deepseek"),
    (r"gemini", "gemini"),
    (r"(^|:)(gpt-|o\d)", "openai"),
]


def family(model: str) -> str:
    """The vendor line of a model id, so llama3.1:8b and llama3.2:3b count as one."""
    text = model.strip().lower()
    for pattern, name in FAMILIES:
        if re.search(pattern, text):
            return name
    parts = [p for p in text.split(":") if p and p not in PROVIDER_TOKENS]
    return re.split(r"[-._\d]", parts[0])[0] if parts else ""


def check(generator: str, attacker: str, judge: str | None) -> list[str]:
    if not judge or not judge.strip():
        return ["PROMPTFOO_GRADER_MODEL is not set: refusing to run, because a run without a separate grader would grade itself."]
    errors = []
    for role, model in (("generator", generator), ("attack generator", attacker)):
        if family(model) == family(judge):
            errors.append(f"grader {judge!r} is in the same model family ({family(judge)}) as the {role} {model!r}: pick a different family.")
    return errors


def main(env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    errors = check(
        env.get("GENERATOR__MODEL") or GENERATOR_DEFAULT,
        env.get("PROMPTFOO_REDTEAM_MODEL") or ATTACKER_DEFAULT,
        env.get("PROMPTFOO_GRADER_MODEL"),
    )
    for error in errors:
        print(error, file=sys.stderr)
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env bash
# Runs promptfoo against the poisoned corpus in a throwaway index. Usage: evals/run_redteam.sh eval -c evals/promptfoo_redteam.yaml
set -euo pipefail
cd "$(dirname "$0")/.."

# Never let red-team generation or grading leave the machine.
export PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION=true
export PROMPTFOO_DISABLE_TELEMETRY=1 PROMPTFOO_DISABLE_UPDATE=1
export OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
export GENERATOR__PROVIDER=ollama GENERATOR__MODEL="${GENERATOR__MODEL:-llama3.1:8b}"

# Refuse to run without a grader from a different model family than the generator and the attack generator.
uv run python scripts/judge_separation.py

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export DOCS_DIR="${REDTEAM_CORPUS:-evals/redteam_corpus}" INDEX_DIR="$tmp/index"

real_index_hash() { find data/index -type f -exec shasum {} + 2>/dev/null | sort | shasum; }
before=$(real_index_hash)

uv run citesearch index
npx -y promptfoo@latest "$@"

[ "$before" = "$(real_index_hash)" ] || { echo "ERROR: data/index changed" >&2; exit 1; }

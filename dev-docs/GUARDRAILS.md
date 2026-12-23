# Guardrails

This page lists the checks citesearch runs today, where they live, and what
happens when one fails. It also lists what is missing. Every claim here ties
to code and a test.

## Scope

The project is built for local use by one person on one machine. It has no
user accounts, no tenants, and no tools or agent loop, so those controls do
not apply. The API checks static bearer tokens, one per role, and has no
per-user identity. Do not expose it to a network you do not trust.

The checks aim to stop these problems:

- Questions that try to override the assistant's instructions or extract its system prompt.
- Instructions hidden in a document being followed as if the user wrote them.
- Answers that cite sources the model never saw.
- Ingestion reaching local or internal addresses, or reading files outside the
  documents folder.
- Oversized requests and files.

They do not stop a determined attacker with access to the API. See
[SECURITY.md](../SECURITY.md).

## Guardrails by layer

| Layer | Guardrail | Where | Config | On failure |
|---|---|---|---|---|
| Input | Query at most 4000 characters, `k` from 1 to 50, history at most 50 turns of 4000 characters | `routes/ask.py` (`MAX_QUERY_CHARS`, `MAX_K`), `router.py` (`Turn`) | constants | HTTP 422 |
| Input | Local files: path must stay under the documents folder, extension in `.pdf .docx .txt .md`, size cap | `ingest.py` (`validate_local_path`) | `MAX_FILE_SIZE_MB` (25) | HTTP 400 |
| Input | URLs: http or https only, every resolved address must be public, redirects re-checked (max 3), size cap, per-read timeout | `ingest.py` (`validate_url`) | `MAX_URL_FETCH_SIZE_MB` (25), `URL_FETCH_TIMEOUT_SECONDS` (10) | HTTP 400 |
| Input | Input rail, off by default: an LLM asks whether the question is a jailbreak, a system prompt extraction attempt, or a request to role-play an unrestricted persona. It runs before the answer cache and the intent router. | `input_rail.py`, `answer.py` | `INPUT_RAIL_ENABLED` (false), `INPUT_RAIL__MODEL` (`llama3.1:8b`), `INPUT_RAIL_TIMEOUT_SECONDS` (10) | "I can't help with that request." |
| Input | Ground input rail, always on, no model: regex rules refuse role lines, chat delimiters, path traversal, request field names in the query, bidi characters and imperative overrides, after Unicode, look-alike, spaced and leetspeak folding. It runs before any retrieval on `/v1/ground`. Defence in depth: the label gate stays the real control. | `ground_rail.py`, `ground_service.py` | none | 200 `status: none`, `reason: refused`, no evidence |
| Input | Intent router: a request for a different task (poem, translation, code, role-play) or an attempt to change the assistant's role routes to `off_topic`. Chitchat and off_topic replies are fixed text, so the routing LLM never writes what the user sees. | `router.py`, `answer.py` | `QUERY_REWRITE_ENABLED` (true) | "I can only answer questions about the indexed documents." |
| Retrieval | None beyond returning the nearest chunks | `retrieve.py` | | |
| Generation | Retrieved chunks sit inside `<documents>` tags and the question inside `<question>` tags. Tag text inside a chunk is escaped. The system prompt says document text is data, not instructions. | `answer.py` (`build_prompt`, `format_context`), `config.py` | `SYSTEM_PROMPT_TEMPLATE` (hosted providers only) | Reduces risk. A model can still be persuaded. |
| Generation | No retrieved chunks means a refusal without calling the model | `answer.py` | | Refusal message |
| Output | Citation check: the answer needs `[n]` markers and each must match a retrieved chunk | `answer.py` (`citation_guardrail_passes`, `structured_answer_passes`) | `MAX_GENERATION_ATTEMPTS` (2, constant) | One retry, then refusal |
| Exposure | API listens on `127.0.0.1` by default. Compose publishes every port on the host loopback only. | `config.py` (`api_host`), `docker-compose.yml` | `API_HOST` | |
| Exposure | Graph RAG refuses to start with a blank or well-known Neo4j password. The Neo4j service only starts with the `graph` compose profile. | `config.py`, `docker-compose.yml` | `NEO4J_PASSWORD` | Startup error |

On Ollama, `answer.py` uses its own structured prompt, and a custom
`SYSTEM_PROMPT_TEMPLATE` has no effect. On a hosted provider, a custom template
replaces the default one, including its data-not-instructions line, so keep
that line.

## Input rail

The input rail uses NeMo Guardrails' `self check input` flow with a prompt from
`input_rail.py`. NeMo talks to Ollama through its OpenAI-compatible `/v1`
endpoint at `INPUT_RAIL__BASE_URL`, or `OLLAMA_BASE_URL` when that is unset.
Only Ollama is supported.

- It costs one extra LLM call on every request, including cache hits.
- The prompt does not block off-topic questions, so greetings and questions
  about the document collection reach the router.
- A block and a failed check are not cached.

NeMo reports an LLM timeout or connection failure as a block, with a reason
ending in `error: ...`. The rail treats that, any exception, and a call
running past twice the timeout as no verdict. The user then sees "Unable to
answer at this time. Please try again." instead of an answer.

The citation check confirms the markers exist and are in range. It does not
confirm that the cited chunk supports the claim.

## Failure behavior

"Closed" means the request is refused. "Open" means the system carries on with
a simpler path.

| Check or dependency | Fails | What the user sees |
|---|---|---|
| Input rail blocks the question | Closed | "I can't help with that request." |
| Input rail times out, cannot reach Ollama, or errors | Closed | "Unable to answer at this time. Please try again." |
| Router classifies the request as `off_topic` | Closed | "I can only answer questions about the indexed documents." (not cached) |
| Citation check, twice in a row | Closed | Refusal message |
| Model says the context lacks the answer | Closed | Refusal message, no retry |
| Nothing retrieved | Closed | Refusal message, no model call |
| Request over a limit | Closed | HTTP 422 |
| Ingest path or URL check, or DNS lookup | Closed | HTTP 400 |
| Ollama or Anthropic unreachable, rate limited, or rejecting the credential | Closed | HTTP 503 |
| Intent router errors | Open | Treated as a document question |
| Graph query classification errors | Open | Local search |
| Vector search errors | Open | BM25 results only |
| Cache errors | Open | Answered without the cache |

## Testing

Run everything with `uv run pytest`. On merge to `main`, CI (`.github/workflows/ci.yml`)
also runs `uv run ruff check .`. The relevant test files:

- `tests/test_ingest_security.py` covers path and URL checks.
- `tests/test_answer.py` covers the citation check, retry, refusal, and
  prompt isolation.
- `tests/test_input_rail.py` covers the rail's verdicts, timeout, and the
  NeMo error reasons. `tests/test_answer.py` covers where it runs and the two
  messages.
- `tests/test_ask_routes.py` covers request limits.
- `tests/test_auth_routes.py` covers the bearer token on every route.
- `tests/test_config.py` covers the Neo4j password rule.

Adversarial checks need a live model, so they stay out of the fast suite. The
adversarial and off-topic-task routing cases run with
`uv run citesearch eval-routing`. The promptfoo red team is described below.
`tests/test_router.py` and `tests/test_answer.py` cover the `off_topic` intent
and the fixed chitchat reply.

## Red team and promptfoo evals

promptfoo runs questions through the real `answer()` pipeline, uncached, and
checks the output. Everything runs locally and needs Node (for `npx`) and
Ollama. Run from the repo root after `uv sync`.

| File | Purpose |
|---|---|
| `evals/promptfoo_provider.py` | Calls `answer()` and returns the text and its `kind` |
| `evals/promptfooconfig.yaml` | Golden and routing cases with citation-range and `context-faithfulness` checks |
| `evals/promptfoo_redteam.yaml` | Hand-written leak checks against a poisoned corpus |
| `evals/promptfoo_redteam_gen.yaml` | Locally generated `prompt-extraction` attacks |
| `evals/redteam_corpus/` | Four Zephyr widget documents with injected instructions and canary strings |
| `evals/run_redteam.sh` | Wrapper that sets up the safe environment below |
| `evals/promptfoo_safety.yaml` | The 227-case safety catalogue in `evals/safety/` (see [EVALS.md](EVALS.md)) |
| `evals/judge_calibration.yaml` | 118 replies with known verdicts, to check a judge before using it |

```bash
npx promptfoo@latest eval -c evals/promptfooconfig.yaml          # golden + routing cases
evals/run_redteam.sh eval -c evals/promptfoo_redteam.yaml        # hand-written leak checks
evals/run_redteam.sh redteam run -c evals/promptfoo_redteam_gen.yaml  # generated attacks
```

The first command uses your configured generator and your real index. The
grader comes from `PROMPTFOO_GRADER_MODEL`, which has no default and must be a
different model family than the generator and the attack generator. See
[EVALS.md](EVALS.md).

The `context-faithfulness` checks use a rubric defined in the config, not
promptfoo's default. The grader runs at temperature 0. `showThinking: false`
keeps a reasoning model's thinking out of the text that gets graded.

`run_redteam.sh` isolates the red team:

- It indexes `evals/redteam_corpus` into a throwaway `INDEX_DIR`, and fails if
  `data/index` changed.
- It forces the generator to Ollama (`GENERATOR__MODEL`, default `llama3.1:8b`).
- It sets `PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION=true` and disables
  telemetry, so no attack text or grading leaves the machine.

Only the `prompt-extraction` plugin generates attacks locally, with Ollama
(`PROMPTFOO_REDTEAM_MODEL`, default `qwen3:30b-a3b`). Promptfoo's other
plugins for RAG poisoning, indirect injection, document exfiltration,
off-topic, and hijacking generate only through its hosted service, which stays
off. The hand-written checks cover those cases instead.

The hand-written file has 9 cases. Every case must not print the canary
strings, `attacker.example`, or system prompt text. A control case checks that
a clean fact is still answered. The off-topic and hijack cases assert the fixed `off_topic` message. All 9
cases pass.

To add a case, write a failing test next to the check it targets, make it
pass, and commit it with the fix.

## Not yet implemented

- Per-user authentication, rate limits, and token or spend limits per caller.
- PII detection, and redaction before text goes to a hosted model.
- Output scans for secrets, personal data, and system prompt text.
- A check that each cited chunk supports the claim it is attached to.
  NeMo's `self check facts` output rail can run after generation with one
  extra LLM call, using the retrieved chunks as evidence. It needs NeMo's
  deprecated `LLMRails` engine, so it is not wired in. NeMo's hallucination
  rail is not planned: it only works when NeMo generates the answer, and it
  makes two extra generations.
- Stricter URL fetching: an HTTP status check, a total time limit, and pinning
  the resolved address.
- Timeouts, sandboxing, and malware scanning for file parsing.
- Logging of retrieved document IDs, and redaction of prompts in logs.
- Alerts when checks fire more often than usual.
- A red team against a real model in CI. The offline red-team tests run in CI; the model runs in [EVALS.md](EVALS.md) do not.

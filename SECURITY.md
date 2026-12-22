# Security policy

citesearch is built to run on your own machine. The API checks static bearer
tokens, one per role, so do not expose it to a network you do not trust. See
[dev-docs/GUARDRAILS.md](dev-docs/GUARDRAILS.md) for what the project checks
today and what it does not.

## Report a vulnerability

citesearch is a demonstration project and has no private reporting channel
or response time. Open a GitHub issue to report a problem. Do not include
secrets, credentials, or personal data in it. Include the steps to reproduce,
the commit you tested, and what an attacker gains.

## Supported versions

Only the latest commit on `main` is supported. There are no tagged releases
yet.

## What counts as a security issue

- A way to bypass a check listed in [GUARDRAILS.md](dev-docs/GUARDRAILS.md):
  the SSRF and path checks on ingestion, the size limits, the citation check.
- A prompt or document that makes the system leak data it should not, or
  follow instructions found inside a document.
- Secrets, personal data, or credentials in the repository, logs, or default
  configuration.
- A default setting that exposes a service beyond the local machine.

## What does not count

- Tokens that are shared secrets with no expiry or per-user identity. This is a
  known limit of the local-use design. Use mutual TLS or your own access control
  for anything wider.
- No cap on the size of a request body. The auth check runs before the body is
  read, so only a caller with a valid token can make the server read one. Set a
  limit in a reverse proxy for anything wider than local use.
- Hosted LLM providers receiving your queries and retrieved text. That is how
  a hosted provider works. Claude is the default generator and judge, so this
  applies out of the box. Use the Ollama setup in `.env.example` if it matters.
- Model mistakes, such as a wrong or incomplete answer.

## Security checks

Run these before a release. Results are from 2026-12-22 on branch `decouple-http`.

| Check | Command | Last result |
| --- | --- | --- |
| Lint with security (`S`) and bugbear (`B`) rules | `uv run ruff check .` | No issues. One `noqa`: S603 in `llm.py` (fixed argv, path from `shutil.which`). |
| Static analysis | `uvx bandit -q -r src -ll` | No medium or high issues. Without `-ll`: 2 low (B404, B603), both the `ant` CLI call in `llm.py`. |
| Locked dependencies | `uv export --frozen --no-hashes --no-emit-project -o req.txt && uvx pip-audit -r req.txt --no-deps --disable-pip` | 14 advisories in 3 packages (chromadb 1.5.9, orjson 3.13.0, pillow 13.0.0). None lists a fixed release. Triage below. |

Plain `uvx pip-audit` audits its own isolated environment, not this project,
so it reports nothing useful here. Use the `uv export` form above.

Triage of the open advisories. Reopen each one when its package ships a fixed
release, and rerun the audit then.

- **chromadb** (PYSEC-2026-311, -3813, -3814, -3815): the advisories describe the
  Chroma HTTP server (its `/api/v2` collection endpoints and its RBAC provider).
  `src` uses the embedded client through `langchain_chroma.Chroma(persist_directory=...)`
  and has no `HttpClient` or server code, and no compose service runs a Chroma
  server. Not reachable as configured. It becomes reachable if someone points the app at a Chroma server.
- **orjson** (PYSEC-2026-4403 to -4406): a transitive dependency of chromadb,
  langsmith and langgraph-sdk. `src` does not import it. Not checked: whether those
  libraries call `orjson.loads` or `dumps` on caller input.
- **pillow** (CVE-2026-137940): a transitive dependency of fastembed, which comes
  from nemoguardrails. `src` does not import PIL and does not call `ImageMath`.
  Not checked: whether fastembed does.

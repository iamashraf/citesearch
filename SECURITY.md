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
  known limit of the local-use design. Use mutual TLS (with `--tls-client-san` to name the
  read callers and `--tls-ingest-san` for a separate documents identity) or your own access control for anything wider.
- Request body caps are fixed in code, not configurable: 64 KiB on `/v1/ground`,
  1 MiB on the JSON routes `/v1/ask`, `/v1/evaluate` and `/v1/ingest`, and
  6 x `MAX_DOCUMENT_BYTES` + 16 KiB on `/v1/documents`. A larger body is 413. The auth
  check runs before the body is read, so only a caller with a valid token can make
  the server read one up to its cap. Set a lower limit in a reverse proxy for
  anything wider than local use.
- Hosted LLM providers receiving your queries and retrieved text. That is how
  a hosted provider works. Claude is the default generator and judge, so this
  applies out of the box. Use the Ollama setup in `.env.example` if it matters.
- Model mistakes, such as a wrong or incomplete answer.

## Web UI request guard

The web server adds the API or WRITE token to each call it forwards. A page on
another site could send the browser a form or `text/plain` POST to `/api/*` with
no CORS preflight, and the web server would forward it with a token. `web/proxy.ts`
runs before every `/api` route and answers `403 {"error":"forbidden"}` to any
POST, PUT, PATCH or DELETE unless both hold:

- The `Content-Type` is `application/json`. A charset is fine. The UI sends it on every POST.
- `Sec-Fetch-Site` is `same-origin` or `none`. A client that sends no `Sec-Fetch-Site`
  (curl, a server) passes when it sends no `Origin`, or an `Origin` whose host equals `Host`.

Limits: this does not sign anyone in, because the UI has no login. Any process on
the machine, and any local user who can reach port 3000, can still call the routes.
Compose publishes the port on `127.0.0.1` only.

The proxy also refuses, for every method, a `Host` that is not on a list. The list
is the `ALLOWED_HOSTS` variable (comma separated, default `localhost:3000,127.0.0.1:3000`).
A rebound page reaches the server under its own hostname and would otherwise be
same-origin to itself, able to send writes and read answers. Set `ALLOWED_HOSTS`
when you publish the port under another name or port.
Tested with unit tests of `proxy.ts` and the route handlers. Not tested in a
browser or a built image.

## Security checks

Run these before a release. Results are from 2026-12-22 on branch `decouple-http`.

| Check | Command | Last result |
| --- | --- | --- |
| Lint with security (`S`) and bugbear (`B`) rules | `uv run ruff check .` | No issues. One `noqa`: S603 in `llm.py` (fixed argv, path from `shutil.which`). |
| Static analysis | `uvx bandit -q -r src -ll` | No medium or high issues. Without `-ll`: 2 low (B404, B603), both the `ant` CLI call in `llm.py`. |
| Locked dependencies | `uv export --frozen --no-hashes --no-emit-project -o req.txt && uvx pip-audit -r req.txt --no-deps --disable-pip` | 14 advisories in 3 packages (chromadb 1.5.9, orjson 3.13.0, pillow 13.0.0). None lists a fixed release. Triage below. |
| Web dependencies | `cd web && npm audit --omit=dev` | Before the bump (next 16.4.3): 2 moderate, 7 Next.js advisories (cache and information disclosure, SVG rejection bypass, Edge cookie exposure) and 1 `semver` ReDoS. After next 16.5.3 and the lockfile update: 0 vulnerabilities. `tsc`, vitest and `next build` pass, and the build still lists the Proxy. |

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

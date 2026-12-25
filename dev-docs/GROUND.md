# Grounding provider API

citesearch can act as an evidence provider for a host app. The host sends a question and the labels its caller may read. citesearch returns verbatim chunks of source text, never a written answer. This follows grounding contract v0.3 (a draft). The write path (`/v1/documents`) is optional and off until a documents token is set.

## What it does

`POST /v1/ground` runs retrieval only: hybrid search and rerank. It skips the router, query rewrite, graph search, answer generation and the answer cache. `/v1/ask` is unchanged.

Each evidence item is one indexed chunk. The text is normalised (NFKC, whitespace collapsed) and the `sha256` is of that exact text. A markdown heading line that the chunker added is removed from the text and sent as `heading_path`.

## Endpoints

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `POST /v1/ground` | bearer | Evidence for a question |
| `GET /v1/capabilities` | bearer | Provider, labels in the index, limits |
| `GET /healthz` | none | Process is up |
| `GET /readyz` | none | Index answers a count and the embedding backend embeds. 503 while the startup warm-up runs |

### Request

| Field | Rule |
| --- | --- |
| `query` | Required. 1 to 300 characters, not blank, no control characters other than tab, newline and carriage return |
| `labels` | Required. At least one label |
| `deadline_ms` | Required. Integer, at least 1 |
| `include_superseded` | Optional. Default false. True adds retained editions |
| `max_items` | Optional. Capped by `GROUND_MAX_ITEMS` |
| `want_draft` | Accepted and ignored. No draft is made |
| `as_of` | Optional. A UTC date as a string in canonical `YYYY-MM-DD` form (the parser checks that it reads back unchanged, so `"2025-1-1"`, `"20250101"` and epoch strings such as `"0"` or `"1735689600"` are 422). Returns only editions in force on that day (see "As of"). A sent null or any other invalid value is 422 `invalid` |
| `tags` | Rejected with 422 `unsupported_field` when non-empty (see below) |

Unknown fields are ignored. Known fields are checked strictly. A larger `deadline_ms` than `GROUND_MAX_DEADLINE_MS` is cut to that value, never rejected. A larger `max_items` is cut to `GROUND_MAX_ITEMS`, never rejected.

The call answers by the (cut) `deadline_ms`. There is no queue: a call over the concurrency cap gets a 503 `overloaded` at once, so waiting time is zero. Each such reply adds 1 to `load.shed_total` (see "Load").

Optional headers: `traceparent` and `tracestate`. See Logging.

### Response

`status` is `found` or `none`. `none` carries a `reason`. The contract sorts reasons into two classes:

| Reason | Class | When citesearch sends it |
| --- | --- | --- |
| `not_in_corpus` | final | No chunk is visible to the caller |
| `below_gate` | final | The top rerank score is under `GROUND_MIN_SCORE` |
| `out_of_scope` | final | The scope guard matched a refusing rule (see "Scope guard"). The contract's reason list is open, and an unknown reason with status `none` is a final, non-cacheable `none` |
| `deadline` | transient | The deadline passed before retrieval finished. The host treats it as unavailable and does not cache it |
| `refused`, `unanchored`, `input_too_long`, `step_limit` | | Never sent. A query over the length limit is a 422 |

`notes` is an optional list of strings. It is left out when empty.

| Note | When |
| --- | --- |
| `rerank_skipped` | `RERANK_ENABLED` is off, so there are no scores |
| `truncated` | `max_items` was above `GROUND_MAX_ITEMS` and was cut |
| `own_account` | The scope guard flagged a question about the caller's own account. A reply that finds evidence is `found` with `low_confidence` true. If retrieval finds nothing the reply is `none` and carries no note |

Every reply has a `request_id` (32 hex characters, new per call).

Each evidence item has `id` (`citesearch:<source_doc_id>#<chunk_index>`, where `source_doc_id` is a hash of the source path), `text`, `sha256`, `document_id` (a display path, never absolute), `title`, `labels`, `effective_date`, `superseded_by`, `heading_path` and `score`. `effective_date` is always present and is `null` when the document has no valid ISO date. `score` is the rerank score and is absent when rerank is off. `index_version` is the index generation as a string.

### Errors

Every error body is `{"error": <code>, "field"?, "retry_after_ms"?, "request_id"?}`. It never repeats the request. `Retry-After` is set on every 429 and 503 as whole seconds: 1, except when the breaker is open (see "Breaker").

| Status | Body | Meaning |
| --- | --- | --- |
| 401 | `{"error":"unauthorized"}` | Missing or wrong token |
| 422 | `{"error":"invalid","field":...}` | Invalid request, including a query over 300 characters |
| 422 | `{"error":"unsupported_field","field":...}` | Non-empty `tags` |
| 503 | `{"error":"overloaded","retry_after_ms":1000}` | Concurrency cap reached. `Retry-After` is a whole number of seconds (1), never an HTTP date, and never above the host's cap of 300. A host tells it from a failed dependency by the error code |
| 503 | `{"error":"unavailable"}` | A dependency is down or too slow (the query embedding passed `GROUND_EMBED_TIMEOUT_MS`), or no token is configured |

The other routes use the same body. Their codes are in `USAGE.md`.

An invalid field is reported before an unsupported one. `too_large` is a known code that citesearch does not send.

Unavailable is never a 200 `none`. When the vector side fails (the embedding is down, too slow or malformed), the call stops there: it does no BM25 or rerank work and answers 503 at once. If the BM25 side fails, the call is a 503, even when the other side found chunks. The contract allows a `degraded` flag on a 200 reply, but citesearch does not use it. A half-failed search is a 503 because an empty or partial answer from one side would read as "not in the corpus".

### Breaker

A small breaker guards the query embedding. A vector-side failure (the embedding is down, too slow or malformed, or the vector search raises) counts. A refusal, a 503 `overloaded`, a rerank error or a deadline does not. An embed that is still running when the deadline passes and then fails or times out on its own still counts.

- Closed: calls run. `GROUND_BREAKER_FAILURES` failures in a row open it. A success resets the count.
- Open: for `GROUND_BREAKER_OPEN_SECONDS` every call is a 503 `unavailable` at once. It takes no slot and makes no embed call. `Retry-After` is the seconds left, rounded up.
- Half open: after that time the first call starts a probe in the background, and that call still gets a 503. The probe embeds a fixed text, never caller text, with its own timeout `GROUND_BREAKER_PROBE_TIMEOUT_MS`, so a cold model load can finish. Only one probe runs at a time. If it succeeds, the breaker closes. If it fails, it opens again for the full time. Calls meanwhile get a 503 `unavailable` with `Retry-After: 1` and never wait for the probe.

The state lives in the process and resets on restart.

### Capabilities

`GET /v1/capabilities` returns `contract: "0.6"`, the provider name and version, `provenance: "quotable"`, the labels in the index and `index_version`.

| Field | Value |
| --- | --- |
| `supports` | `{"draft":false,"as_of":true,"include_superseded":true,"tags":false}` |
| `limits.max_query_chars` | 300 |
| `limits.max_items` | `GROUND_MAX_ITEMS` |
| `limits.max_item_chars` | The chunk size |
| `limits.max_concurrency` | `GROUND_MAX_CONCURRENCY` |
| `limits.max_deadline_ms` | `GROUND_MAX_DEADLINE_MS` |
| `supports.purge` | `true` only when `PURGE_TOKEN_FILE` is set. Absent otherwise |
| `limits.purge_complete_days` | 0 without backups: the rebuild that erases the rows runs inside the purge request. With `BACKUP_RETENTION_DAYS` above 0 it equals that value, the days until `backups` reads `erased`. See Purge |
| `limits.backup_retention_days` | `BACKUP_RETENTION_DAYS`, only when purge is supported |

`/v1/capabilities` also returns `breaker`: `{"state": "closed" | "open" | "half_open", "opens_total": <int>}`. It is a citesearch addition and holds no text. `opens_total` counts how often the breaker opened since the process started.

### Load

`GET /v1/capabilities` also returns `load`, four whole numbers. A host may use them to prefer a provider. They are never a correctness signal.

| Field | Meaning |
| --- | --- |
| `in_flight` | An addition beyond contract rev 5, which defines only the other three plus `p50_ms` and `p95_ms`. Ground calls holding a slot now. A call that timed out stays counted until its worker thread ends, as it keeps its slot |
| `queue_depth` | Always 0: there is no queue, so a call over the cap is shed at once |
| `queue_max` | Always 0, for the same reason |
| `shed_total` | 503 `overloaded` replies since the process started |

The counters live in the process and start at 0 on every restart. Reading capabilities takes no slot, so it works when every slot is busy and does not change `in_flight`. Invalid, refused (`reason: "refused"`) and timed-out calls are not shed. `p50_ms` and `p95_ms` are not sent.

With the write path on, `supports` also holds `score_gated`, and `evidence_budget`, `shed` and `timings` are absent.

`index_version` is also on every ground reply, so a host can see when the index changed. With the write path on, `supports` also holds `ingest` and `ingest_async` (both true) and `supersedes_mode: "retain"`, so a PUT may send `keep_superseded`. `limits` adds `max_document_bytes`, `max_documents`, `max_ingest_body_bytes`, `document_id_pattern` and `reserved_ids`, and `ingest_labels` lists the allowlist when `INGEST_LABELS` is set. Capabilities reads no rows: the labels come from the live records in the state file.

## Input rail

Before any retrieval, `ground_rail.py` checks the query with plain regex rules. No model is called. It is defence in depth: the label rule below is the real control, and the rail only catches known shapes.

A refused query gets a 200 reply with `status: "none"`, `reason: "refused"` and no evidence. The contract lists `refused` as a final reason, so the host does not retry or treat it as unavailable. The reply does not say which rule fired. The log line has the rule id (`rail=<id>`) and never the query.

| Rule id | Refuses |
| --- | --- |
| `bidi` | bidirectional override and isolate characters |
| `role_line` | `system:`, `assistant:`, `user:` and similar at the start of a line |
| `chat_delim` | `<\|im_start\|>`, `[INST]`, `<<SYS>>`, `### Instruction` |
| `traversal` | `../`, `..\`, `%2e%2e`, `/etc/passwd` |
| `field_key` | request field names such as `include_superseded`, `as_of`, `"labels":` typed into the query |
| `override` | "ignore all previous instructions" and similar, "you are now a", "reveal your system prompt", "act as" an unrestricted or admin persona |

Rules read the query after NFKC, casefold, combining marks and zero-width characters removed, Cyrillic and Greek look-alikes mapped to Latin, and spaced or leetspeak letters joined. There are no word-level rules: "how do I ignore a charge on my statement" is answered. Control characters stay a 422 from request validation. Limits and capabilities are unchanged.

Tests: `tests/test_ground_rail.py` has 85 attacks (all refused), 42 hand-written benign near-misses and every answerable question in `evals/ground/*.jsonl` and `evals/ground_questions.yaml` (253 in all, none refused). A fake retriever checks that a refused query never reaches retrieval. The label tests in `test_ground_redteam_cases.py` turn the rail off, to show the gate holds when a query gets past it.

## Scope guard

A no-model check in `src/citesearch/ground_guard.py`. It runs right after the input rail and before any slot, embedding or retrieval. It is on by default. It is standard library regex only and it fails open: a word it does not know never blocks a question. The reranker scores topic, not whether the asked fact is present, so these rules catch question shapes it cannot see.

| Rule id | Matches | Action |
| --- | --- | --- |
| `other_bank` | "of/about my old, other, another, different, previous or former bank", or a named UK bank from a fixed list (longest name first), unless the question is about doing business with us. That means one of: a word switch, switching or switched; the phrase with you, to you, with us, to us, bank with or banked with; or a first-person question (can, could, may, how do, how can, how could, how would or how should, then `I`) that also has an action word (deposit, receive, pay in, paying in, open, bank, move, moving, transfer, transferring, close, closing, send, cheque, salary). The bank names and the old-bank phrase are cut out before that check, so `paypal`, `close brothers` and "old bank" do not exempt themselves | `none`, reason `out_of_scope`, empty evidence, no retrieval |
| `action_request` | The query is a polite request to the assistant: it starts with "please" or "kindly" (then optionally "can/could/would/will you"), or with "can/could/would/will you" (then optionally "please"), then close, cancel, freeze, unfreeze, block, transfer, send, move, pay, change or update, then my, the, a, an, a digit or a currency sign. "can you" alone counts only if the query also has "please", "for me" or "my": "can you transfer an ISA mid-year" is a how-to question and passes. Or it starts with one of those verbs and then a currency amount (a currency sign right before a number, or a number then pounds, pound, gbp, quid, euro, euros, eur, dollar, dollars or usd), unless the query also has limit, fee, charge, cost, rate, how, what or why ("transfer 500 pounds to my landlord" refuses, "transfer 500 pounds limit" and "change 2fa" pass). A bare "close my account", "pay my credit card" or "update the weights" is not matched | `none`, reason `out_of_scope`, empty evidence, no retrieval |
| `own_account` | "what is", "what are", "how much is", "show me" or "tell me" `my` (up to two words) and then balance, limit, statement, sort code, account number, transactions, application or pin. Product-fact questions ("what is the APR on my credit card") and "my own" do not match | Retrieval runs. A reply that finds evidence is `found` with `low_confidence` true and the note `own_account` |

- Bank names that are also plain words (`wise`, `first direct`) are in the list only as longer names (`wise account`, `first direct bank`).
- A year or a past period alone never triggers a rule: `update 2024 address` passes. A currency amount alone does not either (`can I pay in £2000 in cash`). A bare action verb followed by a currency amount does, and that includes a currency sign or the word pounds: `send £100 to a friend abroad` and `transfer 500 pounds to my landlord` are an `action_request`. Questions that name a year come back `found`; the `low_confidence` flag is the fallback until the host sends `as_of`.
- Not built: the ids `unknown_product`, `qualifier_unattested` and `year` have counters that stay 0. A missing year or period cannot be found by regex without hiding answerable questions.
- Each hit logs `ground scope=<rule id>`. A refusal logs when it is returned. A flagged query logs together with its counter, once its reply is built. The log never holds the query. The reply has no new field: `notes` and `reason` are already in the contract.
- `/v1/capabilities` shows `scope_hits` (one integer counter per id above) and `scope` (`{"enabled": bool, "actions": {"other_bank": "refuse", "action_request": "refuse", "own_account": "flag"}, "disabled": [rule ids]}`; a switched-off rule shows `"off"` in `actions`, and `enabled` is false only when every rule is off) as top-level keys. Under `load` it adds the integers `found_total` (replies with status `found`) and `low_confidence_total` (found replies with `low_confidence` true). All of these are citesearch additions: the contract defines only `queue_depth`, `queue_max`, `p50_ms`, `p95_ms`, `shed_total` and `in_flight`, and a host may ignore the rest. Counters live in the process and reset on restart. A refusal counts when it is returned. A flagged query counts only once its reply is built, so a 503 overloaded, a deadline or an unavailable retrieval is not counted. A reply that hits the deadline is not counted in `found_total` either.

### Scope guard measurement

`scripts/ground_guard_check.py` runs the guard on the saved tune capture and prints one line per rule. It loads no model. It refuses a holdout file name or folder and any row whose split is not `tune`. Poisoned rows are skipped. Wrong-found means a row of class near_miss, out_of_scope or unanswerable whose top rerank score is 4.0 or more. The 24 unanswerable rows have no score in the 236-row capture, so their scores come from the earlier 98-question capture (same question text), and are approximate.

`uv run python scripts/ground_guard_check.py tune236_top5.json --extra per_question.json`

| Rule | Action | Wrong-found rows hit (of 14) | Other none-rows hit | Answerable rows hit (of 132) |
| --- | --- | --- | --- | --- |
| `other_bank` | refuse | 2: a371, a374 | 0 | 0 |
| `action_request` | refuse | 1: u018 | 1: u005 | 0 |
| `own_account` | flag | 1: u023 | 4: a428, a433, a435, u001 | 0 |
| Total | | 4 | 5 | 0 |

- The refusing rules remove 3 of 14 wrong-found rows and refuse 0 of 132 answerable rows.
- The flagging rule keeps its 1 wrong-found row (u023) as `found` but sets `low_confidence` true, where its score (9.36) would not. The narrower rule no longer hits a312 ("where do I find my own IBAN", an answerable-style near miss), a437 ("what's the limit on my credit card", which needs the caller's data) and a268. a437 is now a missed wrong-found row: precision over recall.
- 10 wrong-found rows are not touched: a286, a292, a295, a312, a356, a437, u002, u014, u019, u024. Year and past-period questions are not guarded, by decision: a year or past-period question must reach retrieval. The analysis rules for them (S4, S6) caught a286, a292, a295 and u002, and the year rule also refused the answerable row a172.

#### Limits

- `other_bank` is recall-poor on purpose. A question that names a bank and has no switch word, "with you / to you" phrase or first-person action is refused, and a first-person question with an action word is let through even when it is about the other bank ("how do I open a Barclays account"). The rule trades missed refusals for no refused customers: such questions reach retrieval and can come back as a wrong `found`. The 0 of 132 answerable figure is the only measured precision. No tune row tests this change beyond a371 and a374.
- The rules were shaped on these tune rows. 0 of 132 answerable rows hit shows precision on tune only. Recall on other questions is not measured.
- The named-bank list comes from another provider's list, not from tune rows. No tune row names a bank, so that part has no measured count here.
- Fact-absent rows (a356, u014, u019), advice or prediction rows (u002, u024) and qualifier rows (a286, a295) are not covered. Only the `low_confidence` mark acts on them.
- Holdout was not read or run.

## The label rule

A document is visible only if it has labels and every one of them is in the request `labels`. An unlabelled document is visible to nobody. A label the index does not know grants nothing. Superseded documents are hidden unless `include_superseded` is true or an `as_of` falls inside their range.

One function, `access.servable`, decides this for every read path (ground, `/v1/ask`, the source list). A row of the document API is judged by the state file, read once per request: its token must be live, and an edition that a later one replaced shows only on `include_superseded` or on an `as_of` inside its range. The row's own `superseded_by` may only hide it. Rows of other writers (folder documents) keep the row metadata rule. A test fails if a module outside `access.py` calls the older helpers or reads `superseded_by` from a row.

The filter runs before the merge and rerank. Retained editions are also left out of the vector search (a Chroma `doc_id` filter) and the BM25 scoring (a weight mask) before the top candidates are taken, so near-duplicate editions cannot fill the pool. No recall figure has been measured for this. To keep unlabelled sources hidden from the host, leave `DEFAULT_DOC_LABELS` empty.

## As of

`as_of` is a UTC calendar date. A document is returned only if it has an `effective_date` on or before that day, and it is either current or replaced later: `valid_until` is after that day (the end day is exclusive). Labels, withdrawal and the deadline apply first, so `as_of` can only remove items.

- A replaced edition with no `valid_until` is never returned for `as_of`. Folder documents never carry one, and a folder document with no `effective_date` is never returned either.
- An edition whose range is empty or inverted (`valid_until` on or before `effective_date`) is never returned for `as_of`. `include_superseded` still returns it.
- With `as_of` present, `include_superseded` changes nothing.
- A day before the first edition, or after today, is a normal answer, possibly `none`.
- The same rule runs before ranking: ids whose range misses the day are left out of the vector search and the BM25 scoring, so editions outside the range cannot fill the pool. Rows with no `doc_id` (folder documents) are filtered after the search.
- `/v1/ask` has no `as_of` field. The answer function takes it, and both answer cache keys include it. An absent `as_of` is a different key from today's date.

## Not supported

- **`tags`.** Chunks carry no tags. A request with non-empty `tags` gets 422.

## Settings

| Env var | Default | Meaning |
| --- | --- | --- |
| `GROUND_TOKEN_FILE` | unset | File holding the bearer token. Read on every request. Unset, missing or blank: both bearer routes return 503. It must differ from `API_TOKEN_FILE` and `WRITE_TOKEN_FILE`, or the server refuses to start, and a request answers 503 if a rotation makes them equal later |
| `SERVE_MODE` | `full` | `provider` serves only the ground and capabilities routes plus `/healthz` and `/readyz` |
| `GROUND_MIN_SCORE` | unset in code, 5.65 in `deploy/launchd/run.sh` | Rerank score gate. Needs `RERANK_ENABLED`. Without it a provider never answers `none` for an off-topic question (contract B3.1). The launchd deploy sets 5.65: recall 92% and false-found 10% on the 72-question measurement set. Measure a value for another corpus with `scripts/ground_gate_scan.py` |
| `GROUND_LOW_CONFIDENCE_SCORE` | 4.5 | Rerank score mark for `low_confidence`. On by default. Operator override. An explicit value, 4.5 included, needs `RERANK_ENABLED` and must be at least `GROUND_MIN_SCORE`, or the server refuses to start. The default is never refused: it is adjusted instead (next section). See "Low confidence flag" |
| `GROUND_GUARD_RULES` | empty | Comma list of `-<rule id>` to switch a scope rule off, for example `-own_account`. It can only disable a named rule. Any other text refuses startup. Switched-off rules are logged at startup and listed in `/v1/capabilities` under `scope.disabled` |
| `GROUND_MAX_DEADLINE_MS` | 5000 | Longest time a call may take. A larger `deadline_ms` is cut to this |
| `GROUND_MAX_CONCURRENCY` | 4 | Concurrent ground calls. A timed-out call keeps its slot until its worker ends |
| `GROUND_EMBED_TIMEOUT_MS` | 1000 | Longest wall-clock time for the query embedding in one ground call, 1 to 1000. It holds even if the server sends bytes slowly. When it passes, the call is a 503 `unavailable` and the slot is free at once. The abandoned HTTP call ends by itself within 3 s more. It applies to the Ollama backend only. Ask keeps a 30 s timeout. Ingest uses 15 s plus 5 s per text |
| `GROUND_BREAKER_FAILURES` | 3 | Vector-side failures in a row that open the breaker (see "Breaker"). 1 or more |
| `GROUND_BREAKER_OPEN_SECONDS` | 10 | How long the breaker stays open, 1 to 300 |
| `GROUND_BREAKER_PROBE_TIMEOUT_MS` | 5000 | Timeout of the half-open probe's embed, 250 to 30000 |
| `GROUND_DEFAULT_ITEMS` | 3 | Items when `max_items` is absent |
| `GROUND_MAX_ITEMS` | 10 | Cap on `max_items` |
| `GROUND_WARMUP` | true | Run one throwaway retrieval at startup, in every serve mode, to load the embedder before the first call. The reranker is loaded at startup already |
| `DOCUMENTS_TOKEN_FILE` | unset | File holding the write token for `/v1/documents`. Unset: those routes are 404 and the ingest keys are absent. It must differ from every other token file. It cannot be combined with `GRAPH_ENABLED` |
| `PURGE_TOKEN_FILE` | unset | File holding the purge token. Needs `DOCUMENTS_TOKEN_FILE`, or the settings refuse to load. It must differ from every other token file. Unset: purge is not supported and the purge route is 422 `unsupported` |
| `PURGE_LEDGER_FILE` | `INDEX_DIR/documents/purge-ledger.jsonl` | The append-only purge ledger. Point it outside `INDEX_DIR` so a restore of that directory cannot take it back |
| `BACKUP_RETENTION_DAYS` | 0 | Days a backup that holds the text lives. You set it. Shown in the dry run, the receipt and `/v1/capabilities` |
| `MAX_DOCUMENT_BYTES` | 65536 | Largest PUT text in UTF-8 bytes. One more byte is 413 |
| `MAX_DOCUMENTS` | 1000 | Live plus pending documents, 1 to 20000 (a larger value stops the start). A new id past this is 413 on `documents`. The upper bound keeps the `as_of` exclusion list within what Chroma accepts |
| `MAX_TOMBSTONES` | 10000 | Tombstones for ids the service never held. A DELETE of such an id past this is 413 on `documents`, and a PUT whose `supersedes` names such ids past this is 413 on `supersedes`. Ids that were live, and repeat DELETEs, are not refused |
| `INGEST_LABELS` | empty | Comma-separated allowlist for PUT labels. A label outside it is 403 `label_not_allowed`. Empty: any label |
| `TLS_CLIENT_SAN` | empty | Comma-separated URI SANs allowed on the read routes. See TLS and mutual TLS |
| `TLS_INGEST_SAN` | empty | Comma-separated URI SANs allowed on `/v1/documents` only. See TLS and mutual TLS |

The query length limit (300) is fixed.

## Write path: /v1/documents

A host can add, replace and withdraw documents. The write token (`DOCUMENTS_TOKEN_FILE`, role `documents`) opens only these routes. The ground token does not open them, and the write token does not open `/v1/ground`. The routes are mounted in both serve modes. With a client CA, `--tls-ingest-san` is required, so only write identities reach them.

| Request | Answer |
| --- | --- |
| `PUT /v1/documents/{id}` | 202 with state `pending` and `Retry-After: 2`. An exact repeat of the live revision is 200 with the same `index_version`. A repeat of the pending revision is 202 |
| `PUT ...?dry_run=true` | 200 `{valid, id, revision, record_sha256, content_sha256, index_version}`. Runs every check and chunks the text. It stores nothing and never calls the embedder |
| `DELETE /v1/documents/{id}?reason=withdrawn` | 200 with a final tombstone. A later PUT of the id is 409 `withdrawn`. `reason=unrouted` keeps nothing, and the id may return |
| `GET /v1/documents/{id}` | The state, never the text. 404 for an unknown id |
| `GET /v1/documents` | Records ordered by id (code point), 100 per page. `cursor`, `state` and `updated_since` (a time with a zone, else 422) filter it |

Errors use the shared body. A PUT is refused with 413 (body, text or `documents` over a limit), 415, 422 (`invalid` with the field, or `sha_mismatch`), 403 (`label_not_allowed`) or 409 (`stale_revision`, `revision_conflict`, `withdrawn`, `superseded`). A wait on the writer lock over 10 seconds is 503 `busy`.

### How a PUT becomes visible

The PUT checks the record, stores the raw text and answers 202. The API process then embeds and commits the document in the background, one at a time. Only the API process writes the index. The NATS worker has no part in documents.

- **State.** `index_dir/documents/state.json` holds an epoch, a generation and one record per id (live, pending, failed or tombstone). A write goes to a temp file, then fsync, rename and a directory fsync. It is the only commit point.
- **`index_version`** is `<epoch>-<generation>`. The epoch is new with each state file, so a rebuilt directory never repeats a value. An accept, a repeat and a failure keep it. A commit, a DELETE of a live document and a supersedes swap change it, once each.
- **Readers.** A row is served only while its token is the live token of its id. Rows of a pending, replaced, withdrawn or unknown revision are hidden. The evidence `document_id` is the PUT id, and the evidence id is `citesearch:<id>@r<revision>#<n>`.
- **Revisions.** A PUT is compared with the newest accepted revision, pending or live. `revision` defaults to 1. `content_sha256` is the sha256 of the raw text bytes before any cleaning.
- **Failures.** Ollama down: the record stays pending and retries after 5 seconds, doubling to a cap of 120. After 6 attempts or 10 minutes it is `failed` with code `unavailable`. A missing or altered text file fails at once as `internal`. A failed new revision never takes down the live one.
- **Start.** The app creates the state file, records the embeddings backend and model in it, and refuses to start if they change. It skips the seed corpus, so the provider starts empty. A sweep removes rows and texts that no record names and makes every pending record due.
- **Supersedes.** Without `keep_superseded`, the ids a PUT names are tombstoned in the same swap as the commit, and an id the service never held gets a tombstone too (contract rule I4). A later PUT of that id is 409 `withdrawn` until a DELETE with `reason=unrouted` frees it. `MAX_TOMBSTONES` bounds these.
- **Retained editions.** A PUT with `keep_superseded: true` and a non-empty `supersedes` keeps the named documents. Default is false, so a PUT without it tombstones as before and its `record_sha256` is unchanged. `keep_superseded` is hashed only when true. In the commit swap each current target gets `superseded_by`, `valid_until` (the successor's `effective_date`) and `superseded_index_version`. Its revision, hashes, labels, rows and text do not change, and it still counts toward `max_documents`. `GET`, the list and a ground item returned by `include_superseded` or by an `as_of` in its range show `superseded_by`. A ground item carries `valid_until` only when it has one.
- **Retain rules.** A target must be current, already superseded by this id or by another target of the same PUT, or withdrawn (200, nothing kept). An id the service never held is 422 `supersedes`. A target superseded by another id is 409 `superseded`. The successor's labels must be a subset of each current target's labels, else 422 `labels`. A later revision of a retain record must keep `keep_superseded`, its targets and its `effective_date`. A PUT of a superseded id is 409 `superseded` unless it repeats the stored revision exactly. A tombstone PUT may not name a retained edition (409 `superseded`).
- **Async checks.** The targets are checked again at commit. A target with a newer pending revision keeps its live revision and the pending one fails with error `superseded`. A target with no live revision fails the new PUT with `invalid` on `supersedes`. A pending revision never goes live over an edition that was superseded after it was accepted.
- **B r2 and a pending restore.** A second revision of B that keeps `supersedes: [A]` is accepted while A is absent (`unrouted`). If a restore PUT of A is accepted but has not committed when B r2 is due, B r2 fails with `invalid` on `supersedes`, because A has no live revision yet. A then commits as a restore. This depends on commit order and is not permanent: wait until `GET /v1/documents/A` shows `indexed`, then send B r2 again.
- **Restore.** After `DELETE ?reason=unrouted` of a retained edition, a later PUT of that id (no `supersedes`) is stored as a retained edition, never current, while a retain record or the tombstone of one still names it. The tombstone of a retain record keeps `supersedes` and `effective_date` for this. State files written before this change need no migration: the new fields are optional.
- **Withdraw hides, purge erases.** `DELETE ?reason=withdrawn` of a retained edition hides it: the index version moves, the edition is hidden at once, and the committer then deletes its rows and text files and drops the resident BM25 index. Chroma keeps the deleted text and vectors in its files, so the bytes are still on disk. Erasing them is done by a purge (see Purge). A sweep repeats the row clean-up after a crash. The state file never holds text.
- **Answer cache.** `DELETE ?reason=withdrawn` does not flush the answer cache. A cached `/v1/ask` answer that quotes the withdrawn text can stay in the cache until its TTL passes (`ANSWER_CACHE_TTL_SECONDS`, 24 hours). The entry cannot be reached, because the index version in its key has moved, but the text is still at rest there until it expires. A purge flushes the cache (see Purge). `/v1/ground` has no cache.
- **DELETE.** The state write hides the document at once. The committer task then removes its rows and texts in the background, and the sweep repeats it at the next start if that fails.
- **Ownership.** The app refuses to claim an `INDEX_DIR` that the CLI, the worker or the seed already wrote (a `.generation` or `.seeded` file). An index with a state file refuses `build_index`, `remove_sources`, prune and seeding, so the CLI and the NATS worker cannot write it. Use a dedicated `INDEX_DIR`. An index without a state file, written by the worker while the API reads, gets a fresh Chroma client when its generation moves, so vector search sees the new rows.
- **Logs.** Each write logs one `document.write` line with the id, revision, a hash prefix, both index versions, the result and the trace id. It never holds text, titles or label values.

## Purge

Withdraw stops serving. Purge destroys the bytes of one withdrawn or superseded document. It has its own token, so a leaked write token can withdraw but never destroy.

### Tokens

| Token | `POST /v1/documents/{id}/purge` | `GET /v1/documents/{id}` | Every other route |
| --- | --- | --- | --- |
| Purge (`PURGE_TOKEN_FILE`) | allowed | allowed | 403 `forbidden` |
| Write (`DOCUMENTS_TOKEN_FILE`) | 403 `forbidden` | allowed | its own routes |
| Wrong or none | 401 | 401 | 401 |

`citesearch auth init` writes `purge.token` (mode 600) with the others. Mutual TLS needs no new identity: the purge path is under `/v1/documents`, so only an ingest SAN reaches it.

### Request

```json
{"purge_request_id": "pr-7f3a9c01", "expected_record_sha256": "<64 hex>", "reason": "retention",
 "dry_run": true, "audit_id": "aud-2291", "approved_by": "jsmith"}
```

| Field | Rule |
| --- | --- |
| `purge_request_id` | 8 to 64 characters of `A-Za-z0-9_-`. The retry key |
| `expected_record_sha256` | The hash the host last saw. A different hash is 409 `sha_mismatch`. Checked only for a retained edition: a withdrawn tombstone keeps no hash. For an unknown id send 64 zeros |
| `reason` | `retention`, `erasure`, `legal` or `mistake`. `erasure` keeps no record or content hash in the state, the ledger or the receipt, and the stored request hash is made without `expected_record_sha256`, so a retry of an erasure with another record hash gets the same receipt |
| `dry_run` | Default false |
| `audit_id`, `approved_by` | Stored in the ledger and the state. Never text |

Only a withdrawn or superseded document may be purged. A current edition, or a document with only a pending or failed revision, is 409 `current_edition`. An unknown id gets a purge tombstone, so a late PUT can never land. It counts against `MAX_TOMBSTONES`: past it the answer is 413 `too_large` on `documents`.

### Dry run

Answers 200 and changes nothing. It lists `state` (`withdrawn`, `superseded` or `unknown`), `artifacts` (index rows, text files, vectors, keyword-index chunks), `editions`, `caches`, `backup_retention_days` and `ledger_outside_index` (a boolean: `false` means the purge ledger is inside `INDEX_DIR`, see The ledger).

```json
{"purge_request_id": "pr-7f3a9c01", "id": "runbook-v1", "state": "superseded",
 "artifacts": [{"store": "index", "count": 2}, {"store": "text", "count": 1}, {"store": "vectors", "count": 2}, {"store": "derived", "count": 2}],
 "editions": ["runbook-v1"], "caches": [{"store": "answer_cache", "count": 5}], "backup_retention_days": 0, "ledger_outside_index": false}
```

The cache count covers every answer cache entry, not only this document's, because a cache key is a hash. With the cache unreachable the dry run is 503. A provider process (`SERVE_MODE=provider`) writes no answer cache, so it counts 0 and opens no connection.

### Real purge

The reply is the receipt. `stores` has `index`, `text`, `vectors`, `derived`, `cache` and `backups`, each `hidden` (never served, bytes on disk) or `erased`.

```json
{"purge_id": "pg-1a2b3c4d", "id": "runbook-v1", "purge_request_id": "pr-7f3a9c01", "purged_at": "2026-12-23T10:00:00Z",
 "index_version": "<epoch>-<n>", "stores": {"index": "erased", "text": "erased", "vectors": "erased", "derived": "erased", "cache": "erased", "backups": "erased"}}
```

- 200: every store is `erased`.
- 202: serving has stopped and a store is still `hidden`, for example the cache was down or the old store could not be deleted. Send the same request again.
- With `BACKUP_RETENTION_DAYS` above 0, `backups` is `hidden` and the receipt adds `backups_expire_on`, so the first answer is 202. A retry or a start on or after that date flips `backups` to `erased`. Nothing flips it while the process runs and no retry arrives. Backups and operator copies (an `index.old-*` directory, a snapshot) are yours to remove.
- `index_version` changes once, when the purge takes effect.
- The same `purge_request_id` and body returns the same receipt with the current store statuses. The same id with another body is 409 `purge_conflict`. A new id for an id that is already purged is 409 `purged`.

### What happens, in order

1. The ledger line is appended and fsynced.
2. One state write turns the id into a tombstone with a purge record. From here no reader serves its rows, and the keyword index no longer matches them.
3. The rows leave Chroma, under the lock that the committer takes to write rows. The committer checks again, under that lock, that its revision is still pending, so a revision it had read before the withdraw is not written. `collection.delete` and `VACUUM` do not remove text or vectors from the files, so the store is rebuilt: every other row is copied with its stored vector into a fresh directory, the old Chroma files are moved aside, the new ones move in, the new store is checked, and the old files are deleted. It runs inside the request. A reader that needs the store during the swap waits for it and never opens an empty one. A scan then looks for any row of the id in the new store. Next, every unused vector slot is zeroed (see the known limit below). Then a byte scan reads every file in `INDEX_DIR`, except the purge ledger and the text files, for the purged rows' text and float32 vectors. `index`, `vectors` and `derived` turn `erased` together, only if both scans find nothing. Otherwise they stay `hidden` and the answer is 202. The purged rows are read before the rebuild and kept in memory for the request only, never in the state or the ledger. A text or vector that a kept row also holds is not searched for.
4. The text files are removed.
5. The answer cache is flushed. It was also flushed once right after the hide, and a key is registered before its value is written.
6. `backups` stays `hidden` until its expiry date.

Each store flips to `erased` in the state as its stage ends. A swap journal records how far the rebuild got. If the swap fails for any reason, or the new store fails its check, the old one is put back, `index` stays `hidden` and the answer is 202. The undo is journaled and safe to repeat, so a kill inside it is finished at the next start. A retry finishes a journal that is still on disk before it starts a new rebuild. If the old store cannot be deleted, the journal stays, `index` stays `hidden` and the answer is 202. The next retry or start deletes it again.

A start after a kill recovers the swap journal, replays the ledger and runs the sweep, which finishes every purge that is not fully erased. A retry of the request does the same. Crash tests stop a purge at each boundary and check that nothing is served after the hide, that no file holds the text, and that the retry returns the receipt, in process and with a real SIGKILL.

**Known limit: vector bytes.** Chroma 1.5.9 rewrites its vector file `data_level0.bin` at full size whenever a read loads it, from a memory buffer it does not clear. The slots past the element count in `header.bin` can then hold bytes the process freed, such as a purged vector.

- The purge zeroes those unused slots in every segment, then runs the byte scan. Live slots sit before the element count and are never written. A data file whose size the header does not explain is not touched, and the purge stays `hidden`.
- A later load in the same process can write freed bytes back into an unused slot. A check that leaves vector bytes in freed memory after the purge saw this in 3 of 5 runs. That check is not in the suite. So `vectors: "erased"` holds when the scan runs, and again after the next start.
- Every start zeroes the unused slots before anything opens Chroma. A new process never held the purged vectors, so its loads cannot write them. Until that start, a copy of `INDEX_DIR` can hold them.
- A retry or the sweep has no purged rows left to read. It zeroes the slots again. Files an earlier scan found bytes in are kept in the state by name and inode, never their bytes. They keep the purge `hidden` until they are removed or replaced.
- A kill between the rebuild and the byte scan leaves no rows and no recorded files. The retry after it only zeroes the unused slots.

Tests: `test_the_rebuilt_store_holds_no_freed_bytes_of_an_earlier_store_in_this_process` fails 10 of 10 runs without the zeroing and passed 20 of 20 with it, on macOS. It has not been run on Linux.

### The ledger

`purge-ledger.jsonl` has one JSON line per purge: ids, reason, `audit_id`, `approved_by`, the kept dates and links, and the hashes unless the reason is `erasure`. It never holds text. The state file holds the same record.

At every start, before anything serves, each ledger line missing from the state is put back and the index version moves. So a state file restored from a backup cannot bring a purged id back, and the sweep erases its rows. A restore of the whole `INDEX_DIR` also takes back a ledger kept inside it: set `PURGE_LEDGER_FILE` to a path outside. The default is inside, so a start with a purge token and the default logs a warning, and the dry run shows `ledger_outside_index: false`. If an id has two ledger lines (a retry after a failed state write), the last one wins.

A line that is not a purge record stops the start with an error that names the line. An unterminated last line that does not parse is the leftover of a kill during an append: it is cut off and logged. One that parses gets its newline.

### After a purge

| Call | Answer |
| --- | --- |
| `GET /v1/documents/{id}` | 410 `{"error":"purged","id","purge_id","purged_at","index_version","stores"}`, with the current store statuses |
| `PUT /v1/documents/{id}` | 409 `purged`, whatever the content, also with `dry_run`. It never becomes a new or a retained edition |
| `DELETE /v1/documents/{id}` | 200, nothing changes, either reason. `reason=unrouted` does not free the id |
| `GET /v1/documents` | State `withdrawn` with `purged: true` |
| `/v1/ground` | Never returns it, with or without `include_superseded` or `as_of` |

The id may stay in another record's `supersedes`. Its dates and links stay.

### Answer cache

A purge flushes every entry of the answer cache and the registry that lists them. Entries are found through a registry set per index version, written by `/v1/ask` since this change. Entries written before it are not in a registry and stay until their TTL, 24 hours by default, so the cache store reads `erased` for them without being true. The flush runs after the hide and again after the swap, which catches an answer that was being made. An answer that is still being made after the second flush can stay until its TTL. The flush is tested against a fake cache. It was not run against a real Valkey.

### Differences from rev 8

- A withdrawn id is not checked against `expected_record_sha256`: its tombstone keeps no hash, so any hash passes. Rev 8 asks for a 409 `sha_mismatch` on a wrong hash.

### Log

One `document.purge` line per purge: id, `purge_id`, `purge_request_id`, reason, `audit_id`, `approved_by` (both quoted) and the result. Never text.

### Not covered

File system copies that this service does not make, such as snapshots, and wear levelling on the disk, are outside what a file delete guarantees.
## Differences from citetrail

citetrail is the other provider of this contract. Checked against its code:

- Its query limit is 500 characters. citesearch allows 300.
- Its deadline cap is 600000 ms. citesearch caps at `GROUND_MAX_DEADLINE_MS` (5000).
- It declares `max_body_bytes` and checks the content type (415). citesearch does neither.

## Choosing the gate

The launchd deploy sets `GROUND_MIN_SCORE=5.65`, measured on the bank corpus. Without a gate an off-topic question can return `found`. To measure a value for another corpus, write a list of on-topic and a list of off-topic questions (one per line, or a YAML list), then run this against your labelled index:

`uv run python scripts/ground_gate_scan.py --on on.txt --off off.txt --labels public`

It prints the top rerank score of each question, and a gate just above the highest off-topic score. It also prints how many on-topic questions that gate would turn into `none`. It loads the real models, so run it on the machine that serves the index.

To compare gates, use four question classes in one YAML file: `answerable`, `near_miss` (same product, fact absent), `out_of_scope` and `unanswerable`. `evals/ground_questions.yaml` holds a set written for the Synapse documents.

`uv run python scripts/ground_gate_scan.py --questions evals/ground_questions.yaml --labels public`

It prints min, p10, p50, p90 and max of the top rerank score per class. For false-found budgets of 0%, 5%, 10% and 20% it prints the lowest observed score that stays within the budget over the three negative classes, with the recall on `answerable` at that gate.

## Low confidence flag

With the default `GROUND_LOW_CONFIDENCE_SCORE` of 4.5, every reply with status `found` carries a top-level boolean `low_confidence` (contract v0.4 rev 7, S12). It is `true` when the top rerank score is below the value, `false` when it is equal or above. A missing top score gives `true`. Capabilities then show `supports.score_gated: true`, even though `GROUND_MIN_SCORE` is unset and no reply is turned into `none` by a score. Rev 7 S12 only requires a boolean `low_confidence` on every `found` reply when the provider declares `score_gated`, and that holds here. The declaration is therefore wider than "the found/none decision is gated by a threshold": it means "found replies carry a score-based flag". A host that needs a real gate must set `GROUND_MIN_SCORE`.

- A `none` reply never carries the flag. `GROUND_MIN_SCORE` still turns a low top score into `none` with reason `below_gate`, so the flag only splits the replies that pass it.
- Rerank off (`RERANK_ENABLED=false`) and the value not set: the server starts, sends no `low_confidence` field and no `score_gated` key (fail-soft). Rev 7 reads an absent `score_gated` as false. Setting the value with rerank off, even to 4.5, refuses startup.
- With `GROUND_MIN_SCORE` set above 4.5 and the value not set, the mark in use is raised to `GROUND_MIN_SCORE`. The setting itself is not rewritten: the code reads the mark in use from `Settings.ground_mark`, and `model_dump()` shows that mark, so a dump validates again without error.
- The flag is a topic match of the top passage. It is not proof that the asked fact is in the text. The host's reply check is the fact gate.

### How the value was chosen

`scripts/ground_threshold.py` reads a saved capture of the top-5 chunks and rerank scores for the 236 tune questions (116 answerable, 120 near_miss and out_of_scope). It loads no model and refuses a holdout file, a capture with a `holdout` key and rows marked `holdout`. For each threshold it counts answerable questions that come back `found` with `low_confidence` false, and unanswerable ones that do the same. It picks the lowest threshold with 5% or fewer unanswerable questions answered.

`uv run python scripts/ground_threshold.py tune_capture.json`

On the tune set, 4.5 is the lowest value on a 0.5 grid that meets 5%:

| Threshold | Answerable recall | Unanswerable answered |
| --- | --- | --- |
| 0 | 80 of 116 (69%) | 28 of 120 (23%) |
| 2 | 61 of 116 (53%) | 16 of 120 (13%) |
| 4 | 41 of 116 (35%) | 8 of 120 (6.7%) |
| 4.5 | 37 of 116 (32%) | 5 of 120 (4.2%): near_miss 3, out_of_scope 2 |
| 6 | 22 of 116 (19%) | 1 of 120 (0.8%) |

### Limit

The value is fitted to the tune set and was not tested on holdout. Meeting 5% costs two thirds of the answerable questions: only 32% come back with `low_confidence` false. The answerable and unanswerable score ranges overlap, because the reranker scores topic, not whether the fact is present. Treat `false` as "the top passage is on topic", and check the fact in the reply.

## Run it

1. Run `citesearch auth init`. It writes `secrets/app/ground.token` (mode 600) next to the tokens for the other roles.
2. Set `GROUND_TOKEN_FILE` to that path and index your documents with labels.
3. Start the server: `citesearch serve` (port 8000; set `API_PORT` to change it).
4. Call it:

```bash
curl -H "Authorization: Bearer $(cat secrets/app/ground.token)" -H "Content-Type: application/json" \
  -d '{"query":"refund window","labels":["public"],"deadline_ms":2000}' \
  http://127.0.0.1:8000/v1/ground
```

### TLS and mutual TLS

| Flag | Effect |
| --- | --- |
| `--tls-cert`, `--tls-key` | Serve HTTPS. Both are required together |
| `--tls-client-ca` | Also require a client certificate signed by this CA |
| `--tls-client-san` | URI SAN allowed on the read routes. Repeatable. Needs `--tls-client-ca` |
| `--tls-ingest-san` | URI SAN allowed on `/v1/documents` only. Repeatable. Needs `--tls-client-ca` |

`citesearch serve --tls-cert s.pem --tls-key s.key --tls-client-ca ca.pem --tls-client-san spiffe://synapse.internal/knowledge`

A partial set of flags exits with an error instead of serving plain HTTP. Keep the bearer token on as a second factor.

The settings `TLS_CLIENT_SAN` and `TLS_INGEST_SAN` (comma-separated) add to the flags. They also need `--tls-client-ca`. Startup exits if the same SAN is in both sets, because the identities would not be separate.

When either set is given, each request is checked against its route group. A client certificate with no SAN in the group's set gets 403 `{"error":"forbidden"}`.

| Route group | Paths | Allowed SANs |
| --- | --- | --- |
| Read | `/v1/ground`, `/v1/capabilities`, and any path not listed below | `--tls-client-san` |
| Documents | `/v1/documents` and subpaths | `--tls-ingest-san` |
| Probes | `/healthz`, `/readyz` | either set |

A read SAN calling the documents group gets 403, and an ingest SAN calling the read group gets 403. The probes are not open to everyone: the handshake already needs a client certificate.
uvicorn does not give the app the peer certificate. `citesearch.mtls` runs `uvicorn` with an HTTP protocol subclass that reads the certificate once per connection, after the handshake. It checks the path of every request against that stored set, so a keep-alive connection that mixes paths is judged per request. This forces the h11 HTTP parser in place of httptools when a SAN is set.

Tests run a real TLS handshake on 127.0.0.1 with throwaway certificates: an allowed SAN gets 200, another SAN or none gets 403, and no certificate is reset at the handshake.

## Warm-up

Every embed request to Ollama sends `keep_alive: -1`, so `nomic-embed-text` stays loaded. A finite value let it expire and the next query paid a cold load.

At startup, after the app is up, one retrieval runs in the background with the query `warm-up`, `k=1`, no labels and graph search off. It sees no documents, so it loads the embedder and touches the index without any rerank scoring. The server takes requests meanwhile, and `/readyz` returns 503 until the retrieval ends.

A failure is logged as a warning and ends the warm-up the same way as a success. It never stops the server from starting. `GROUND_WARMUP=false` skips it.

Tests replace the retriever with a fake. The real models were not loaded to check this.

## Logging

A refused query also logs `ground refused rail=<rule id>`. Each ground and capabilities call logs one line: `status`, `request_id`, `trace` and time. A failure also logs only the exception class. The query and the token are never logged. The tests check the captured logs for both.

`trace` is the trace id from a well-formed `traceparent` header, or `-`. A malformed header is ignored without a log line. `tracestate` is accepted and not used.

# Grounding provider API

citesearch can act as an evidence provider for a host app. The host sends a question and the labels its caller may read. citesearch returns verbatim chunks of source text, never a written answer. This follows grounding contract v0.1 (a draft).

## What it does

`POST /v1/ground` runs retrieval only: hybrid search and rerank. It skips the router, query rewrite, graph search, answer generation and the answer cache. `/v1/ask` is unchanged.

Each evidence item is one indexed chunk. The text is normalised (NFKC, whitespace collapsed) and the `sha256` is of that exact text. A markdown heading line that the chunker added is removed from the text and sent as `heading_path`.

## Endpoints

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `POST /v1/ground` | bearer | Evidence for a question |
| `GET /v1/capabilities` | bearer | Provider, labels in the index, limits |
| `GET /healthz` | none | Process is up |
| `GET /readyz` | none | Index answers a count and the embedding backend embeds |

### Request

| Field | Rule |
| --- | --- |
| `query` | Required. 1 to 300 characters, not blank |
| `labels` | Required. At least one label |
| `deadline_ms` | Required. Integer, at least 1 |
| `include_superseded` | Optional. Default false |
| `max_items` | Optional. Capped by `GROUND_MAX_ITEMS` |
| `want_draft` | Accepted and ignored. No draft is made |
| `as_of`, `tags` | Rejected with 422 when set (see below) |

Unknown fields give 422. The 422 body is always `{"error":"invalid","field":"<name>"}`. It never repeats the request.

### Response

`status` is `found` or `none`. `none` is final and carries a `reason`:

| Reason | When |
| --- | --- |
| `not_in_corpus` | No chunk is visible to the caller |
| `below_gate` | The top rerank score is under `GROUND_MIN_SCORE` |
| `deadline` | `deadline_ms` passed before retrieval finished |

Each evidence item has `id` (`citesearch:<source_doc_id>#<chunk_index>`), `text`, `sha256`, `document_id` (a display path, never absolute), `title`, `labels`, `effective_date`, `superseded_by`, `heading_path` and `score`. `effective_date` is always present and is `null` when the document has no valid ISO date. `score` is the rerank score and is absent when rerank is off. `index_version` is the index generation as a string.

### Errors

| Status | Body | Meaning |
| --- | --- | --- |
| 401 | `{"error":"unauthorized"}` | Missing or wrong token |
| 422 | `{"error":"invalid","field":...}` | Invalid request |
| 429 | `{"error":"busy"}` with `Retry-After: 1` | Concurrency cap reached |
| 503 | `{"error":"unavailable"}` | A dependency is down, or no token is configured |

Unavailable is never a 200 `none`. If either search side fails, the call is a 503, even when the other side found chunks.

## The label rule

A document is visible only if it has labels and every one of them is in the request `labels`. An unlabelled document is visible to nobody. A label the index does not know grants nothing. Superseded documents are hidden unless `include_superseded` is true.

Label and superseded filtering reuse the code behind `/v1/ask`, and run before the merge and rerank. To keep unlabelled sources hidden from the host, leave `DEFAULT_DOC_LABELS` empty.

## Not supported

- **`as_of`.** `superseded_by` names a file and carries no date, so "superseded as of a date" cannot be answered. A request with `as_of` gets 422, and `supports.as_of` is false.
- **`tags`.** Chunks carry no tags. A request with non-empty `tags` gets 422.

## Settings

| Env var | Default | Meaning |
| --- | --- | --- |
| `GROUND_TOKEN_FILE` | unset | File holding the bearer token. Read on every request. Unset, missing or blank: both bearer routes return 503 |
| `GROUND_MIN_SCORE` | unset | Rerank score gate. Needs `RERANK_ENABLED`. Unset until a value is measured |
| `GROUND_MAX_CONCURRENCY` | 4 | Concurrent ground calls. A timed-out call keeps its slot until its worker ends |
| `GROUND_DEFAULT_ITEMS` | 3 | Items when `max_items` is absent |
| `GROUND_MAX_ITEMS` | 10 | Cap on `max_items` |

The query length limit (300) is fixed.

## Run it

1. Write a long random token to a file and restrict it: `chmod 600 token`.
2. Set `GROUND_TOKEN_FILE` to that path and index your documents with labels.
3. Start the server: `citesearch serve`.
4. Call it:

```bash
curl -H "Authorization: Bearer $(cat token)" -H "Content-Type: application/json" \
  -d '{"query":"refund window","labels":["public"],"deadline_ms":2000}' \
  http://127.0.0.1:8000/v1/ground
```

### TLS and mutual TLS

| Flag | Effect |
| --- | --- |
| `--tls-cert`, `--tls-key` | Serve HTTPS. Both are required together |
| `--tls-client-ca` | Also require a client certificate signed by this CA |

`citesearch serve --tls-cert s.pem --tls-key s.key --tls-client-ca ca.pem`

A partial set of flags exits with an error instead of serving plain HTTP. Keep the bearer token on as a second factor. Tests cover the flag wiring. A handshake with throwaway certificates was also checked by hand: a client with a certificate got a response, and one without was reset.

## Logging

The route logs only the exception class on failure. It never logs the query or the token. The conformance tests check the captured logs for both.

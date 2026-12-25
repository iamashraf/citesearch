# citesearch as a grounding provider

citesearch finds passages in a document set and returns them as quotable evidence. The only model call on the question path is the query embedding. The host writes its own answer from the evidence.

## How a question is answered

The provider embeds the question, searches by meaning and by keyword, reranks, and applies a score gate.

```mermaid
flowchart LR
  Q[Question] --> E[Embed with nomic-embed-text]
  E --> D[Dense search]
  Q --> B[Keyword search]
  D --> M[Merge]
  B --> M
  M --> R[Cross-encoder rerank]
  R --> G{Top score at or above gate?}
  G -- yes --> F[found plus evidence]
  G -- no --> N[none, below_gate]
```

## The /v1/ground contract

The provider speaks contract 0.6. A host feature-detects the additive fields in `GET /v1/capabilities`.

| Reply | Meaning |
| --- | --- |
| `found` | Evidence passages with document ids and text |
| `none` | A reason, such as `below_gate` or `refused` |

`supports` reports `as_of`, `include_superseded`, `score_gated`, `ingest`, `ingest_async` and `supersedes_mode: retain`. `tags`, `draft` and `evidence_budget` are false. [GROUND.md](../dev-docs/GROUND.md) lists every field.

## The score gate

`GROUND_MIN_SCORE` is a floor on the top rerank score. Below it the provider answers `none`. Without it an off-topic question can return `found`, which the contract forbids.

The deploy sets 5.65. A sweep on 26 answerable and 72 unanswerable questions gave:

| Gate | Recall on answerable | False-found on unanswerable |
| --- | --- | --- |
| 5.65 | 92 percent (24 of 26) | 10 percent (7 of 72) |
| 7.0 | 73 percent (19 of 26) | 7 percent (5 of 72) |

A higher gate costs recall and removes few false answers, because near-miss questions score as high as real ones.

## Measured results

A separate test harness ran 236 questions on the same 34 documents, read only.

| | citesearch | citemind | citetrail |
| --- | --- | --- | --- |
| False answers of 120 unanswerable | 2 | 33 | 8 to 11 |
| Correct of 116 answerable | 25 | 83 | 92 to 95 |
| Latency p50 / p95 / max | 59 / 70 / 228 ms | 12 / 19 / 23 ms | not compared |

The citetrail figures are a range over several runs. The other two are one run each.

citesearch is strict. At gate 5.65 it declines 90 of the 116 answerable questions, or 78 percent. That is far below the 92 percent recall in the sweep, which used a much smaller set.

## Past periods

A past-period question gets `none` unless the request sends `as_of` or `include_superseded`. The harness sends neither, so citesearch scored 0 of 9, all declined. citemind got 1 and citetrail 8.

```json
{"query": "What were the card fees abroad in 2025?", "labels": ["public"], "as_of": "2025-06-01"}
```

## Contract conformance

| Run | Suite | Pass | Fail | Skip |
| --- | --- | --- | --- | --- |
| Live, read only | v0.3 | 16 | 0 | 59 |
| Live, read only | v0.4 | 4 | 0 | 62 |
| Live, read only | v0.5 | 1 | 0 | 12 |
| Live, read only | v0.6 | 1 | 0 | 9 |

The live target is not a scratch instance and has no ingest identity, so every case that writes a document skips. A few others need a log file, a third identity, an operator switch or a restart. Cases for the unadvertised `evidence_budget` skip too.

The write cases ran on a scratch instance. E-31, E-37 and E-72 pass there. E-30 skips because it depends on timing. E-37 passes because the contract sets no commit order and the case accepts both outcomes.

## Latency and stability

The query embed has a 1000 ms cap. A cold model load took 286 ms in a test, so the old 250 ms cap made the first call after an eviction a 503. Three embed failures in a row open the breaker for 10 seconds.

Every embed request sends `keep_alive: -1`. A finite value let `nomic-embed-text` expire, and the next question paid a cold load.

## Limits

- No language model judges a near-miss. Only the score gate does.
- At 5.65 most answerable questions decline.
- Ollama must run with `nomic-embed-text` loaded. Without it every ground call is a 503.

## Run it

```bash
SERVE_MODE=provider GROUND_MIN_SCORE=5.65 GROUND_TOKEN_FILE=ground.token \
  citesearch serve --tls-cert server.crt --tls-key server.key --tls-client-ca ca.crt \
  --tls-client-san spiffe://example/read
```

`GROUND_TOKEN_FILE` holds the read token. `DOCUMENTS_TOKEN_FILE` and `--tls-ingest-san` turn on the write routes. [GROUND.md](../dev-docs/GROUND.md) lists the settings.

## Deploy it

A native macOS launchd job runs one pinned release. To update, add a release directory, repoint `current` and kickstart once. To roll back, repoint at the old release. Steps: [deploy/launchd/README.md](../deploy/launchd/README.md).

## Load documents

Send each document with `PUT /v1/documents/{id}` under the ingest identity. The id is the file name without its extension. Declare any text you cut, such as a link footer.

To check the load, list the documents and compare each `content_sha256` with the SHA-256 of the text you sent. All 34 matched. `index_version` changes when the index changes.

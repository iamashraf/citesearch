# Architecture

How a query moves through the system, and the concepts behind each stage.
For scope (what is built and what is not) see [CLAUDE.md](../CLAUDE.md). For
setup and usage see [USAGE.md](../USAGE.md).

## Diagram

```mermaid
flowchart TD
    subgraph Ingest["Ingest & Index (offline)"]
        SRC[PDF / docx / markdown / URL] --> ING[ingest: security-gated load]
        ING --> CHUNK[chunk: 512 chars / 50 overlap]
        CHUNK --> VEC[(Vector store<br/>Chroma, per embeddings backend)]
        CHUNK --> BM[(BM25 index)]
        CHUNK -. "if graph_enabled" .-> EXTRACT[Triplet extraction, LLM]
        EXTRACT --> RESOLVE[Entity resolution<br/>embedding-similarity clustering]
        RESOLVE --> GWRITE[(Neo4j graph write)]
        GWRITE --> LEIDEN[Community detection<br/>Neo4j GDS Leiden]
        LEIDEN --> CSUM[Community summarization, LLM]
        CSUM --> GSTORE[(Community summaries)]
    end

    subgraph Query["Query (online)"]
        Q[User query] --> CACHE{Answer cached?}
        CACHE -- hit --> ANS[Answer + citations]
        CACHE -- miss --> ROUTE{"Smalltalk rules match?"}
        ROUTE -- yes --> CHITCHAT["Chitchat reply<br/>no retrieval"]
        ROUTE -- no --> ANALYZE{"query_rewrite_enabled?<br/>analyze intent, LLM"}
        ANALYZE -- disabled --> RESOLVED["Resolved query"]
        ANALYZE -- doc --> RESOLVED
        ANALYZE -- "call failed" --> RESOLVED
        ANALYZE -- chitchat --> CHITCHAT
        ANALYZE -- meta --> METAREPLY["Meta reply<br/>indexed sources, deterministic"]
        ANALYZE -- off_topic --> OFFTOPIC["Fixed refusal<br/>no retrieval"]
        RESOLVED --> CLASSIFY{"graph_enabled?<br/>classify local/global, LLM"}
        CLASSIFY -- "global" --> GLOBAL[Global search:<br/>map-score community summaries]
        GLOBAL -- found --> CTX
        GLOBAL -- "none / degraded" --> VSEARCH
        CLASSIFY -- "local / disabled" --> VSEARCH[Vector search]
        CLASSIFY -- "local" --> LOCAL[Local search:<br/>graph traversal from named entities]
        RESOLVED --> BSEARCH[BM25 search]
        VSEARCH --> MERGE[Hybrid merge<br/>alpha-weighted blend]
        BSEARCH --> MERGE
        LOCAL -. "merged into pool" .-> MERGE
        MERGE --> RERANK[Cross-encoder rerank<br/>optional]
        RERANK --> CTX[Top-k chunks -> numbered context]
        CTX --> GEN[Generator LLM]
        GEN --> GUARD{Citation guardrail}
        GUARD -- fails twice --> REFUSE[Refusal after one retry]
        GUARD -- passes --> ANS
        ANS --> CACHESET[(Cache result)]
        REFUSE --> CACHESET
    end

    VEC --> VSEARCH
    BM --> BSEARCH
    GSTORE --> GLOBAL
    GWRITE --> LOCAL

    subgraph Evaluate["Evaluate (offline)"]
        GOLD[Golden questions] --> Query
        ANS --> JUDGE[LLM-as-judge<br/>accuracy/relevance/completeness]
    end
```

The diagram shows the ingest and query *logic*, not process topology.
`/v1/ingest` and `/v1/index` validate the source synchronously, so a bad
request still gets an immediate 400 or 404. They then enqueue a job on NATS
JetStream and return `202`. The `dispatch`/`build_index` work in the Ingest
subgraph runs in a separate `worker` process, not the request handler.

For the full runtime topology (API, worker, NATS, Chroma, Valkey, Neo4j,
Ollama, and the trust boundary around them), see the interactive diagram:
[runtime-architecture.html](../docs/runtime-architecture.html). For the checks
the system runs and how each one fails, see [GUARDRAILS.md](GUARDRAILS.md).

## Graph RAG behavior

Graph RAG (triplet extraction, entity resolution, community
detection and summarization, local and global search) is gated behind
`graph_enabled` (default `False`). At query time, a Neo4j or LLM failure
degrades to the plain hybrid path above. So does a global search where no
community scores above 0 or every scoring call fails. At ingest time, the
build status (`ok`, `skipped` or `failed: <ExceptionClass>`) appears as
`graph` in the job result. A graph failure never fails the vector index job.

Graph indexing is incremental. `build_index` tells `build_graph` which
sources were new, replaced, or re-ingested with no chunks. The graph drops
those sources' facts: their `chunk_refs` on entities and `RELATED_TO` edges,
and any entity or edge left with none. It then processes every chunk of those
sources, and unchanged chunk text reuses its cached extraction.
It resolves new entity names against the existing entity names, and existing
names win as canonical. Community detection and summaries then re-run over
the whole graph. An unchanged re-ingest does no extraction.

The graph is wiped and rebuilt from all chunks in three cases:

- The graph is empty.
- Old edges have no `chunk_refs`. The first ingest after upgrading re-tags
  them.
- The incremental update fails before it writes.

`citesearch index --rebuild-graph` (or `build_index(...,
full_graph_rebuild=True)`) forces this rebuild. The API does not. Limits:

- Chunks whose extraction failed earlier are not retried on an unchanged re-ingest.
- Incremental and full rebuild can resolve entities slightly differently (first-seen cluster rule).
- Every changed ingest still embeds all existing entity names and re-runs Leiden over the whole graph.

Removing a source deletes its chunks, bumps the index generation once, and
drops its graph facts. A graph error does not fail the removal. Community
detection does not re-run. The file watcher sends a `remove` job for each
deleted file, so deploy the worker before the watcher. A full index also
prunes `docs_dir` sources whose files no longer exist. The API process
rebuilds its BM25 index from Chroma on the first query after an index change.

Two Valkey caches cut repeat LLM calls. Extracted triplets are cached per
chunk, keyed on chunk text, extraction prompt, and model, with a 30 day TTL.
Unparseable or failed extractions are not cached. Community summaries are
cached keyed on the sorted member names, prompt, and model. Leiden community
ids are unstable, so a summary is reused only when membership is identical. If
Valkey is down, extraction and summarization run as before.

## Access control and display paths

Each chunk carries labels. Retrieval shows a chunk only to a caller who
holds all of them.

- **Labels.** A `.md` or `.txt` file can start with YAML frontmatter. Its
  `audience` and `labels` values become the chunk's labels (stored as
  `labels`, joined by `|`). `effective_date` and `superseded_by` are stored
  as metadata. The frontmatter is stripped from the indexed text.
- **Fail closed.** A chunk with no labels is visible to nobody. This covers
  files with no frontmatter, PDFs, URLs, and malformed frontmatter. Set
  `DEFAULT_DOC_LABELS` (comma separated, for example `public`) to label
  sources that have none. Malformed frontmatter never takes the default.
- **Caller labels.** `POST /v1/ask` takes `labels`. The CLI takes `--labels`.
  The default is `public`. The older `audience` field maps `public` to
  `{public}` and `verified` to `{public, verified}`. Any other value maps to
  no labels.
- **Superseded.** A chunk with a non-empty `superseded_by` is hidden unless
  the caller sets `include_superseded`.
- **Where it runs.** The filter runs on the vector and BM25 candidates
  before the hybrid merge and rerank. Each side searches 3 times the pool
  size first, so hidden chunks cannot starve the result. Local graph results
  are filtered the same way. Global graph search is skipped, because
  community summaries carry no labels.
- **Cache key.** Both answer cache keys include the sorted caller labels and
  `include_superseded`. A cached answer is never served to a caller with
  different access.
- **Meta replies.** The "what documents do you have" reply lists only
  sources with a chunk the caller can see.
- **Display paths.** Citations, the prompt context, and meta replies show
  URLs unchanged. Local files show relative to the docs dir, or else the bare
  file name. Stored `source` and `source_doc_id` keep the full path.
- **Content hash.** Labels, `effective_date`, and `superseded_by` are part of
  the per-source content hash, so editing them re-indexes the source.

## Grounding provider API

`POST /v1/ground` returns retrieved chunks as verbatim, hashed, labelled
evidence for a host app. It calls `retrieve()` directly, so it skips the
router, query rewrite, graph search, generation and the answer cache. It
uses the same label and superseded filtering as `/v1/ask`. It is guarded by
a bearer token and a concurrency cap, honours a per-call deadline, and
can be served over mutual TLS. Details are in [GROUND.md](GROUND.md).

## HTTP layers

Each group of routes is its own router. `app.py` builds the app and mounts them.
`api.py` holds only `app = create_app()`, the target `uvicorn` loads.

| Module | Routes | Token role |
|---|---|---|
| `routes/health.py` | `/healthz`, `/readyz` in every mode; `/health`, `/ready` in full mode only | none |
| `routes/ground.py` | `/v1/ground`, `/v1/capabilities` | `ground` |
| `routes/ask.py` | `/v1/ask`, `/v1/evaluate` | `api` |
| `routes/ingest.py` | `/v1/ingest`, `/v1/index` | `write` |
| `routes/ingest.py` | `/v1/jobs`, `/v1/jobs/{id}` | `api` |

Dependencies point one way: routes call services, and services call the
infrastructure (index, queue, Valkey, LLM clients). Services never import
FastAPI. `ground_service.py` holds the grounding logic, and `enqueue.py` records
and publishes a job.

Routers do not reach for module globals. They receive their collaborators
through `Depends` providers in `deps.py`: settings, retriever, answerer,
evaluator, job store, publisher and source validator. A test overrides a
provider instead of patching a module.

`security.py` is the one auth mechanism. A `Role` names a credential, and
`require(role)` is the dependency that checks it. The token file named by
`<role>_token_file` is read on every request. A missing or wrong token is 401. A
role with no usable token is 503. A token never opens another role. At startup
`assert_distinct_tokens` refuses to run if two roles hold the same secret, and
`require` checks the same on every request, because tokens rotate live. A
role that is unusable (missing, blank, a directory, unreadable, or equal to
another role's token) is logged once with its state and the exception class,
never the path or the token.
The ask, evaluate and ingest routes parse their JSON body in a dependency
(`json_body` in `deps.py`), after the role check, so a request with no valid
token is 401 even when its body is not JSON. FastAPI cannot see that body, so
`body_docs` in `deps.py` writes the request body into each route's OpenAPI entry
from the same Pydantic model. `error_responses` in `errors_http.py` lists each
route's error statuses in OpenAPI with the shared `ErrorBody` model.
`errors_http.py` builds the one error body every route returns, `{error, field?,
retry_after_ms?, request_id?}`. `error` is a fixed code. `app.py` maps the domain
exceptions (path, URL and file-type refusals, the job store, the
model) to codes and logs one warning for each, with the exception class, the
route template and the request id. The ingest route alone maps a missing file to
`not_found`; anywhere else it is an `internal` error. `errors_http.py` turns validation failures into `invalid` with the first
failing field and no submitted values, and `app.py` answers any other exception with `internal`. The web proxy in
`web/lib/errors.ts` is the one place a code becomes a message for the user.

`SERVE_MODE=provider` mounts only the ground router and the two probes
(`/healthz`, `/readyz`), and turns off `/docs` and `/openapi.json`. The default,
`full`, mounts every router.

## CLI and API

Both the CLI (`ingest`/`index`/`ask`/`evaluate`/`serve`/`worker`) and the
HTTP API (`/v1/...`) drive this same pipeline. No logic is duplicated between
them. There is one binary, not three. The `app` and `worker` containers in
`docker-compose.yml` are the same CLI image, started with `serve` and `worker`
respectively. `ingest`, `index`, `ask`, and `evaluate` are the CLI's own
direct, synchronous subcommands. They call the pipeline without going through
the API or the queue.

## Token usage

A token is the unit a model reads and writes. Each routing, query
classification and answer generation call records its counts on its trace span
and adds them to counters (`metrics.record_token_usage`). Each retry of an
answer is a separate span.

| Span attribute (`gen_ai.usage.*`) | Meaning |
|---|---|
| `input_tokens` | All input, including cached tokens |
| `output_tokens` | Tokens the model wrote |
| `cache_read.input_tokens` | Input read from the prompt cache |
| `cache_write.input_tokens` | Input written to the prompt cache |

The prompt cache is Anthropic's store of a repeated prompt prefix. Anthropic
reports its `input_tokens` without cached tokens, so the recorded total adds
both cache counts back. This follows the OpenTelemetry GenAI convention.

```text
uncached input  = input - cache read - cache write
cache hit ratio = cache read / input
```

Treat a missing cache count as 0. The cache counts are absent when:

- The count is zero.
- The provider is not Anthropic. The OpenAI and Ollama clients read no cache counts.
- The call has no system prompt (query classification). Only the system prompt is marked for caching.
- The system prompt is below the model's minimum cacheable length (512 tokens for
  `claude-haiku-5-5` and `claude-sonnet-5-5`). The router's prompt is close to
  it and the others are far below.

Totals can undercount. Graph extraction, community summaries and the evaluation
judge record no tokens. Neither does a structured answer that fails to parse.

## Concepts used

- **Vector search.** Embeds chunks and the query into the same space and
  retrieves by similarity. It catches paraphrases and semantic matches.
- **BM25.** Classic sparse keyword scoring (the `bm25s` library, Lucene-style
  IDF). It catches exact terms and acronyms that vector search can miss.
- **Hybrid fusion.** Min-max normalization scales both sides' scores, then
  the pipeline blends them as `alpha * vector + (1 - alpha) * bm25`. A chunk
  found by only one side still competes, because the missing side scores 0.
  Nothing is dropped outright. Each side returns only its top
  `candidate_pool_size` hits, so min-max normalization sees only those, and
  any other chunk scores 0 on that side.
- **Intent routing.** A free rules check catches bare greetings, thanks, and
  goodbyes before anything else runs. Everything else goes through one LLM
  call that classifies the query as doc, chitchat, meta, or off_topic. For doc, the call
  also rewrites the query into a standalone search query using conversation
  history. Routing decides what *kind* of input the query is, not whether the
  documents can answer it. An off-topic question is still routed as doc. The
  call returns three fields: intent, standalone query, and search query.
  Only hybrid retrieval uses the search query. The generator gets the user's
  original wording next to the resolved question. If the source listing fails
  for a meta question, the reply falls back to the resolved queries.
- **Idempotent ingestion.** Each source gets a content hash over its page
  contents (length-separated), chunk size, chunk overlap, content format, and
  the embedding model. The pipeline skips an indexed source with the same
  hash.
- **Chunk-level updates.** A chunk's id is `source_doc_id:chunk_hash`, where
  the chunk hash covers the embedding model and the chunk text. For a changed
  source, only chunks with new ids are embedded. Kept chunks get a metadata
  update, and missing ones are deleted, in that order. Identical chunks within
  a source are stored once. A source indexed with the older id format is
  re-embedded in full the first time it changes, or on its next ingest if it
  holds identical chunks. A failed run can leave old and
  new chunks together until the next run cleans up. Two concurrent runs on one
  source can drop a chunk until the next ingest.
- **Cross-encoder reranking.** A separate, more expensive model scores
  (query, chunk) pairs jointly and re-sorts the merged candidate pool before
  the pipeline truncates to the final k.
- **Citation-grounded generation.** The generator must cite `[n]` markers
  tied to the retrieved chunks. A deterministic guardrail (not an LLM)
  rejects missing or out-of-range citations, retries once, then refuses. It
  does not check that a cited chunk supports the claim. The prompt also fences
  the chunks in `<documents>` tags, escapes any such tag inside a chunk, and
  tells the model the content is data. That lowers the chance that the model
  follows a document's text as an instruction. It is not a guarantee.
- **LLM-as-judge evaluation.** A separately configured model scores answers
  against a golden question set, so you can compare retrieval and config
  changes on the same questions.
- **Pluggable backends.** Generator, judge, and embeddings are each a
  `Protocol` and factory pair (`llm.py`, `embeddings.py`). Swapping providers
  is a config change, not a code change.
- **Caching.** An exact-match answer cache (Valkey) has two tiers. Tier 1 (in
  `answer()`) is keyed on the query, the trimmed history, `history_max_turns`,
  the analyze prompt, and every setting that affects the answer. That includes
  the index generation, a counter bumped on every ingest write. Tier 2 (on the
  doc path) is keyed on the resolved standalone query, plus the user's raw
  wording when it differs. The generation is a local `.generation` file in the
  index directory, written atomically. It bumps after any change to the store
  (insert, replace, pure delete, or a failed run that already changed it) and
  not on an unchanged re-ingest. App and worker share it through the `./data`
  mount, so replicas must share that mount. A re-ingest invalidates stale
  entries automatically, even one that replaces a source with the same chunk
  count. The cache skips chitchat and meta answers, and any result built from
  a degraded retrieval (one side failed).
- **Graph RAG (local/global search).** At ingest time, an LLM extracts
  (subject, relation, object) triplets per chunk. The pipeline resolves them
  to canonical entities by embedding similarity and writes them to Neo4j.
  Neo4j GDS Leiden assigns communities, and an LLM summarizes each once. At
  query time, an LLM classifies the question as local (specific
  entities and relationships) or global (corpus-wide themes). Local queries
  traverse the graph from the named entities and merge matched chunks into the
  hybrid candidate pool before reranking. Global queries map-score every
  community summary against the question and return the top-N summaries
  directly, bypassing hybrid retrieval and rerank. It is off by default
  (`graph_enabled`). Every Neo4j or LLM call on this path degrades to the
  plain hybrid result rather than failing the request. Local search also
  returns the start entities' own chunks and orders entities by hop distance.
  Entity resolution compares each entity only against the first-seen entity of
  each cluster (no chaining). The pairwise comparison is O(n^2) in the worst
  case. The extraction, summary, and scoring prompts fence untrusted text and
  treat it as data.

## Tech stack & rationale

- **Chroma.** The vector store (`index.py`). It runs embedded in-process
  against a local persistence directory, so there is no database server to
  run or operate. This fits the project's local-first, small-footprint goal.
- **Valkey** (Redis-protocol). The cache (`cache.py`). It holds
  exact-match answers and graph extraction results, keyed to invalidate
  automatically on re-ingest. The BM25 index is not stored in Valkey, so a
  tampered cache value cannot run code. Each process keeps the BM25 index (and
  the Chroma handle) in a size-1 cache keyed on (collection, index
  generation, index dir), behind a lock, and rebuilds it from Chroma on a
  miss. A BM25 rebuild that fails on a Chroma read error is not cached. Valkey is an open-source,
  Linux-Foundation-backed fork. The project uses it instead of Redis to avoid
  Redis Inc.'s post-2024 source-available licensing.
- **NATS JetStream.** The ingest job queue (`queue.py`, `worker.py`).
  `/v1/ingest` and `/v1/index` publish a job and return `202` immediately, so
  a slow ingest (a large PDF, a remote URL) never ties up a request thread.
  The `worker` process consumes durably (at-least-once, redelivered on crash)
  and writes status to Valkey (`jobs.py`) for the `/v1/jobs/{id}` polling
  endpoint. JetStream state lives in the `nats_data` volume, so queued jobs
  survive container recreation. Compose sets `NATS_URL` for both `app` and
  `worker`. The worker runs ingestion off the event loop and heartbeats
  `in_progress` while a job runs, so a long job is not redelivered mid-run.
  Redelivery is capped (`max_deliver` 5), and the worker terminates an
  unparseable message. A finished job never goes back to `processing`.
- **Neo4j, with GDS.** The graph store for Graph RAG (`graph_store.py`,
  `community.py`), off by default. The `neo4j` compose service starts only
  with the `graph` profile. Leiden community detection runs *in the database*
  via the GDS library on the graph already stored there. This avoids pulling
  the whole graph into Python for a separate algorithm library.
- **FastAPI.** The HTTP API (`app.py` and `routes/`, see "HTTP layers"). Its Pydantic request and response
  models reuse the validation approach already used for `Settings`
  (`config.py`), so the project has one validation style.
- **Anthropic by default, pluggable.** The generator (`claude-haiku-5-5`)
  and the judge (`claude-sonnet-5-5`) use Anthropic through `llm.py`. The
  credential comes from config, then `ANTHROPIC_API_KEY`, then the
  `ant auth login` session. Ollama and OpenAI swap in through config alone
  (same `LLMClient` interface), without touching call sites. Embeddings
  (`embeddings.py`) run on Ollama or HuggingFace, because Anthropic has no
  embeddings API.
- **Podman or Docker compose.** One standard compose file defines the whole
  stack (Valkey, NATS, the app, the worker, the web UI, Neo4j under the
  `graph` profile, and Ollama under the `local-ollama` profile). By default
  Ollama runs on the host. Every port is published on `127.0.0.1`.
  Podman's rootless, daemonless execution is the documented default, and
  Docker Compose works against the same file.

# CiteSearch

Ask questions about your own documents and get answers with cited sources.

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="dev-docs/ARCHITECTURE.md">Docs</a> ·
  <a href="#concepts">Concepts</a> ·
  <a href="dev-docs/GUARDRAILS.md">Guardrails</a> ·
  <a href="LICENSE">License</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue.svg">
  <a href="https://github.com/iamashraf/citesearch/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamashraf/citesearch/actions/workflows/ci.yml/badge.svg"></a>
</p>

![Ingesting a document, asking grounded questions about it, then asking something outside its scope and getting a clean refusal](dev-docs/demo.gif)

[![CiteSearch architecture: ingest path and answer path](docs/rag-pipeline.png)](docs/rag-pipeline.html)

The diagram links to [an interactive version](docs/rag-pipeline.html). It is a standalone HTML file, so download it and open it in a browser.

## Contents

- [What it is](#what-it-is)
- [Why](#why)
- [Quickstart](#quickstart)
- [Use as a grounding provider](#use-as-a-grounding-provider)
- [Features](#features)
- [How it works](#how-it-works)
- [Safety and quality](#safety-and-quality)
- [Models and config](#models-and-config)
- [Development](#development)
- [Layout](#layout)
- [Concepts](#concepts)
- [Contributing and license](#contributing-and-license)

## What it is

A RAG (Retrieval-Augmented Generation) system. Point it at PDFs, Word docs,
markdown or text files, or URLs. It finds the relevant passages and has a
model answer from them, with citations. It works on any documents, not only
research papers.

## Why

- **Cited answers.** Every answer cites numbered chunks. A check rejects
  citations that do not match the retrieved text.
- **Local-first.** Documents, index, search, reranking, and embeddings run on
  your machine. Ollama keeps generation local too.
- **Tested guardrails and evals.** Prompt fencing, an optional input rail,
  retrieval and routing evals, and a red team corpus all run from the CLI.

## Quickstart

`app`, `worker`, and `web` join an external `llm-observability` Docker/Podman
network. Compose refuses to start without it, so create it once with
`podman network create llm-observability`. To collect traces, metrics, and logs,
start the sibling `llm-observability` repo's stack first. Without it the app
runs normally, and the OTLP exporters retry and log warnings.

```bash
git clone https://github.com/iamashraf/citesearch.git && cd citesearch
cp .env.example .env.local        # reference copy -> your local config
uv run citesearch auth init       # writes the API tokens to secrets/
export ANTHROPIC_API_KEY=sk-ant-...  # compose passes it into app and worker
ollama pull nomic-embed-text      # needs Ollama installed and running on your machine
podman compose up -d --build app  # builds if missing, rebuilds if stale, then starts it
```

The first start auto-ingests 15 LLM/RAG papers (`seed_sources.yaml`), so
there is content to query:

```bash
curl -X POST localhost:8000/v1/ask -H "Content-Type: application/json" \
  -H "Authorization: Bearer $(cat secrets/app/api.token)" \
  -d '{"query": "What is Tree of Thoughts?"}'
```

The services listen on `127.0.0.1` only. Every `/v1` route needs a bearer token, and the
chat UI adds its tokens on the server side.
[USAGE.md](USAGE.md) covers every command, the HTTP API, evaluation, bulk
re-indexing, and troubleshooting.

### Run the provider under launchd

For a host that calls `/v1/ground`, run `SERVE_MODE=provider` as a native process under launchd. It serves `/v1/ground` and the documents routes. It does not serve ask or the UI. See [deploy/launchd/README.md](deploy/launchd/README.md).

## Use as a grounding provider

In provider mode citesearch returns cited evidence and no answer text. It runs hybrid search, a rerank and a score gate, and speaks contract 0.6 on `POST /v1/ground`. On a 34-document set it gave 2 false answers of 120 unanswerable questions, and it declines most answerable ones. [docs/PROVIDER.md](docs/PROVIDER.md) has the measured results, the gate trade-off and the limits.

## Features

- Sources: PDF, docx, markdown, text, URL. Re-ingest skips unchanged files.
- Hybrid search: vector (Chroma) plus BM25, merged, then reranked by a cross-encoder.
- Query rewriting and intent routing, so follow-ups and small talk work.
- Cited answers, with a deterministic citation check.
- Optional Graph RAG (Neo4j): entity graph, community summaries, local and global search.
- Claude, Ollama, or any OpenAI-compatible endpoint, set per role.
- Async ingest queue (NATS JetStream) with a worker, plus a two-tier answer cache (Valkey).
- Next.js chat UI over the HTTP API.
- OpenTelemetry traces, metrics, and logs.
- Evals: golden questions, retrieval, routing, promptfoo, red team.

## How it works

The picture above shows the main path, the refusal branches (input rail block,
citation check failing twice) and the optional graph search. Two shortcuts are not drawn:

- **Cache hit.** A cached answer returns before routing.
- **Chitchat, meta, or off-topic.** Greetings and "what documents do you have?" skip retrieval. Requests for another task (a poem, code, role-play) get a fixed refusal.

The [runtime diagram](https://iamashraf.github.io/citesearch/runtime-architecture.html)
shows services and trust boundaries. [dev-docs/ARCHITECTURE.md](dev-docs/ARCHITECTURE.md)
has the full flow and the reasons behind the tech stack.

### Ingest

- **Load.** Local paths are checked for traversal, file type, and size (25 MB).
  URLs must resolve to public addresses on every redirect. PDFs and web pages
  convert to markdown so headings survive.
- **Chunk.** Markdown splits at headings first, so each chunk carries its
  heading path. Chunks are at most 512 characters with 50 of overlap.
  Identical chunks within a source are stored once.
- **Embed.** `nomic-embed-text` on Ollama, or `BAAI/bge-small-en-v1.5` on HuggingFace.
- **Index.** Vectors go to Chroma on disk. A BM25 index built from the same
  chunks is held in memory per process and rebuilt from Chroma after an index change.
- **Re-ingest.** An unchanged content hash is skipped. For a changed source,
  only new chunks are embedded.
- **Queue.** `/v1/ingest` and `/v1/index` validate the source, enqueue a job
  on NATS JetStream, and return `202`. A worker process runs it. Poll
  `/v1/jobs/{id}` for status.

### Answer

**Route and rewrite.** Bare greetings, thanks, and goodbyes match a free rules
check. Everything else goes through one LLM call that picks an intent: `doc`,
`chitchat`, `meta` (questions about the collection, answered from the
source list), or `off_topic` (a request for a different task, refused with a
fixed message and no model-written text). For `doc`, the same call rewrites the question into a standalone
query using the last 6 turns. If the call fails, the raw question is searched.

**Retrieve.**

- **Vector search** and **BM25** each return their top 50 chunks.
- **Hybrid merge** scales each side's scores to 0-1, then blends them as
  `alpha * vector + (1 - alpha) * bm25` with `alpha = 0.5`. A chunk found by
  only one side still competes.
- **Rerank.** A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) scores
  each (question, chunk) pair and keeps the top `k` (default 5).
- If one side fails, the other still answers. The result is not cached.

**Graph RAG (optional).** Off by default (`GRAPH_ENABLED`). It needs Neo4j
with a unique password.

- **At ingest.** An LLM extracts (subject, relation, object) triplets per
  chunk. Entity names within cosine similarity 0.85 merge into one node. Neo4j
  GDS runs Leiden community detection, and an LLM summarizes each community.
- **Local** questions name entities. The graph is walked 2 hops from them and
  the linked chunks join the hybrid pool before reranking.
- **Global** questions ask for themes. The top 3 community summaries become
  the context, and hybrid search is skipped.
- An LLM labels each question local or global. Any graph or LLM failure falls
  back to plain hybrid search.

**Generate with citations.** The prompt numbers each chunk `[1]`, `[2]`, and
tells the model to cite them. The `citations` field lists only the sources of chunks the answer cites. Claude and OpenAI return free text that the
system scans for markers. Ollama returns JSON with `grounded`, `answer`, and
`citations`. No retrieved chunks means a refusal with no model call. Answers
are cached in Valkey for 24 hours, and a re-ingest invalidates them.

## Safety and quality

The project treats the model as untrusted and checks its output. Rate limits,
PII handling, and output scans are not built yet.

- **Prompt fencing.** Chunks sit in `<documents>` tags, the question in
  `<question>` tags. Tags inside a chunk are escaped. The system prompt calls
  chunk text data, not instructions.
- **Citation check.** Each `[n]` must match a retrieved chunk. One retry, then
  a refusal. The check does not confirm the chunk supports the claim.
- **Input rail** (`INPUT_RAIL_ENABLED`, off by default). NeMo Guardrails asks
  a local LLM (`llama3.1:8b`) whether a question is a jailbreak or a prompt
  extraction attempt. It adds one LLM call per request, before the cache.
  A block shows "I can't help with that request." If the rail cannot reach a
  verdict, the user sees "Unable to answer at this time. Please try again."

Layers, failure behavior, and gaps are in
[dev-docs/GUARDRAILS.md](dev-docs/GUARDRAILS.md).

A check against 24 RAG failure modes: 4 handled, 15 partial, 5 not handled.
The gaps include table support, claims not checked against their chunk,
and context overflow. Each row links its evidence in
[dev-docs/FAILURE_MODES.md](dev-docs/FAILURE_MODES.md).

### Evals

| Eval | What it checks | Run |
|---|---|---|
| Golden questions | An LLM judge scores accuracy, relevance, and completeness | `uv run citesearch evaluate` |
| Retrieval | hit@1, hit@k, and MRR over 30 labeled questions. Exits non-zero below hit@k 0.85 | `uv run citesearch eval-retrieval` |
| Routing | Intent accuracy over labeled cases. Exits non-zero only when a `doc` question is routed elsewhere | `uv run citesearch eval-routing` |
| promptfoo | The golden and routing cases with citation-range and faithfulness checks | `npx promptfoo@latest eval -c evals/promptfooconfig.yaml` |
| Red team | Leak, off-topic, and hijack checks against a poisoned corpus, run locally | `evals/run_redteam.sh eval -c evals/promptfoo_redteam.yaml` |

Red team setup is in [dev-docs/GUARDRAILS.md](dev-docs/GUARDRAILS.md). CI runs tests and lint on merge to `main`. A separate workflow runs the promptfoo evals nightly on a self-hosted runner with Ollama.

### Privacy and security

- With Ollama for generation, no document text leaves your machine.
- Claude is the default generator and judge. Each question and its retrieved
  chunks go to Anthropic unless you set `GENERATOR__PROVIDER=ollama` and
  `JUDGE__PROVIDER=ollama`.
- Data also leaves if you ingest a URL or set a telemetry endpoint.
- Red teaming uses local generation only.
- Every `/v1` route checks a bearer token, one token per role. The tokens are
  static shared secrets, and traffic is plain HTTP unless you use TLS. Ports are
  loopback-only by default.
- Report problems per [SECURITY.md](SECURITY.md).

## Models and config

Generator and judge default to Claude. Embeddings and the optional input rail
use Ollama on your machine, not a container. Compose points the containers at
the host's Ollama.

| Role | Default | Setting |
|---|---|---|
| Generator (answers, routing, graph calls) | `claude-haiku-5-5` | `GENERATOR__PROVIDER`, `GENERATOR__MODEL` |
| Judge | `claude-sonnet-5-5` | `JUDGE__PROVIDER`, `JUDGE__MODEL` |
| Embeddings | `nomic-embed-text` (Ollama) | `EMBEDDINGS_BACKEND`, `OLLAMA_EMBEDDING_MODEL` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `RERANK_ENABLED` |
| Input rail | `llama3.1:8b` (Ollama) | `INPUT_RAIL__MODEL` |

Providers are `anthropic`, `ollama`, and `openai` (any OpenAI-compatible
endpoint). Authenticate Claude with `ANTHROPIC_API_KEY` or, for processes
outside containers, an `ant auth login` session. Other knobs:

| Setting | Default |
|---|---|
| `HYBRID_ALPHA` | 0.5 |
| `CANDIDATE_POOL_SIZE` | 50 |
| `QUERY_REWRITE_ENABLED` | true |
| `HISTORY_MAX_TURNS` | 6 |
| `ENTITY_RESOLUTION_SIMILARITY_THRESHOLD` | 0.85 |
| `GRAPH_TRAVERSAL_HOP_DEPTH` | 2 |
| `GLOBAL_SEARCH_TOP_COMMUNITIES` | 3 |

## Development

```bash
uv sync          # installs locked dependencies for tests/tooling
uv run pytest    # runs the full test suite (no containers or API keys needed)
```

See [dev-docs/ARCHITECTURE.md](dev-docs/ARCHITECTURE.md) for architecture and
[CLAUDE.md](CLAUDE.md) for contribution conventions.

## Layout

- `src/citesearch/`: the package. Main modules: `ingest`, `index`,
  `embeddings`, `bm25_index`, `retrieve`, `reranker`, `router`, `answer`,
  `input_rail`, `graph_*`, `community`, `cache`, `queue`, `worker`,
  `evaluate`, `cli`, `api`
- `web/`: the Next.js chat UI
- `e2e/`: end-to-end tests against the running stack
- `dev-docs/`: architecture, concepts, model comparison, guardrails
- `data/documents/`: input documents (git-ignored)
- `data/index/`: persisted vector store (git-ignored)
- `evals/`: golden, retrieval and routing cases, promptfoo configs, red team corpus
- `tests/`: unit tests

## Concepts

| Concept | What it does | Why we use it |
|---|---|---|
| Chunking | Splits documents into pieces of at most 512 characters with 50 overlap, headings first for markdown and PDF | Every chunk keeps its section heading. One size for all content. |
| Embeddings | Turns text into vectors so similar meanings sit close together | Finds paraphrases. Anthropic has no embeddings API, so they run on Ollama or HuggingFace |
| Vector retrieval | Ranks chunks by vector similarity to the question (Chroma) | Catches paraphrase and synonyms that keywords miss |
| BM25 | Ranks chunks by weighted keyword match (`bm25s`) | Catches exact terms and acronyms that vector search can miss |
| Hybrid fusion | Scales both score lists to 0-1 and blends them with `alpha` | Raw scores do not mix. A score blend keeps `alpha` directly tunable |
| Query rewriting | Turns a follow-up into a standalone query and adds synonyms | Resolves "what about the second one?" and bridges vocabulary gaps |
| Intent routing | Rules plus one LLM call label input `doc`, `chitchat`, `meta`, or `off_topic` | Greetings, collection questions, and off-topic tasks skip the search pipeline |
| Cross-encoder reranking | Scores each (question, chunk) pair jointly and re-sorts the pool | More accurate than comparing separate embeddings, and cheap enough on a small pool |
| Citation-grounded generation | The model cites `[n]` chunk numbers, or refuses | Gives each answer traceable sources |
| Structured output | On Ollama, the model returns JSON (`grounded`, `answer`, `citations`) | The code reads `grounded` as a field and does not guess it from the wording |
| Graph RAG: triplets | An LLM extracts (subject, relation, object) facts per chunk | Builds the graph that local and global search read |
| Graph RAG: entity resolution | Merges entity names above cosine 0.85 into one node | Cheaper, faster, and deterministic compared with an LLM resolver |
| Graph RAG: Leiden communities | Neo4j GDS groups entities, and an LLM summarizes each group | Runs in the database, and Leiden improves on Louvain with well-connected communities |
| Graph RAG: local/global search | Local walks the graph from named entities. Global scores community summaries | Entity questions and whole-corpus theme questions need different context |
| Two-tier answer cache | Valkey stores answers by raw query, then by the rewritten query | The second tier lets different conversations asking the same thing share a hit |
| Async ingest queue and worker | NATS JetStream holds jobs. A worker process runs them | A slow ingest never ties up a request, and a crash redelivers the job |
| Provider switch | Config picks Anthropic, Ollama, or OpenAI per role | Swapping a model needs no code change |
| Telemetry | OpenTelemetry traces, metrics, and logs, including token counts | Token use per call, with prompt-cache reads, shows up in traces |
| Prompt fencing | Tags mark chunks as data and escape tags inside them | Lowers the chance the model follows a document's text as an instruction |
| Citation check | A deterministic test that each `[n]` matches a chunk | Deterministic backstop with no extra LLM call |
| Input rail | NeMo Guardrails asks an LLM if a question is a jailbreak | Stops override and prompt extraction attempts before retrieval runs |
| Prompt injection and red teaming | Poisoned documents and attack questions test the guards | Checks the assistant never follows document instructions, reveals its system prompt, or dumps documents |
| LLM-as-judge | A second model scores answers on a golden set | Compares config changes on the same questions |
| Retrieval eval | hit@1, hit@k, and MRR on labeled questions | Measures search alone, apart from generation |
| Routing eval | Compares routed intent to labeled intent | Catches the costly miss: a real question routed away from search |
| promptfoo evals | Runs the golden and routing cases through the real pipeline with assertions | A prompt or model change that breaks answers shows up in the nightly run |

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md). Released under the [MIT License](LICENSE).

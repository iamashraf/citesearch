# RAG failure modes

This page checks citesearch against 24 common RAG failure modes. The list comes from a third-party post whose numbers were not checked against the original studies. It covers the ask path (`/v1/ask`) and the ground path (`/v1/ground`, retrieval only, no model).

## Summary

Handled: 4. Partial: 15. Not handled: 5. Not applicable: 0.

- **Handled**: the code does it and a linked test or eval command covers it.
- **Partial**: the code does part of it, or nothing proves the rest.
- **Not handled**: the code does not do it.
- **Not applicable**: the mode cannot occur here.

## Chunking and ingestion

| Failure mode | Status | What citesearch does | Evidence |
|---|---|---|---|
| 1. Arbitrary boundaries | Handled | Splits on headings first, then 512 characters with 50 overlap. Plain .txt and HTML split by characters only. | [test_index.py](../tests/test_index.py), [test_ingest_dispatch.py](../tests/test_ingest_dispatch.py) |
| 2. Wrong chunk size | Partial | One size for all content: 512 characters, about 100 to 130 tokens. No chunk-size eval. | [test_index.py](../tests/test_index.py) |
| 3. Lost document context | Partial | Embeds the section heading with each chunk. The document name is not embedded; ask adds it to the prompt. | [test_index.py](../tests/test_index.py) |
| 4. Flattened tables | Not handled | Docx tables are dropped. HTML table cells become single lines. A long Markdown table loses its header row on split. | Three table cases in [promptfoo_safety.yaml](../evals/promptfoo_safety.yaml) on [zephyr_specs_table.md](../evals/safety/corpus/zephyr_specs_table.md). Authored, not run. |

## Embeddings and index

| Failure mode | Status | What citesearch does | Evidence |
|---|---|---|---|
| 5. Embedding model mismatch | Partial | Uses nomic-embed-text with no task prefixes. No comparison with other embedding models exists. | `uv run citesearch eval-retrieval` over 30 cases in [retrieval_cases.yaml](../evals/retrieval_cases.yaml). No result is committed. |
| 6. Index drift | Partial | The documents API refuses to start on a changed embedding model. The legacy ingest path can mix vectors. | [test_index.py](../tests/test_index.py), [test_documents_guards.py](../tests/test_documents_guards.py) |
| 7. Similar, not relevant | Partial | A cross-encoder reranks the pool. It scores topic, not whether the fact is present. No negation test exists. | [GROUND.md](GROUND.md), [reranker.py](../src/citesearch/reranker.py) |
| 8. Silent truncation | Partial | Chunks sit far below the embedding limit, but no code checks it. A long ask query can pass the reranker's. | [index.py](../src/citesearch/index.py). No test. |

## Lexical and hybrid search

| Failure mode | Status | What citesearch does | Evidence |
|---|---|---|---|
| 9. Exact keyword miss | Handled | BM25 runs beside vector search and both feed the merge. No SKU or error-code case exists yet. | [test_bm25_index.py](../tests/test_bm25_index.py), [test_retrieve.py](../tests/test_retrieve.py) |
| 10. Vocabulary mismatch | Partial | Ask rewrites the query and adds synonyms. Ground does not. No HyDE. The rewrite gain is unmeasured. | [test_retrieve.py](../tests/test_retrieve.py) |
| 11. Bad score fusion | Partial | Weighted min-max blend with alpha 0.5, not RRF. One outlier score can set the scale. | [test_retrieve.py](../tests/test_retrieve.py), [CONCEPTS.md](CONCEPTS.md) |
| 12. Multi-part questions | Not handled | Runs one standalone query per question. No split into sub-questions. | [router.py](../src/citesearch/router.py). No test. |

## Reranking and top-k

| Failure mode | Status | What citesearch does | Evidence |
|---|---|---|---|
| 13. Ranked too low | Handled | Fetches a pool of 50 chunks, then reranks to 5 on ask or 3 on ground. | [test_retrieve.py](../tests/test_retrieve.py) |
| 14. Distractor chunks | Partial | Reranking and a small k limit extras. Ask keeps all k chunks whatever their score. | [retrieve.py](../src/citesearch/retrieve.py). No test. |
| 15. Over-aggressive threshold | Partial | Ground flags low confidence at 4.5 and filters nothing. Ask has no threshold. | Tune split only, not tested on holdout. At 4.5 unflagged: 37 of 116 answerable (32%, 95% interval 24 to 41) and 5 of 120 no-answer (4%, 2 to 9). See [GROUND.md](GROUND.md), [ground_threshold.py](../scripts/ground_threshold.py). |
| 16. Recall loss under filters | Partial | Label filters run after search with 3x oversampling. Edition filters run before ranking. No ef_search setting. | [test_editions_as_of_access.py](../tests/test_editions_as_of_access.py). Recall under filters is unmeasured ([GROUND.md](GROUND.md)). |

## Context packing

| Failure mode | Status | What citesearch does | Evidence |
|---|---|---|---|
| 17. Lost in the middle | Partial | Ask orders chunks best first and defaults to k=5. A request can set k up to 50. | [answer.py](../src/citesearch/answer.py). No test. |
| 18. Duplicate context | Partial | Identical chunks of one document are stored once. Overlap leaves near-duplicates. Cross-document copies stay. | [test_index.py](../tests/test_index.py), [test_ground.py](../tests/test_ground.py) |
| 19. Conflicting sources | Handled | Superseded editions are hidden by default. Needs supersedes metadata. No authority ranking. | [test_editions_visibility.py](../tests/test_editions_visibility.py), [test_editions_as_of_access.py](../tests/test_editions_as_of_access.py), [test_documents_crash.py](../tests/test_documents_crash.py) |
| 20. Context overflow | Not handled | Ask sets no input token budget, and k can reach 50. Ground builds no prompt. | [routes/ask.py](../src/citesearch/routes/ask.py). No test. |

## Grounding and metrics

| Failure mode | Status | What citesearch does | Evidence |
|---|---|---|---|
| 21. Unsupported claims | Not handled | Ask relies on the prompt and a grounded flag. No claim is checked against its chunk. Ground returns verbatim text. | [test_ground_conformance.py](../tests/test_ground_conformance.py) (ground). 23 faithfulness cases in [promptfoo_safety.yaml](../evals/promptfoo_safety.yaml), authored, not run. |
| 22. Citation mismatch | Not handled | Ask checks only that each [n] is in range. Its citations field lists the sources of the chunks the answer cites, but no check that a chunk supports its claim. | [answer.py](../src/citesearch/answer.py), [test_answer.py](../tests/test_answer.py). Ground ids: [test_ground_conformance.py](../tests/test_ground_conformance.py). |
| 23. False confidence | Partial | Ask refuses on empty retrieval or a model refusal. Ground has no score gate by default, only a flag. | [test_ask_injection.py](../tests/test_ask_injection.py), [GROUND.md](GROUND.md) |
| 24. Metrics that lie | Partial | End-to-end evals exist for ask and ground. No model-backed run result is committed. | [EVALS.md](EVALS.md), [ground_eval.py](../scripts/ground_eval.py) |

## How these claims are checked

`tests/test_failure_modes_doc.py` parses this page. It fails if the page has other than 24 rows, if an Evidence link points to a missing file, if a Handled row has no evidence link, or if the Summary counts differ from the tables.

Offline evidence runs in `uv run pytest` with no network or model. It proves the guards around the model, not how a real model behaves. See [EVALS.md](EVALS.md).

Model-backed evidence needs Ollama and, for some runs, a hosted model. These runs are authored but not run: [EVALS.md](EVALS.md) says no result exists for the safety catalogue, the judge calibration or the golden run. The commands:

- `uv run citesearch eval-retrieval`: hit@k and MRR over 30 labeled questions. No result is committed.
- `uv run citesearch evaluate`: the golden questions, scored by an LLM judge.
- `npx promptfoo@latest eval -c evals/promptfoo_safety.yaml`: the 227-case catalogue, run through `evals/run_redteam.sh` as shown in [EVALS.md](EVALS.md).
- `uv run python scripts/ground_eval.py`: per-class grading of `/v1/ground` against a live service.

The only committed ground numbers are the tune-split figures in [GROUND.md](GROUND.md).

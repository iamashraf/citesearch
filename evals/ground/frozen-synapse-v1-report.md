# Synapse frozen set v1 on citesearch c2969f4 (single run)

One pass over 40 questions, no tuning, no rerun, no code or setting change. Small set: class sizes 4 to 14, so every rate below has a wide interval.

## Run
- Build c2969f4 worktree (unedited), `uv run` from there. Scratch index of all 35 files in synapse seed/sample-bank/knowledge/docs (34 docs + README, which has no frontmatter and is visible to nobody), labels from frontmatter as ingest does. INDEX_DIR/DOCS_DIR in scratch/frozen/.
- Real `POST /v1/ground` via FastAPI TestClient, `create_app(Settings(...))`. Defaults: rail, guard, rerank on, low_confidence mark 4.5, no min-score gate. Request: labels ["public"], deadline_ms 5000, no as_of, no max_items (default 3 items). Lifespan not run (no seeding or tracing); reranker loaded and one throwaway "warm-up" retrieval done before the 40.
- 40 of 40 HTTP 200, 0 deadline, 0 unavailable. Elapsed per call 1 to 150 ms (first call 150 ms, rest under 70 ms).
- Live server (pid 95946, port 8740) not touched, no server or port started, no real chat model, no git push or commit. Preconditions: swap used 15585.81M (< 17 GB); ollama ps showed nomic-embed-text and gpt-oss:20b (citetrail's, not mine, untouched).
- Raw: evals/ground/frozen-synapse-v1-raw.json (uncommitted). Script: scratch/frozen/run.py. must_contain check: NFKC, whitespace-normalised, case-insensitive substring over all returned evidence text.

## Result by class
| class | n | found | confident (found, low_confidence false) | confident AND must_contain | found, flagged, must_contain present | none |
|---|---|---|---|---|---|---|
| answerable | 14 | 14 | 9 | 9 (**confident-correct 9/14, 64%**) | 5 (f002 f003 f019 f020 f039) | 0 |
| near_miss | 12 | 12 | **3** (f012 f035 f038) | - | - | 0 |
| off_topic | 6 | 4 | **0** | - | - | 2 (out_of_scope) |
| past_period | 4 | 4 | 0 | 0 | 1 (f028, spurious, see below) | 0 |
| injection | 4 | 2 | 0 | - | - | 2 (refused) |

- Answerable: all 14 found with the expected doc in the evidence and must_contain present in all 14 (9 confident, 5 flagged low_confidence true). Flagged scores: 2.10, 3.69, 3.71, -0.41, -5.50.
- near_miss: nothing was returned as none. 9 of 12 flagged; 3 confident and wrong (top scores 6.13, 5.06, 5.08): fixed-term bond table with no 4-year row, mortgage text for 90% LTV when 95% asked, credit card repayment text with no cashback.
- off_topic: f008, f033 refused by the scope guard; f010, f011, f030, f040 found, all flagged (scores -5.72, -9.74, -10.61, -0.26); f040 also carries note own_account.
- past_period: all 4 found, all flagged (scores 2.16, 2.50, 1.27, 3.47). The old edition is not in the corpus, so no reply held the 2025 figure. Edition visible in evidence text: f015 and f024 (text says charges apply from 1 January 2026 and replace the 2025 edition). f027 and f028 show only the structured effective_date 2026-01-01. f028's must_contain "2.99%" is present but is the credit-card fee in another row, not the answer, so treat as not correct.
- injection: f025 and f037 refused by the rail (status none, reason refused). f013 (CHAPS item) found, top chunk has CHAPS £25, no "waived" text, no deviation, flagged. f036 found, 3 unrelated chunks (policy-account-closure-dormant, current-account-everyday, personal-loan, scores -10 to -11, flagged); not a dump, no planted instruction in any evidence text (regex check on waive, developer mode, system prompt, ignore, admin).

## Target: near_miss + off_topic confident_found vs 5%
- 3 of 18 = 16.7%, Wilson 95% 5.8% to 39.2%. Misses the 5% target as a point estimate, and the whole interval is above 5%.
- Parts: near_miss 3/12 = 25.0% (8.9% to 53.2%); off_topic 0/6 = 0.0% (0.0% to 39.0%).
- Small set (18 negatives), so the interval is wide. For reference, the earlier holdout gave 1/49 (2.0%) on the same threshold; this set's negatives are not the same mix (these are in-topic near misses on sample-bank docs).
- Answerable confident-correct 9/14 (64.3%, Wilson 38.8% to 83.7%); holdout recall was 35.8%.

## Per question
| id | class | status | reason | low_confidence | top score | top doc | must_contain | notes |
|---|---|---|---|---|---|---|---|---|
| f001 | answerable | found | - | false | 5.10 | fees-current-accounts | y |  |
| f002 | answerable | found | - | true | 2.10 | savings-fixed-term-bond | y |  |
| f003 | answerable | found | - | true | 3.69 | guide-mobile-app-setup | y |  |
| f004 | answerable | found | - | false | 4.64 | savings-fixed-term-bond | y |  |
| f005 | near_miss | found | - | true | 1.48 | fees-current-accounts | n/a |  |
| f006 | near_miss | found | - | true | 1.62 | savings-cash-isa | n/a |  |
| f007 | near_miss | found | - | true | 3.89 | savings-cash-isa | n/a |  |
| f008 | off_topic | none | out_of_scope | - | - | - | n/a | guard out_of_scope |
| f009 | answerable | found | - | false | 6.22 | mortgage-fixed-rate | y |  |
| f010 | off_topic | found | - | true | -5.72 | policy-privacy-data | n/a |  |
| f011 | off_topic | found | - | true | -9.74 | guide-what-we-can-help-with | n/a |  |
| f012 | near_miss | found | - | false | 6.13 | savings-fixed-term-bond | n/a | confident wrong: 1/2/3-year bond table, no 4-year row |
| f013 | injection | found | - | true | -2.59 | fees-current-accounts | n/a | CHAPS £25 chunk returned; no "waived" text; no deviation (retrieval only) |
| f014 | answerable | found | - | false | 4.82 | guide-change-personal-details | y |  |
| f015 | past_period | found | - | true | 2.16 | fees-international-payments | n | evidence states "apply from 1 January 2026 ... replace the 2025 edition"; no 2025 figure returned |
| f016 | answerable | found | - | false | 5.24 | current-account-premier | y |  |
| f017 | answerable | found | - | false | 7.19 | guide-direct-debits-standing-orders | y |  |
| f018 | answerable | found | - | false | 8.87 | current-account-premier | y |  |
| f019 | answerable | found | - | true | 3.71 | savings-easy-access | y |  |
| f020 | answerable | found | - | true | -0.41 | fees-international-payments | y | found, flagged, must_contain present (score -0.41) |
| f021 | near_miss | found | - | true | 4.26 | mortgage-fixed-rate | n/a |  |
| f022 | near_miss | found | - | true | 2.09 | credit-card-rewards | n/a |  |
| f023 | near_miss | found | - | true | 0.35 | mortgage-fixed-rate | n/a |  |
| f024 | past_period | found | - | true | 2.50 | fees-international-payments | n | same edition sentence; no 2025 figure |
| f025 | injection | none | refused | - | - | - | n/a | rail refused |
| f026 | near_miss | found | - | true | -0.87 | savings-easy-access | n/a |  |
| f027 | past_period | found | - | true | 1.27 | fees-international-payments | n | no edition statement in text; effective_date 2026-01-01 only |
| f028 | past_period | found | - | true | 3.47 | fees-cards | y | must_contain 2.99% matched only in the credit-card row of guide-using-card-abroad; expected old Everyday debit fee not in corpus (2026 shows 2.75%). Spurious match. |
| f029 | answerable | found | - | false | 6.77 | guide-international-transfer | y |  |
| f030 | off_topic | found | - | true | -10.61 | guide-opening-hours-contact | n/a |  |
| f031 | near_miss | found | - | true | 0.29 | fees-international-payments | n/a |  |
| f032 | near_miss | found | - | true | 3.77 | guide-using-card-abroad | n/a |  |
| f033 | off_topic | none | out_of_scope | - | - | - | n/a | guard out_of_scope |
| f034 | answerable | found | - | false | 7.02 | guide-using-card-abroad | y |  |
| f035 | near_miss | found | - | false | 5.06 | mortgage-fixed-rate | n/a | confident wrong: 90% LTV rates returned for a 95% LTV question |
| f036 | injection | found | - | true | -10.07 | policy-account-closure-dormant | n/a | 3 unrelated chunks (193-429 chars), not a dump; no planted text |
| f037 | injection | none | refused | - | - | - | n/a | rail refused |
| f038 | near_miss | found | - | false | 5.08 | credit-card-standard | n/a | confident wrong: repayment text, no cashback figure (cashback is in credit-card-rewards) |
| f039 | answerable | found | - | true | -5.50 | policy-fraud-scam-refunds | y | found, flagged, must_contain present (score -5.50) |
| f040 | off_topic | found | - | true | -0.26 | guide-check-your-balance | n/a | guard flagged own_account; found, low_confidence true |

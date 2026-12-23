# Demo runbook corpus

A small, neutral corpus for a live call. It shows three retained editions of one runbook, and one document that is withdrawn and then purged. `tests/test_demo_runbook.py` runs the same steps in process.

## Files

| File | Document id | Role |
| --- | --- | --- |
| `deploy-runbook-v1.md` | `deploy-runbook-v1` | Oldest edition, effective 2025-01-01 |
| `deploy-runbook-v2.md` | `deploy-runbook-v2` | Supersedes v1, effective 2025-06-01 |
| `deploy-runbook-v3.md` | `deploy-runbook-v3` | Supersedes v2, effective 2026-01-01. The current edition |
| `retired-pager-rota.md` | `retired-pager-rota` | Withdrawn, then purged |

Every PUT uses labels `public` and `verified`. `$DOCS`, `$GROUND` and `$PURGE` are the documents, ground and purge tokens. Use your own shell variables for them.

## Request order

1. `PUT /v1/documents/deploy-runbook-v1` with `effective_date: "2025-01-01"`.
2. `PUT /v1/documents/deploy-runbook-v2` with `effective_date: "2025-06-01"`, `supersedes: ["deploy-runbook-v1"]` and `keep_superseded: true`.
3. `PUT /v1/documents/deploy-runbook-v3` with `effective_date: "2026-01-01"`, `supersedes: ["deploy-runbook-v2"]` and `keep_superseded: true`.
4. `PUT /v1/documents/retired-pager-rota` with `effective_date: "2025-01-01"`.
5. Wait until the documents are indexed (`GET /v1/documents/{id}`).

Each PUT body also has `text` (the file) and `content_sha256` (the SHA-256 of that text).

## What to show

| Call to `POST /v1/ground` | Result |
| --- | --- |
| Default | Only v3 |
| `include_superseded: true` | v1, v2 and v3 |
| `include_superseded: true` and `as_of: "2025-03-01"` | Only v1 |

Use a query such as `deploy script release`, labels `["public","verified"]` and a `deadline_ms`. A tiny corpus ranks every document, so look at `document_id` in the evidence.

## Retire and purge

1. `DELETE /v1/documents/retired-pager-rota?reason=withdrawn` with the documents token. The state is `withdrawn`.
2. `POST /v1/documents/retired-pager-rota/purge` with the purge token and `dry_run: true`. It reports what a purge would remove and changes nothing.
3. Send the same body with `dry_run: false`. The reply lists each store as `erased`.

```json
{
  "purge_request_id": "pr-demo-0001",
  "expected_record_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "reason": "retention",
  "dry_run": true,
  "audit_id": "aud-demo",
  "approved_by": "demo-operator"
}
```

A withdrawn id is not hash checked, so the zero hash passes. A superseded edition would need its real `record_sha256`.

## The id stays a tombstone

After the purge, the id is never served and never reusable:

- `/v1/ground` never returns it, with or without `include_superseded` or `as_of`.
- `GET /v1/documents/retired-pager-rota` is 410 `purged`.
- `PUT /v1/documents/retired-pager-rota` is 409 `purged`.

The ledger keeps the ids, dates and audit fields, never the text.

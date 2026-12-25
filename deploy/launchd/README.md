# Run the provider under launchd

The provider is `citesearch serve` in `SERVE_MODE=provider`. It runs as a native macOS process under launchd, not in a container. This keeps it out of the Podman VM, which already holds most of the memory.

The wrapper runs under launchd. It sets `GROUND_MIN_SCORE=5.65`, the measured gate (see [docs/PROVIDER.md](../../docs/PROVIDER.md)). Embed requests send `keep_alive: -1` so Ollama keeps `nomic-embed-text` loaded.

## What runs

Provider mode serves only these routes:

- `POST /v1/ground`: hybrid search and rerank, no answer text
- `GET /v1/capabilities` and `GET /readyz`
- `/v1/documents`: ingest, list, withdraw and purge (purge is off unless a purge token file is set)

It does not serve `/v1/ask`, the web UI, the worker, the answer cache or Graph RAG. Those need `serve_mode=full` and still run from `docker-compose.yml`.

Chunking, embedding, hybrid search and rerank are the same code in both modes. A provider starts with an empty index and takes documents through `PUT /v1/documents/{id}`.

## Files

| File | Job |
|---|---|
| `run.sh` | The wrapper that launchd starts |
| `com.cite.citesearch.plist` | The LaunchAgent. `__HOME__` is replaced at install |
| `~/cite-live/citesearch/releases/<sha>` | A pinned git worktree with its own `.venv` |
| `~/cite-live/citesearch/current` | Symlink to the release in use |
| `~/cite-live/citesearch/data/` | `index/` and `purge-ledger.jsonl`. Never inside a release |
| `~/Library/Logs/cite/` | `citesearch.log` (rotated at start) and `restarts.log` |

## Needs

- Ollama running on this machine, with `nomic-embed-text` pulled.
- The host app's server certificate, CA and two token files (read and ingest), each mode 600. The wrapper takes paths and never prints a value. Set `SYNAPSE_ROOT` if the host app is not at `~/github_space/synapse`.
- `uv`, to build the release.

## Install

```bash
BASE=~/cite-live/citesearch; SHA=$(git rev-parse --short HEAD)
mkdir -p $BASE/releases $BASE/data/index
git worktree add --detach $BASE/releases/$SHA $SHA
(cd $BASE/releases/$SHA && uv sync --frozen)
ln -sfn $BASE/releases/$SHA $BASE/current
cp deploy/launchd/run.sh $BASE/run.sh
sed "s|__HOME__|$HOME|g" deploy/launchd/com.cite.citesearch.plist > ~/Library/LaunchAgents/com.cite.citesearch.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.cite.citesearch.plist
```

An existing index goes into `$BASE/data/index` before the first start. Check that `index_version` is the same after the start.

## Check it

`restarts.log` gets one line per start: the UTC time, `ready` or `NOT-READY`, the build and the `index_version`. `/readyz` over mTLS answers 200 when the server is ready. Start takes about 50 s.

## Update and roll back

1. Add a release for the new commit and run `uv sync --frozen` in it.
2. Point `current` at it.
3. `launchctl kickstart -k gui/$(id -u)/com.cite.citesearch`.
4. Check `restarts.log` and `index_version`.

To roll back, point `current` at the old release and kick the job again. After a plist change, run `launchctl bootout` and then `bootstrap`.

## What the wrapper checks

- The release exists and the secret files exist with mode 600. The two token files must differ.
- The port is free.
- Ollama answers and `nomic-embed-text` is pulled.
- `/readyz` over mTLS, for up to 240 s.

A permanent fault (missing file, wrong mode, model not pulled) exits 0, so launchd stops. A transient fault (port busy, Ollama down, server exit before ready) exits non-zero, so launchd retries after 30 s.

Every path and port can be overridden with a `CITE_*` variable, which is how the scratch test runs.

## Limits

- LaunchAgents run only while you are logged in. After a reboot nothing starts until login.
- Purge stays off. The purge check reads rows, not file bytes, so vector bytes can remain on disk. See `dev-docs/GROUND.md`.

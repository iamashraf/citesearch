#!/bin/bash
# citesearch live wrapper. exit 0 = permanent fault (launchd stops), non-zero = transient (launchd retries).
# Every path and port can be overridden through CITE_* for a scratch test. No secret value is read or printed.
set -uo pipefail; umask 077
BASE="${CITE_BASE:-$HOME/cite-live/citesearch}"
REL="$BASE/current"
PORT="${CITE_PORT:-8740}"
SYN="${SYNAPSE_ROOT:-$HOME/github_space/synapse}"   # host app that holds the PKI and token files
PKI="${CITE_SERVER_PKI:-$SYN/.pki/live/ground-provider-citesearch-server}"
CLIENT_PKI="${CITE_CLIENT_PKI:-$SYN/.pki/live/knowledge-client}"
TOK="${CITE_READ_TOKEN:-$SYN/.secrets/knowledge/citesearch_token}"
WTOK="${CITE_WRITE_TOKEN:-$SYN/.secrets/knowledge/citesearch_write_token}"
READ_SAN="${CITE_READ_SAN:-spiffe://synapse.internal/knowledge}"
INGEST_SAN="${CITE_INGEST_SAN:-spiffe://synapse.internal/knowledge-ingest}"
DATA="${CITE_DATA:-$BASE/data}"
LOGDIR="${CITE_LOGDIR:-$HOME/Library/Logs/cite}"
LOG="$LOGDIR/citesearch.log"
RESTARTS="$LOGDIR/restarts.log"
READY_SECONDS="${CITE_READY_SECONDS:-240}"

mkdir -p "$LOGDIR" "$DATA/index"
for i in 4 3 2 1; do [ -f "$LOG.$i" ] && mv "$LOG.$i" "$LOG.$((i+1))"; done
[ -f "$LOG" ] && mv "$LOG" "$LOG.1"
exec >>"$LOG" 2>&1

[ -x "$REL/.venv/bin/citesearch" ] || { echo "no release at $REL"; exit 0; }
for f in "$TOK" "$WTOK" "$PKI/tls.key"; do
  [ -f "$f" ] || { echo "missing secret file: $f"; exit 0; }
  [ "$(stat -L -f %Lp "$f")" = 600 ] || { echo "bad mode (want 600): $f"; exit 0; }
done
cmp -s "$TOK" "$WTOK" && { echo "read and ingest token files hold the same value"; exit 0; }
lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null && { echo "port $PORT busy"; exit 1; }

# Ollama up, and the embed model pulled (loaded is not needed: it loads on first use)
for _ in $(seq 30); do curl -fsS -m 2 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
curl -fsS -m 2 http://127.0.0.1:11434/api/version >/dev/null || { echo "ollama not ready"; exit 1; }
curl -fsS -m 5 http://127.0.0.1:11434/api/tags | grep -q '"nomic-embed-text' || { echo "nomic-embed-text is not pulled"; exit 0; }

REV=$(basename "$(readlink "$REL")")
cd "$REL" || exit 0
SERVE_MODE=provider API_HOST=127.0.0.1 API_PORT="$PORT" INDEX_DIR="$DATA/index" PURGE_LEDGER_FILE="$DATA/purge-ledger.jsonl" \
GROUND_MIN_SCORE="${CITE_MIN_SCORE:-5.65}" GROUND_TOKEN_FILE="$TOK" DOCUMENTS_TOKEN_FILE="$WTOK" \
"$REL/.venv/bin/citesearch" serve --tls-cert "$PKI/tls.crt" --tls-key "$PKI/tls.key" --tls-client-ca "$PKI/ca.crt" \
  --tls-client-san "$READ_SAN" --tls-ingest-san "$INGEST_SAN" &
SERVER=$!
trap 'kill -TERM "$SERVER" 2>/dev/null; wait "$SERVER"; exit $?' TERM INT

# ready gate: /readyz over mTLS with the read identity, then the index_version goes to restarts.log
ready=""
for _ in $(seq $((READY_SECONDS / 2))); do
  kill -0 "$SERVER" 2>/dev/null || { wait "$SERVER"; echo "server exited before ready"; exit 1; }
  if curl -fsS -m 3 --cacert "$PKI/ca.crt" --cert "$CLIENT_PKI/tls.crt" --key "$CLIENT_PKI/tls.key" "https://127.0.0.1:$PORT/readyz" >/dev/null 2>&1; then ready=1; break; fi
  sleep 2
done
IV=$(curl -fsS -m 5 --cacert "$PKI/ca.crt" --cert "$CLIENT_PKI/tls.crt" --key "$CLIENT_PKI/tls.key" -H "Authorization: Bearer $(cat "$TOK")" "https://127.0.0.1:$PORT/v1/capabilities" 2>/dev/null | grep -o '"index_version": *"[^"]*"' | head -1)
echo "$(date -u +%FT%TZ) $([ -n "$ready" ] && echo ready || echo NOT-READY) citesearch build=$REV port=$PORT $IV" | tee -a "$RESTARTS"
wait "$SERVER"

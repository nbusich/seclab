#!/bin/bash
# Start llama-server on a GGUF, answer every pending suite v3 batch, then stop the server.
# Run it under tmux or nohup so an SSH drop does not kill it:
#   GGUF=/path/to/qwen.gguf LLAMA_SERVER=/path/to/llama-server nohup bash scripts/explorer/run_llamacpp.sh > llm.log 2>&1 &
# Extra args go to answer_llamacpp.py, e.g. `--limit 1 --only rd-exfiltration` for a smoke test,
# or `--deadline 100` to start no new batch after 100 minutes.
#
# NP parallel slots share CTX tokens of context: CTX/NP must hold the longest prompt (~2.5k tokens) plus 1024 out.
set -euo pipefail

: "${GGUF:?set GGUF to the .gguf model file}"
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
NP="${NP:-16}"
CTX="${CTX:-$((NP * 4096))}"
PORT="${PORT:-8080}"
FA="${FA:-}"   # set FA="-fa on" to try flash attention; leave empty if the server rejects it on the V100
REPO="$(cd "$(dirname "$0")/../.." && pwd)"

"$LLAMA_SERVER" -m "$GGUF" -ngl 99 -np "$NP" -c "$CTX" --port "$PORT" --host 127.0.0.1 \
  --jinja --reasoning-budget 0 $FA > "$REPO/llama-server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

echo "waiting for llama-server (log: $REPO/llama-server.log)"
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "llama-server exited:"; tail -30 "$REPO/llama-server.log"; exit 1; }
  sleep 2
done

python3 "$REPO/scripts/explorer/answer_llamacpp.py" --url "http://127.0.0.1:$PORT" --parallel "$NP" "$@"

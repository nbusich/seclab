#!/bin/bash
# One-shot: answer every pending suite v3 prompt with a GGUF on this GPU node, writing each answer file straight to DEST.
#
#   GGUF=/path/qwen.gguf LLAMA_SERVER=/path/llama-server bash scripts/explorer/v100_run.sh
#
# What it does:
#   1. checks python3 >= 3.9, curl, the binaries, and that DEST is writable
#   2. re-launches itself inside tmux (session "llm"), so an SSH drop does not kill it
#   3. starts llama-server once, runs a one-batch smoke test and aborts if most answers fail the payload checks
#   4. answers everything, starting no new batch MARGIN minutes before the allocation ends. Each batch's answer
#      file lands in DEST the moment it is done (atomic rename), so a kill loses at most the batches in flight,
#      and a rerun with the same DEST skips every batch already there.
#
# Knobs (env): NP=16 parallel slots, CTX=NP*4096, PORT=8080, FA="-fa on", TIME_MIN=120 (used when not under
# Slurm), MARGIN=6, MIN_OK=0.5 (smoke-test pass rate below which it aborts), NO_TMUX=1,
# DEST=/home/usich.n/model_results (where answer files are written).
set -uo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
SELF="$REPO/scripts/explorer/v100_run.sh"
cd "$REPO"
LOG="$REPO/llm.log"
NP="${NP:-16}"; CTX="${CTX:-$((NP * 4096))}"; PORT="${PORT:-8080}"; FA="${FA:-}"
MARGIN="${MARGIN:-6}"; MIN_OK="${MIN_OK:-0.5}"
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
DEST="${DEST:-/home/usich.n/model_results}"
START="${START:-$(date +%s)}"
# clusters often set http_proxy; requests to our own server on 127.0.0.1 must not go through it (curl and python)
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"

die() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "[$(date +%H:%M:%S)] $*"; }

# ---------- 1. preflight (runs before tmux, so problems show up right away) ----------
if [[ -z "${INSIDE_RUN:-}" ]]; then
  : "${GGUF:?set GGUF=/path/to/model.gguf}"
  [[ -f "$GGUF" ]] || die "GGUF not found: $GGUF"
  command -v "$LLAMA_SERVER" >/dev/null || [[ -x "$LLAMA_SERVER" ]] || die "llama-server not found: $LLAMA_SERVER"
  command -v curl >/dev/null || die "curl not found"
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || die "need python3 >= 3.9 (load a newer module)"
  ls data/suite3/llm/pending/*.jsonl >/dev/null 2>&1 || die "no pending batches in data/suite3/llm/pending"
  mkdir -p "$DEST" && [[ -w "$DEST" ]] || die "cannot write to DEST=$DEST"
  export INSIDE_RUN=1 GGUF LLAMA_SERVER START
  if [[ -z "${NO_TMUX:-}" && -z "${TMUX:-}" ]] && command -v tmux >/dev/null; then
    # a running tmux server does not inherit this shell's env, so pass every knob explicitly
    VARS=$(for v in INSIDE_RUN GGUF LLAMA_SERVER START NP CTX PORT FA TIME_MIN MARGIN MIN_OK DEST \
                     SLURM_JOB_ID PATH LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES; do
             [[ -n "${!v:-}" ]] && printf '%s=%q ' "$v" "${!v}"; done)
    tmux new-session -d -s llm "env $VARS bash $(printf %q "$SELF") 2>&1 | tee -a $(printf %q "$LOG"); echo; echo 'done: press enter to close'; read" \
      || die "tmux session 'llm' already exists: tmux attach -t llm"
    echo "running in tmux session 'llm' (log: $LOG)"
    echo "  watch:  tmux attach -t llm   (detach: Ctrl-b d)   or   tail -f $LOG"
    exit 0
  fi
fi

# ---------- time budget ----------
minutes_left() {
  if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v squeue >/dev/null; then
    local t; t=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null)   # [D-]HH:MM:SS, MM:SS, or UNLIMITED
    if [[ "$t" =~ ^(([0-9]+)-)?(([0-9]+):)?([0-9]+):([0-9]+)$ ]]; then
      echo $(( ${BASH_REMATCH[2]:-0} * 1440 + 10#${BASH_REMATCH[4]:-0} * 60 + 10#${BASH_REMATCH[5]} ))
      return
    fi
  fi
  echo $(( ${TIME_MIN:-120} - ($(date +%s) - START) / 60 ))
}

# ---------- 5. on the way out: stop the server, report ----------
finish() {
  [[ -n "${SERVER:-}" ]] && kill "$SERVER" 2>/dev/null
  rm -f "$DEST"/*.jsonl.tmp
  say "answer files in $DEST: $(ls "$DEST"/*.jsonl 2>/dev/null | wc -l) of $(ls data/suite3/llm/pending/*.jsonl | wc -l) batches"
}
trap finish EXIT
trap 'say "stopped by signal"; exit 1' INT TERM

# ---------- 3. server ----------
# Try the requested slots/context first; if the KV cache does not fit, retry with 8-bit KV cache (needs flash
# attention), then with half the slots at the same 4096 tokens per slot. Never shrink the per-slot context: the
# longest pending prompt (~2.2k tokens) plus max_tokens 1024 needs ~3.3k. Each attempt waits for /health or exit.
start_server() {  # np ctx extra-flags...
  local np=$1 ctx=$2; shift 2
  say "starting llama-server: $(basename "$GGUF"), $np slots, ctx $ctx $*"
  "$LLAMA_SERVER" -m "$GGUF" -ngl 99 -np "$np" -c "$ctx" --port "$PORT" --host 127.0.0.1 \
    --jinja --reasoning-budget 0 "$@" > "$REPO/llama-server.log" 2>&1 &
  SERVER=$!
  until curl -sf --noproxy "*" --max-time 5 "http://127.0.0.1:$PORT/health" >/dev/null; do
    kill -0 "$SERVER" 2>/dev/null || { tail -15 "$REPO/llama-server.log"; SERVER=; return 1; }
    sleep 2
  done
  NP=$np
}
start_server "$NP" "$CTX" $FA \
  || start_server "$NP" "$CTX" -fa on -ctk q8_0 -ctv q8_0 \
  || start_server 8 32768 $FA \
  || start_server 8 32768 -fa on -ctk q8_0 -ctv q8_0 \
  || die "llama-server would not start (log above; unknown --jinja/--reasoning-budget -> llama.cpp too old)"
say "server up with $NP slots"

ANSWER=(python3 scripts/explorer/answer_llamacpp.py --url "http://127.0.0.1:$PORT" --parallel "$NP" --answers "$DEST")

# ---------- smoke test ----------
say "smoke test: one rd-exfiltration batch"
SMOKE=$("${ANSWER[@]}" --limit 1 --only rd-exfiltration) || die "smoke test failed: $SMOKE"
echo "$SMOKE"
if [[ "$SMOKE" =~ ([0-9]+)/([0-9]+)\ ok ]]; then
  OK=${BASH_REMATCH[1]}; N=${BASH_REMATCH[2]}
  FILE=$(ls -t "$DEST"/rd-exfiltration-*.jsonl | head -1)
  say "sample answer:"
  python3 -c 'import json,sys
for l in open(sys.argv[1]):
    v = json.loads(l)["value"]
    if v: print("  " + v[:600].replace("\n", "\n  ")); break' "$FILE"
  python3 -c "import sys; sys.exit($OK / $N < $MIN_OK)" \
    || die "only $OK/$N smoke answers passed the payload checks (MIN_OK=$MIN_OK); see fails above. Not running the rest."
else
  say "smoke batch already answered earlier; skipping the check"
fi

# ---------- 4. full run ----------
LEFT=$(minutes_left)
DEADLINE=$(( LEFT - MARGIN ))
(( DEADLINE > 0 )) || die "only $LEFT min left in the allocation; not starting"
say "full run: $LEFT min left, no new batches after $DEADLINE min"
"${ANSWER[@]}" --deadline "$DEADLINE" || say "answerer exited with an error (see above); saving what is done"

#!/usr/bin/env bash
# Gemma-4 trace collection on one GPU: for each workload file, start a traced
# server, drive its requests at bs=1, stop the server, verify the traces.
#
#   run_collection.sh <root> <limit|all> <set:file> [<set:file> ...]
#     e.g. run_collection.sh ~/gemma4_traces/pilot 30 \
#            s9-codegen:$HOME/workloads/stage9_capped/codegen_verify.jsonl
#
# Layout: <root>/verify/<set>/  traces    <root>/summaries/<set>.*  driver output
#         <root>/logs/serve_<set>.log, verify_<set>.json
# Resumable: rerunning skips requests already in <set>.results.jsonl (the
# server restarts and appends new chunks to the same trace dir).
# Launch with: setsid nohup run_collection.sh ... > <log> 2>&1 < /dev/null &
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:?root}"; LIMIT="${2:?limit|all}"; shift 2
VENV="${VENV:-$HOME/venvs/gemma}"
PORT="${PORT:-8000}"
K="${K:-8}"
mkdir -p "$ROOT/logs" "$ROOT/summaries"

wait_ready() {  # pid
  for _ in $(seq 1 240); do
    kill -0 "$1" 2>/dev/null || return 1
    curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null && return 0
    sleep 5
  done
  return 1
}

stop_server() {  # pid: SIGTERM the API server only, so it shuts the engine down
  kill -TERM "$1" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 "$1" 2>/dev/null || return 0; sleep 2; done
  echo "[run] server $1 did not exit; killing its process group"
  kill -KILL -- "-$1" 2>/dev/null
}

for spec in "$@"; do
  set_name="${spec%%:*}"; wfile="${spec#*:}"
  tdir="$ROOT/verify/$set_name"
  echo "[run] $(date -u +%FT%TZ) $set_name <- $wfile"
  setsid "$HERE/serve_trace.sh" "$tdir" "$K" "$PORT" > "$ROOT/logs/serve_${set_name}.log" 2>&1 < /dev/null &
  spid=$!
  if ! wait_ready "$spid"; then
    echo "[run] server for $set_name failed to start; see logs/serve_${set_name}.log"
    stop_server "$spid"; exit 1
  fi
  lim=(); [[ "$LIMIT" != all ]] && lim=(--limit "$LIMIT")
  "$VENV/bin/python" "$HERE/collect.py" --workload "$wfile" --tag "$set_name" \
      --out "$ROOT/summaries/$set_name" --port "$PORT" "${lim[@]}"
  echo "[run] collect exit=$? for $set_name"
  stop_server "$spid"
  (cd "$HERE/.." && "$VENV/bin/python" -m gemma4_traces.verify_traces --mode verify \
      --trace-dir "$tdir" --k "$K" --procs 16 \
      --summary "$ROOT/summaries/$set_name.summary.json" \
      --out "$ROOT/logs/verify_${set_name}.json" > /dev/null)
  echo "[run] verify exit=$? for $set_name; $(du -sh "$tdir" | cut -f1)"
done
echo "[run] $(date -u +%FT%TZ) all done"

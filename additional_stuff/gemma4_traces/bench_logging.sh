#!/usr/bin/env bash
# Logging-cost profile: serve the same N greedy codegen requests under several
# configs and record per-request latency (collect.py results). Optional py-spy
# sampling of the engine-core process during the measured requests.
#
#   bench_logging.sh <out_root> <config> [<config> ...]
#   config = name:trace(0|1):eager(0|1):async(0|1):pyspy(0|1)
#   env: N (default 6, first is warm-up), WORKLOAD, PORT
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:?out_root}"; shift
VENV="${VENV:-$HOME/venvs/gemma}"
PORT="${PORT:-8000}"
N="${N:-6}"
WORKLOAD="${WORKLOAD:-$HOME/workloads/stage9_capped/codegen_verify.jsonl}"
mkdir -p "$OUT"

for cfg in "$@"; do
  IFS=: read -r name trace eager async pyspy <<< "$cfg"
  rm -rf "$OUT/$name"; mkdir -p "$OUT/$name"
  tdir=none; [[ "$trace" == 1 ]] && tdir="$OUT/$name/trace"
  echo "[bench] $(date -u +%T) $name trace=$trace eager=$eager async=$async"
  EAGER=$eager ASYNC=$async setsid "$HERE/serve_trace.sh" "$tdir" 8 "$PORT" \
      > "$OUT/$name/serve.log" 2>&1 < /dev/null &
  spid=$!
  ok=0
  for _ in $(seq 1 240); do
    kill -0 "$spid" 2>/dev/null || break
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && { ok=1; break; }
    sleep 5
  done
  if [[ $ok != 1 ]]; then echo "[bench] $name: server failed"; kill -TERM "$spid"; continue; fi
  # warm-up request, then the measured ones (with optional py-spy)
  "$VENV/bin/python" "$HERE/collect.py" --workload "$WORKLOAD" --tag "$name-warm" \
      --out "$OUT/$name/warm" --port "$PORT" --start 0 --limit 1 > /dev/null
  if [[ "$pyspy" == 1 ]]; then
    ec=$(pgrep -f "VLLM::EngineCore" | head -1)
    sudo "$VENV/bin/py-spy" record -p "$ec" -r 200 -d 60 --idle --threads -f raw \
        -o "$OUT/$name/pyspy.raw" > "$OUT/$name/pyspy.log" 2>&1 &
    ppid_spy=$!
  fi
  "$VENV/bin/python" "$HERE/collect.py" --workload "$WORKLOAD" --tag "$name" \
      --out "$OUT/$name/meas" --port "$PORT" --start 1 --limit $((N - 1)) > /dev/null
  [[ "$pyspy" == 1 ]] && wait "$ppid_spy"
  kill -TERM "$spid"
  for _ in $(seq 1 60); do kill -0 "$spid" 2>/dev/null || break; sleep 2; done
  kill -0 "$spid" 2>/dev/null && kill -KILL -- "-$spid"
  echo "[bench] $(date -u +%T) $name done"
done

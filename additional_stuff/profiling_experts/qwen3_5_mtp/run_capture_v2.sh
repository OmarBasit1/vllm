#!/usr/bin/env bash
# Consolidated-capture trace collection for Qwen3.5-35B-A3B (TP=2, 2x A40):
# for each benchmark, start a traced server, send its workload rows one at a
# time (resumable, request id = row uid), stop ONLY that server, verify.
#
#   run_capture_v2.sh <trace_root> <benchmark> [<benchmark> ...]
#     benchmarks: codegen sharegpt wildchat mmlu gsm8k longbench lmsys
#
# Protocol (same as Stage 9 except K, the 32k context, prompt tail and the full
# router logits): chat template, one user message, no system prompt, thinking
# off, temperature 0, bs=1, K verified MTP drafts, max_tokens from the row
# (2048), top-32 router probs with ids + raw router logits over all experts
# (prob mode topm_ids_full), gate input none, --enforce-eager.
#
# Layout: <trace_root>/verify/<benchmark>/          trace chunks + index
#         <trace_root>/summaries/<benchmark>.results.jsonl / .summary.json
#         <trace_root>/logs/serve_<benchmark>.log, collect_<benchmark>.log,
#                            verify_<benchmark>.json
# Rerunning resumes: rows with an ok line in results.jsonl are skipped and the
# server appends new chunks to the same trace dir (iter_no continues).
#
# Env (defaults are this machine's):
#   K=10                 MTP draft tokens verified per step
#   PROMPT_TAIL=256      keep only the last N prompt rows per request (0 = all)
#   MAX_MODEL_LEN=32768  MAX_NUM_BATCHED_TOKENS (unset = vLLM default, 2048 on A40)
#   SMOKE=N              only the first N rows of each benchmark (0 = all)
#   PORT=9010            must be free: the script refuses to start if anything
#                        already answers there (other sessions run vLLM servers)
#   VENV_BIN=/home/obasit/miniconda3/envs/vllm-moe/bin (editable vllm ->
#                        vllm-MoE-gate-logging), HF_HOME=/export3/obasit/hf_home
#   WORKLOAD_DIR=.../agents_consolidated_data_collection/dataset/workloads
#   CUDA_VISIBLE_DEVICES (unset = both GPUs), NCCL_SOCKET_IFNAME=lo,
#   NCCL_P2P_DISABLE=1 (GPU0<->GPU1 P2P returns wrong data on this box)
#   PROB_MODE=topm_ids_full  (topm_ids = last round's fields only)
#   PREFIX_CACHING (unset = vLLM default; it was off for Qwen3.5 last round)
#   CLIENT_TIMEOUT_S=3600 per request, READY_TIMEOUT_S=1800 server start
# Launch: setsid nohup ./run_capture_v2.sh ROOT codegen ... > ROOT.log 2>&1 < /dev/null &
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:?usage: run_capture_v2.sh <trace_root> <benchmark> [<benchmark> ...]}"; shift
(( $# )) || { echo "no benchmarks given" >&2; exit 2; }

export VENV_BIN="${VENV_BIN:-/home/obasit/miniconda3/envs/vllm-moe/bin}"
export HF_HOME="${HF_HOME:-/export3/obasit/hf_home}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export VLLM_PORT="${PORT:-9010}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
export SERVER_LOG_DIR="$ROOT/logs"
export STUDY_ROOT="$ROOT"
export MTP_TRACE_GATE_INPUT_MODE=none
export MTP_TRACE_PROB_MODE="${PROB_MODE:-topm_ids_full}"
export MTP_TRACE_PROB_TOP_M=32
export MTP_TRACE_PROMPT_TAIL="${PROMPT_TAIL:-256}"
K="${K:-10}"
SMOKE="${SMOKE:-0}"
WORKLOAD_DIR="${WORKLOAD_DIR:-/export2/obasit/ClusterMoE/agents/paper_sigmetrics/agents_consolidated_data_collection/dataset/workloads}"
CLIENT_TIMEOUT_S="${CLIENT_TIMEOUT_S:-3600}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-1800}"
PY="$VENV_BIN/python"
BASE="http://127.0.0.1:${VLLM_PORT}"
mkdir -p "$ROOT/logs" "$ROOT/summaries" "$ROOT/verify"

log() { echo "[run_v2 $(date -u +%FT%TZ)] $*"; }
# curl without the conda lib dir (system curl breaks against its libffi)
healthy() { env -u LD_LIBRARY_PATH curl -sf -m 5 "$BASE/health" >/dev/null 2>&1; }

wait_ready() {  # pid
  local waited=0
  while (( waited < READY_TIMEOUT_S )); do
    kill -0 "$1" 2>/dev/null || return 1
    healthy && return 0
    sleep 5; waited=$((waited + 5))
  done
  return 1
}

stop_server() {  # pid == pgid (started with setsid): only our server's process group
  local pid="$1"
  kill -TERM "$pid" 2>/dev/null
  for _ in $(seq 1 90); do
    kill -0 -- "-$pid" 2>/dev/null || { log "server $pid stopped"; return 0; }
    sleep 2
  done
  log "server group $pid still alive after 180 s; SIGKILL to group $pid"
  kill -KILL -- "-$pid" 2>/dev/null
  sleep 5
}

SPID=""
cleanup() { [[ -n "$SPID" ]] && stop_server "$SPID"; SPID=""; }
trap 'cleanup; exit 130' INT TERM

rc=0
for bench in "$@"; do
  wfile="$WORKLOAD_DIR/$bench.jsonl"
  tdir="$ROOT/verify/$bench"
  if [[ ! -s "$wfile" ]]; then log "!!! $bench: no workload file $wfile"; rc=1; continue; fi
  if healthy; then
    log "!!! something already answers on $BASE -- refusing to start (set PORT)"; exit 1
  fi
  mkdir -p "$tdir"
  log "=== $bench: K=$K prompt_tail=$MTP_TRACE_PROMPT_TAIL prob_mode=$MTP_TRACE_PROB_MODE max_model_len=$MAX_MODEL_LEN smoke=$SMOKE"
  SERVE_LOG="$ROOT/logs/serve_${bench}.log" \
    setsid "$HERE/serve.sh" "v2_${bench}" "$K" "$tdir" 0 > "$ROOT/logs/serve_${bench}.launcher.log" 2>&1 < /dev/null &
  SPID=$!
  if ! wait_ready "$SPID"; then
    log "!!! $bench: server failed to start; tail of logs/serve_${bench}.log:"
    tail -30 "$ROOT/logs/serve_${bench}.log"
    cleanup; rc=1; continue
  fi
  log "$bench: server $SPID ready"
  lim=(); (( SMOKE > 0 )) && lim=(--limit "$SMOKE")
  "$PY" "$HERE/collect_traces.py" --workload "$wfile" --mode bs1 --endpoint chat --no-thinking \
      --base-url "$BASE" --timeout-s "$CLIENT_TIMEOUT_S" "${lim[@]}" \
      --results-path "$ROOT/summaries/$bench.results.jsonl" --resume \
      --summary-path "$ROOT/summaries/$bench.summary.json" --flush-tag "$bench" \
      > "$ROOT/logs/collect_${bench}.log" 2>&1
  crc=$?
  log "$bench: collect exit=$crc"
  # Stop only after the writer has put every finished request on disk (a big
  # last chunk was lost to the shutdown force-kill in the 2026-12-20 Gemma smoke).
  "$PY" "$HERE/wait_trace.py" --trace-dir "$tdir" --results "$ROOT/summaries/$bench.results.jsonl" \
      --timeout "${TRACE_WAIT_S:-600}" >> "$ROOT/logs/collect_${bench}.log" 2>&1
  wrc=$?
  log "$bench: trace written check exit=$wrc ($(tail -1 "$ROOT/logs/collect_${bench}.log" | cut -c1-120))"
  (( wrc == 0 )) || rc=1
  cleanup
  (( crc == 0 )) || rc=1
  vargs=(--mode verify --trace-dir "$tdir" --k "$K" --procs "${VERIFY_PROCS:-12}"
         --summary "$ROOT/summaries/$bench.summary.json" --out "$ROOT/logs/verify_${bench}.json")
  (cd "$HERE" && "$PY" -m stage9.verify_traces "${vargs[@]}" > /dev/null)
  vrc=$?
  (( vrc == 0 )) || rc=1
  log "$bench: verify exit=$vrc ($ROOT/logs/verify_${bench}.json); $(du -sh "$tdir" 2>/dev/null | cut -f1)"
done
log "all done (rc=$rc)"
exit $rc

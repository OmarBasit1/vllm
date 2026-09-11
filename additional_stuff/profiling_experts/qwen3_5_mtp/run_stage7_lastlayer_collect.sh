#!/usr/bin/env bash
# Small supplemental collection: 50 requests per workload (codegen, sharegpt,
# wildchat), reusing the existing Stage 5 fresh workload files (--limit 50),
# with MTP_TRACE_GATE_INPUT_MODE=first_last so gate_input covers layer 0 AND
# the actual last layer (39) -- Stage 5's every_n=4 capture stopped at layer
# 36. Only the layer-39 slice is used downstream; layer 0 is captured for
# free (first_last is an existing tracer mode, cheaper than adding a new
# "last only" mode to the shared tracer). Same server config as Stage 5
# (K=4, TP=2, --enforce-eager) so trace format stays compatible with
# stage7/dataset.py unchanged.
set -uo pipefail

HERE=/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
WORKLOAD_DIR=/export3/obasit/ClusterMoE/mtp_pred/workloads/stage5
TRACE_ROOT=/export3/obasit/ClusterMoE/mtp_pred/traces/stage7_lastlayer
SUMMARY_DIR=/export3/obasit/ClusterMoE/mtp_pred/stage7_lastlayer_summaries
RUNLOG=/export3/obasit/ClusterMoE/mtp_pred/logs/stage7_lastlayer_run.log

N_REQUESTS=50
PHASE_TIMEOUT_S=7200   # 2h hard cap per workload -- 50 requests, generous margin

mkdir -p "$TRACE_ROOT" "$SUMMARY_DIR"
cd "$HERE"

log() { echo "[$(date +%Y-%m-%dT%H:%M:%S)] $*" | tee -a "$RUNLOG"; }

wait_ready() {
  local logfile="$1"
  for i in $(seq 1 60); do
    sleep 5
    if grep -q "Application startup complete" "$logfile" 2>/dev/null; then return 0; fi
    if grep -qi "Traceback" "$logfile" 2>/dev/null; then return 1; fi
  done
  return 1
}

stop_server_and_wait() {
  pkill -TERM -f "vllm serve" 2>/dev/null
  sleep 3
  for i in $(seq 1 30); do
    if ! pgrep -f "VLLM::EngineCore" >/dev/null 2>&1; then break; fi
    sleep 2
  done
  local apis
  apis=$(pgrep -f "vllm serve" || true)
  if [ -n "$apis" ]; then kill -TERM $apis 2>/dev/null; sleep 5; fi
  for i in $(seq 1 15); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
    if [ "${used:-9999}" -lt 200 ]; then break; fi
    sleep 3
  done
}

run_workload() {
  local name="$1"
  local trace_dir="${TRACE_ROOT}/${name}"
  local tag="stage7ll_${name}"

  log "=== workload=${name} starting ==="
  mkdir -p "$trace_dir"
  # serve.sh internally `exec`s into vllm with its OWN redirect to
  # ${SERVER_LOG_DIR}/serve_${tag}.log (see serve.sh's $LOG) -- that exec
  # replaces the process's fds, so nothing after that point reaches whatever
  # this wrapper's own redirect points at. wait_ready must poll serve.sh's
  # real log, not a separate wrapper-side file (a bug found and fixed here
  # 2026-09-11 -- the first run silently false-failed on codegen because it
  # was polling the wrong file and never saw "Application startup complete").
  local wrapper_log="/export3/obasit/ClusterMoE/mtp_pred/logs/wrapper_stage7_lastlayer_${name}.log"
  local server_log="/export3/obasit/ClusterMoE/mtp_pred/logs/serve_${tag}.log"
  rm -f "$wrapper_log" "$server_log"
  MTP_TRACE_GATE_INPUT_MODE=first_last \
    nohup ./serve.sh "${tag}" 4 "$trace_dir" > "$wrapper_log" 2>&1 &
  disown

  if ! wait_ready "$server_log"; then
    log "!!! workload=${name} server failed to start, skipping"
    tail -40 "$server_log" | tee -a "$RUNLOG"
    stop_server_and_wait
    return 1
  fi
  log "workload=${name} server ready"

  local fresh_file="${WORKLOAD_DIR}/${name}_fresh.jsonl"

  log "workload=${name} phase=fresh(limit=${N_REQUESTS}) starting (timeout=${PHASE_TIMEOUT_S}s)"
  timeout "${PHASE_TIMEOUT_S}" /home/obasit/miniconda3/envs/vllm-moe/bin/python collect_traces.py \
    --workload "$fresh_file" --mode bs1 --endpoint chat --no-thinking --limit "${N_REQUESTS}" \
    --summary-path "${SUMMARY_DIR}/${name}_summary.json" \
    >> "$RUNLOG" 2>&1
  log "workload=${name} phase=fresh done (exit=$?)"

  stop_server_and_wait
  log "=== workload=${name} finished, trace_dir=${trace_dir} size=$(du -sh "$trace_dir" 2>/dev/null | cut -f1) ==="
}

log "=== STAGE 7 LAST-LAYER GATE_INPUT COLLECTION START (${N_REQUESTS} req/workload) ==="
for wl in codegen sharegpt wildchat; do
  run_workload "$wl"
done
log "=== STAGE 7 LAST-LAYER GATE_INPUT COLLECTION DONE ==="
du -sh "$TRACE_ROOT"/* 2>&1 | tee -a "$RUNLOG"
nvidia-smi --query-gpu=index,memory.used --format=csv | tee -a "$RUNLOG"

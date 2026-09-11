#!/usr/bin/env bash
# Stage 3 overnight trace collection: for each of {sharegpt, wildchat,
# codegen, mooncake}, run a bs=1 phase (clean causal signal) followed by a
# batched/open-loop-arrival phase (mooncake uses its real arrival offsets;
# the others use a fixed-concurrency closed-loop pool), against a single
# server session per workload, K=4, tracing on (gate_input=every_n, i.e.
# hidden states included per the user's 2026-08-15 request).
set -uo pipefail

HERE=/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
WORKLOAD_DIR=/export3/obasit/ClusterMoE/mtp_pred/workloads
TRACE_ROOT=/export3/obasit/ClusterMoE/mtp_pred/traces/stage3
SUMMARY_DIR=/export3/obasit/ClusterMoE/mtp_pred/stage3_summaries
RUNLOG=/export3/obasit/ClusterMoE/mtp_pred/logs/stage3_overnight.log

BS1_LIMIT=150
BATCH_CONCURRENCY=12
PHASE_TIMEOUT_S=2700   # 45 min hard cap per phase (bs1 or batched/openloop);
                       # keeps total Stage 3 time to <=6h across 4 workloads
                       # x 2 phases, leaving the rest of the night for Stage 4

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
  local mode_batch="$2"   # "batched" or "openloop"
  local wl_file="${WORKLOAD_DIR}/${name}.jsonl"
  local trace_dir="${TRACE_ROOT}/${name}"

  log "=== workload=${name} starting (mode_batch=${mode_batch}) ==="
  mkdir -p "$trace_dir"
  local server_log="/export3/obasit/ClusterMoE/mtp_pred/logs/serve_stage3_${name}.log"
  rm -f "$server_log"
  nohup ./serve.sh "stage3_${name}" 4 "$trace_dir" > "$server_log" 2>&1 &
  disown

  if ! wait_ready "$server_log"; then
    log "!!! workload=${name} server failed to start, skipping"
    tail -40 "$server_log" | tee -a "$RUNLOG"
    stop_server_and_wait
    return 1
  fi
  log "workload=${name} server ready"

  log "workload=${name} phase=bs1 starting (limit=${BS1_LIMIT}, timeout=${PHASE_TIMEOUT_S}s)"
  timeout "${PHASE_TIMEOUT_S}" /home/obasit/miniconda3/envs/vllm-moe/bin/python collect_traces.py \
    --workload "$wl_file" --mode bs1 --limit "$BS1_LIMIT" \
    --summary-path "${SUMMARY_DIR}/${name}_bs1_summary.json" \
    >> "$RUNLOG" 2>&1
  log "workload=${name} phase=bs1 done (exit=$?)"

  log "workload=${name} phase=${mode_batch} starting (concurrency=${BATCH_CONCURRENCY}, timeout=${PHASE_TIMEOUT_S}s)"
  timeout "${PHASE_TIMEOUT_S}" /home/obasit/miniconda3/envs/vllm-moe/bin/python collect_traces.py \
    --workload "$wl_file" --mode "$mode_batch" --concurrency "$BATCH_CONCURRENCY" \
    --summary-path "${SUMMARY_DIR}/${name}_${mode_batch}_summary.json" \
    >> "$RUNLOG" 2>&1
  log "workload=${name} phase=${mode_batch} done (exit=$?)"

  stop_server_and_wait
  log "=== workload=${name} finished, trace_dir=${trace_dir} size=$(du -sh "$trace_dir" 2>/dev/null | cut -f1) ==="
}

log "=== STAGE 3 OVERNIGHT COLLECTION START ==="
run_workload sharegpt batched
run_workload wildchat batched
run_workload codegen batched
run_workload mooncake openloop
log "=== STAGE 3 OVERNIGHT COLLECTION DONE ==="
du -sh "$TRACE_ROOT"/* 2>&1 | tee -a "$RUNLOG"
nvidia-smi --query-gpu=index,memory.used --format=csv | tee -a "$RUNLOG"

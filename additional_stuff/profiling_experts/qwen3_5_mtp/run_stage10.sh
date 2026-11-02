#!/usr/bin/env bash
# Stage 10: 2000 EXTRA verify-mode requests/dataset on top of Stage 9's
# 1000/dataset corpus (user request, 2026-09-19: predictor training hadn't
# saturated at 1000/dataset; draft_only is not being extended). Candidates
# are the shortest-2000 eligible never-before-used prompts per dataset (see
# prepare_workloads_stage10.py) -- prefill is expensive and uninformative for
# this predictor, so short prompts are prioritized to maximize decode-token
# yield per wall-clock hour. Verify mode only (force_zero_accept=0), K=8,
# same trace settings as Stage 9 (gate_input_mode=none, prob_mode=topm_ids).
#
# Usage:
#   ./run_stage10.sh [--skip N]
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SKIP_N="0"
if [[ "${1:-}" == "--skip" ]]; then
  SKIP_N="${2:?--skip requires a value}"
fi

K=8
FORCE_ZERO_ACCEPT=0

WORKLOAD_DIR="${WORKLOAD_DIR:-/export3/obasit/ClusterMoE/mtp_pred/workloads/stage10}"
TRACE_ROOT="${TRACE_ROOT:-/export3/obasit/ClusterMoE/mtp_pred/traces/stage10/verify}"
SUMMARY_DIR="${SUMMARY_DIR:-/export3/obasit/ClusterMoE/mtp_pred/stage10_summaries}"
RUNLOG="${RUNLOG:-/export3/obasit/ClusterMoE/mtp_pred/logs/stage10_run.log}"
PHASE_TIMEOUT_S="${PHASE_TIMEOUT_S:-86400}"   # 24h/workload cap (2000 short prompts)

mkdir -p "$TRACE_ROOT" "$SUMMARY_DIR" "$(dirname "$RUNLOG")"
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
  if [ -n "$apis" ]; then kill -9 $apis 2>/dev/null; sleep 3; fi
  for i in $(seq 1 15); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
    if [ "${used:-9999}" -lt 200 ]; then break; fi
    sleep 3
  done
}

run_workload() {
  local wl="$1"
  local trace_dir="${TRACE_ROOT}/${wl}"
  local file="${WORKLOAD_DIR}/${wl}_verify.jsonl"

  if [ ! -s "$file" ]; then
    log "!!! workload=${wl} missing workload file ${file}, skipping"
    return 1
  fi

  log "=== workload=${wl} starting (K=${K} force_zero_accept=${FORCE_ZERO_ACCEPT} skip=${SKIP_N}) ==="
  mkdir -p "$trace_dir"
  local server_log="/export3/obasit/ClusterMoE/mtp_pred/logs/serve_stage10_${wl}.log"
  rm -f "$server_log"
  MTP_TRACE_GATE_INPUT_MODE=none \
  MTP_TRACE_PROB_MODE=topm_ids \
  MTP_TRACE_PROB_TOP_M=32 \
    nohup ./serve.sh "stage10_${wl}" "$K" "$trace_dir" "$FORCE_ZERO_ACCEPT" \
    > "$server_log" 2>&1 &
  disown

  if ! wait_ready "$server_log"; then
    log "!!! workload=${wl} server failed to start, skipping"
    tail -40 "$server_log" | tee -a "$RUNLOG"
    stop_server_and_wait
    return 1
  fi
  log "workload=${wl} server ready"

  local skip_args=()
  [[ "$SKIP_N" -gt 0 ]] && skip_args=(--skip "$SKIP_N")

  timeout "${PHASE_TIMEOUT_S}" /home/obasit/miniconda3/envs/vllm-moe/bin/python collect_traces.py \
    --workload "$file" --mode bs1 --endpoint chat --no-thinking \
    "${skip_args[@]}" \
    --summary-path "${SUMMARY_DIR}/${wl}_verify_summary.json" \
    >> "$RUNLOG" 2>&1
  local ec=$?
  log "workload=${wl} collection done (exit=${ec})"

  stop_server_and_wait
  log "=== workload=${wl} finished, trace_dir=${trace_dir} size=$(du -sh "$trace_dir" 2>/dev/null | cut -f1) ==="
}

WORKLOADS="${WORKLOADS:-codegen sharegpt wildchat}"
log "=== STAGE 10 COLLECTION START (skip=${SKIP_N}, workloads=${WORKLOADS}) ==="
for wl in ${WORKLOADS}; do
  run_workload "$wl"
done
log "=== STAGE 10 FULL COLLECTION DONE ==="
du -sh "$TRACE_ROOT"/* 2>&1 | tee -a "$RUNLOG"
nvidia-smi --query-gpu=index,memory.used --format=csv | tee -a "$RUNLOG"

log "=== EXIT CRITERION CHECK ==="
/home/obasit/miniconda3/envs/vllm-moe/bin/python - << PYEOF | tee -a "$RUNLOG"
import json, glob
ok = True
for f in sorted(glob.glob("${SUMMARY_DIR}/*_verify_summary.json")):
    d = json.load(open(f))
    n_req = d.get("n_requests", 0)
    frac_stop = d.get("frac_finished_stop", 0.0)
    n_fail = d.get("n_fail", -1)
    if n_req == 0:
        status = "SKIP"
    else:
        status = "PASS" if (n_fail == 0 and frac_stop >= 0.80) else "FAIL"
        if status == "FAIL":
            ok = False
    print(f"{status}  {f.split('/')[-1]:50s} n_requests={n_req} n_fail={n_fail} frac_stop={frac_stop:.3f}")
print("OVERALL:", "PASS" if ok else "FAIL -- see above")
PYEOF

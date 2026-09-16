#!/usr/bin/env bash
# Stage 9 full collection at the user-set request counts (2026-09-16):
# verify = 1000 requests/dataset; draft_only = 200 requests/dataset, a
# STRICT PREFIX of the same 1000 (same prompts, same order) -- mirrors how
# Stage 8 only re-collected a subset of Stage 5's requests under
# force_zero_accept rather than the full corpus. Workload files built by
# prepare_workloads_stage9_capped.py. One server launch per (mode,
# workload), single phase (the file already has the exact request list),
# --skip-based resume, generous configurable timeout.
#
# Usage:
#   ./run_stage9_capped.sh <verify|draft_only> [--skip N]
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="${1:?usage: run_stage9_capped.sh <verify|draft_only> [--skip N]}"
shift || true
SKIP_N="0"
if [[ "${1:-}" == "--skip" ]]; then
  SKIP_N="${2:?--skip requires a value}"
fi

case "$MODE" in
  verify) FORCE_ZERO_ACCEPT=0 ;;
  draft_only) FORCE_ZERO_ACCEPT=1 ;;
  *) echo "mode must be 'verify' or 'draft_only', got '$MODE'" >&2; exit 1 ;;
esac
K=8

WORKLOAD_DIR="${WORKLOAD_DIR:-/export3/obasit/ClusterMoE/mtp_pred/workloads/stage9_capped}"
TRACE_ROOT="${TRACE_ROOT:-/export3/obasit/ClusterMoE/mtp_pred/traces/stage9/${MODE}}"
SUMMARY_DIR="${SUMMARY_DIR:-/export3/obasit/ClusterMoE/mtp_pred/stage9_summaries}"
RUNLOG="${RUNLOG:-/export3/obasit/ClusterMoE/mtp_pred/logs/stage9_${MODE}_run.log}"

if [[ "$MODE" == "draft_only" ]]; then
  PHASE_TIMEOUT_S="${PHASE_TIMEOUT_S:-43200}"   # 12h/workload cap
else
  PHASE_TIMEOUT_S="${PHASE_TIMEOUT_S:-64800}"   # 18h/workload cap
fi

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
  local file="${WORKLOAD_DIR}/${wl}_${MODE}.jsonl"

  if [ ! -s "$file" ]; then
    log "!!! mode=${MODE} workload=${wl} missing workload file ${file}, skipping"
    return 1
  fi

  log "=== mode=${MODE} workload=${wl} starting (K=${K} force_zero_accept=${FORCE_ZERO_ACCEPT} skip=${SKIP_N}) ==="
  mkdir -p "$trace_dir"
  local server_log="/export3/obasit/ClusterMoE/mtp_pred/logs/serve_stage9_${MODE}_${wl}.log"
  rm -f "$server_log"
  MTP_TRACE_GATE_INPUT_MODE=none \
  MTP_TRACE_PROB_MODE=topm_ids \
  MTP_TRACE_PROB_TOP_M=32 \
    nohup ./serve.sh "stage9_${MODE}_${wl}" "$K" "$trace_dir" "$FORCE_ZERO_ACCEPT" \
    > "$server_log" 2>&1 &
  disown

  if ! wait_ready "$server_log"; then
    log "!!! mode=${MODE} workload=${wl} server failed to start, skipping"
    tail -40 "$server_log" | tee -a "$RUNLOG"
    stop_server_and_wait
    return 1
  fi
  log "mode=${MODE} workload=${wl} server ready"

  local skip_args=()
  [[ "$SKIP_N" -gt 0 ]] && skip_args=(--skip "$SKIP_N")

  timeout "${PHASE_TIMEOUT_S}" /home/obasit/miniconda3/envs/vllm-moe/bin/python collect_traces.py \
    --workload "$file" --mode bs1 --endpoint chat --no-thinking \
    "${skip_args[@]}" \
    --summary-path "${SUMMARY_DIR}/${wl}_${MODE}_summary.json" \
    >> "$RUNLOG" 2>&1
  local ec=$?
  log "mode=${MODE} workload=${wl} collection done (exit=${ec})"

  stop_server_and_wait
  log "=== mode=${MODE} workload=${wl} finished, trace_dir=${trace_dir} size=$(du -sh "$trace_dir" 2>/dev/null | cut -f1) ==="
}

log "=== STAGE 9 (${MODE}) FULL COLLECTION START (skip=${SKIP_N}) ==="
for wl in codegen sharegpt wildchat; do
  run_workload "$wl"
done
log "=== STAGE 9 (${MODE}) FULL COLLECTION DONE ==="
du -sh "$TRACE_ROOT"/* 2>&1 | tee -a "$RUNLOG"
nvidia-smi --query-gpu=index,memory.used --format=csv | tee -a "$RUNLOG"

log "=== EXIT CRITERION CHECK (mode=${MODE}) ==="
/home/obasit/miniconda3/envs/vllm-moe/bin/python - << PYEOF | tee -a "$RUNLOG"
import json, glob
ok = True
for f in sorted(glob.glob("${SUMMARY_DIR}/*_${MODE}_summary.json")):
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

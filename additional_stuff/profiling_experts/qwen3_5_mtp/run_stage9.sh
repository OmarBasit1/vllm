#!/usr/bin/env bash
# Stage 9: K=8 MTP expert traces, two decode modes, top-32 soft probabilities
# with expert IDs. See COLLECTION_PLAN_K8.md for the full spec. Modeled on
# run_stage5.sh / run_stage8.sh: one server launch per (workload, mode),
# fresh phase then reissued phase, both bs=1 sequential chat-endpoint with
# thinking disabled and a generous per-phase timeout (a hardcoded cap killed
# a Stage 5 phase mid-run; see PROGRESS.md session 8).
#
# Usage:
#   ./run_stage9.sh <mode> [pilot_limit]
#     mode        - "verify" (K=8, normal spec decode) or "draft_only"
#                   (K=8, force_zero_accept=1). Order per the plan: verify
#                   first (cheaper, predictor-relevant), then draft_only.
#     pilot_limit - if set, passed as --limit to collect_traces.py for every
#                   phase (pilot runs; omit for the full collection).
#
# Env overrides: PHASE_TIMEOUT_S (default 12h), SKIP_WORKLOADS (space-
# separated names already handled), TRACE_ROOT / WORKLOAD_DIR / SUMMARY_DIR
# / RUNLOG (default to the stage9 paths below).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="${1:?usage: run_stage9.sh <verify|draft_only> [pilot_limit]}"
PILOT_LIMIT="${2:-0}"
case "$MODE" in
  verify) FORCE_ZERO_ACCEPT=0 ;;
  draft_only) FORCE_ZERO_ACCEPT=1 ;;
  *) echo "mode must be 'verify' or 'draft_only', got '$MODE'" >&2; exit 1 ;;
esac
K=8

WORKLOAD_DIR="${WORKLOAD_DIR:-/export3/obasit/ClusterMoE/mtp_pred/workloads/stage9}"
TRACE_ROOT="${TRACE_ROOT:-/export3/obasit/ClusterMoE/mtp_pred/traces/stage9/${MODE}}"
SUMMARY_DIR="${SUMMARY_DIR:-/export3/obasit/ClusterMoE/mtp_pred/stage9_summaries}"
RUNLOG="${RUNLOG:-/export3/obasit/ClusterMoE/mtp_pred/logs/stage9_${MODE}_run.log}"

# Generous by design (S6.2: "a hardcoded 4h timeout silently killed a phase
# at 475/500 requests in an earlier run"). draft_only is ~2x slower per
# committed token than verify at K=8 (full verify pass + doubled draft
# chain per token), so give it more room by default.
if [[ "$MODE" == "draft_only" ]]; then
  PHASE_TIMEOUT_S="${PHASE_TIMEOUT_S:-64800}"   # 18h
else
  PHASE_TIMEOUT_S="${PHASE_TIMEOUT_S:-43200}"   # 12h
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
  if [ -n "$apis" ]; then kill -TERM $apis 2>/dev/null; sleep 5; fi
  for i in $(seq 1 15); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
    if [ "${used:-9999}" -lt 200 ]; then break; fi
    sleep 3
  done
}

run_phase() {
  local name="$1" phase="$2"
  local file="${WORKLOAD_DIR}/${name}_${phase}.jsonl"
  if [ ! -s "$file" ]; then
    log "workload=${name} mode=${MODE} phase=${phase} SKIPPED (no workload file)"
    return 0
  fi
  local extra_args=()
  if [[ "$PILOT_LIMIT" -gt 0 ]]; then
    extra_args=(--limit "$PILOT_LIMIT")
  fi
  log "workload=${name} mode=${MODE} phase=${phase} starting (timeout=${PHASE_TIMEOUT_S}s limit=${PILOT_LIMIT})"
  timeout "${PHASE_TIMEOUT_S}" /home/obasit/miniconda3/envs/vllm-moe/bin/python collect_traces.py \
    --workload "$file" --mode bs1 --endpoint chat --no-thinking \
    --summary-path "${SUMMARY_DIR}/${name}_${MODE}_${phase}_summary.json" \
    "${extra_args[@]}" \
    >> "$RUNLOG" 2>&1
  local ec=$?
  log "workload=${name} mode=${MODE} phase=${phase} done (exit=${ec})"
}

run_workload() {
  local name="$1"
  local trace_dir="${TRACE_ROOT}/${name}"

  log "=== workload=${name} mode=${MODE} starting (K=${K} force_zero_accept=${FORCE_ZERO_ACCEPT}) ==="
  mkdir -p "$trace_dir"
  local server_log="/export3/obasit/ClusterMoE/mtp_pred/logs/serve_stage9_${MODE}_${name}.log"
  rm -f "$server_log"
  MTP_TRACE_GATE_INPUT_MODE=none \
  MTP_TRACE_PROB_MODE=topm_ids \
  MTP_TRACE_PROB_TOP_M=32 \
    nohup ./serve.sh "stage9_${MODE}_${name}" "$K" "$trace_dir" "$FORCE_ZERO_ACCEPT" \
    > "$server_log" 2>&1 &
  disown

  if ! wait_ready "$server_log"; then
    log "!!! workload=${name} mode=${MODE} server failed to start, skipping"
    tail -40 "$server_log" | tee -a "$RUNLOG"
    stop_server_and_wait
    return 1
  fi
  log "workload=${name} mode=${MODE} server ready"

  run_phase "$name" fresh
  run_phase "$name" reissued

  stop_server_and_wait
  log "=== workload=${name} mode=${MODE} finished, trace_dir=${trace_dir} size=$(du -sh "$trace_dir" 2>/dev/null | cut -f1) ==="
}

log "=== STAGE 9 (${MODE}) COLLECTION START (pilot_limit=${PILOT_LIMIT}) ==="
SKIP_WORKLOADS="${SKIP_WORKLOADS:-}"
for wl in codegen sharegpt wildchat; do
  case " ${SKIP_WORKLOADS} " in
    *" ${wl} "*) log "=== workload=${wl} SKIPPED (already handled) ===" ;;
    *) run_workload "$wl" ;;
  esac
done
log "=== STAGE 9 (${MODE}) COLLECTION DONE ==="
du -sh "$TRACE_ROOT"/* 2>&1 | tee -a "$RUNLOG"
nvidia-smi --query-gpu=index,memory.used --format=csv | tee -a "$RUNLOG"

# Exit-criterion check (plan S6.3): zero failures, >=80% finish_reason==stop
# per phase (project's bar, lowered from 90% by the user for long chat
# replies -- see PROGRESS.md). A summary with n_requests==0 means the phase
# had no rows resolved here, not a failure.
log "=== EXIT CRITERION CHECK (mode=${MODE}) ==="
/home/obasit/miniconda3/envs/vllm-moe/bin/python - << PYEOF | tee -a "$RUNLOG"
import json, glob
ok = True
for f in sorted(glob.glob("${SUMMARY_DIR}/*_${MODE}_*_summary.json")):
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

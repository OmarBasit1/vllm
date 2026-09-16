#!/usr/bin/env bash
# Stage 8: base-only, fresh-drafter-every-iteration re-collection of the
# Stage 5 predictor test split (534 of 540 test requests; 6 excluded for an
# ambiguous sharegpt identity -- see select_stage8_requests.py). Same server
# config as Stage 5 (K=4, TP=2, --enforce-eager, gate_input_mode=every_n)
# plus force_zero_accept=1, so the rejection sampler always rejects every
# draft and exactly one token/iteration commits, intended to approximate
# plain K=0 greedy decoding while the drafter still runs its full 4-step
# chain every iteration, producing a full, uncorrupted anchor per iteration
# instead of only at Stage 5's chain-start points. NOT actually verified
# byte-identical to K=0: validate_stage8.sh's own report found only 1/9
# prompts matched exactly (see stage8_validation/validation_report.json and
# PROGRESS.md's Stage 8 section) -- re-checked at K=8 in Stage 9
# (2026-09-16), same result (0/3 matched). Treat this mode's output as a
# real, self-consistent greedy generation, not as proven identical to a
# separate K=0 run of the same prompt.
set -uo pipefail

HERE=/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
WORKLOAD_DIR=/export3/obasit/ClusterMoE/mtp_pred/workloads/stage8
TRACE_ROOT=/export3/obasit/ClusterMoE/mtp_pred/traces/stage8_baseonly
SUMMARY_DIR=/export3/obasit/ClusterMoE/mtp_pred/stage8_summaries
RUNLOG=/export3/obasit/ClusterMoE/mtp_pred/logs/stage8_run.log

# Set conservatively high: force_zero_accept means every completion token
# costs a full K=4 verify pass instead of Stage 5's partial multi-token
# acceptance, so per-request cost is higher even with ~6x fewer requests.
# Calibrate down using validate_stage8.sh's observed tokens/s if desired --
# not required for correctness.
PHASE_TIMEOUT_S=21600   # 6h hard cap per phase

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

run_phase() {
  local name="$1" phase="$2"
  local file="${WORKLOAD_DIR}/${name}_baseonly_${phase}.jsonl"
  if [ ! -s "$file" ]; then
    log "workload=${name} phase=${phase} SKIPPED (no test-split requests resolved here)"
    return 0
  fi
  log "workload=${name} phase=${phase} starting (timeout=${PHASE_TIMEOUT_S}s)"
  timeout "${PHASE_TIMEOUT_S}" /home/obasit/miniconda3/envs/vllm-moe/bin/python collect_traces.py \
    --workload "$file" --mode bs1 --endpoint chat --no-thinking \
    --summary-path "${SUMMARY_DIR}/${name}_baseonly_${phase}_summary.json" \
    >> "$RUNLOG" 2>&1
  log "workload=${name} phase=${phase} done (exit=$?)"
}

run_workload() {
  local name="$1"
  local trace_dir="${TRACE_ROOT}/${name}"

  log "=== workload=${name} starting ==="
  mkdir -p "$trace_dir"
  local server_log="/export3/obasit/ClusterMoE/mtp_pred/logs/serve_stage8_${name}.log"
  rm -f "$server_log"
  nohup ./serve.sh "stage8_${name}" 4 "$trace_dir" 1 > "$server_log" 2>&1 &
  disown

  if ! wait_ready "$server_log"; then
    log "!!! workload=${name} server failed to start, skipping"
    tail -40 "$server_log" | tee -a "$RUNLOG"
    stop_server_and_wait
    return 1
  fi
  log "workload=${name} server ready"

  run_phase "$name" fresh
  run_phase "$name" reissued

  stop_server_and_wait
  log "=== workload=${name} finished, trace_dir=${trace_dir} size=$(du -sh "$trace_dir" 2>/dev/null | cut -f1) ==="
}

log "=== STAGE 8 COLLECTION START ==="
SKIP_WORKLOADS="${SKIP_WORKLOADS:-}"
for wl in sharegpt codegen wildchat; do
  case " ${SKIP_WORKLOADS} " in
    *" ${wl} "*) log "=== workload=${wl} SKIPPED (already handled) ===" ;;
    *) run_workload "$wl" ;;
  esac
done
log "=== STAGE 8 COLLECTION DONE ==="
du -sh "$TRACE_ROOT"/* 2>&1 | tee -a "$RUNLOG"
nvidia-smi --query-gpu=index,memory.used --format=csv | tee -a "$RUNLOG"

# Exit-criterion check: zero failures and >=90% finish_reason==stop, per
# phase. A summary with n_requests==0 is a legitimate empty selection (no
# test-split ids landed in that phase) -- treated as SKIP, not a 0/0 FAIL.
log "=== EXIT CRITERION CHECK ==="
/home/obasit/miniconda3/envs/vllm-moe/bin/python - << 'PYEOF' | tee -a "$RUNLOG"
import json, glob
ok = True
for f in sorted(glob.glob("/export3/obasit/ClusterMoE/mtp_pred/stage8_summaries/*_summary.json")):
    d = json.load(open(f))
    n_req = d.get("n_requests", 0)
    frac_stop = d.get("frac_finished_stop", 0.0)
    n_fail = d.get("n_fail", -1)
    if n_req == 0:
        status = "SKIP"
    else:
        status = "PASS" if (n_fail == 0 and frac_stop >= 0.90) else "FAIL"
        if status == "FAIL":
            ok = False
    print(f"{status}  {f.split('/')[-1]:40s} n_requests={n_req} n_fail={n_fail} frac_stop={frac_stop:.3f}")
print("OVERALL:", "PASS" if ok else "FAIL -- see above")
PYEOF

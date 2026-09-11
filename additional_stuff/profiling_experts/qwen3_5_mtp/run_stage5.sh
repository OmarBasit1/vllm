#!/usr/bin/env bash
# Stage 5: chat-path, EOS-terminated, bs=1-only re-collection that REPLACES
# the Stage 3 corpus. For each of {sharegpt, codegen, wildchat}: one server
# launch, fresh-500 phase first (delivers the user's headline ask even on an
# early abort), then the reissued-700 phase, both bs=1 sequential, both on
# /v1/chat/completions with thinking disabled. Same server config as Stage 3
# (K=4, TP=2, --enforce-eager, gate_input_mode=every_n) so the corpora stay
# feature-compatible. See PLAN.md "Addendum (2026-09-08)" Stage 5.
set -uo pipefail

HERE=/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
WORKLOAD_DIR=/export3/obasit/ClusterMoE/mtp_pred/workloads/stage5
TRACE_ROOT=/export3/obasit/ClusterMoE/mtp_pred/traces/stage5
SUMMARY_DIR=/export3/obasit/ClusterMoE/mtp_pred/stage5_summaries
RUNLOG=/export3/obasit/ClusterMoE/mtp_pred/logs/stage5_run.log

# Generous per-phase timeout. Original estimate (~10-11h total) assumed
# ~350 avg completion tokens; observed reality on ShareGPT was ~950 (2.7x),
# which caused the original 4h cap to kill the fresh phase mid-run (475/500
# done, exit=124) and would have killed reissued (700 reqs, ~6h needed) the
# same way. Bumped with a large safety margin -- see PROGRESS.md session 8.
PHASE_TIMEOUT_S=43200   # 12h hard cap per phase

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

  log "=== workload=${name} starting ==="
  mkdir -p "$trace_dir"
  local server_log="/export3/obasit/ClusterMoE/mtp_pred/logs/serve_stage5_${name}.log"
  rm -f "$server_log"
  nohup ./serve.sh "stage5_${name}" 4 "$trace_dir" > "$server_log" 2>&1 &
  disown

  if ! wait_ready "$server_log"; then
    log "!!! workload=${name} server failed to start, skipping"
    tail -40 "$server_log" | tee -a "$RUNLOG"
    stop_server_and_wait
    return 1
  fi
  log "workload=${name} server ready"

  local fresh_file="${WORKLOAD_DIR}/${name}_fresh.jsonl"
  local reissued_file="${WORKLOAD_DIR}/${name}_reissued.jsonl"

  log "workload=${name} phase=fresh starting (timeout=${PHASE_TIMEOUT_S}s)"
  timeout "${PHASE_TIMEOUT_S}" /home/obasit/miniconda3/envs/vllm-moe/bin/python collect_traces.py \
    --workload "$fresh_file" --mode bs1 --endpoint chat --no-thinking \
    --summary-path "${SUMMARY_DIR}/${name}_fresh_summary.json" \
    >> "$RUNLOG" 2>&1
  log "workload=${name} phase=fresh done (exit=$?)"

  log "workload=${name} phase=reissued starting (timeout=${PHASE_TIMEOUT_S}s)"
  timeout "${PHASE_TIMEOUT_S}" /home/obasit/miniconda3/envs/vllm-moe/bin/python collect_traces.py \
    --workload "$reissued_file" --mode bs1 --endpoint chat --no-thinking \
    --summary-path "${SUMMARY_DIR}/${name}_reissued_summary.json" \
    >> "$RUNLOG" 2>&1
  log "workload=${name} phase=reissued done (exit=$?)"

  stop_server_and_wait
  log "=== workload=${name} finished, trace_dir=${trace_dir} size=$(du -sh "$trace_dir" 2>/dev/null | cut -f1) ==="
}

log "=== STAGE 5 COLLECTION START ==="
# SKIP_WORKLOADS: space-separated names to skip (used to resume after
# sharegpt was handled manually outside this script -- see PROGRESS.md
# session 8). Unset/empty runs the full sharegpt/codegen/wildchat sequence.
SKIP_WORKLOADS="${SKIP_WORKLOADS:-}"
for wl in sharegpt codegen wildchat; do
  case " ${SKIP_WORKLOADS} " in
    *" ${wl} "*) log "=== workload=${wl} SKIPPED (already handled) ===" ;;
    *) run_workload "$wl" ;;
  esac
done
log "=== STAGE 5 COLLECTION DONE ==="
du -sh "$TRACE_ROOT"/* 2>&1 | tee -a "$RUNLOG"
nvidia-smi --query-gpu=index,memory.used --format=csv | tee -a "$RUNLOG"

# Exit-criterion check: zero failures and >=90% finish_reason==stop, per phase.
log "=== EXIT CRITERION CHECK ==="
/home/obasit/miniconda3/envs/vllm-moe/bin/python - << 'PYEOF' | tee -a "$RUNLOG"
import json, glob
ok = True
for f in sorted(glob.glob("/export3/obasit/ClusterMoE/mtp_pred/stage5_summaries/*.json")):
    d = json.load(open(f))
    frac_stop = d.get("frac_finished_stop", 0.0)
    n_fail = d.get("n_fail", -1)
    status = "PASS" if (n_fail == 0 and frac_stop >= 0.90) else "FAIL"
    if status == "FAIL":
        ok = False
    print(f"{status}  {f.split('/')[-1]:40s} n_fail={n_fail} frac_stop={frac_stop:.3f}")
print("OVERALL:", "PASS" if ok else "FAIL -- see above")
PYEOF

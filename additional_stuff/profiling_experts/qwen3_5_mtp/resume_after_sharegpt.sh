#!/usr/bin/env bash
# Waits for the manually-launched sharegpt_reissued collect_traces.py (pid
# passed as $1) to finish, verifies its summary, cleanly stops the sharegpt
# server, then launches run_stage5.sh for the remaining workloads
# (codegen, wildchat) via SKIP_WORKLOADS. See PROGRESS.md session 8.
set -uo pipefail

HERE=/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
RUNLOG=/export3/obasit/ClusterMoE/mtp_pred/logs/stage5_run.log
COLLECTOR_PID="${1:?usage: resume_after_sharegpt.sh <collect_traces.py pid>}"

log() { echo "[$(date +%Y-%m-%dT%H:%M:%S)] $*" | tee -a "$RUNLOG"; }

log "resume_after_sharegpt: waiting for collect_traces.py pid=${COLLECTOR_PID} (sharegpt_reissued) to exit"
while kill -0 "$COLLECTOR_PID" 2>/dev/null; do
  sleep 30
done
log "resume_after_sharegpt: sharegpt_reissued collector process exited"

SUMMARY=/export3/obasit/ClusterMoE/mtp_pred/stage5_summaries/sharegpt_reissued_summary.json
if [ -f "$SUMMARY" ]; then
  log "resume_after_sharegpt: summary found -> $(cat "$SUMMARY" | tr -d '\n' | head -c 400)"
else
  log "resume_after_sharegpt: !!! no summary written, sharegpt_reissued may have crashed -- check ${RUNLOG} and server log"
fi

cd "$HERE"
log "resume_after_sharegpt: stopping sharegpt server"
pkill -TERM -f "vllm serve" 2>/dev/null
sleep 3
for i in $(seq 1 30); do
  if ! pgrep -f "VLLM::EngineCore" >/dev/null 2>&1; then break; fi
  sleep 2
done
apis=$(pgrep -f "vllm serve" || true)
if [ -n "$apis" ]; then kill -TERM $apis 2>/dev/null; sleep 5; fi
for i in $(seq 1 15); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
  if [ "${used:-9999}" -lt 200 ]; then break; fi
  sleep 3
done
log "resume_after_sharegpt: server stopped, GPUs idle"

log "resume_after_sharegpt: launching run_stage5.sh for codegen + wildchat (SKIP_WORKLOADS=sharegpt)"
SKIP_WORKLOADS=sharegpt nohup ./run_stage5.sh >> /export3/obasit/ClusterMoE/mtp_pred/logs/stage5_run_stdout.log 2>&1 &
disown
log "resume_after_sharegpt: launched, bg pid=$!"

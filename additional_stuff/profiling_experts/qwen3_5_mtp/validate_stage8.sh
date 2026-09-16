#!/usr/bin/env bash
# Stage 8 pre-flight validation: prove that K=4 + force_zero_accept produces
# byte-identical output to plain K=0 greedy decoding on a small fixed set of
# prompts, before spending GPU time on the full ~540-request collection.
# Duplicates run_stage5.sh's log/wait_ready/stop_server_and_wait rather than
# refactoring it into a shared file, to keep the working Stage 5 script
# untouched.
set -uo pipefail

HERE=/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
OUT_DIR=/export3/obasit/ClusterMoE/mtp_pred/stage8_validation
LOG_DIR=/export3/obasit/ClusterMoE/mtp_pred/logs
RUNLOG="${OUT_DIR}/validate_run.log"
PYBIN=/home/obasit/miniconda3/envs/vllm-moe/bin/python

mkdir -p "$OUT_DIR" "$LOG_DIR"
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

log "=== STAGE 8 VALIDATION START ==="

log "=== launching baseline (K=0) server ==="
server_log="${LOG_DIR}/serve_validate_k0.log"
rm -f "$server_log"
nohup ./serve.sh validate_k0 0 "" > "$server_log" 2>&1 &
disown
if ! wait_ready "$server_log"; then
  log "!!! K=0 server failed to start"
  tail -40 "$server_log" | tee -a "$RUNLOG"
  stop_server_and_wait
  exit 1
fi
log "K=0 server ready"
"$PYBIN" validate_stage8_byteidentical.py --base-url http://127.0.0.1:9010 --out "${OUT_DIR}/k0_responses.json" 2>&1 | tee -a "$RUNLOG"
stop_server_and_wait

log "=== launching K=4 + force_zero_accept server ==="
server_log="${LOG_DIR}/serve_validate_k4fz.log"
rm -f "$server_log"
nohup ./serve.sh validate_k4fz 4 "" 1 > "$server_log" 2>&1 &
disown
if ! wait_ready "$server_log"; then
  log "!!! K=4+force_zero_accept server failed to start"
  tail -40 "$server_log" | tee -a "$RUNLOG"
  stop_server_and_wait
  exit 1
fi
log "K=4+force_zero_accept server ready"
"$PYBIN" validate_stage8_byteidentical.py --base-url http://127.0.0.1:9010 --out "${OUT_DIR}/k4fz_responses.json" 2>&1 | tee -a "$RUNLOG"
stop_server_and_wait

log "=== DIFF ==="
"$PYBIN" - << PYEOF | tee -a "$RUNLOG"
import json
a = json.load(open("${OUT_DIR}/k0_responses.json"))
b = json.load(open("${OUT_DIR}/k4fz_responses.json"))
report = []
for pa, pb in zip(a, b):
    assert pa["prompt"] == pb["prompt"]
    match = pa["text"] == pb["text"]
    first_diff = next((i for i, (x, y) in enumerate(zip(pa["text"], pb["text"])) if x != y), None)
    report.append({
        "prompt": pa["prompt"][:80], "match": match,
        "len_k0": len(pa["text"]), "len_k4fz": len(pb["text"]),
        "first_diff_char": first_diff,
    })
    print(("MATCH   " if match else "DIVERGE "), pa["prompt"][:60])
json.dump(report, open("${OUT_DIR}/validation_report.json", "w"), indent=2)
n_match = sum(r["match"] for r in report)
print(f"{n_match}/{len(report)} byte-identical")
PYEOF

log "=== STAGE 8 VALIDATION DONE -- see ${OUT_DIR}/validation_report.json ==="

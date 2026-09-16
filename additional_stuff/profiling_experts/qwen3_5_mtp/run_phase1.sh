#!/usr/bin/env bash
# Decision 7k Phase 1 screening queue: runs a fixed sequence of
# stage7.phase1_screen invocations on one GPU, one H, logging each to its
# own file. usage: ./run_phase1.sh <cuda device> <H>
set -uo pipefail
cd /export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
DEV="$1"; H="$2"
PY=/home/obasit/miniconda3/envs/vllm-moe/bin/python
OUT=/export3/obasit/ClusterMoE/mtp_pred/phase1
LOG=/export3/obasit/ClusterMoE/mtp_pred/logs
mkdir -p "$OUT" "$LOG"

run() {
  local name="$1"; shift
  echo "=== H${H} ${name} starting $(date +%H:%M:%S) ===" | tee -a "$LOG/phase1_H${H}_queue.log"
  $PY -m stage7.phase1_screen --cache-root /export3/obasit/ClusterMoE/mtp_pred/horizon_cache \
    --H "$H" --device "$DEV" --out "$OUT/H${H}_${name}.json" "$@" \
    > "$LOG/phase1_H${H}_${name}.log" 2>&1
  echo "=== H${H} ${name} exit=$? $(date +%H:%M:%S) ===" | tee -a "$LOG/phase1_H${H}_queue.log"
}

# 1a: each extra input alone
run 1a_history      --extras history
run 1a_draft_ids    --extras draft_ids
run 1a_drafter_topk --extras drafter_topk

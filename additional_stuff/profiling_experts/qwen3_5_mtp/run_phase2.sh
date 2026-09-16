#!/usr/bin/env bash
# Decision 7k Phase 2: bigger-model sweep, one GPU, one H, a fixed sequence
# of sizes at the v1 recipe (dropout 0.1, lr 3e-4, bs 512).
# usage: ./run_phase2.sh <cuda device> <H>
set -uo pipefail
cd /export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
DEV="$1"; H="$2"
PY=/home/obasit/miniconda3/envs/vllm-moe/bin/python
OUT=/export3/obasit/ClusterMoE/mtp_pred/phase2
LOG=/export3/obasit/ClusterMoE/mtp_pred/logs
mkdir -p "$OUT" "$LOG"

run() {
  local hidden="$1" depth="$2" lr="$3" name="$4"
  echo "=== H${H} ${name} starting $(date +%H:%M:%S) ===" | tee -a "$LOG/phase2_H${H}_queue.log"
  $PY -m stage7.phase2_bigger --cache-root /export3/obasit/ClusterMoE/mtp_pred/horizon_cache \
    --H "$H" --device "$DEV" --hidden "$hidden" --depth "$depth" --lr "$lr" \
    --out "$OUT/H${H}_${name}.json" \
    > "$LOG/phase2_H${H}_${name}.log" 2>&1
  echo "=== H${H} ${name} exit=$? $(date +%H:%M:%S) ===" | tee -a "$LOG/phase2_H${H}_queue.log"
}

run 4096 4 3e-4 4096x4
run 6144 3 3e-4 6144x3
run 8192 2 3e-4 8192x2
run 8192 3 3e-4 8192x3
run 8192 4 3e-4 8192x4

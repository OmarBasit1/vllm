#!/usr/bin/env bash
# Soft-routing-input screen, H=1 only (user: verify new inputs on H=1).
# usage: ./run_phase_soft.sh <cuda device> <tag> <variants>
set -uo pipefail
cd /export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
DEV="$1"; TAG="$2"; VARIANTS="$3"
PY=/home/obasit/miniconda3/envs/vllm-moe/bin/python
OUT=/export3/obasit/ClusterMoE/mtp_pred/phase_soft
LOG=/export3/obasit/ClusterMoE/mtp_pred/logs
mkdir -p "$OUT" "$LOG"
$PY -m stage7.phase_extras_screen --cache-root /export3/obasit/ClusterMoE/mtp_pred/horizon_cache_v5 \
  --H 1 --device "$DEV" --variants "$VARIANTS" --out "$OUT/${TAG}.json" \
  > "$LOG/phase_soft_${TAG}.log" 2>&1
echo "${TAG} exit=$?" >> "$LOG/phase_soft_queue.log"

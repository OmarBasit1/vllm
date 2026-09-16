#!/usr/bin/env bash
# Code-review follow-up: feature (current_topk vs last_accepted_topk) x loss
# (BCE vs listwise) screen at the deployed 4096x3 recipe, on the fixed cache.
# usage: ./run_phase_review.sh <cuda device> <H>
set -uo pipefail
cd /export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
DEV="$1"; H="$2"
PY=/home/obasit/miniconda3/envs/vllm-moe/bin/python
OUT=/export3/obasit/ClusterMoE/mtp_pred/phase_review
LOG=/export3/obasit/ClusterMoE/mtp_pred/logs
mkdir -p "$OUT" "$LOG"
$PY -m stage7.phase_review_screen --cache-root /export3/obasit/ClusterMoE/mtp_pred/horizon_cache_v2 \
  --H "$H" --device "$DEV" --out "$OUT/H${H}.json" \
  > "$LOG/phase_review_H${H}.log" 2>&1
echo "H=${H} exit=$?" >> "$LOG/phase_review_queue.log"

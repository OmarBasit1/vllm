#!/usr/bin/env bash
# Code-review round 2: re-test draft_ids / history (both were screened on
# stale data in Phase 1) and the new all-accepted-rows variant, against the
# adopted last_accepted_topk baseline.
# usage: ./run_phase_extras.sh <cuda device> <H>
set -uo pipefail
cd /export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
DEV="$1"; H="$2"
PY=/home/obasit/miniconda3/envs/vllm-moe/bin/python
OUT=/export3/obasit/ClusterMoE/mtp_pred/phase_extras
LOG=/export3/obasit/ClusterMoE/mtp_pred/logs
mkdir -p "$OUT" "$LOG"
$PY -m stage7.phase_extras_screen --cache-root /export3/obasit/ClusterMoE/mtp_pred/horizon_cache_v3 \
  --H "$H" --device "$DEV" --out "$OUT/H${H}.json" \
  > "$LOG/phase_extras_H${H}.log" 2>&1
echo "H=${H} exit=$?" >> "$LOG/phase_extras_queue.log"

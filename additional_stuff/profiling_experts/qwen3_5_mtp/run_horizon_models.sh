#!/usr/bin/env bash
# Decision 7j: per-token expert-routing models for H=1..4, one queue per GPU.
# usage: ./run_horizon_models.sh <cuda device> <H> [<H> ...]
set -uo pipefail
cd /export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
DEV="$1"; shift
for H in "$@"; do
  /home/obasit/miniconda3/envs/vllm-moe/bin/python -m stage7.horizon_models \
    --cache-root /export3/obasit/ClusterMoE/mtp_pred/horizon_cache \
    --models-root /export2/obasit/ClusterMoE/agents/agents_MTP_pred/models \
    --results-dir /export3/obasit/ClusterMoE/mtp_pred/horizon_models \
    --H "$H" --device "$DEV" > "/export3/obasit/ClusterMoE/mtp_pred/logs/stage7_tokenmodel_H${H}.log" 2>&1
  echo "H=${H} exit=$?" >> /export3/obasit/ClusterMoE/mtp_pred/logs/stage7_tokenmodel_queue.log
done

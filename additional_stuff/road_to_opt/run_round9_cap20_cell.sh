#!/usr/bin/env bash
# agents_road_to_OPT/PLAN.md ROUND 9 -- ONE live cell at cap1229 (20%).
# Forked from run_capacity_sweep.sh's methodology, single-cell so a master
# dispatcher can assign any cell to any free GPU.
#
# Usage: run_round9_cap20_cell.sh CFG_SPEC GPU PORT
#   CFG_SPEC = name:decode_policy:extra_env (colon-spec, extra_env is
#   space-separated KEY=VAL or "-"). Prefill/mixed is always lfu, capacity
#   always 1229 -- both fixed by PLAN.md ROUND 9's design.
set -uo pipefail

SCRIPTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWEEP="$SCRIPTDIR/../chunked_v_non_chunked/run_batch_sweep.sh"
PY=/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python

CFG_SPEC="$1"
GPU="${2:-0}"
PORT="${3:-8000}"

CAP=1229
BUDGET_GB=$($PY -c "print(round(57.9821 * $CAP / 6144, 4))")
EXP_ROOT="${ROUND10_EXP_ROOT:-/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/round9_cap20_live}"
DATASET=/export3/obasit/ClusterMoE/qwen3_coder/traffic_raw/ShareGPT_V3_unfiltered_cleaned_split.json

cname="${CFG_SPEC%%:*}"
rest="${CFG_SPEC#*:}"
env_part="${rest##*:}"
dec_policy="${rest%:*}"

exp_dir="$EXP_ROOT/$cname"
if [ -f "$exp_dir/DONE" ]; then
  echo "[skip] round9/$cname already done"
  exit 0
fi
rm -rf "$exp_dir"; mkdir -p "$exp_dir"

export PYTHONPATH="$SCRIPTDIR${PYTHONPATH:+:$PYTHONPATH}"

env_args=()
if [ "$env_part" != "-" ]; then
  for kv in $env_part; do
    env_args+=("$kv")
  done
fi

PREFETCH_OFF_ARGS="--expert-cache-prefetch-horizon 0 --expert-cache-predict-k 0 --expert-cache-predictor first_k"
export EXPERT_CACHE_EXTRA_ARGS="$PREFETCH_OFF_ARGS --expert-cache-eviction-policy $dec_policy \
  --expert-cache-eviction-policy-prefill lfu --expert-cache-capacity $CAP --expert-cache-budget-gb $BUDGET_GB"
export VLLM_EXPERT_CACHE_STATS_JSON="$exp_dir/stats.json"
export VLLM_EXPERT_CACHE_TRACE="$exp_dir/trace.jsonl"
export VLLM_EXPERT_CACHE_TRACE_ROUTING=1

echo "[$(date +%T)] === ROUND9 cap20 cell $cname (decode=$dec_policy cap=$CAP budget=${BUDGET_GB}GB GPU=$GPU) ==="
env "${env_args[@]}" \
  EXP="$exp_dir" DATASET="$DATASET" DATASET_NAME=sharegpt BATCH_GRID="4" \
  NPROMPTS=100 GPU="$GPU" PORT="$PORT" TEMPERATURE=0 \
  bash "$SWEEP" sweep expert_cache_w1
rc=$?
unset EXPERT_CACHE_EXTRA_ARGS VLLM_EXPERT_CACHE_STATS_JSON VLLM_EXPERT_CACHE_TRACE VLLM_EXPERT_CACHE_TRACE_ROUTING

if [ $rc -eq 0 ] && compgen -G "$exp_dir/results/*_b4.json" > /dev/null; then
  touch "$exp_dir/DONE"
  echo "[$(date +%T)] done  round9/$cname"
else
  echo "[$(date +%T)] FAILED round9/$cname rc=$rc -- see $exp_dir/logs"
fi
exit $rc

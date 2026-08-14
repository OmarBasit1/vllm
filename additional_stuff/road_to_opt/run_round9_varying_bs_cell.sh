#!/usr/bin/env bash
# agents_varying_bs/PLAN.md resumption (2026-08-14) -- ONE live LearnedGapEviction
# cell against a varying_bs_study open-loop trace. Forked from
# varying_bs_study/run_varying_cell.sh, extended to support the
# `policies_learned:LearnedGapEviction` module:Class policy (not in
# run_varying_cell.sh's resolve_policy()) and a prefetch on/off toggle
# (run_varying_cell.sh always forces prefetch off).
#
# Usage: run_round9_varying_bs_cell.sh CFG_SPEC GPU PORT
#   CFG_SPEC = name:workload_jsonl:pf_on|pf_off
set -uo pipefail

SCRIPTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VBS=/export2/obasit/ClusterMoE/varying_bs_study
SWEEP="$VBS/run_batch_sweep_selftimed.sh"
PY=/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python

CFG_SPEC="$1"
GPU="${2:-0}"
PORT="${3:-8000}"

CAP=1843
MAXSEQS=12
BUDGET_GB=$($PY -c "print(round(57.9821 * $CAP / 6144, 4))")
EXP_ROOT_BASE=/export3/obasit/ClusterMoE/experiments/exp54_varying_bs
LGP_TABLE=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/learned_gap_table.npz

IFS=: read -r cname workload pf <<< "$CFG_SPEC"
WORKLOAD="$VBS/$workload"

exp_dir="$EXP_ROOT_BASE/cap${CAP}/$cname"
if [ -f "$exp_dir/DONE" ]; then
  echo "[skip] round9-vbs/$cname already done"
  exit 0
fi
[ -f "$WORKLOAD" ] || { echo "missing workload: $WORKLOAD"; exit 1; }
rm -rf "$exp_dir"; mkdir -p "$exp_dir"

# road_to_opt dir first (policies_learned), then varying_bs_study (harmless,
# no module collision) -- run_batch_sweep_selftimed.sh appends its own
# ClusterMoE-root PYTHONPATH after this, same pattern as every P12 script.
export PYTHONPATH="/export2/obasit/ClusterMoE/vllm-MoE/additional_stuff/road_to_opt:$VBS${PYTHONPATH:+:$PYTHONPATH}"

PF_ARGS=""
if [ "$pf" = "pf_off" ]; then
  PF_ARGS="--expert-cache-prefetch-horizon 0 --expert-cache-predict-k 0 --expert-cache-predictor first_k"
fi
# else pf_on: leave EXPERT_CACHE_COMMON's engine defaults (predict_k=-1,
# prefetch_horizon=1, predictor=hybrid) in effect.

export EXPERT_CACHE_EXTRA_ARGS="$PF_ARGS --expert-cache-eviction-policy policies_learned:LearnedGapEviction \
  --expert-cache-eviction-policy-prefill lfu --expert-cache-capacity $CAP --expert-cache-budget-gb $BUDGET_GB"
export VLLM_EXPERT_CACHE_STATS_JSON="$exp_dir/stats.json"
export VLLM_EXPERT_CACHE_TRACE="$exp_dir/trace.jsonl"
export VLLM_EXPERT_CACHE_TRACE_ROUTING=1
export VLLM_LGP_TABLE="$LGP_TABLE"

echo "[$(date +%T)] === ROUND9-vbs cell $cname (workload=$(basename "$WORKLOAD") pf=$pf cap=$CAP GPU=$GPU) ==="
EXP="$exp_dir" DATASET="$WORKLOAD" DATASET_NAME=custom BATCH_GRID="$MAXSEQS" \
  NPROMPTS="$(wc -l < "$WORKLOAD")" GPU="$GPU" PORT="$PORT" TEMPERATURE=0 SELF_TIMED=1 \
  bash "$SWEEP" sweep expert_cache_w1
rc=$?
unset EXPERT_CACHE_EXTRA_ARGS VLLM_EXPERT_CACHE_STATS_JSON VLLM_EXPERT_CACHE_TRACE \
  VLLM_EXPERT_CACHE_TRACE_ROUTING VLLM_LGP_TABLE

if [ $rc -eq 0 ] && compgen -G "$exp_dir/results/*_b${MAXSEQS}.json" > /dev/null; then
  touch "$exp_dir/DONE"
  echo "[$(date +%T)] done  round9-vbs/$cname"
else
  echo "[$(date +%T)] FAILED round9-vbs/$cname rc=$rc -- see $exp_dir/logs"
fi
exit $rc

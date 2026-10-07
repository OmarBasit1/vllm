#!/usr/bin/env bash
# MoE-Infinity PLAN Gate 3a: greedy output text of MI must equal A1-lru's at
# bs=1 (a cache policy must not change outputs). Same settings as the V4p final
# grid (phase-6 fast, target graphs, prefill policy LRU), validation requests.
# Cells run one at a time.
#
#   bash gate3a.sh [N_REQUESTS] [OUT_ROOT] [GPU]
set -euo pipefail
N=${1:-6}
OUT=${2:-/export3/obasit/ClusterMoE/moe_infinity/gate3a}
GPU=${3:-1}
PY=/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python
cd "$(dirname "$0")/../horizon_opt_mtp"
for ARM in A1-lru MI; do
  "$PY" run_cell.py --arm "$ARM" --cap 3072 --batch 1 --run-type L \
    --prefill-policy lru --phase6 fast --target-graphs --gpu "$GPU" \
    --manifest manifests/validation.jsonl --n-requests "$N" --save-text \
    --out "$OUT/$ARM-b1"
done

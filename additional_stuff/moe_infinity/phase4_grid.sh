#!/usr/bin/env bash
# MoE-Infinity PLAN Phase 4: A40, 30% (3,072 experts), batch 1/2/4, first 24
# test requests, V4p final-grid settings (START_HERE section 5). Arms MI,
# A1-lru, V4p, all in one session, one cell (one server) at a time.
#
#   bash phase4_grid.sh [OUT_ROOT] [GPU] [ARMS...]
set -euo pipefail
OUT=${1:-/export3/obasit/ClusterMoE/moe_infinity/phase4}
GPU=${2:-1}
shift 2 || true
ARMS=("$@")
[ ${#ARMS[@]} -eq 0 ] && ARMS=(MI A1-lru V4p)
PY=/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python
export HOPT_BEST_A3_LOCKED=1  # the V4p study's test-split guard; its lock is done
cd "$(dirname "$0")/../horizon_opt_mtp"
for B in 1 2 4; do
  for ARM in "${ARMS[@]}"; do
    [ -f "$OUT/$ARM-b$B/cell.json" ] && continue
    EXTRA=()
    [ "$ARM" = V4p ] && EXTRA=(--verify-k 2)
    "$PY" run_cell.py --arm "$ARM" --cap 3072 --batch "$B" --run-type L "${EXTRA[@]}" \
      --prefill-policy lru --phase6 fast --target-graphs --gpu "$GPU" \
      --manifest manifests/test.jsonl --n-requests 24 --out "$OUT/$ARM-b$B"
  done
done

#!/usr/bin/env bash
# MoE-Infinity PLAN Gate 5b (arm MI-fc, correctness only): bs=1 output text of
# MI-fc must equal V1-lru at K=2 (both verify 2 drafts; a cache policy must not
# change outputs); MI-fc cells run the Algorithm 1 self-check, the bs=1 cell
# also dumps the forecast (probability table vs logits, gate5b_check.py).
# Same settings as the V4p final grid; cells run one at a time; done cells
# (cell.json present) are skipped.
#
#   PY=/path/python HOST_ARGS="--gpu 0 --numa 0 --port 8003" \
#     EXTRA_ARGS="--moe-backend triton" bash gate5b.sh [N] [OUT_ROOT]
# (EXTRA_ARGS -> run_cell --extra-args; sm_120 GPUs default to FlashInfer MoE,
# which the expert cache rejects; the A40 picks Triton by itself.)
set -euo pipefail
N=${1:-6}
OUT=${2:-$HOME/mi_fc/gate5b}
PY=${PY:-python}
HOST_ARGS=${HOST_ARGS:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
cd "$(dirname "$0")/../horizon_opt_mtp"
# shellcheck disable=SC2206
common=(--cap 3072 --run-type L --prefill-policy lru --phase6 fast --target-graphs
        --manifest manifests/validation.jsonl --save-text $HOST_ARGS)
if [ -n "$EXTRA_ARGS" ]; then common+=(--extra-args "$EXTRA_ARGS"); fi
run() {
  local name=$1; shift
  if [ -f "$OUT/$name/cell.json" ]; then echo "[gate5b] $name done, skipped"; return 0; fi
  echo "[gate5b] $(date -u +%T) $name"
  "$PY" run_cell.py "${common[@]}" "$@" --out "$OUT/$name"
}
# ARM=MI-L reuses this gate for PLAN Gate 6b (same cells, same checks)
ARM=${ARM:-MI-fc}
CHECK=(--env VLLM_EC_MI_FC_CHECK=1)
run V1-lru-k2-b1 --arm V1-lru --k-draft 2 --batch 1 --n-requests "$N"
run "$ARM-b1" --arm "$ARM" --batch 1 --n-requests "$N" "${CHECK[@]}" \
  --env VLLM_MTP_FORECAST_DUMP="$OUT/$ARM-b1/fcdump" --env VLLM_MTP_FORECAST_DUMP_ITERS=300
run "$ARM-b2" --arm "$ARM" --batch 2 --n-requests $((2 * N)) "${CHECK[@]}"
run "$ARM-b4" --arm "$ARM" --batch 4 --n-requests $((4 * N)) "${CHECK[@]}"
run "$ARM-b1-nodebug" --arm "$ARM" --batch 1 --n-requests "$N"
echo "[gate5b] $(date -u +%T) all cells done"

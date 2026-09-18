#!/usr/bin/env bash
# Stage 9: verify + parse one finished (mode, workload) trace directory.
#   1. stage9.verify_traces      full-corpus integrity checks (+ collector summary cross-check)
#   2. stage9.compact_routing    simulator format (+ top-32 sidecar)
#   3. stage9.check_compact      read-back invariants on the compact file
#   4. stage9.build_horizon_cache  predictor dataset (verify mode only) + its join checks
# Stops at the first failing step. CPU-only, low priority -- safe to run next to
# a live collection (only indexed, fully-written chunks are read).
# usage: ./run_stage9_parse.sh <verify|draft_only> <codegen|sharegpt|wildchat> [procs]
set -euo pipefail
cd /export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
MODE="$1"; WL="$2"; PROCS="${3:-12}"
PY=/home/obasit/miniconda3/envs/vllm-moe/bin/python
SUM=/export3/obasit/ClusterMoE/mtp_pred/stage9_summaries
COMPACT=/export3/obasit/ClusterMoE/simulator_for_caching/compact/stage9
RUN="nice -n 19 ionice -c3 $PY -m"
mkdir -p "$SUM"
SUMMARY="$SUM/${WL}_${MODE}_summary.json"
[ -f "$SUMMARY" ] || { echo "no collector summary at $SUMMARY -- is this workload finished?"; exit 1; }
DELIVERED=$(python3 -c "import json; print(json.load(open('$SUMMARY'))['total_completion_tokens'])")

echo "[1/4] verify_traces $MODE/$WL"
$RUN stage9.verify_traces --mode "$MODE" --workload "$WL" --procs "$PROCS" --summary "$SUMMARY" \
  --out "$SUM/${MODE}_${WL}_integrity.json" > /dev/null
echo "[2/4] compact_routing $MODE/$WL"
$RUN stage9.compact_routing --mode "$MODE" --workload "$WL" --procs "$PROCS" --top32 --out-dir "$COMPACT"
echo "[3/4] check_compact (expect delivered=$DELIVERED)"
$RUN stage9.check_compact "$COMPACT/${MODE}_${WL}.npz" --expect-delivered "$DELIVERED" \
  > "$SUM/compact_${MODE}_${WL}_check.json" \
  || { echo "FAILED -- report follows:"; cat "$SUM/compact_${MODE}_${WL}_check.json"; exit 1; }
if [ "$MODE" = "verify" ]; then
  echo "[4/4] build_horizon_cache $WL"
  $RUN stage9.build_horizon_cache --workload "$WL" --procs "$PROCS" > "$SUM/horizon_cache_s9_${WL}_check.log" \
    || { echo "FAILED -- report follows:"; cat "$SUM/horizon_cache_s9_${WL}_check.log"; exit 1; }
else
  echo "[4/4] skipped: the predictor dataset needs accept/reject labels (verify mode only)"
fi
echo "OK $MODE/$WL -- reports in $SUM"

#!/usr/bin/env bash
# Stage 10: verify + parse one finished verify-mode workload with the UNMODIFIED
# stage9/ tooling, redirected to Stage 10 trace/output paths (run_stage9_parse.sh
# hardcodes Stage 9's). Same 4 steps. build_horizon_cache has no --trace-root
# flag, so tracefmt.TRACE_ROOT is patched at runtime (ProcessPoolExecutor forks,
# so workers inherit it). If the workload has no collector summary (run was
# stopped early), the summary cross-checks are skipped.
# usage: [FROM_STEP=1..4] ./run_stage10_parse.sh <codegen|sharegpt|wildchat> [procs]
set -euo pipefail
cd /export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp
WL="$1"; PROCS="${2:-12}"; FROM_STEP="${FROM_STEP:-1}"
PY=/home/obasit/miniconda3/envs/vllm-moe/bin/python
MP=/export3/obasit/ClusterMoE/mtp_pred
TRACE_ROOT="$MP/traces/stage10"
TRACE_DIR="$TRACE_ROOT/verify/$WL"
SUM="$MP/stage10_summaries"
COMPACT=/export3/obasit/ClusterMoE/simulator_for_caching/compact/stage10
CACHE_ROOT="$MP/horizon_cache_s10"
RUN="nice -n 19 ionice -c3 $PY -m"
mkdir -p "$SUM" "$COMPACT" "$CACHE_ROOT"
SUMMARY="$SUM/${WL}_verify_summary.json"

SUMMARY_ARGS=(); EXPECT_ARGS=()
if [ -f "$SUMMARY" ]; then
  SUMMARY_ARGS=(--summary "$SUMMARY")
  EXPECT_ARGS=(--expect-delivered "$($PY -c "import json; print(json.load(open('$SUMMARY'))['total_completion_tokens'])")")
else
  echo "note: no collector summary for $WL (run stopped early) -- summary cross-checks skipped"
fi

echo "[1/4] verify_traces verify/$WL"
[ "$FROM_STEP" -le 1 ] && $RUN stage9.verify_traces --mode verify --workload "$WL" --trace-dir "$TRACE_DIR" --procs "$PROCS" \
  "${SUMMARY_ARGS[@]}" --out "$SUM/verify_${WL}_integrity.json" > /dev/null
echo "[2/4] compact_routing verify/$WL"
[ "$FROM_STEP" -le 2 ] && $RUN stage9.compact_routing --mode verify --workload "$WL" --trace-dir "$TRACE_DIR" --procs "$PROCS" \
  --top32 --out-dir "$COMPACT"
echo "[3/4] check_compact"
if [ "$FROM_STEP" -le 3 ]; then
  $RUN stage9.check_compact "$COMPACT/verify_${WL}.npz" "${EXPECT_ARGS[@]}" \
    > "$SUM/compact_verify_${WL}_check.json" \
    || { echo "FAILED -- report follows:"; cat "$SUM/compact_verify_${WL}_check.json"; exit 1; }
fi
echo "[4/4] build_horizon_cache $WL"
nice -n 19 ionice -c3 $PY - "$WL" "$PROCS" "$TRACE_ROOT" "$CACHE_ROOT" > "$SUM/horizon_cache_s10_${WL}_check.log" 2>&1 <<'PYEOF' \
  || { echo "FAILED -- report follows:"; cat "$SUM/horizon_cache_s10_${WL}_check.log"; exit 1; }
import sys
from pathlib import Path
import stage9.tracefmt as tf
wl, procs, trace_root, cache_root = sys.argv[1:5]
tf.TRACE_ROOT = Path(trace_root)
import stage9.build_horizon_cache as b      # imported normally: runpy's __main__ breaks pickling of workers
sys.argv = ["build_horizon_cache", "--workload", wl, "--procs", procs, "--out-root", cache_root]
b.main()
PYEOF
echo "OK verify/$WL -- reports in $SUM"

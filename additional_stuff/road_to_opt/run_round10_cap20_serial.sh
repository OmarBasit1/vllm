#!/usr/bin/env bash
# ROUND 10 Track A1 (agents_road_to_OPT/PLAN.md): re-run the 4 cap1229 cells
# STRICTLY SERIALLY, one GPU, nothing else on the box -- ROUND 9 ran them
# two-at-a-time and the trace shows LFU's latency numbers are contaminated
# (work-decoupled stall bursts, absent in its zero-stall neighbour). This
# reuses run_round9_cap20_cell.sh UNCHANGED; only the dispatch is serial and
# the output root is fresh so last night's (contaminated) data survives for
# comparison.
set -uo pipefail

ROAD=/export2/obasit/ClusterMoE/vllm-MoE/additional_stuff/road_to_opt
CAP20_LGP_TABLE=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/learned_gap_table.npz
LOG=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/round10_serial.log

# Same 4 cells as ROUND 9, same colon-spec, different EXP_ROOT (env override
# below) and GPU 0 only, one at a time.
JOBS=(
  "lru_lfu:lru:-"
  "lfu_lfu:lfu:-"
  "wr_w64:policies_predictive:WindowRateEviction:VLLM_RGP_WINDOW=64 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"
  "lgp_hp16:policies_learned:LearnedGapEviction:VLLM_LGP_TABLE=${CAP20_LGP_TABLE} VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"
)

echo "[$(date +%T)] === ROUND10 Track A1: 4 cells, SERIAL, GPU0 only ===" | tee -a "$LOG"
for cfg_spec in "${JOBS[@]}"; do
  cell_name="${cfg_spec%%:*}"
  echo "[$(date +%T)] -> $cell_name (serial)" | tee -a "$LOG"
  ROUND10_EXP_ROOT=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/round9_cap20_live_serial \
    bash "$ROAD/run_round9_cap20_cell.sh" "$cfg_spec" 0 8000 >> "$LOG" 2>&1
  rc=$?
  echo "[$(date +%T)] <- $cell_name rc=$rc" | tee -a "$LOG"
done
echo "[$(date +%T)] === ROUND10_TRACKA1_COMPLETE ===" | tee -a "$LOG"

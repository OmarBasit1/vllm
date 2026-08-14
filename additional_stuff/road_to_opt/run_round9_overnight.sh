#!/usr/bin/env bash
# ROUND 9 (agents_road_to_OPT/PLAN.md) + agents_varying_bs/PLAN.md resumption,
# user-directed overnight run, 2026-08-14.
#
# Master dispatcher for all 10 live GPU cells across this machine's two idle
# A40s (identical NUMA/CPU affinity, confirmed via `nvidia-smi topo -m`),
# using the exact free-GPU-polling pattern already established in this
# codebase by varying_bs_study/run_lfu_mixed_dyn_grid.sh. Each cell is
# resume-safe (DONE sentinel, checked by the per-cell runner itself), so a
# crashed or interrupted dispatcher can simply be re-run.
#
# Part 1 (4 cells): live validation of ROUND 8's offline cap1229 findings.
# Part 3 (6 cells): LearnedGapEviction on the varying_bs_study's down2000/
#   a135/down1500 open-loop traces, prefetch on and off.
# (Part 2 -- consolidating the EXISTING a135/down1500/down2000/t2 grid --
# needs no GPU time; done separately as an analysis pass over data already
# on disk.)
set -uo pipefail

ROAD=/export2/obasit/ClusterMoE/vllm-MoE/additional_stuff/road_to_opt
LOG=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/round9_overnight.log

CAP20_LGP_TABLE=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/learned_gap_table.npz

# runner|cfg_spec
JOBS=(
  # --- Part 1: cap1229 live validation (agents_road_to_OPT ROUND 9) ---
  "cap20|lru_lfu:lru:-"
  "cap20|lfu_lfu:lfu:-"
  "cap20|wr_w64:policies_predictive:WindowRateEviction:VLLM_RGP_WINDOW=64 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"
  "cap20|lgp_hp16:policies_learned:LearnedGapEviction:VLLM_LGP_TABLE=${CAP20_LGP_TABLE} VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"
  # --- Part 3: LearnedGap on varying_bs traces (agents_varying_bs resumption) ---
  "vbs|cap30_lgp_pflfu_down2000:workloads/trace_cap30_down2000_seed0.jsonl:pf_off"
  "vbs|cap30_lgp_pflfu_down2000_pfon:workloads/trace_cap30_down2000_seed0.jsonl:pf_on"
  "vbs|cap30_lgp_pflfu_a135:workloads/trace_cap30_seg42045_a135_dwelltest.jsonl:pf_off"
  "vbs|cap30_lgp_pflfu_a135_pfon:workloads/trace_cap30_seg42045_a135_dwelltest.jsonl:pf_on"
  "vbs|cap30_lgp_pflfu_down1500:workloads/trace_cap30_down1500_seed0.jsonl:pf_off"
  "vbs|cap30_lgp_pflfu_down1500_pfon:workloads/trace_cap30_down1500_seed0.jsonl:pf_on"
)

gpu_mem_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
declare -A GPU_PID
gpu_actually_free() {
  local g=$1
  if [ -n "${GPU_PID[$g]:-}" ] && kill -0 "${GPU_PID[$g]}" 2>/dev/null; then
    return 1
  fi
  [ "$(gpu_mem_used "$g")" -lt 1000 ]
}

echo "[$(date +%T)] === ROUND9 overnight dispatcher starting: ${#JOBS[@]} cells across GPU 0,1 ===" | tee -a "$LOG"
idx=0
while [ $idx -lt ${#JOBS[@]} ]; do
  for g in 0 1; do
    [ $idx -ge ${#JOBS[@]} ] && break
    if gpu_actually_free "$g"; then
      IFS='|' read -r runner cfg_spec <<< "${JOBS[$idx]}"
      port=$((8000 + g))
      cell_name="${cfg_spec%%:*}"
      case "$runner" in
        cap20) script="$ROAD/run_round9_cap20_cell.sh" ;;
        vbs)   script="$ROAD/run_round9_varying_bs_cell.sh" ;;
        *) echo "unknown runner $runner"; idx=$((idx+1)); continue ;;
      esac
      echo "[$(date +%T)] GPU$g -> [$runner] $cell_name" | tee -a "$LOG"
      bash "$script" "$cfg_spec" "$g" "$port" >> "$LOG" 2>&1 &
      GPU_PID[$g]=$!
      idx=$((idx + 1))
      sleep 15
    fi
  done
  sleep 20
done
for g in 0 1; do
  [ -n "${GPU_PID[$g]:-}" ] && wait "${GPU_PID[$g]}" 2>/dev/null
done
echo "[$(date +%T)] === ROUND9 overnight dispatcher: all ${#JOBS[@]} cells dispatched and finished ===" | tee -a "$LOG"

# Completeness summary
echo "[$(date +%T)] === completeness check ===" | tee -a "$LOG"
missing=0
for job in "${JOBS[@]}"; do
  IFS='|' read -r runner cfg_spec <<< "$job"
  cell_name="${cfg_spec%%:*}"
  case "$runner" in
    cap20) d="/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/round9_cap20_live/$cell_name" ;;
    vbs)   d="/export3/obasit/ClusterMoE/experiments/exp54_varying_bs/cap1843/$cell_name" ;;
  esac
  if [ -f "$d/DONE" ]; then
    echo "  OK      $runner/$cell_name" | tee -a "$LOG"
  else
    echo "  MISSING $runner/$cell_name -- $d" | tee -a "$LOG"
    missing=$((missing + 1))
  fi
done
echo "[$(date +%T)] === ROUND9_OVERNIGHT_COMPLETE missing=$missing/${#JOBS[@]} ===" | tee -a "$LOG"

#!/usr/bin/env bash
# agents_road_to_OPT/PLAN.md "ROUND 8" -- the 20% capacity point (cap1229).
#
# Standalone rather than a new stage in run_road_to_opt_grid.sh because that
# script's TRACES list pins one capacity per trace, and 20% has no live capture
# of its own: it replays the cap1843 trace at --capacity 1229. That is licensed
# by the md5-verified fact that the `needed` demand sequences are byte-identical
# across cap1843/cap2458/cap3072 -- demand is capacity-invariant over 30-50pp
# for this workload -- but 20% is OUTSIDE that verified span, so these are
# offline hit rates on a 30%-captured trajectory (see PLAN.md ROUND 8 "Caveat").
#
# Usage: ./run_cap20_sweep.sh [OUT_ROOT] [MAX_JOBS]
set -uo pipefail

SCRIPTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOWMEM=/export2/obasit/ClusterMoE/lowmem_study
PY=/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python
OUT_ROOT="${1:-/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/cap20_sweep}"
MAX_JOBS="${2:-14}"

EXP53=/export3/obasit/ClusterMoE/experiments/exp53_capacity_batch_sweep
TRACE=$EXP53/cap1843/cap30_B_batch4/trace.jsonl
OTABLE=$EXP53/cap1843/cap30_B_batch4/oracle_table.npz
# round(frac * 6144); cf. 1843=30%, 2458=40%, 3072=50%. Overridable so the
# same runner can locate the LRU cliff found between 20% and 30% (SET=cliff).
CAP="${CAP:-1229}"
CELL="${CELL:-cap20_b4}"
SET="${SET:-main}"

LGP_TABLE=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/learned_gap_table.npz

# name:decode_policy:prefill_policy:extra_env (space-separated KEY=VAL or "-")
ANCHORS=(
  # anchors -- lfu/lfu is the user's requested baseline, opt/lfu the ceiling
  "lru_lfu:lru:lfu:-"
  "lfu_lfu:lfu:lfu:-"
  "opt_lfu:opt:lfu:-"
)
WR32="wr_w32_hp16_lru:policies_predictive:WindowRateEviction:lfu:VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"
LGP16="lgp_hp16_lru:policies_learned:LearnedGapEviction:lfu:VLLM_LGP_TABLE=${LGP_TABLE} VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"
# ROUND 8's actual cap1229-retuned WindowRate winner (W=64, not the cap30-tuned W=32 above).
WR64="wr_w64_hp16_lru:policies_predictive:WindowRateEviction:lfu:VLLM_RGP_WINDOW=64 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"

case "$SET" in
  main)
    # round 1's shipped, live-validated policy: the control that isolates what
    # the LEARNED table buys (same scoring shell, only `D` differs)
    CONFIGS=("${ANCHORS[@]}" "$WR32")
    # LearnedGapEviction: Hp bracketed on BOTH sides of round 2's {8,16,32} so a
    # shorter optimum under tighter capacity is visible rather than clipped.
    for hp in 4 8 16 32 64; do
      for tie in lru lfu; do
        CONFIGS+=("lgp_hp${hp}_${tie}:policies_learned:LearnedGapEviction:lfu:VLLM_LGP_TABLE=${LGP_TABLE} VLLM_RGP_HORIZON_PASSES=${hp} VLLM_RGP_TIEBREAK=${tie}")
      done
    done
    ;;
  wr)
    # The main sweep found `WindowRateEviction(W=32)` BEATS every learned cell
    # at 20%, reversing rounds 2-3. W=32 is its cap30-tuned value, so re-tune
    # it here before concluding: a single config is not a policy comparison.
    CONFIGS=()
    for w in 8 16 32 64 128; do
      for hp in 8 16 32; do
        CONFIGS+=("wr_w${w}_hp${hp}_lru:policies_predictive:WindowRateEviction:lfu:VLLM_RGP_WINDOW=${w} VLLM_RGP_HORIZON_PASSES=${hp} VLLM_RGP_TIEBREAK=lru")
      done
    done
    ;;
  cliff)
    # lru/lfu collapses 0.6883 (30%) -> 0.2871 (20%). Locate the knee.
    CONFIGS=("${ANCHORS[@]}" "$WR32" "$LGP16")
    ;;
  b2)
    # ROUND 10 Track B2: VLLM_RGP_CONTINUOUS_PROT=1 un-ties keys inside a
    # ceil(D) level (`-100*D` instead of `-100*ceil(D)`) -- opt-in, default
    # off, tested against BOTH policies (fair test of the mechanism itself,
    # not just a LearnedGap patch).
    CONFIGS=(
      "wr_w64_cont:policies_predictive:WindowRateEviction:lfu:VLLM_RGP_WINDOW=64 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru VLLM_RGP_CONTINUOUS_PROT=1"
      "lgp_hp16_cont:policies_learned:LearnedGapEviction:lfu:VLLM_LGP_TABLE=${LGP_TABLE} VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru VLLM_RGP_CONTINUOUS_PROT=1"
    )
    ;;
  b3)
    # ROUND 10 Track B3: tail-preserving table refits (p75/p90/logmean),
    # each swept with BOTH tiebreaks and standalone + combined with B2's
    # continuous-protection flag.
    CONFIGS=()
    for stat in p75 p90 logmean; do
      table="/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/learned_gap_table_${stat}.npz"
      for tie in lru lfu; do
        CONFIGS+=("lgp_${stat}_${tie}:policies_learned:LearnedGapEviction:lfu:VLLM_LGP_TABLE=${table} VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=${tie}")
      done
      CONFIGS+=("lgp_${stat}_lru_cont:policies_learned:LearnedGapEviction:lfu:VLLM_LGP_TABLE=${table} VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru VLLM_RGP_CONTINUOUS_PROT=1")
    done
    ;;
  regress)
    # Regression guard (PLAN.md ROUND 10 Verification #2): reproduce the
    # cap1843 anchors BIT-EXACTLY with every new flag left at its default
    # (off). Run with CAP=1843 CELL=cap1843_regress.
    CONFIGS=(
      "lru_lfu:lru:lfu:-"
      "wr32_lru:policies_predictive:WindowRateEviction:lfu:VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"
      "lgp_hp16_lru:policies_learned:LearnedGapEviction:lfu:VLLM_LGP_TABLE=${LGP_TABLE} VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"
    )
    ;;
  *) echo "unknown SET '$SET' (main|wr|cliff|b2|b3|regress)"; exit 1 ;;
esac

export PYTHONPATH="$SCRIPTDIR:$LOWMEM${PYTHONPATH:+:$PYTHONPATH}"

run_one() {
  local cfg_spec="$1"
  local cname rest env_part rest2 pre_policy dec_policy out_dir log env_args kv rc

  cname="${cfg_spec%%:*}"
  rest="${cfg_spec#*:}"
  env_part="${rest##*:}"
  rest2="${rest%:*}"
  pre_policy="${rest2##*:}"
  dec_policy="${rest2%:*}"

  out_dir="$OUT_ROOT/$CELL/$cname"
  mkdir -p "$out_dir"
  log="$out_dir/replay.log"

  if [ -f "$out_dir/DONE" ]; then
    echo "[skip] $CELL/$cname already done"
    return 0
  fi

  env_args=()
  if [ "$env_part" != "-" ]; then
    for kv in $env_part; do
      env_args+=("$kv")
    done
  fi

  echo "[$(date +%T)] start $CELL/$cname (decode=$dec_policy prefill=$pre_policy cap=$CAP)"
  env "${env_args[@]}" $PY "$LOWMEM/replay_residency.py" "$TRACE" \
    --decode-policy "$dec_policy" --prefill-policy "$pre_policy" \
    --capacity "$CAP" --num-layers 48 --num-experts 128 \
    --snapshot-every 2000 \
    --oracle-table "$OTABLE" \
    --out "$out_dir/residency.npz" \
    > "$log" 2>&1
  rc=$?
  # No --live-stats: there is no live 20% run to diff against, and passing
  # cap1843's would print a meaningless delta.
  if [ $rc -eq 0 ] && grep -q "replay decode_only hit_rate=" "$log"; then
    touch "$out_dir/DONE"
    echo "[$(date +%T)] done  $CELL/$cname  $(grep -m1 'replay decode_only hit_rate=' "$log")"
  else
    echo "[$(date +%T)] FAILED $CELL/$cname rc=$rc, see $log"
  fi
}

njobs=0
for cfg_spec in "${CONFIGS[@]}"; do
  run_one "$cfg_spec" &
  njobs=$((njobs + 1))
  if [ "$njobs" -ge "$MAX_JOBS" ]; then
    wait -n
    njobs=$((njobs - 1))
  fi
done
wait
echo "[$(date +%T)] cap20 sweep complete -> $OUT_ROOT/$CELL"

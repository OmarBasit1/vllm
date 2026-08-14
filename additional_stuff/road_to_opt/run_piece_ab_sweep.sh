#!/usr/bin/env bash
# agents_road_to_OPT ROUND 3 -- sweep driver for the piece_ab ALIGNED trace
# (batch-4 reconstructed decode + causal Piece A/B predictions.npz). Never
# persisted before this round; earlier piece_ab cells were run ad hoc.
# Mirrors run_road_to_opt_grid.sh's conventions (colon-spec CONFIGS, DONE
# sentinels, one subprocess per cell) but is a separate script because this
# trace/oracle-table pair lives outside exp53 and every cell here needs
# VLLM_PAB_PRED/VLLM_FUSED_PRED, which the main grid's traces don't have.
#
# Usage: ./run_piece_ab_sweep.sh STAGE [OUT_ROOT] [MAX_JOBS]
#   STAGE: incumbents | fused | adaptive_hp | pab_broad | all
set -uo pipefail

SCRIPTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOWMEM=/export2/obasit/ClusterMoE/lowmem_study
PY=/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python3
STAGE="${1:?usage: run_piece_ab_sweep.sh STAGE [OUT_ROOT] [MAX_JOBS]}"
OUT_ROOT="${2:-/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/piece_ab/sweep3}"
MAX_JOBS="${3:-8}"

PAB=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/piece_ab
TRACE="$PAB/trace.jsonl"
OTABLE="$PAB/oracle_table.npz"
PRED="$PAB/predictions.npz"
LGP=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/learned_gap_table.npz

CAPS=(1843 2458 3072)

# name:decode_policy:prefill_policy:extra_env (space-separated KEY=VAL or "-")
INCUMBENTS=(
  "lru_lfu:lru:lfu:-"
  "wr_round1:policies_predictive:WindowRateEviction:lfu:VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"
  "lgp_round2:policies_learned:LearnedGapEviction:lfu:VLLM_LGP_TABLE=${LGP} VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"
  "pab_both_k32_learned:policies_piece_ab:PieceABEviction:lfu:VLLM_PAB_PRED=${PRED} VLLM_PAB_BASE=learned VLLM_LGP_TABLE=${LGP} VLLM_PAB_SIDE=both VLLM_PAB_K=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru"
)

# B3/B4/B5: FusedContinuousEviction, continuous mode, demote on/off x
# demote penalty x min_c8.
FUSED=(
  "fused_base:policies_fused:FusedContinuousEviction:lfu:VLLM_FUSED_LGP_TABLE=${LGP} VLLM_FUSED_PRED=${PRED} VLLM_FUSED_DEMOTE=0"
)
for pen in 24 48 96; do
  for mc in 4 6 8; do
    FUSED+=("fused_dem_p${pen}_mc${mc}:policies_fused:FusedContinuousEviction:lfu:VLLM_FUSED_LGP_TABLE=${LGP} VLLM_FUSED_PRED=${PRED} VLLM_FUSED_DEMOTE=1 VLLM_FUSED_DEMOTE_PENALTY=${pen} VLLM_FUSED_DEMOTE_MIN_C8=${mc}")
  done
done
for k in 8 16 24 32; do
  FUSED+=("fused_k${k}:policies_fused:FusedContinuousEviction:lfu:VLLM_FUSED_LGP_TABLE=${LGP} VLLM_FUSED_PRED=${PRED} VLLM_FUSED_K=${k} VLLM_FUSED_DEMOTE=1 VLLM_FUSED_DEMOTE_PENALTY=48 VLLM_FUSED_DEMOTE_MIN_C8=6")
done

# B4 isolated: tiered_adaptive_hp mode (old binary shell, calibrated Hp).
ADAPTIVE_HP=()
for cf in 0.5 0.8 1.0 1.5 2.0; do
  ADAPTIVE_HP+=("ahp_cf${cf}:policies_fused:FusedContinuousEviction:lfu:VLLM_FUSED_LGP_TABLE=${LGP} VLLM_FUSED_PRED=${PRED} VLLM_FUSED_MODE=tiered_adaptive_hp VLLM_FUSED_CAP_FRACTION=${cf}")
done

# E9: broaden the corrected A+B x learned-base sweep -- small k, side
# combos, and VLLM_RCR_TICK_ORDER-style exact-d ordering was already
# in PieceABEviction by construction (its ahead/behind ranking uses exact
# `d`), so this axis adds k granularity and side isolation only.
PAB_BROAD=()
for k in 4 6 8 10 12 16 20 24 28 32; do
  PAB_BROAD+=("pab_both_k${k}:policies_piece_ab:PieceABEviction:lfu:VLLM_PAB_PRED=${PRED} VLLM_PAB_BASE=learned VLLM_LGP_TABLE=${LGP} VLLM_PAB_SIDE=both VLLM_PAB_K=${k} VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru")
done
for side in ahead behind; do
  for k in 16 32; do
    PAB_BROAD+=("pab_${side}_k${k}:policies_piece_ab:PieceABEviction:lfu:VLLM_PAB_PRED=${PRED} VLLM_PAB_BASE=learned VLLM_LGP_TABLE=${LGP} VLLM_PAB_SIDE=${side} VLLM_PAB_K=${k} VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru")
  done
done
for hp in 8 24 32; do
  PAB_BROAD+=("pab_both_k12_hp${hp}:policies_piece_ab:PieceABEviction:lfu:VLLM_PAB_PRED=${PRED} VLLM_PAB_BASE=learned VLLM_LGP_TABLE=${LGP} VLLM_PAB_SIDE=both VLLM_PAB_K=12 VLLM_RGP_HORIZON_PASSES=${hp} VLLM_RGP_TIEBREAK=lru")
done

# Round-3 idea #1: LeCaR-style regret-minimizing mixture of LRU + LearnedGap,
# online-adapted weight via ghost-list feedback. LR sweep.
LECAR=()
for lr in 0.05 0.1 0.2 0.4 0.8; do
  LECAR+=("lecar_lr${lr}:policies_lecar:LeCaRMixEviction:lfu:VLLM_LGP_TABLE=${LGP} VLLM_RGP_HORIZON_PASSES=16 VLLM_LECAR_LR=${lr}")
done

# Round-3 idea #2: shadow-duel (DRRIP-style) mixture -- direct counterfactual
# membership dueling instead of LeCaR's regret feedback. Window sweep.
DUEL=()
for w in 2 4 8 16 32; do
  DUEL+=("duel_w${w}:policies_lecar:ShadowDuelEviction:lfu:VLLM_LGP_TABLE=${LGP} VLLM_RGP_HORIZON_PASSES=16 VLLM_DUEL_WINDOW=${w}")
done

# Round-3 idea #5: stable-hash tiebreak (`VLLM_RGP_TIEBREAK=hash`) vs the
# incumbent lru tiebreak, on the 3 policies that matter (round 1/2/3 bests).
HASH_TIEBREAK=(
  "wr_hash:policies_predictive:WindowRateEviction:lfu:VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=hash"
  "lgp_hash:policies_learned:LearnedGapEviction:lfu:VLLM_LGP_TABLE=${LGP} VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=hash"
  "fused_hash:policies_fused:FusedContinuousEviction:lfu:VLLM_FUSED_LGP_TABLE=${LGP} VLLM_FUSED_PRED=${PRED} VLLM_FUSED_DEMOTE=0 VLLM_RGP_TIEBREAK=hash"
)

# Recommendation C: HawkeyeEviction (capacity-aware binary OPT-hit label,
# `build_hawkeye_table.py`). `__HKTABLE__` is substituted per-capacity in
# run_one below (one table PER capacity, unlike every other artifact here)
# -- the same trick A3 uses in run_road_to_opt_grid.sh for a per-capacity
# env var, adapted to this script's simpler cap-is-a-loop-variable shape.
HK_DIR=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/hawkeye
HAWKEYE=(
  "hawkeye:policies_hawkeye:HawkeyeEviction:lfu:VLLM_HK_TABLE=__HKTABLE__ VLLM_RGP_TIEBREAK=lru"
)

case "$STAGE" in
  incumbents) CONFIGS=("${INCUMBENTS[@]}") ;;
  fused) CONFIGS=("${FUSED[@]}") ;;
  adaptive_hp) CONFIGS=("${ADAPTIVE_HP[@]}") ;;
  pab_broad) CONFIGS=("${PAB_BROAD[@]}") ;;
  hawkeye) CONFIGS=("${HAWKEYE[@]}") ;;
  hash_tiebreak) CONFIGS=("${HASH_TIEBREAK[@]}") ;;
  lecar) CONFIGS=("${LECAR[@]}") ;;
  duel) CONFIGS=("${DUEL[@]}") ;;
  all) CONFIGS=("${INCUMBENTS[@]}" "${FUSED[@]}" "${ADAPTIVE_HP[@]}" "${PAB_BROAD[@]}" "${HAWKEYE[@]}" "${HASH_TIEBREAK[@]}" "${LECAR[@]}" "${DUEL[@]}") ;;
  *) echo "unknown STAGE '$STAGE' (supported: incumbents, fused, adaptive_hp, pab_broad, hawkeye, hash_tiebreak, lecar, duel, all)"; exit 1 ;;
esac

export PYTHONPATH="$SCRIPTDIR:$LOWMEM${PYTHONPATH:+:$PYTHONPATH}"

run_one() {
  local cfg_spec="$1" cap="$2"
  local cname rest env_part rest2 pre_policy dec_policy out_dir log env_args kv

  cname="${cfg_spec%%:*}"
  rest="${cfg_spec#*:}"
  env_part="${rest##*:}"
  rest2="${rest%:*}"
  pre_policy="${rest2##*:}"
  dec_policy="${rest2%:*}"

  out_dir="$OUT_ROOT/$cname"
  mkdir -p "$out_dir"
  log="$out_dir/log_${cap}.txt"

  if [ -f "$out_dir/DONE_${cap}" ]; then
    echo "[skip] $cname cap${cap} already done"
    return 0
  fi

  env_args=()
  if [ "$env_part" != "-" ]; then
    for kv in $env_part; do
      kv="${kv/__HKTABLE__/${HK_DIR}/hawkeye_table_cap${cap}.npz}"
      env_args+=("$kv")
    done
  fi

  echo "[$(date +%T)] start $cname cap${cap} (decode=$dec_policy prefill=$pre_policy)"
  env "${env_args[@]}" $PY "$LOWMEM/replay_residency.py" "$TRACE" \
    --decode-policy "$dec_policy" --prefill-policy "$pre_policy" \
    --capacity "$cap" --num-layers 48 --num-experts 128 \
    --snapshot-every 2000 \
    --oracle-table "$OTABLE" \
    --out "$out_dir/res_${cap}.npz" \
    > "$log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    touch "$out_dir/DONE_${cap}"
    echo "[$(date +%T)] done  $cname cap${cap}"
  else
    echo "[$(date +%T)] FAILED $cname cap${cap} rc=$rc, see $log"
  fi
}

njobs=0
for cfg_spec in "${CONFIGS[@]}"; do
  for cap in "${CAPS[@]}"; do
    run_one "$cfg_spec" "$cap" &
    njobs=$((njobs + 1))
    if [ "$njobs" -ge "$MAX_JOBS" ]; then
      wait -n
      njobs=$((njobs - 1))
    fi
  done
done
wait
echo "=== piece_ab sweep ($STAGE) done -> $OUT_ROOT ==="

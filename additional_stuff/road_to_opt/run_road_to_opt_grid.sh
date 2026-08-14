#!/usr/bin/env bash
# agents_road_to_OPT/PLAN.md "Sweep design" -- decode-only expert-cache
# eviction sweep for the predictive short-horizon Belady study.
#
# Methodology (mirrors lowmem_study/run_capsweep_replay_grid.sh, PLAN.md
# section "Assets"): the three capacity traces at cap{1843,2458,3072}/
# cap{30,40,50}_B_batch4/trace.jsonl are byte-identical in their `needed`
# demand sequences (md5-verified) -- only capacity differs -- so this is a
# pure offline-replay sweep against three pre-captured live lru/lfu
# reference traces, one per capacity, each with its own pre-built
# oracle_table.npz. "opt" here is the Belady ceiling for that trace's own
# admission trajectory (see run_capsweep_replay_grid.sh's header for the
# same caveat: not a literal live OPT/OPT capture, which is known-bistable).
#
# Usage: ./run_road_to_opt_grid.sh STAGE [OUT_ROOT] [MAX_JOBS]
#   STAGE: stage0 | a1 | a2 | a3 | a4 | stage2 | stage2b | stage4 | all
#          round 2: stage6a | stage6b | stage6c | stage7 | stage10a
set -uo pipefail

SCRIPTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOWMEM=/export2/obasit/ClusterMoE/lowmem_study
PY=/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python
STAGE="${1:?usage: run_road_to_opt_grid.sh STAGE [OUT_ROOT] [MAX_JOBS]}"
OUT_ROOT="${2:-/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/replay_grid}"
MAX_JOBS="${3:-16}"

EXP53=/export3/obasit/ClusterMoE/experiments/exp53_capacity_batch_sweep

# name:capacity:trace_path:live_stats_path
TRACES=(
  "cap30_b4:1843:$EXP53/cap1843/cap30_B_batch4/trace.jsonl:$EXP53/cap1843/cap30_B_batch4/results/expert_cache_w1_b4_stats.json"
  "cap40_b4:2458:$EXP53/cap2458/cap40_B_batch4/trace.jsonl:$EXP53/cap2458/cap40_B_batch4/results/expert_cache_w1_b4_stats.json"
  "cap50_b4:3072:$EXP53/cap3072/cap50_B_batch4/trace.jsonl:$EXP53/cap3072/cap50_B_batch4/results/expert_cache_w1_b4_stats.json"
)

# name:decode_policy:prefill_policy:extra_env (space-separated KEY=VAL or "-")
STAGE0=(
  "lru_lfu:lru:lfu:-"
  "lfu_lfu:lfu:lfu:-"
  "opt_lfu:opt:lfu:-"
  "opt_opt:opt:opt:-"
  "hybrid_lfu:policies_workingset:SlackThrashLRU:lfu:VLLM_WSPOL_WINDOW_PASSES=4 VLLM_WSPOL_SLACK_WEIGHT=1.0"
)

# PLAN.md Phase 0 A1: HorizonBelady exact-mode H-sweep (ticks), lfu prefill,
# lfu tiebreak (only engaged for candidates beyond the horizon, which at
# every finite H here is virtually all of them, so tiebreak choice matters).
A1_HORIZONS=(1 24 48 96 192 384 768 1536 inf)
A1=()
for h in "${A1_HORIZONS[@]}"; do
  A1+=("hb_exact_h${h}:policies_horizon:HorizonBelady:lfu:VLLM_HB_MODE=exact VLLM_HB_HORIZON_TICKS=${h} VLLM_HB_TIEBREAK=lfu")
done

# PLAN.md Phase 1 A3: NoisyHorizonBelady accuracy-budget grid, at each
# capacity's own H* (the tick where the A1 sweep showed that capacity
# crossing ~90%+ gap closure -- cap30:192, cap40:384, cap50:768), exact
# mode (graded, per PLAN.md "run in graded mode, not binary"), lfu tiebreak.
# 9 (recall, fp) points x 2 persistence modes, matching the scoping pass's
# original grid for direct comparability.
declare -A A3_HSTAR=( [cap30_b4]=192 [cap40_b4]=384 [cap50_b4]=768 )
A3_POINTS=(
  "r100_fp0:1.0:0.0"
  "r95_fp0:0.95:0.0"
  "r90_fp0:0.90:0.0"
  "r80_fp0:0.80:0.0"
  "r60_fp0:0.60:0.0"
  "r100_fp05:1.0:0.05"
  "r100_fp15:1.0:0.15"
  "r90_fp05:0.90:0.05"
  "r80_fp15:0.80:0.15"
)

# PLAN.md Phase 1 A4: oracle ceilings -- 1 global-rate + 5 local-rate(W) +
# 3 combined(H_intra, W=8) = 9 configs x 3 caps = 27 cells.
FUTURE_RATE_TABLE=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/future_rate_table.npz
A4=(
  "oracle_global:policies_oracle_ceiling:OracleGlobalRateEviction:lfu:VLLM_OLR_TABLE=${FUTURE_RATE_TABLE}"
)
for w in 2 4 8 16 32; do
  A4+=("oracle_local_w${w}:policies_oracle_ceiling:OracleLocalRateEviction:lfu:VLLM_OLR_TABLE=${FUTURE_RATE_TABLE} VLLM_OLR_WINDOW=${w}")
done
for hi in 24 47 96; do
  A4+=("oracle_combined_h${hi}_w8:policies_oracle_ceiling:CombinedOracleEviction:lfu:VLLM_OLR_TABLE=${FUTURE_RATE_TABLE} VLLM_CO_H_INTRA=${hi} VLLM_CO_WINDOW=8")
done

# PLAN.md Phase 2: WindowRateEviction sweep -- W x Hp x tiebreak, 5x3x2=30
# configs x 3 caps = 90 cells.
STAGE2=()
for w in 8 16 32 64 128; do
  for hp in 8 16 32; do
    for tie in lru lfu; do
      STAGE2+=("wr_w${w}_hp${hp}_${tie}:policies_predictive:WindowRateEviction:lfu:VLLM_RGP_WINDOW=${w} VLLM_RGP_HORIZON_PASSES=${hp} VLLM_RGP_TIEBREAK=${tie}")
    done
  done
done

# PLAN.md Phase 2 ablation (write-up material, not gating): does
# layer-segmented LFU alone (no windowed working-set machinery) reproduce
# most of SlackThrashLRU's win?
STAGE2B=(
  "seg_lrulfu:policies_predictive:SegmentedLRULFU:lfu:-"
)

# ---------------------------------------------------------------------------
# ROUND 2 (PLAN.md "ROUND 2" section)
# ---------------------------------------------------------------------------

# Phase 6a: WindowRateSlackEviction -- compose round 1's per-key rate tier
# with SlackThrashLRU's per-layer slack/thrash machinery. W/Hp are pinned to
# round 1's winning (32, 16) so this sweep isolates the NEW axes only.
# weight=0 + thrash=0 is the degeneracy arm: it must reproduce
# WindowRateEviction exactly (asserted in _self_test, re-measured here on the
# real trace as a sweep-level correctness anchor).
STAGE6A=()
for wgt in 0 0.25 1.0 4.0 16.0; do
  for th in 0 1; do
    for tie in lru lfu; do
      STAGE6A+=("wrs_w${wgt}_th${th}_${tie}:policies_composite:WindowRateSlackEviction:lfu:VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=${tie} VLLM_WSPOL_WINDOW_PASSES=4 VLLM_WRS_SLACK_WEIGHT=${wgt} VLLM_WRS_THRASH=${th}")
    done
  done
done
# float64 control for round 1's headline policy (see WindowRateEvictionF64).
STAGE6A+=("wr_f64_ctrl:policies_composite:WindowRateEvictionF64:lfu:VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru")

# Phase 6b: THE GATE-6B INFORMATION CELL -- oracle intra-pass membership over
# the CAUSAL rate tier. The delta vs the best round-2 causal policy is the
# entire value of a perfect short-horizon predictor, and decides whether
# Phase 10's GPU work is worth doing.
STAGE6B=()
for side in ahead behind; do
  STAGE6B+=("oic_side_${side}:policies_composite:OracleIntraCausalRateEviction:lfu:VLLM_OIC_H_INTRA=47 VLLM_OIC_SIDE=${side} VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru")
done
for pt in "0.75:0.05" "0.75:0.15" "0.75:0.30" "0.75:0.50" "0.60:0.15" "0.90:0.15" "0.90:0.30" "0.50:0.05"; do
  IFS=: read -r rr ff <<< "$pt"
  STAGE6B+=("oic_r${rr}_fp${ff}:policies_composite:OracleIntraCausalRateEviction:lfu:VLLM_OIC_H_INTRA=47 VLLM_OIC_RECALL=${rr} VLLM_OIC_FP=${ff} VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru")
done
for r in 0.50 0.60 0.70 0.80 0.90 0.95; do
  STAGE6B+=("oic_recall_${r}:policies_composite:OracleIntraCausalRateEviction:lfu:VLLM_OIC_H_INTRA=47 VLLM_OIC_RECALL=${r} VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru")
done
for hi in 4 8 12 16 20 24 28 32 36 40 44 45 46 47 48 49 52 56 96 192; do
  STAGE6B+=("oic_h${hi}:policies_composite:OracleIntraCausalRateEviction:lfu:VLLM_OIC_H_INTRA=${hi} VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru")
done

# Phase 6c: the already-implemented CPU-cache classics, never run on THIS
# study's trace (agents_isolation swept them on a different workload at one
# capacity only, and concluded "nothing beats LRU on decode" -- a premise
# round 1 falsified by +6.6pp).
STAGE6C=(
  "cls_arc:custom_eviction_policies_ref:ARCEviction:lfu:-"
  "cls_2q:custom_eviction_policies_ref:TwoQEviction:lfu:-"
  "cls_slru:custom_eviction_policies_ref:SLRUEviction:lfu:-"
  "cls_lirs:custom_eviction_policies_ref:LIRSEviction:lfu:-"
  "cls_wtinylfu:custom_eviction_policies_ref:WTinyLFUEviction:lfu:-"
)

# Phase 7: better ESTIMATION of the same reuse statistic. All three arms
# share round 1's scoring shell, so differences are attributable to `D`.
LGP_TABLE=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/learned_gap_table.npz
STAGE7=()
for hp in 8 16 32; do
  for tie in lru lfu; do
    STAGE7+=("lgp_hp${hp}_${tie}:policies_learned:LearnedGapEviction:lfu:VLLM_LGP_TABLE=${LGP_TABLE} VLLM_RGP_HORIZON_PASSES=${hp} VLLM_RGP_TIEBREAK=${tie}")
  done
done
for r in 16 64 256; do
  STAGE7+=("eva_r${r}:policies_learned:EVAEviction:lfu:VLLM_EVA_REFRESH=${r} VLLM_RGP_TIEBREAK=lru")
done
for mc in 2 3; do
  STAGE7+=("qd_mc${mc}:policies_learned:QuickDemotionWindowRate:lfu:VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru VLLM_QD_MIN_COUNT=${mc}")
done

# Phase 10a: intra-pass membership protection WITHOUT GPU capture. Measures
# how much of GATE 6b's +5.82pp a free/trace-only predictor can capture,
# BEFORE spending any GPU re-capture time (PLAN.md ROUND 2 Phase 10).
AFFINITY_TABLE=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/affinity_table.npz
STAGE10A=()
for rr in 0 1; do
  STAGE10A+=("la_rr${rr}:policies_intrapass:LayerAheadRateEviction:lfu:VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru VLLM_LA_REQUIRE_RATE=${rr}")
done
for km in 0.5 1.0 1.5 3.0; do
  STAGE10A+=("aip_k${km}:policies_intrapass:AffinityIntraPassEviction:lfu:VLLM_AIP_TABLE=${AFFINITY_TABLE} VLLM_AIP_K_MULT=${km} VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru")
done

# PIECE B (Phase 10 decomposition): causal same-layer next-pass recurrence.
# Perfect-oracle ceiling for this half is +1.28/+0.93/+0.54pp.
RCR_TABLE=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/recurrence_table.npz
STAGEB=()
for th in 0.20 0.30 0.40 0.50 0.60 0.70; do
  STAGEB+=("rcr_t${th}:policies_recurrence:RecurrencePredictEviction:lfu:VLLM_RCR_TABLE=${RCR_TABLE} VLLM_RCR_THRESHOLD=${th} VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru")
done
# The free exact-`d` ordering, never tested in this study.
for th in 0.50 0.70; do
  STAGEB+=("rcr_tick_t${th}:policies_recurrence:RecurrencePredictEviction:lfu:VLLM_RCR_TABLE=${RCR_TABLE} VLLM_RCR_THRESHOLD=${th} VLLM_RCR_TICK_ORDER=1 VLLM_RGP_WINDOW=32 VLLM_RGP_HORIZON_PASSES=16 VLLM_RGP_TIEBREAK=lru")
done

case "$STAGE" in
  stage0) CONFIGS=("${STAGE0[@]}") ;;
  stage6a) CONFIGS=("${STAGE6A[@]}") ;;
  stage7) CONFIGS=("${STAGE7[@]}") ;;
  stage10a) CONFIGS=("${STAGE10A[@]}") ;;
  stageb) CONFIGS=("${STAGEB[@]}") ;;
  stage6b) CONFIGS=("${STAGE6B[@]}") ;;
  stage6c) CONFIGS=("${STAGE6C[@]}") ;;
  a1) CONFIGS=("${A1[@]}") ;;
  stage2) CONFIGS=("${STAGE2[@]}") ;;
  stage2b) CONFIGS=("${STAGE2B[@]}") ;;
  a3)
    CONFIGS=()
    for point in "${A3_POINTS[@]}"; do
      IFS=: read -r pname recall fp <<< "$point"
      for persist in pass key; do
        CONFIGS+=("hbn_${pname}_${persist}:policies_horizon:NoisyHorizonBelady:lfu:VLLM_HB_MODE=exact VLLM_HB_TIEBREAK=lfu VLLM_HB_RECALL=${recall} VLLM_HB_FP=${fp} VLLM_HB_NOISE_PERSIST=${persist} VLLM_HB_NOISE_SEED=0")
      done
    done
    ;;
  a4) CONFIGS=("${A4[@]}") ;;
  all) CONFIGS=("${STAGE0[@]}" "${A1[@]}") ;;
  *) echo "unknown STAGE '$STAGE' (supported: stage0, a1, stage2, stage2b, a3, a4, all, stage6a, stage6b, stage6c, stage7)"; exit 1 ;;
esac

if [ "$STAGE" = "a3" ]; then
  # A3's horizon is per-capacity (VLLM_HB_HORIZON_TICKS varies by trace, not
  # by config) -- set once per trace inside run_one via a lookup, not baked
  # into CONFIGS. run_one below reads A3_HSTAR keyed by $tname.
  export ROAD_TO_OPT_A3=1
fi

export PYTHONPATH="$SCRIPTDIR:$LOWMEM${PYTHONPATH:+:$PYTHONPATH}"

run_one() {
  local tname="$1" tcap="$2" tpath="$3" tlstats="$4" cfg_spec="$5"
  local cname rest env_part rest2 pre_policy dec_policy out_dir log env_args oracle_args kv otable

  cname="${cfg_spec%%:*}"
  rest="${cfg_spec#*:}"
  env_part="${rest##*:}"
  rest2="${rest%:*}"
  pre_policy="${rest2##*:}"
  dec_policy="${rest2%:*}"

  out_dir="$OUT_ROOT/$tname/$cname"
  mkdir -p "$out_dir"
  log="$out_dir/replay.log"

  if [ -f "$out_dir/DONE" ]; then
    echo "[skip] $tname/$cname already done"
    return 0
  fi
  if [ ! -f "$tpath" ]; then
    echo "[skip] $tname/$cname trace not present yet"
    return 0
  fi

  env_args=()
  if [ "$env_part" != "-" ]; then
    for kv in $env_part; do
      env_args+=("$kv")
    done
  fi
  # Always pass --oracle-table: harmless (just an env var) for policies that
  # don't read it, and avoids fragile substring-matching on policy names to
  # decide when BeladyEviction-derived classes need it (CombinedOracleEviction
  # and OracleLocalRateEviction don't contain "opt"/"horizon" in their names).
  otable="$(dirname "$tpath")/oracle_table.npz"
  oracle_args=(--oracle-table "$otable")

  if [ "${ROAD_TO_OPT_A3:-0}" = "1" ]; then
    env_args+=("VLLM_HB_HORIZON_TICKS=${A3_HSTAR[$tname]}")
  fi

  echo "[$(date +%T)] start $tname/$cname (decode=$dec_policy prefill=$pre_policy cap=$tcap)"
  env "${env_args[@]}" $PY "$LOWMEM/replay_residency.py" "$tpath" \
    --decode-policy "$dec_policy" --prefill-policy "$pre_policy" \
    --capacity "$tcap" --num-layers 48 --num-experts 128 \
    --snapshot-every 2000 \
    "${oracle_args[@]}" \
    --out "$out_dir/residency.npz" \
    --live-stats "$tlstats" \
    > "$log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    touch "$out_dir/DONE"
    echo "[$(date +%T)] done  $tname/$cname"
  else
    echo "[$(date +%T)] FAILED $tname/$cname rc=$rc, see $log"
  fi
}

njobs=0
for trace_spec in "${TRACES[@]}"; do
  IFS=: read -r tname tcap tpath tlstats <<< "$trace_spec"
  for cfg_spec in "${CONFIGS[@]}"; do
    run_one "$tname" "$tcap" "$tpath" "$tlstats" "$cfg_spec" &
    njobs=$((njobs + 1))
    if [ "$njobs" -ge "$MAX_JOBS" ]; then
      wait -n
      njobs=$((njobs - 1))
    fi
  done
done
wait
echo "=== road_to_opt replay grid ($STAGE) done ==="

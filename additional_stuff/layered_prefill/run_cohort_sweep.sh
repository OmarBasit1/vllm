#!/usr/bin/env bash
# Phase 6 acceptance test (PLAN.md sec 10.5): does cohort admission
# (layered_max_inflight > 1) fix the TTFT/throughput regression Phase 5
# found? Bar: some config must beat the expert_cache_w2 baseline on mean
# TTFT without regressing throughput. "TPOT improved" is NOT sufficient
# evidence (Phase 5 already had TPOT at 0.41x while TTFT was 13.6x worse).
#
# Axes: layers_per_group in LAYERS_GRID x layered_max_inflight in
# INFLIGHT_GRID x --max-num-seqs in BATCH_GRID. Reuses Phase 5's exp30
# results for max_inflight=1 at batch=8 (identical config) rather than
# re-running them -- see seed_existing_b8_results() below; every other
# batch gets its own freshly-measured baseline.
#
# BATCH_GRID matters more than it looks: the client runs with
# --max-concurrency == --max-num-seqs, so at batch=8 there are rarely 8
# requests wanting prefill at the same instant and cohorts form well below
# layered_max_inflight regardless of the knob. Larger batches are the only
# regime where a big cohort can actually assemble.
#
# Usage:
#   ./run_cohort_sweep.sh sweep
#   BATCH_GRID="16" LAYERS_GRID="12" INFLIGHT_GRID="8" ./run_cohort_sweep.sh sweep
set -uo pipefail

ENV_BIN=${ENV_BIN:-/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin}
EXP=${EXP:-/export3/obasit/ClusterMoE/experiments/exp31_layered_cohort_sweep}
SRC_EXP=${SRC_EXP:-/export3/obasit/ClusterMoE/experiments/exp30_layered_prefill_sweep}
DATASET=${DATASET:-/export3/obasit/ClusterMoE/qwen3_coder/traffic/mooncake_100.jsonl}
DATASET_NAME=${DATASET_NAME:-timed_trace}
SCRIPTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHUNKDIR="$(cd "$SCRIPTDIR/../chunked_v_non_chunked" && pwd)"
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct
PORT=8002
NPROMPTS=${NPROMPTS:-100}
BATCH_GRID=${BATCH_GRID:-"8"}
LAYERS_GRID=${LAYERS_GRID:-"1 4 12"}
INFLIGHT_GRID=${INFLIGHT_GRID:-"2 4 8"}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
mkdir -p "$EXP/results" "$EXP/logs" "$EXP/monitor"

export HF_HOME=/export3/obasit/hf_home
export LD_LIBRARY_PATH=$ENV_BIN/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_VISIBLE_DEVICES=0
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-1800}

CURL="env -u LD_LIBRARY_PATH curl"
NUMACTL="$ENV_BIN/numactl --cpunodebind=1 --localalloc"

COMMON="$MODEL --max-model-len 8192 --gpu-memory-utilization 0.87 \
  --no-enable-prefix-caching --no-enable-chunked-prefill \
  --max-num-batched-tokens $MAX_NUM_BATCHED_TOKENS --port $PORT \
  --compilation-config {\"fast_moe_cold_start\":false}"

EXPERT_CACHE_COMMON="--offload-backend expert_cache --expert-cache-capacity 3072 \
  --expert-cache-predict-k -1 --expert-cache-prefetch-horizon 1 \
  --expert-cache-budget-gb 27 --expert-cache-params w13_weight w2_weight \
  --expert-cache-predictor-artifacts /export3/obasit/ClusterMoE/qwen3_coder \
  --expert-cache-waves 2 --enforce-eager"

BASELINE_ARGS="$EXPERT_CACHE_COMMON"

layered_args() {  # $1=layers_per_group $2=max_inflight
  echo "$EXPERT_CACHE_COMMON --enable-layered-prefill --layered-layers-per-group $1 --layered-max-inflight $2"
}

seed_existing_b8_results() {
  # max_inflight=1 at batch=8 is byte-for-byte the same experiment Phase 5
  # already ran (same code path: layered_max_inflight defaults to 1, and
  # cohort admission with cap 1 is exactly the old single-in-flight
  # behavior). Copy those results in under this sweep's naming convention
  # instead of re-running them.
  cp "$SRC_EXP/results/expert_cache_w2_baseline_b${BATCH}.json" \
     "$EXP/results/expert_cache_w2_baseline_b${BATCH}.json" 2>/dev/null
  cp "$SRC_EXP/logs/server_expert_cache_w2_baseline_b${BATCH}.log" \
     "$EXP/logs/server_expert_cache_w2_baseline_b${BATCH}.log" 2>/dev/null
  for layers in $LAYERS_GRID; do
    local src="$SRC_EXP/results/expert_cache_w2_layered_L${layers}_b${BATCH}.json"
    local dst="$EXP/results/expert_cache_w2_layered_L${layers}_mi1_b${BATCH}.json"
    [ -f "$src" ] && cp "$src" "$dst"
    # Copy the server log too, not just the result: summarize_layered_sweep.py
    # scrapes the ExpertCacheOffloader stats line out of it, so a seeded row
    # with no log shows up with a blank hit_rate/load_gb.
    local srclog="$SRC_EXP/logs/server_expert_cache_w2_layered_L${layers}_b${BATCH}.log"
    local dstlog="$EXP/logs/server_expert_cache_w2_layered_L${layers}_mi1_b${BATCH}.log"
    [ -f "$srclog" ] && cp "$srclog" "$dstlog"
  done
  echo "[$(date +%T)] seeded max_inflight=1 results from $SRC_EXP"
}

SERVER_PID=""

start_server() {  # $1=cfg $2=extra_args
  local cfg=$1 extra_args=$2
  local stale_pid
  stale_pid=$(lsof -ti ":$PORT" 2>/dev/null)
  if [ -n "$stale_pid" ]; then
    echo "[$(date +%T)] WARNING: port $PORT already held by pid(s) $stale_pid -- killing before start"
    kill -9 $stale_pid 2>/dev/null
    sleep 2
  fi
  echo "[$(date +%T)] starting server: $cfg"
  # shellcheck disable=SC2086
  $NUMACTL $ENV_BIN/vllm serve $COMMON $extra_args --max-num-seqs "$BATCH" \
    > "$EXP/logs/server_${cfg}.log" 2>&1 &
  SERVER_PID=$!
}

wait_ready() {
  for _ in $(seq 1 240); do
    $CURL -sf "localhost:$PORT/health" > /dev/null && return 0
    kill -0 "$SERVER_PID" 2> /dev/null || { echo "server died (see log)"; return 1; }
    sleep 10
  done
  echo "server readiness timeout"; return 1
}

start_server_ready() {  # $1=cfg $2=extra_args
  local cfg=$1 extra_args=$2
  for attempt in 1 2 3; do
    start_server "$cfg" "$extra_args"
    wait_ready && return 0
    echo "[$(date +%T)] startup attempt $attempt failed for $cfg, retrying"
    stop_server
  done
  echo "[$(date +%T)] giving up on $cfg after 3 attempts"
  return 1
}

stop_server() {
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2> /dev/null
  wait "$SERVER_PID" 2> /dev/null
  SERVER_PID=""
  local holder
  holder=$(lsof -ti ":$PORT" 2>/dev/null)
  [ -n "$holder" ] && kill -9 $holder 2>/dev/null
  local waited=0
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -lt 1000 ]; do
    sleep 5
    waited=$((waited + 5))
    if [ "$waited" -ge 120 ]; then
      echo "[$(date +%T)] ERROR: GPU memory still not freed after ${waited}s -- giving up"
      return 1
    fi
  done
}

run_bench() {  # $1=cfg
  local cfg=$1
  bash "$CHUNKDIR/monitor.sh" "$cfg" "b${BATCH}" "$EXP/monitor" "$PORT" &
  local mon_pid=$!
  local timed_trace_flags=()
  if [ "$DATASET_NAME" = "timed_trace" ]; then
    timed_trace_flags=(--no-self-timed --timed-trace-chunk-hash-size \
      "${TIMED_TRACE_CHUNK_HASH_SIZE:-512}")
  fi
  $NUMACTL $ENV_BIN/vllm bench serve \
    --backend openai --host 127.0.0.1 --port $PORT --model $MODEL \
    --dataset-name "$DATASET_NAME" --dataset-path "$DATASET" \
    --custom-output-len -1 --num-prompts "$NPROMPTS" --seed 0 --disable-shuffle \
    --ignore-eos --num-warmups 3 --burstiness 1.0 "${timed_trace_flags[@]}" \
    --request-rate inf --max-concurrency "$BATCH" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --save-detailed --result-dir "$EXP/results" \
    --result-filename "${cfg}.json" \
    --metadata "backend=$cfg" "max_num_seqs=$BATCH" \
    >> "$EXP/logs/bench_${cfg}.log" 2>&1
  local rc=$?
  kill "$mon_pid" 2> /dev/null; pkill -P "$mon_pid" 2> /dev/null
  echo "[$(date +%T)] bench $cfg done (rc=$rc)"
}

check_offloader() {  # $1=cfg
  grep -m1 "Offloader" "$EXP/logs/server_${1}.log" || echo "WARNING: no 'Offloader' line"
}

result_complete() {  # $1=cfg
  local f="$EXP/results/${1}.json"
  [ -f "$f" ] || return 1
  $ENV_BIN/python3 -c "
import json, sys
d = json.load(open('$f'))
sys.exit(0 if d.get('failed') == 0 and d.get('completed') == d.get('num_prompts') and d.get('completed', 0) > 0 else 1)
" 2>/dev/null
}

cmd=${1:-sweep}

case $cmd in
  sweep)
    for BATCH in $BATCH_GRID; do
      # Phase 5's exp30 only ever ran batch {2,4,8}; any other batch needs
      # its own baseline measured here, or the layered numbers have nothing
      # comparable to be a ratio against.
      if [ "$BATCH" = 8 ]; then
        seed_existing_b8_results
      fi
      cfg="expert_cache_w2_baseline_b${BATCH}"
      if result_complete "$cfg"; then
        echo "[$(date +%T)] skip $cfg: already complete"
      else
        if start_server_ready "$cfg" "$BASELINE_ARGS"; then
          check_offloader "$cfg"
          run_bench "$cfg"
          stop_server
        fi
      fi

      for layers in $LAYERS_GRID; do
        for mi in $INFLIGHT_GRID; do
          cfg="expert_cache_w2_layered_L${layers}_mi${mi}_b${BATCH}"
          if result_complete "$cfg"; then
            echo "[$(date +%T)] skip $cfg: already complete"
            continue
          fi
          start_server_ready "$cfg" "$(layered_args "$layers" "$mi")" || continue
          check_offloader "$cfg"
          run_bench "$cfg"
          stop_server
        done
      done
    done
    ;;
  *) echo "unknown command: $cmd"; exit 1 ;;
esac
echo "[$(date +%T)] all done: $cmd"

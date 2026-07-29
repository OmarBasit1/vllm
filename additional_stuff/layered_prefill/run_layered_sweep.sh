#!/usr/bin/env bash
# Phase 5 evaluation: does layered prefill (arXiv:2510.08055) actually help
# TTFT/TPOT/throughput on the real 30B model with the expert_cache offloader,
# vs. the expert_cache_w2 baseline (current code, no layered prefill)?
#
# Sweep axes: --layered-layers-per-group in LAYERS_GRID, --max-num-seqs in
# BATCH_GRID. One expert_cache_w2 baseline (layered prefill off) is run at
# each batch size too, for a like-for-like comparison on the SAME current
# codebase (deliberately NOT reusing older expert_cache_w2 result files from
# earlier experiments -- those predate Phase 7/layered-prefill fixes and
# would confound the comparison).
#
# Dataset: mooncake_100 timed_trace (mean input_length ~1628 tokens, per
# run_batch_sweep.sh's chunk-hash-size comment) -- layered prefill's whole
# thesis is reducing TTFT-stalling from LONG prefills interleaving with
# other requests' decode, so this "long-prompt trace" is the dataset where
# the mechanism should actually engage (default --layered-min-prompt-tokens
# 512 admits the large majority of this trace's prompts). A ShareGPT-style
# short-prompt-heavy pass (median ~45 tokens on the wildchat set already
# used by chunked_v_non_chunked/run_batch_sweep.sh) is deferred to a
# follow-up sweep -- Phase 5's TODO item for that dataset is intentionally
# left unchecked pending that follow-up.
#
# Usage:
#   ./run_layered_sweep.sh sweep              # full grid: baseline + layered_L{1,2,4,8,12} x batch{2,4,8}
#   LAYERS_GRID="4 8" BATCH_GRID="4" ./run_layered_sweep.sh sweep
set -uo pipefail

ENV_BIN=${ENV_BIN:-/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin}
EXP=${EXP:-/export3/obasit/ClusterMoE/experiments/exp30_layered_prefill_sweep}
DATASET=${DATASET:-/export3/obasit/ClusterMoE/qwen3_coder/traffic/mooncake_100.jsonl}
DATASET_NAME=${DATASET_NAME:-timed_trace}
SCRIPTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHUNKDIR="$(cd "$SCRIPTDIR/../chunked_v_non_chunked" && pwd)"
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct
PORT=8001
NPROMPTS=${NPROMPTS:-100}
BATCH_GRID=${BATCH_GRID:-"2 4 8"}
LAYERS_GRID=${LAYERS_GRID:-"1 2 4 8 12"}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
mkdir -p "$EXP/results" "$EXP/logs" "$EXP/monitor"

export HF_HOME=/export3/obasit/hf_home
export LD_LIBRARY_PATH=$ENV_BIN/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_VISIBLE_DEVICES=0
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-1800}

CURL="env -u LD_LIBRARY_PATH curl"
NUMACTL="$ENV_BIN/numactl --cpunodebind=1 --localalloc"

# Non-chunked prefill (layered prefill's comparison point per PLAN.md is the
# non-chunked baseline; chunked-prefill interaction is out of scope, see
# PLAN.md sec 6).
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

layered_args() {  # $1=layers_per_group
  echo "$EXPERT_CACHE_COMMON --enable-layered-prefill --layered-layers-per-group $1"
}

SERVER_PID=""

start_server() {  # $1=cfg $2=batch $3=extra_args
  local cfg=$1 batch=$2 extra_args=$3
  # Safety: refuse to start if a stale process is still bound to $PORT (e.g.
  # a prior run that didn't get cleanly killed) -- a silent bind() failure
  # here would leave this function's $SERVER_PID pointing at the WRONG
  # process while the port's real owner keeps serving unsupervised.
  local stale_pid
  stale_pid=$(lsof -ti ":$PORT" 2>/dev/null)
  if [ -n "$stale_pid" ]; then
    echo "[$(date +%T)] WARNING: port $PORT already held by pid(s) $stale_pid -- killing before start"
    kill -9 $stale_pid 2>/dev/null
    sleep 2
  fi
  echo "[$(date +%T)] starting server: $cfg batch=$batch"
  # shellcheck disable=SC2086
  $NUMACTL $ENV_BIN/vllm serve $COMMON $extra_args --max-num-seqs "$batch" \
    > "$EXP/logs/server_${cfg}_b${batch}.log" 2>&1 &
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

start_server_ready() {  # $1=cfg $2=batch $3=extra_args
  local cfg=$1 batch=$2 extra_args=$3
  for attempt in 1 2 3; do
    start_server "$cfg" "$batch" "$extra_args"
    wait_ready && return 0
    echo "[$(date +%T)] startup attempt $attempt failed for $cfg batch=$batch, retrying"
    stop_server
  done
  echo "[$(date +%T)] giving up on $cfg batch=$batch after 3 attempts"
  return 1
}

stop_server() {
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2> /dev/null
  wait "$SERVER_PID" 2> /dev/null
  SERVER_PID=""
  # Belt and suspenders: also kill whatever is actually bound to $PORT.
  # $SERVER_PID (from `numactl ... vllm serve ... &`'s $!) has previously
  # failed to reach the true server process in this harness -- don't rely
  # on it alone to guarantee the GPU is freed.
  local holder
  holder=$(lsof -ti ":$PORT" 2>/dev/null)
  [ -n "$holder" ] && kill -9 $holder 2>/dev/null
  # Bounded wait (was an unconditional `until`, which hung silently for a
  # full sweep run when the kill above didn't reach the real process --
  # fail loudly instead of blocking forever).
  local waited=0
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -lt 1000 ]; do
    sleep 5
    waited=$((waited + 5))
    if [ "$waited" -ge 120 ]; then
      echo "[$(date +%T)] ERROR: GPU memory still not freed after ${waited}s -- giving up on this stop_server call"
      return 1
    fi
  done
}

run_bench() {  # $1=cfg $2=batch
  local cfg=$1 batch=$2 tag="b${batch}"
  bash "$CHUNKDIR/monitor.sh" "$cfg" "$tag" "$EXP/monitor" "$PORT" &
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
    --request-rate inf --max-concurrency "$batch" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --save-detailed --result-dir "$EXP/results" \
    --result-filename "${cfg}_${tag}.json" \
    --metadata "backend=$cfg" "max_num_seqs=$batch" \
    >> "$EXP/logs/bench_${cfg}_${tag}.log" 2>&1
  local rc=$?
  kill "$mon_pid" 2> /dev/null; pkill -P "$mon_pid" 2> /dev/null
  echo "[$(date +%T)] bench $cfg/$tag done (rc=$rc)"
}

check_offloader() {  # $1=cfg $2=batch
  local log="$EXP/logs/server_${1}_b${2}.log"
  grep -m1 "Offloader" "$log" || echo "WARNING: no 'Offloader' line in $log"
}

result_complete() {  # $1=cfg $2=batch -- resume support: skip configs whose
  # result JSON already shows a full, clean completion (num_prompts ==
  # completed, 0 failed). Lets an interrupted sweep resume without
  # re-burning GPU time on configs already done.
  local f="$EXP/results/${1}_b${2}.json"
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
    for batch in $BATCH_GRID; do
      # baseline: expert_cache_w2, layered prefill off
      cfg="expert_cache_w2_baseline"
      if result_complete "$cfg" "$batch"; then
        echo "[$(date +%T)] skip $cfg batch=$batch: already complete"
      else
        start_server_ready "$cfg" "$batch" "$BASELINE_ARGS" || continue
        check_offloader "$cfg" "$batch"
        run_bench "$cfg" "$batch"
        stop_server
      fi

      for layers in $LAYERS_GRID; do
        cfg="expert_cache_w2_layered_L${layers}"
        if result_complete "$cfg" "$batch"; then
          echo "[$(date +%T)] skip $cfg batch=$batch: already complete"
          continue
        fi
        start_server_ready "$cfg" "$batch" "$(layered_args "$layers")" || continue
        check_offloader "$cfg" "$batch"
        run_bench "$cfg" "$batch"
        stop_server
      done
    done
    ;;
  *) echo "unknown command: $cmd"; exit 1 ;;
esac
echo "[$(date +%T)] all done: $cmd"

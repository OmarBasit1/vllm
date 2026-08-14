#!/usr/bin/env bash
# UVA vs Prefetch — max batch size (max-num-seqs) sweep.
#
# Question: is there a concurrency point where speculative Prefetch beats
# on-demand UVA? (n=100 capacity probes at max-concurrency=16 showed UVA
# ~2.2x faster; hypothesis is prefetch may win at low concurrency where
# PCIe has slack to hide transfer behind compute, per exp1 finding that
# chunked-vs-nonchunked barely matters, so prefill mode is fixed here to
# non-chunked to isolate the batch-size axis).
#
# GPU memory budget is IDENTICAL across every run: --gpu-memory-utilization
# and --cpu-offload-gb are fixed in COMMON regardless of batch size — vLLM's
# KV-cache pool is sized from a profiling pass keyed on gpu-memory-utilization
# and max-num-batched-tokens (both fixed), not on max-num-seqs, so raising the
# batch cap does not change how much GPU memory is reserved.
#
# Usage:
#   ./run_batch_sweep.sh sweep [cfg...]     # BATCH_GRID sweep (default below)
#   BATCH_GRID="1 4 16" ./run_batch_sweep.sh sweep uva
#   PREFILL_MODE=chunked ./run_batch_sweep.sh sweep uva prefetch expert_cache_w2
#   GPU=1 PORT=8001 TEMPERATURE=0 ./run_batch_sweep.sh sweep expert_cache_w1
#   DATASET_NAME=random RANDOM_INPUT_LEN=512 RANDOM_OUTPUT_LEN=1000 \
#     NPROMPTS=20 ./run_batch_sweep.sh sweep expert_cache_w1
set -uo pipefail

ENV_BIN=${ENV_BIN:-/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin}
EXP=${EXP:-/export3/obasit/ClusterMoE/experiments/exp3_batch_sweep}
DATASET=${DATASET:-/export3/obasit/ClusterMoE/experiments/exp1_chunk_interference/dataset/wildchat_1k.jsonl}
DATASET_NAME=${DATASET_NAME:-custom}
SCRIPTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct
GPU=${GPU:-0}
PORT=${PORT:-8000}
NPROMPTS=${NPROMPTS:-50}
# TEMPERATURE (env-overridable, default empty = vllm bench serve's own
# server-side default, i.e. NOT greedy -- see its own deprecation warning).
# Anything comparing routing/traces across runs needs deterministic decode,
# so those callers must set TEMPERATURE=0 explicitly.
TEMPERATURE=${TEMPERATURE:-}
BATCH_GRID=${BATCH_GRID:-"1 2 4 8 16 24 32"}
# DATASET_NAME=random (agents_isolation/PLAN_STUDY2_BTYPE.md Stage 1: fixed-
# length synthetic workloads for decode-heavy/mixed-heavy btype isolation)
# is fully synthetic -- no --dataset-path needed (RandomDataset.sample()
# never reads one). RANDOM_RANGE_RATIO=0.0 (default) means fixed lengths,
# no variance, so the actual btype composition matches the pass-arithmetic
# model's prediction as closely as possible.
RANDOM_INPUT_LEN=${RANDOM_INPUT_LEN:-1024}
RANDOM_OUTPUT_LEN=${RANDOM_OUTPUT_LEN:-128}
RANDOM_RANGE_RATIO=${RANDOM_RANGE_RATIO:-0.0}
# CAVEAT: RandomDataset samples both prompt AND length from uniform random
# vocab ids -- real text has a very different (skewed) expert-routing
# distribution than garbage tokens do, so `random` is NOT appropriate for
# any study whose results depend on expert-cache hit rate/routing (e.g.
# Study 2's btype isolation). Prefer DATASET_NAME=sharegpt +
# SHAREGPT_OUTPUT_LEN below for those -- real prompts, real live generation,
# only the target length is overridden.
# SHAREGPT_OUTPUT_LEN=N overrides --sharegpt-output-len (real prompt text
# unchanged, only the generation-length target); unset/empty = natural
# (real reference-completion) length, matching Study 1's original grid.
SHAREGPT_OUTPUT_LEN=${SHAREGPT_OUTPUT_LEN:-}
# PREFILL_MODE=nonchunked (default, this directory's original fixed axis) or
# =chunked (enables vLLM's default chunked-prefill scheduling instead).
PREFILL_MODE=${PREFILL_MODE:-nonchunked}
# Chunked-prefill's per-step chunk is bounded by this (it is also the KV-cache
# sizing knob per the comment above, so it stays fixed across the batch axis
# regardless of value chosen here).
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
case "$PREFILL_MODE" in
  nonchunked) CHUNKED_FLAG="--no-enable-chunked-prefill" ;;
  chunked) CHUNKED_FLAG="--enable-chunked-prefill" ;;
  *) echo "PREFILL_MODE must be 'chunked' or 'nonchunked', got '$PREFILL_MODE'"; exit 1 ;;
esac
mkdir -p "$EXP/results" "$EXP/logs" "$EXP/monitor"

export HF_HOME=/export3/obasit/hf_home
export LD_LIBRARY_PATH=$ENV_BIN/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_VISIBLE_DEVICES=$GPU
# agents_isolation/PLAN_STUDY2_BTYPE.md Stage 3: makes custom eviction
# policies (`--expert-cache-eviction-policy custom_eviction_policies:X`,
# ClusterMoE root, e.g. `custom_eviction_policies.py`) importable from a
# live `vllm serve` process -- without this, `create_eviction()`'s
# `module.path:ClassName` loader raises ModuleNotFoundError at startup.
export PYTHONPATH="$SCRIPTDIR/../../../${PYTHONPATH:+:$PYTHONPATH}"
# expert_cache eagerly loads every expert and CPU-pins it at startup, and the
# HF weights stream from /export3, so engine bring-up can exceed the default
# ready timeout. Raise it so a slow-but-healthy startup isn't killed (the
# 3-attempt retry in start_server_ready then only fires on genuine failures).
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-1800}

CURL="env -u LD_LIBRARY_PATH curl"
NUMACTL="$ENV_BIN/numactl --cpunodebind=1 --localalloc"

# Fixed across every run: model, GPU memory budget, CPU-offload budget,
# max-model-len, prefill mode ($PREFILL_MODE). Only --max-num-seqs varies.
COMMON="$MODEL --max-model-len 8192 --gpu-memory-utilization 0.87 \
  --no-enable-prefix-caching $CHUNKED_FLAG \
  --max-num-batched-tokens $MAX_NUM_BATCHED_TOKENS --port $PORT \
  --compilation-config {\"fast_moe_cold_start\":false}"
# --enforce-eager on every arm (not just expert_cache): expert_cache's
# cache-miss resolution is inherently data-dependent (inspects actual
# topk_ids values at runtime), which is fundamentally incompatible with
# CUDA graph capture, so it always runs eager. UVA and Prefetch normally run
# with CUDA graphs enabled; forcing eager here too is required for a fair
# apples-to-apples 3-way comparison rather than comparing expert_cache's
# eager numbers against the other two backends' graph-mode numbers.
UVA="--offload-backend uva --cpu-offload-gb 27 --cpu-offload-params w13_weight w2_weight \
  --enforce-eager"
PREFETCH="--offload-backend prefetch --offload-group-size 2 --offload-num-in-group 1 \
  --offload-prefetch-step 1 --offload-params w13_weight w2_weight --enforce-eager"
# expert_cache is now a single GLOBAL cross-layer expert cache: one GPU pool of
# --expert-cache-capacity experts is shared across ALL 48 layers (not a per-layer
# hot set). Experts a step needs that are resident ("hits") cost no transfer; the
# rest ("misses") are loaded on demand, evicting the least-valuable resident
# experts (graded LFU). The pool is sized for parity with the UVA arm's
# --cpu-offload-gb 27: this model has 128 experts/layer at ~9.0 MiB/expert (bf16
# w13+w2), so 3072 pooled experts ~= 3072*9.0 MiB ~= 27 GiB (P7.4 structural:
# no separate compute buffer any more -- `param.data` aliases the pool
# directly). --expert-cache-budget-gb 27 fails fast if the *measured* resident
# footprint drifts >15% from the UVA bar.
#
# --expert-cache-waves selects the per-layer schedule: 1 = stall (load all misses,
# then one kernel over hits+misses); 2 = overlap (compute resident hits while the
# misses stream in, then compute the misses; the runner sums the two). We sweep
# BOTH as separate arms for a head-to-head. Predicted upcoming-layer experts are
# prefetched within a measured PCIe budget (--expert-cache-predict-k /
# --expert-cache-prefetch-horizon). --expert-cache-max-transient-experts is gone
# (the old per-wave scratch no longer exists).
# EXPERT_CACHE_EXTRA_ARGS (env-overridable, default empty): appended verbatim
# so a one-off knob (e.g. P7.8's --expert-cache-eviction-policy-prefill) can be
# swept without changing the fixed baseline args every other comparison uses.
EXPERT_CACHE_COMMON="--offload-backend expert_cache --expert-cache-capacity 3072 \
  --expert-cache-predict-k -1 --expert-cache-prefetch-horizon 1 \
  --expert-cache-budget-gb 27 --expert-cache-params w13_weight w2_weight \
  --expert-cache-predictor-artifacts /export3/obasit/ClusterMoE/qwen3_coder \
  --enforce-eager ${EXPERT_CACHE_EXTRA_ARGS:-}"
EXPERT_CACHE_W1="$EXPERT_CACHE_COMMON --expert-cache-waves 1"
EXPERT_CACHE_W2="$EXPERT_CACHE_COMMON --expert-cache-waves 2"
# Round 7: waves 0 = adaptive, chosen per (layer, step) from live cache
# pressure (see ExpertCacheOffloader._use_two_waves). Sweep the split cost
# with VLLM_EXPERT_CACHE_WAVE_SPLIT_MS rather than editing this line.
EXPERT_CACHE_WA="$EXPERT_CACHE_COMMON --expert-cache-waves 0"

declare -A BACKEND_ARGS=(
  [uva]="$UVA" [prefetch]="$PREFETCH"
  [expert_cache_w1]="$EXPERT_CACHE_W1" [expert_cache_w2]="$EXPERT_CACHE_W2"
  [expert_cache_wa]="$EXPERT_CACHE_WA"
)
ALL_CFGS="uva prefetch expert_cache_w1 expert_cache_w2 expert_cache_wa"

SERVER_PID=""

start_server() {  # $1=cfg $2=batch $3=stage
  local cfg=$1 batch=$2 stage=$3
  echo "[$(date +%T)] starting server: $cfg batch=$batch"
  # VLLM_EXPERT_CACHE_STATS_JSON: periodically (and atomically, at shutdown)
  # rewritten with ExpertCacheOffloader.get_stats() -- setting it also
  # auto-enables `_detailed_stats` (see the field's docstring), which is
  # required for the btype (prefill_only/mixed/decode_only) breakdown to be
  # anything other than "unclassified". No-op for uva/prefetch (they have no
  # expert_cache offloader to read the env var).
  # shellcheck disable=SC2086
  VLLM_EXPERT_CACHE_STATS_JSON="$EXP/results/${cfg}_b${batch}_stats.json" \
    $NUMACTL $ENV_BIN/vllm serve $COMMON ${BACKEND_ARGS[$cfg]} --max-num-seqs "$batch" \
    > "$EXP/logs/server_${cfg}_b${batch}_${stage}.log" 2>&1 &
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

start_server_ready() {  # $1=cfg $2=batch $3=stage — retries: UVA pin_memory flakily fails at startup
  local cfg=$1 batch=$2 stage=$3
  for attempt in 1 2 3; do
    start_server "$cfg" "$batch" "$stage"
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
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")" -lt 1000 ]; do
    sleep 5
  done
}

run_bench() {  # $1=cfg $2=batch
  local cfg=$1 batch=$2 tag="b${batch}"
  bash "$SCRIPTDIR/monitor.sh" "$cfg" "$tag" "$EXP/monitor" "$PORT" &
  local mon_pid=$!
  # timed_trace (e.g. mooncake) defaults to replaying its own embedded
  # per-request timestamps (--self-timed), which would bypass the
  # --max-concurrency/--request-rate knobs this batch-size sweep depends on
  # to control concurrency. --no-self-timed is only valid for timed_trace
  # (errors otherwise), so gate it on $DATASET_NAME.
  #
  # --timed-trace-chunk-hash-size: TimedTrace._expand_prompt() reconstructs
  # each prompt by expanding `hash_ids` in chunks of this size, STOPPING once
  # it runs out of hash_ids entries -- it does not pad/extend to reach the
  # trace's declared input_length if hash_ids falls short. The vLLM arg
  # default (16) is the Qwen/Alibaba trace's chunk size; Moonshot/Mooncake
  # traces use 512 (per the flag's own --help text) -- passing the wrong
  # value silently truncates every prompt to len(hash_ids)*chunk_size instead
  # of the trace's real input_length (verified empirically against
  # mooncake_100.jsonl: chunk_size=16 reconstructed a mean of ~57 tokens vs a
  # declared mean of ~1628; chunk_size=512 reproduces the declared
  # input_length exactly for all 100 entries).
  local timed_trace_flags=()
  if [ "$DATASET_NAME" = "timed_trace" ]; then
    timed_trace_flags=(--no-self-timed --timed-trace-chunk-hash-size \
      "${TIMED_TRACE_CHUNK_HASH_SIZE:-512}")
  fi
  local temperature_flags=()
  [ -n "$TEMPERATURE" ] && temperature_flags=(--temperature "$TEMPERATURE")
  # random is fully synthetic (RandomDataset.sample() never reads
  # --dataset-path) -- omit it rather than pass an empty/irrelevant path,
  # and add the length knobs instead.
  local dataset_path_flags=(--dataset-path "$DATASET")
  local random_flags=()
  if [ "$DATASET_NAME" = "random" ]; then
    dataset_path_flags=()
    random_flags=(--random-input-len "$RANDOM_INPUT_LEN" \
      --random-output-len "$RANDOM_OUTPUT_LEN" \
      --random-range-ratio "$RANDOM_RANGE_RATIO")
  fi
  # sharegpt-output-len overrides the target decode length while keeping the
  # real human-turn prompt text and live model generation untouched -- unlike
  # `random` (uniformly-sampled vocab ids for BOTH prompt and length), this
  # keeps expert routing on real content. Leave SHAREGPT_OUTPUT_LEN unset for
  # natural (real reference-completion) lengths.
  local sharegpt_flags=()
  if [ "$DATASET_NAME" = "sharegpt" ] && [ -n "$SHAREGPT_OUTPUT_LEN" ]; then
    sharegpt_flags=(--sharegpt-output-len "$SHAREGPT_OUTPUT_LEN")
  fi
  # Load shape. Default (REQUEST_RATE unset or "inf"): saturating closed loop
  # at a pinned concurrency -- holds cache pressure CONSTANT by construction,
  # which is exactly the regime a fixed `waves` setting is tuned for. Setting
  # REQUEST_RATE to a finite value switches to open-loop Poisson arrivals with
  # NO concurrency cap, so the running batch size -- and therefore cache
  # pressure -- varies within a single run (round 7 phase 12c).
  local load_flags=()
  if [ "${REQUEST_RATE:-inf}" = "inf" ]; then
    load_flags=(--request-rate inf --max-concurrency "$batch")
  else
    load_flags=(--request-rate "$REQUEST_RATE")
  fi
  $NUMACTL $ENV_BIN/vllm bench serve \
    --backend openai --host 127.0.0.1 --port $PORT --model $MODEL \
    --dataset-name "$DATASET_NAME" "${dataset_path_flags[@]}" \
    --custom-output-len -1 --num-prompts "$NPROMPTS" --seed 0 --disable-shuffle \
    --ignore-eos --num-warmups 3 --burstiness 1.0 "${timed_trace_flags[@]}" \
    "${random_flags[@]}" "${sharegpt_flags[@]}" "${temperature_flags[@]}" \
    "${load_flags[@]}" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --save-detailed --result-dir "$EXP/results" \
    --result-filename "${cfg}_${tag}.json" \
    --metadata "backend=$cfg" "max_num_seqs=$batch" \
    >> "$EXP/logs/bench_${cfg}_${tag}.log" 2>&1
  local rc=$?
  kill "$mon_pid" 2> /dev/null; pkill -P "$mon_pid" 2> /dev/null
  echo "[$(date +%T)] bench $cfg/$tag done (rc=$rc)"
}

check_offloader() {  # $1=cfg $2=batch $3=stage
  local log="$EXP/logs/server_${1}_b${2}_${3}.log"
  grep -m1 "Offloader" "$log" || echo "WARNING: no 'Offloader' line in $log"
}

cmd=${1:-sweep}; shift || true
cfgs=${*:-$ALL_CFGS}

case $cmd in
  sweep)
    for cfg in $cfgs; do
      for batch in $BATCH_GRID; do
        start_server_ready "$cfg" "$batch" sweep || continue
        check_offloader "$cfg" "$batch" sweep
        run_bench "$cfg" "$batch"
        stop_server
      done
    done
    ;;
  *) echo "unknown command: $cmd"; exit 1 ;;
esac
echo "[$(date +%T)] all done: $cmd"

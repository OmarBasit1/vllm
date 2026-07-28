#!/usr/bin/env bash
# UVA vs Prefetch batch-size sweep, GPU memory capped to ~20 GiB (rest of the
# model lives on CPU). Same protocol as run_batch_sweep.sh (n=NPROMPTS
# requests, --request-rate inf, --max-concurrency=batch, non-chunked prefill)
# but with a much tighter memory budget requiring near-total expert offload.
#
# --gpu-memory-utilization 0.445 targets 20 GiB of this box's 44.99 GiB A40
# (46068 MiB). Verified via live smoke test (2026-07-20):
#   UVA:      --cpu-offload-gb 54 (all 48 layers x 1.125 GiB/layer of
#             w13_weight/w2_weight) -> "Total CPU offloaded parameters: 54.0",
#             actual nvidia-smi usage 20547 MiB (20.06 GiB), 15.73 GiB KV cache.
#   Prefetch: --offload-group-size 1 --offload-num-in-group 1 (offload every
#             layer, nothing permanently resident except the prefetch staging
#             buffer) -> "Initialized 48 modules ... Total GPU memory saved:
#             57.98 GB, Static buffer pool: 1.21 GB", actual usage 21697 MiB
#             (21.19 GiB) -- same 15.73 GiB KV cache pool as UVA (171,856 vs
#             171,840 tokens), so the two backends end up with matched
#             functional budgets despite the small static-buffer overhead.
# At 0.87 utilization (the full-memory sweep) only half the expert weight
# needed offloading; at this budget there's no room to keep any meaningful
# fraction of experts resident, so both backends offload essentially 100%.
#
# Usage:
#   ./run_batch_sweep_mem20gb.sh sweep [cfg...]
#   BATCH_GRID="2 8" NPROMPTS=25 ./run_batch_sweep_mem20gb.sh sweep uva
set -uo pipefail

ENV_BIN=/home/obasit/miniconda3/envs/vllm-moe/bin
EXP=${EXP:-/export3/obasit/ClusterMoE/experiments/exp5_mem20gb/vllm}
DATASET=/export3/obasit/ClusterMoE/experiments/exp1_chunk_interference/dataset/wildchat_1k.jsonl
SCRIPTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct
PORT=8000
NPROMPTS=${NPROMPTS:-25}
BATCH_GRID=${BATCH_GRID:-"2 4 8 16 24"}
mkdir -p "$EXP/results" "$EXP/logs" "$EXP/monitor"

export HF_HOME=/export3/obasit/hf_home
export LD_LIBRARY_PATH=/home/obasit/miniconda3/envs/vllm-moe/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_VISIBLE_DEVICES=0

CURL="env -u LD_LIBRARY_PATH curl"
NUMACTL="$ENV_BIN/numactl --cpunodebind=1 --localalloc"

COMMON="$MODEL --max-model-len 8192 --gpu-memory-utilization 0.445 \
  --no-enable-prefix-caching --no-enable-chunked-prefill \
  --max-num-batched-tokens 8192 --port $PORT \
  --compilation-config {\"fast_moe_cold_start\":false}"
UVA="--offload-backend uva --cpu-offload-gb 54 --cpu-offload-params w13_weight w2_weight"
PREFETCH="--offload-backend prefetch --offload-group-size 1 --offload-num-in-group 1 \
  --offload-prefetch-step 1 --offload-params w13_weight w2_weight"

declare -A BACKEND_ARGS=( [uva]="$UVA" [prefetch]="$PREFETCH" )
ALL_CFGS="uva prefetch"

SERVER_PID=""

start_server() {  # $1=cfg $2=batch $3=stage
  local cfg=$1 batch=$2 stage=$3
  echo "[$(date +%T)] starting server: $cfg batch=$batch"
  # shellcheck disable=SC2086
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

start_server_ready() {  # $1=cfg $2=batch $3=stage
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
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -lt 1000 ]; do
    sleep 5
  done
}

run_bench() {  # $1=cfg $2=batch
  local cfg=$1 batch=$2 tag="b${batch}"
  bash "$SCRIPTDIR/monitor.sh" "$cfg" "$tag" "$EXP/monitor" "$PORT" &
  local mon_pid=$!
  $NUMACTL $ENV_BIN/vllm bench serve \
    --backend openai --host 127.0.0.1 --port $PORT --model $MODEL \
    --dataset-name custom --dataset-path "$DATASET" \
    --custom-output-len -1 --num-prompts "$NPROMPTS" --seed 0 --disable-shuffle \
    --ignore-eos --num-warmups 3 --burstiness 1.0 \
    --request-rate inf --max-concurrency "$batch" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --save-detailed --result-dir "$EXP/results" \
    --result-filename "${cfg}_${tag}.json" \
    --metadata "backend=$cfg" "max_num_seqs=$batch" "gpu_mem_budget=20GB" \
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

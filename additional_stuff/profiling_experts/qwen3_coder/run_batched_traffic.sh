#!/usr/bin/env bash
# Drive the 2026-07-23 data-expansion traffic (sharegpt/burstgpt/mooncake/
# longbench, 100 reqs each) against the gate-input-logging server.
#
# mooncake/longbench are driven in small (5-request) chunks, restarting the
# server between chunks, AND with per-request length capped hard (mooncake
# input_length<=3000, longbench context<=10000 chars/~2.5K tokens). This is
# tighter than it sounds necessary because of a measured, not assumed, host
# RAM blowup in this branch's MoERequestLogger: a single ~5.5K-token request
# alone pushed host RSS to 115GB/251GB (a 1.3GB disk record for one request).
# A RAM watchdog (start_ram_watchdog) is a second line of defense that
# force-kills the server if available memory drops below a safety floor
# mid-chunk, regardless of whether the length caps above were conservative
# enough. sharegpt/burstgpt are short-context and safe to run as one session.
set -uo pipefail

ROOT=/export2/obasit/ClusterMoE/vllm-MoE-gate-logging
TRAFFIC=/export3/obasit/ClusterMoE/qwen3_coder/traffic
LOGDIR=/export3/obasit/ClusterMoE/qwen3_coder/pre_gating_logs
RUNLOG=/export3/obasit/ClusterMoE/qwen3_coder/traffic/batched_run.log
PORT=9100
HOST=127.0.0.1
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$RUNLOG"; }

start_server() {
    log "starting server..."
    HF_HOME=/export3/obasit/hf_home NCCL_P2P_LEVEL=PIX \
    VLLM_ENABLE_V1_MULTIPROCESSING=1 \
    nohup vllm serve "$MODEL" \
        --host 0.0.0.0 --port $PORT --tensor-parallel-size 2 --enforce-eager \
        --disable-custom-all-reduce --gpu-memory-utilization 0.90 \
        --max-model-len 32768 --enable-moe-profiling \
        --moe-profiling-log-dir "$LOGDIR" \
        >> "$RUNLOG" 2>&1 &
    SERVER_PID=$!
    log "server launcher pid=$SERVER_PID, waiting for health..."
    for i in $(seq 1 120); do
        if curl -sf "http://$HOST:$PORT/health" >/dev/null 2>&1; then
            log "server healthy after ${i}0s"
            return 0
        fi
        sleep 10
    done
    log "ERROR: server did not become healthy within 1200s"
    return 1
}

drain_log_writer() {
    # MoERequestLogger writes each finished request's record asynchronously;
    # killing the server right after the benchmark tool exits can lose
    # records still queued (observed empirically: a 5-request longbench
    # chunk lost all 5 to an immediate kill -9). Give the writer time to
    # catch up before stopping the server.
    log "draining log writer queue (90s)..."
    sleep 90
}

stop_server() {
    log "stopping server..."
    PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sort -u)
    if [ -n "$PIDS" ]; then
        for p in $PIDS; do
            kill -9 "$p" 2>/dev/null
        done
    fi
    pkill -9 -f "vllm serve" 2>/dev/null
    # nvidia-smi's compute-apps query can miss a still-running EngineCore
    # child if the parent has already gone zombie (observed empirically:
    # the launcher pid went <defunct> while EngineCore kept holding GPU mem
    # and did not show up in the query at that moment). Sweep by process
    # name too, since pkill -f on the display name works for this pattern
    # (unlike "VLLM::Worker", "VLLM::EngineCore" does appear via ps/comm).
    ps aux | grep -E "VLLM::(EngineCore|Worker)" | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 10
    log "server stopped"
}

wait_gpu_idle() {
    for i in $(seq 1 30); do
        TOTAL=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
        if [ "$TOTAL" -lt 500 ]; then
            log "GPUs idle (used=${TOTAL}MiB)"
            return 0
        fi
        sleep 5
    done
    log "WARNING: GPUs still busy after wait, proceeding anyway"
}

RAM_FLOOR_MB=40000  # abort mid-chunk if available RAM drops below ~40GB

start_ram_watchdog() {
    (
        while true; do
            AVAIL=$(free -m | awk '/^Mem:/{print $7}')
            if [ "$AVAIL" -lt "$RAM_FLOOR_MB" ]; then
                echo "[$(date +%H:%M:%S)] RAM WATCHDOG: available=${AVAIL}MiB below ${RAM_FLOOR_MB}MiB floor, force-killing server" >> "$RUNLOG"
                for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
                    kill -9 "$p" 2>/dev/null
                done
                pkill -9 -f "vllm serve" 2>/dev/null
                pkill -9 -f "aiperf" 2>/dev/null
                break
            fi
            sleep 5
        done
    ) &
    WATCHDOG_PID=$!
}

stop_ram_watchdog() {
    kill "$WATCHDOG_PID" 2>/dev/null
    wait "$WATCHDOG_PID" 2>/dev/null
}

run_short_traffic() {
    log "=== ShareGPT (100) + BurstGPT (100) ==="
    start_server || { log "abort: server failed to start for sharegpt/burstgpt"; return 1; }

    start_ram_watchdog
    log "-- sharegpt --"
    vllm bench serve --model "$MODEL" --backend vllm --host $HOST --port $PORT \
        --dataset-name sharegpt \
        --dataset-path /export3/obasit/ClusterMoE/qwen3_coder/traffic_raw/ShareGPT_V3_unfiltered_cleaned_split.json \
        --num-prompts 100 --seed 0 \
        --save-result --result-dir "$TRAFFIC" --result-filename sharegpt_bench_result.json \
        >> "$RUNLOG" 2>&1
    log "sharegpt done (exit=$?)"

    log "-- burstgpt --"
    vllm bench serve --model "$MODEL" --backend vllm --host $HOST --port $PORT \
        --dataset-name burstgpt \
        --dataset-path /export3/obasit/ClusterMoE/qwen3_coder/traffic_raw/BurstGPT_without_fails_2.csv \
        --num-prompts 100 --seed 0 \
        --save-result --result-dir "$TRAFFIC" --result-filename burstgpt_bench_result.json \
        >> "$RUNLOG" 2>&1
    log "burstgpt done (exit=$?)"
    drain_log_writer
    stop_ram_watchdog

    stop_server
    wait_gpu_idle
}

run_chunked_custom() {
    # $1 = name (for logging), $2 = glob of chunk files, output-len cap applied
    local name="$1"
    local chunkdir="$2"
    for f in $(ls "$chunkdir"/${name}_chunk_*.jsonl | sort); do
        log "=== $name chunk: $f ==="
        start_server || { log "abort: server failed to start for $f, skipping chunk"; stop_server; continue; }
        n=$(wc -l < "$f")
        start_ram_watchdog
        vllm bench serve --model "$MODEL" --backend vllm --host $HOST --port $PORT \
            --dataset-name custom --dataset-path "$f" \
            --num-prompts "$n" --custom-output-len 128 --ignore-eos --seed 0 \
            --save-result --result-dir "$TRAFFIC" --result-filename "${name}_$(basename "$f" .jsonl)_result.json" \
            >> "$RUNLOG" 2>&1
        log "$name chunk $f done (exit=$?)"
        drain_log_writer
        stop_ram_watchdog
        stop_server
        wait_gpu_idle
    done
}

mkdir -p "$TRAFFIC"
# NOTE: sharegpt+burstgpt (run_short_traffic) already completed successfully
# in an earlier invocation (2026-07-23 21:13-21:40; see
# sharegpt_bench_result.json / burstgpt_bench_result.json, both 100/100,
# 197/200 request logs verified intact) -- do not re-run, would just
# duplicate data. Resuming with the longbench/mooncake chunked portion only.

run_chunked_custom "longbench" "$TRAFFIC/chunks"

log "=== mooncake chunks (aiperf, mooncake_trace format) ==="
for f in $(ls "$TRAFFIC"/chunks/mooncake_chunk_*.jsonl | sort); do
    log "=== mooncake chunk: $f ==="
    start_server || { log "abort: server failed to start for $f, skipping chunk"; stop_server; continue; }
    n=$(wc -l < "$f")
    start_ram_watchdog
    aiperf profile --model "$MODEL" --url "http://$HOST:$PORT" --endpoint-type chat \
        --input-file "$f" --custom-dataset-type mooncake_trace \
        --streaming --concurrency 1 --request-rate 1 --arrival-pattern constant \
        --request-count "$n" \
        >> "$RUNLOG" 2>&1
    log "mooncake chunk $f done (exit=$?)"
    drain_log_writer
    stop_ram_watchdog
    stop_server
    wait_gpu_idle
done

log "=== ALL DONE ==="

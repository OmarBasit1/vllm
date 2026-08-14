#!/usr/bin/env bash
# agents_road_to_OPT ROUND 2 -- PIECE A capture.
#
# Captures per-token, per-layer ROUTED EXPERTS *and* GATE INPUTS for the same
# workload shape the replay study uses (ShareGPT, batch 4, temperature 0,
# 100 prompts -- matching run_capacity_sweep.sh's NPROMPTS/BATCH_GRID/
# TEMPERATURE), on the `gate-input-logging` branch.
#
# WHY A NEW CAPTURE AT ALL. The existing 747-request log set already answered
# the PREDICTOR-QUALITY question (see PROGRESS.md "PIECE A"): the Fate probe
# holds recall 0.87 at fp 0.21 across the pass, and the behind half is free
# from the router's own top-32. What it cannot give is a demand trace and a
# prediction stream that are the SAME run -- and the replay simulator needs
# both aligned tick-for-tick. This capture produces that pair, so the
# combined A+B policy can be MEASURED rather than projected.
#
# GPU: tensor-parallel 2 (the model is 57GB bf16; one A40 is 46GB, so a
# single-GPU load is impossible without offload). ONE job at a time -- this
# script never runs two servers concurrently.
#
# RAM: this branch's MoERequestLogger is memory-hungry (a single ~5.5K-token
# request pushed host RSS to 115GB in a prior run). ShareGPT is short-context
# and was explicitly recorded as safe to run in one session, but the watchdog
# below still force-stops the server if available memory falls under the
# floor, rather than letting the host thrash.
set -uo pipefail

ROOT=/export2/obasit/ClusterMoE/vllm-MoE-gate-logging
OUT=/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/piece_a_capture
LOGDIR=$OUT/gate_logs
RUNLOG=$OUT/capture.log
PORT=9137
HOST=127.0.0.1
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct
DATASET=/export3/obasit/ClusterMoE/qwen3_coder/traffic_raw/ShareGPT_V3_unfiltered_cleaned_split.json
NPROMPTS="${NPROMPTS:-100}"
CONCURRENCY="${CONCURRENCY:-4}"
RAM_FLOOR_GB="${RAM_FLOOR_GB:-40}"

mkdir -p "$LOGDIR"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$RUNLOG"; }

stop_server() {
    log "stopping server..."
    pkill -9 -f "vllm serve" 2>/dev/null
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sort -u); do
        kill -9 "$p" 2>/dev/null
    done
    sleep 15
}

start_ram_watchdog() {
    ( while true; do
        avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
        if [ "${avail:-999}" -lt "$RAM_FLOOR_GB" ]; then
            echo "[$(date +%H:%M:%S)] RAM WATCHDOG: ${avail}GB < ${RAM_FLOOR_GB}GB, killing server" >> "$RUNLOG"
            pkill -9 -f "vllm serve" 2>/dev/null
            exit 1
        fi
        sleep 20
      done ) &
    WATCHDOG_PID=$!
}

trap 'kill $WATCHDOG_PID 2>/dev/null; stop_server' EXIT

stop_server
start_ram_watchdog

log "starting gate-logging server (TP=2, both A40s, single job)..."
cd "$ROOT" || exit 1
HF_HOME=/export3/obasit/hf_home NCCL_P2P_LEVEL=PIX \
VLLM_ENABLE_V1_MULTIPROCESSING=1 \
nohup vllm serve "$MODEL" \
    --host 0.0.0.0 --port $PORT --tensor-parallel-size 2 --enforce-eager \
    --disable-custom-all-reduce --gpu-memory-utilization 0.90 \
    --max-model-len 32768 --enable-moe-profiling \
    --moe-profiling-log-dir "$LOGDIR" \
    >> "$RUNLOG" 2>&1 &

log "waiting for health (up to 20 min)..."
ok=0
for i in $(seq 1 120); do
    if curl -sf "http://$HOST:$PORT/health" >/dev/null 2>&1; then
        log "server healthy after ${i}0s"; ok=1; break
    fi
    sleep 10
done
[ "$ok" = 1 ] || { log "ERROR: server never became healthy; see $RUNLOG"; exit 1; }

log "running bench: sharegpt, $NPROMPTS prompts, concurrency $CONCURRENCY, temp 0"
HF_HOME=/export3/obasit/hf_home \
vllm bench serve --model "$MODEL" --backend vllm --host $HOST --port $PORT \
    --dataset-name sharegpt --dataset-path "$DATASET" \
    --num-prompts "$NPROMPTS" --max-concurrency "$CONCURRENCY" \
    --temperature 0 --seed 0 \
    --save-result --result-dir "$OUT" \
    >> "$RUNLOG" 2>&1
rc=$?
log "bench finished rc=$rc"

# The logger writes finished-request records asynchronously; an immediate
# kill loses whatever is still queued (a prior 5-request chunk lost all 5).
log "draining log writer (120s)..."
sleep 120

n=$(ls "$LOGDIR" 2>/dev/null | wc -l)
sz=$(du -sh "$LOGDIR" 2>/dev/null | cut -f1)
log "captured $n request records ($sz) in $LOGDIR"
log "PIECE A CAPTURE DONE"

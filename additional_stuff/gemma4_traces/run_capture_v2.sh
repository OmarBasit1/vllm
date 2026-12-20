#!/usr/bin/env bash
# Consolidated-capture trace collection for Gemma-4-26B-A4B-it (+ -assistant
# drafter): for each benchmark, start a traced server, send its workload rows
# one at a time (resumable, request id = row uid), stop ONLY that server,
# verify. Graph mode (CUDA graphs + compile), as last round.
#
#   run_capture_v2.sh <trace_root> <benchmark> [<benchmark> ...]
#     benchmarks: codegen sharegpt wildchat mmlu gsm8k longbench lmsys
#
# Protocol (as last round except K, the 32k context, prompt tail and the full
# router logits): chat template, one user message, no system prompt, thinking
# off, temperature 0, bs=1, K verified drafts, max_tokens from the row (2048),
# top-32 router probs with ids + raw fp32 router logits over all 128 experts,
# gate input none, max_num_batched_tokens 8192 (last round's value on the
# 96 GB card; an A100/A40 would default to 2048), prefix caching vLLM default
# (on, as last round).
#
# Layout: <trace_root>/verify/<benchmark>/          trace chunks + index + router_meta
#         <trace_root>/summaries/<benchmark>.results.jsonl / .summary.json
#         <trace_root>/logs/serve_<benchmark>.log, collect_<benchmark>.log,
#                            verify_<benchmark>.json
# Rerunning resumes (ok rows skipped; iter_no continues in the same dir).
#
# Env (defaults are this machine's):
#   K=10  PROMPT_TAIL=256 (0 = all)  ROUTER_LOGITS=1  SMOKE=N (first N rows; 0 = all)
#   TP=1 (2: --tensor-parallel-size 2 --disable-custom-all-reduce, NCCL_P2P_DISABLE=1;
#        needed on 46 GB A40s -- the bf16 model is ~52 GB)
#   CUDA_VISIBLE_DEVICES (unset = all), PORT=8040 (must be free)
#   MAX_MODEL_LEN=32768  MAX_NUM_BATCHED_TOKENS=8192  GPU_MEM_UTIL=0.90  PREFIX_CACHING (unset)
#   VENV=/home/obasit/miniconda3/envs/vllm-moe-expert-cache
#   PYTHONPATH gets <this worktree>[:EXTRA_PYLIBS] prepended (the env's editable
#     vllm points at another checkout)
#   LD_PREFIX: prepended to LD_LIBRARY_PATH (default empty)
#   CUDA_HOME (default: the env's nvidia/cu13 toolkit, for FlashInfer JIT)
#   HF_HOME=/export3/obasit/hf_home  WORKLOAD_DIR=.../dataset/workloads
#   CLIENT_TIMEOUT_S=3600  READY_TIMEOUT_S=1800
# The worktree needs vllm's compiled extensions (vllm/_C_stable_libtorch.abi3.so
# etc.); the script stops if they are missing.
# Launch: setsid nohup ./run_capture_v2.sh ROOT codegen ... > ROOT.log 2>&1 < /dev/null &
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE="$(cd "$HERE/../.." && pwd)"
ROOT="${1:?usage: run_capture_v2.sh <trace_root> <benchmark> [<benchmark> ...]}"; shift
(( $# )) || { echo "no benchmarks given" >&2; exit 2; }

export VENV="${VENV:-/home/obasit/miniconda3/envs/vllm-moe-expert-cache}"
export HF_HOME="${HF_HOME:-/export3/obasit/hf_home}"
_cu13="$VENV/lib/python3.11/site-packages/nvidia/cu13"
[[ -x "$_cu13/bin/nvcc" ]] && export CUDA_HOME="${CUDA_HOME:-$_cu13}"
export PYTHONPATH="$WORKTREE${EXTRA_PYLIBS:+:$EXTRA_PYLIBS}${PYTHONPATH:+:$PYTHONPATH}"
[[ -n "${LD_PREFIX:-}" ]] && export LD_LIBRARY_PATH="$LD_PREFIX${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
export TP="${TP:-1}"
export VLLM_MTP_TRACE_PROB_MODE=topm_ids
export VLLM_MTP_TRACE_GATE_INPUT=none
export VLLM_MTP_TRACE_TOP_M=32
export VLLM_MTP_TRACE_PROMPT_TAIL="${PROMPT_TAIL:-256}"
export VLLM_MTP_TRACE_ROUTER_LOGITS="${ROUTER_LOGITS:-1}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
K="${K:-10}"
PORT="${PORT:-8040}"
SMOKE="${SMOKE:-0}"
WORKLOAD_DIR="${WORKLOAD_DIR:-/export2/obasit/ClusterMoE/agents/paper_sigmetrics/agents_consolidated_data_collection/dataset/workloads}"
CLIENT_TIMEOUT_S="${CLIENT_TIMEOUT_S:-3600}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-1800}"
PY="$VENV/bin/python"
BASE="http://127.0.0.1:${PORT}"
mkdir -p "$ROOT/logs" "$ROOT/summaries" "$ROOT/verify"

log() { echo "[run_v2 $(date -u +%FT%TZ)] $*"; }
healthy() { env -u LD_LIBRARY_PATH curl -sf -m 5 "$BASE/health" >/dev/null 2>&1; }

# This tree builds the *_stable_libtorch libraries (what the CUDA platform imports).
# Build them in place for every GPU you run on (the 2026-07 build had sm_86-only
# MoE sort kernels: silent garbage + illegal memory access on A100).
for so in vllm/_C_stable_libtorch.abi3.so vllm/_moe_C_stable_libtorch.abi3.so \
          vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so; do
  if [[ ! -e "$WORKTREE/$so" ]]; then
    log "!!! $WORKTREE/$so missing: this worktree has no compiled extensions."
    log "    Build in place (setup.py build_ext --inplace; recipe in agents/paper_sigmetrics/"
    log "    agents_consolidated_data_collection/PROGRESS.md) or copy a build of this commit."
    exit 1
  fi
done
if ! (cd /tmp && "$PY" -c "import vllm, sys; sys.exit(0 if vllm.__file__.startswith('$WORKTREE/') else 1)" 2>/dev/null); then
  log "!!! $PY does not import vllm from $WORKTREE (PYTHONPATH=$PYTHONPATH)"; exit 1
fi
if ! "$PY" -c "import zstandard, msgspec" 2>/dev/null; then
  # the trace writer needs zstandard; vllm-moe-expert-cache does not ship it
  log "!!! $PY cannot import zstandard/msgspec. Put them in a private dir and pass it, e.g.:"
  log "    mkdir -p /export2/obasit/ClusterMoE/pylibs_g4 && cp -r \\"
  log "      /home/obasit/miniconda3/envs/vllm-moe/lib/python3.11/site-packages/zstandard{,-0.25.0.dist-info} \\"
  log "      /export2/obasit/ClusterMoE/pylibs_g4/ ; export EXTRA_PYLIBS=/export2/obasit/ClusterMoE/pylibs_g4"
  exit 1
fi

wait_ready() {  # pid
  local waited=0
  while (( waited < READY_TIMEOUT_S )); do
    kill -0 "$1" 2>/dev/null || return 1
    healthy && return 0
    sleep 5; waited=$((waited + 5))
  done
  return 1
}

stop_server() {  # pid == pgid (started with setsid): only our server's process group
  local pid="$1"
  kill -TERM "$pid" 2>/dev/null
  for _ in $(seq 1 90); do
    kill -0 -- "-$pid" 2>/dev/null || { log "server $pid stopped"; return 0; }
    sleep 2
  done
  log "server group $pid still alive after 180 s; SIGKILL to group $pid"
  kill -KILL -- "-$pid" 2>/dev/null
  sleep 5
}

SPID=""
cleanup() { [[ -n "$SPID" ]] && stop_server "$SPID"; SPID=""; }
trap 'cleanup; exit 130' INT TERM

rc=0
for bench in "$@"; do
  wfile="$WORKLOAD_DIR/$bench.jsonl"
  tdir="$ROOT/verify/$bench"
  if [[ ! -s "$wfile" ]]; then log "!!! $bench: no workload file $wfile"; rc=1; continue; fi
  if healthy; then
    log "!!! something already answers on $BASE -- refusing to start (set PORT)"; exit 1
  fi
  log "=== $bench: K=$K TP=$TP prompt_tail=$VLLM_MTP_TRACE_PROMPT_TAIL router_logits=$VLLM_MTP_TRACE_ROUTER_LOGITS max_model_len=$MAX_MODEL_LEN smoke=$SMOKE"
  setsid "$HERE/serve_trace.sh" "$tdir" "$K" "$PORT" > "$ROOT/logs/serve_${bench}.log" 2>&1 < /dev/null &
  SPID=$!
  if ! wait_ready "$SPID"; then
    log "!!! $bench: server failed to start; tail of logs/serve_${bench}.log:"
    tail -30 "$ROOT/logs/serve_${bench}.log"
    cleanup; rc=1; continue
  fi
  log "$bench: server $SPID ready"
  lim=(); (( SMOKE > 0 )) && lim=(--limit "$SMOKE")
  "$PY" "$HERE/collect.py" --workload "$wfile" --tag "$bench" --out "$ROOT/summaries/$bench" \
      --port "$PORT" --timeout "$CLIENT_TIMEOUT_S" "${lim[@]}" > "$ROOT/logs/collect_${bench}.log" 2>&1
  crc=$?
  log "$bench: collect exit=$crc"
  # Stop only after the writer has put every finished request on disk (a big
  # last chunk was lost to the shutdown force-kill in the 2026-12-20 smoke).
  "$PY" "$HERE/wait_trace.py" --trace-dir "$tdir" --results "$ROOT/summaries/$bench.results.jsonl" \
      --timeout "${TRACE_WAIT_S:-600}" >> "$ROOT/logs/collect_${bench}.log" 2>&1
  wrc=$?
  log "$bench: trace written check exit=$wrc ($(tail -1 "$ROOT/logs/collect_${bench}.log" | cut -c1-120))"
  (( wrc == 0 )) || rc=1
  cleanup
  (( crc == 0 )) || rc=1
  (cd "$WORKTREE/additional_stuff" && "$PY" -m gemma4_traces.verify_traces --mode verify \
      --trace-dir "$tdir" --k "$K" --procs "${VERIFY_PROCS:-16}" \
      --summary "$ROOT/summaries/$bench.summary.json" \
      --out "$ROOT/logs/verify_${bench}.json" > /dev/null)
  vrc=$?
  (( vrc == 0 )) || rc=1
  log "$bench: verify exit=$vrc ($ROOT/logs/verify_${bench}.json); $(du -sh "$tdir" 2>/dev/null | cut -f1)"
done
log "all done (rc=$rc)"
exit $rc

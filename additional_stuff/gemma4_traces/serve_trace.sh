#!/usr/bin/env bash
# Serve Gemma-4-26B-A4B-it with its -assistant drafter (K verified drafts) and
# the MTP expert trace on, for one 96 GB GPU (whole model resident, no expert
# cache). Runs in the foreground; launch with setsid nohup.
#
#   serve_trace.sh <trace_dir> [K=8] [port=8000]
#
# Env: VENV (default ~/venvs/gemma), HF_HOME (default ~/hf_home), MAX_MODEL_LEN
# (default 8192), GPU_MEM_UTIL (0.90). Trace knobs (VLLM_MTP_TRACE_*) are read
# by GPUModelRunner.init_mtp_trace_capturer.
# Switches: trace_dir "none" serves without the trace; EAGER=1 adds
# --enforce-eager (default off: the trace works under CUDA graphs + compile);
# ASYNC=1 drops --no-async-scheduling (needs trace off).
# Optional (unset = previous behaviour): TP=N (>1 adds --tensor-parallel-size N
# --disable-custom-all-reduce, NCCL_P2P_DISABLE=1, NCCL_SOCKET_IFNAME=lo),
# MAX_NUM_BATCHED_TOKENS, PREFIX_CACHING (1 / 0), MAX_NUM_SEQS (4).
# VLLM_MTP_TRACE_PROMPT_TAIL / VLLM_MTP_TRACE_ROUTER_LOGITS pass through.
set -euo pipefail
TRACE_DIR="${1:?usage: serve_trace.sh <trace_dir> [K] [port]}"
K="${2:-8}"
PORT="${3:-8000}"
VENV="${VENV:-$HOME/venvs/gemma}"
export HF_HOME="${HF_HOME:-$HOME/hf_home}"
# FlashInfer JIT-compiles kernels at warm-up and needs ninja + nvcc on PATH.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="${VENV}/bin:${CUDA_HOME}/bin:${PATH}"
export HF_HUB_OFFLINE=1
[[ "${TRACE_DIR}" != none ]] && export VLLM_MTP_TRACE_DIR="${TRACE_DIR}"
export VLLM_MTP_TRACE_PROB_MODE="${VLLM_MTP_TRACE_PROB_MODE:-topm_ids}"
export VLLM_MTP_TRACE_GATE_INPUT="${VLLM_MTP_TRACE_GATE_INPUT:-none}"
# Drafter backbone outputs are redundant and ~35% of raw bytes (pilot,
# 2026-10-08); off by default for the full corpus.
export VLLM_MTP_TRACE_DRAFT_BACKBONE="${VLLM_MTP_TRACE_DRAFT_BACKBONE:-0}"
[[ "${TRACE_DIR}" != none ]] && mkdir -p "${TRACE_DIR}"
MODE_ARGS=()
[[ "${EAGER:-0}" == 1 ]] && MODE_ARGS+=(--enforce-eager)
[[ "${ASYNC:-0}" == 0 ]] && MODE_ARGS+=(--no-async-scheduling)
if [[ "${TP:-1}" -gt 1 ]]; then
  MODE_ARGS+=(--tensor-parallel-size "${TP}" --disable-custom-all-reduce)
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
fi
[[ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]] && MODE_ARGS+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
[[ "${PREFIX_CACHING:-}" == 1 ]] && MODE_ARGS+=(--enable-prefix-caching)
[[ "${PREFIX_CACHING:-}" == 0 ]] && MODE_ARGS+=(--no-enable-prefix-caching)

# --no-async-scheduling: one trace iteration open at a time.
# --moe-backend triton: the router path the trace hooks (and the A40 expert
#   cache) use; a monolithic MoE kernel would route internally.
# --generation-config vllm: ignore the checkpoint's sampling defaults; the
#   client sends temperature 0.
# --language-model-only: no vision tower (text prompts only).
exec "${VENV}/bin/vllm" serve google/gemma-4-26B-A4B-it \
  --host 127.0.0.1 --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN:-8192}" \
  --max-num-seqs "${MAX_NUM_SEQS:-4}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.90}" \
  "${MODE_ARGS[@]}" \
  --moe-backend triton \
  --generation-config vllm \
  --language-model-only \
  --speculative-config "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":${K}}" \
  ${SERVE_EXTRA_ARGS:-}

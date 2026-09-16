#!/usr/bin/env bash
# Launch Qwen3.5-35B-A3B on 2x A40 (TP=2, BF16), optionally with MTP
# speculative decoding and/or MTP expert tracing.
#
# Usage:
#   ./serve.sh <tag> [num_speculative_tokens] [trace_dir] [force_zero_accept]
#
#   tag                - short name used for the server log file
#   K                  - if given and > 0, enable MTP spec decode with K draft tokens
#   trace_dir          - if given, enable --enable-mtp-expert-trace writing here
#                        (forces --enforce-eager; see mtp_trace_logger.py)
#   force_zero_accept  - if "1" (and K > 0), force the rejection sampler to
#                        reject every draft unconditionally, so exactly one
#                        token/iteration commits (byte-identical to K=0
#                        greedy decoding) while the drafter still runs its
#                        full K-step chain every iteration. Requires
#                        VLLM_USE_V2_MODEL_RUNNER to stay unset/0 -- the V2
#                        model runner path has its own separate rejection
#                        sampler that does not read this flag. See
#                        vllm/config/speculative.py's force_zero_accept field.
#
# Extra vLLM args can be appended via SERVE_EXTRA_ARGS.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${HERE}/env.sh"

TAG="${1:?usage: serve.sh <tag> [num_speculative_tokens] [trace_dir] [force_zero_accept]}"
K="${2:-0}"
TRACE_DIR="${3:-}"
FORCE_ZERO_ACCEPT="${4:-0}"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"

SPEC_ARGS=()
if [[ "${K}" -gt 0 ]]; then
  if [[ "${FORCE_ZERO_ACCEPT}" == "1" ]]; then
    SPEC_ARGS=(--speculative-config "{\"method\":\"qwen3_5_mtp\",\"num_speculative_tokens\":${K},\"force_zero_accept\":true}")
  else
    SPEC_ARGS=(--speculative-config "{\"method\":\"qwen3_5_mtp\",\"num_speculative_tokens\":${K}}")
  fi
fi

TRACE_ARGS=()
if [[ -n "${TRACE_DIR}" ]]; then
  mkdir -p "${TRACE_DIR}"
  # gate_input_mode=every_n: measured at scale (session 4) that hidden-state
  # capture is ~91% of trace bytes (~41 KB/token raw) versus <4 KB/token for
  # topk_ids/topk_weights/probs combined. Originally defaulted to "none" for
  # disk budget, but /export3 has 2.9TB free -- user asked (session 5) to
  # collect hidden states in the Stage 3 pass rather than run a separate
  # supplemental collection later, so this defaults back to "every_n".
  TRACE_ARGS=(
    --enable-mtp-expert-trace
    --mtp-expert-trace-dir "${TRACE_DIR}"
    --mtp-trace-gate-input-mode "${MTP_TRACE_GATE_INPUT_MODE:-every_n}"
    --mtp-trace-gate-input-every-n "${MTP_TRACE_GATE_INPUT_EVERY_N:-4}"
    --mtp-trace-prob-mode "${MTP_TRACE_PROB_MODE:-topm}"
    --mtp-trace-prob-top-m "${MTP_TRACE_PROB_TOP_M:-32}"
    # REQUIRED, not just recommended: async scheduling pipelines
    # execute_model() for iteration N+1 ahead of sample_tokens() for
    # iteration N, so begin_iteration()/end_iteration() (which share one
    # `self._state`) can interleave across two iterations and corrupt the
    # capture -- confirmed via a live crash: `torch.stack` on per-layer
    # topk_ids failing with mismatched token counts across layers within
    # one recorded iteration. (A second, unrelated overlap source -- empty
    # scheduling ticks at request boundaries -- was found and fixed directly
    # in gpu_model_runner.py in session 4, so this flag is no longer the
    # only thing standing between tracing and corrupted captures, but it's
    # still required for the async-scheduling race itself.)
    --no-async-scheduling
  )
fi

LOG="${SERVER_LOG_DIR}/serve_${TAG}.log"
echo "[serve] tag=${TAG} K=${K} trace_dir=${TRACE_DIR:-<off>} force_zero_accept=${FORCE_ZERO_ACCEPT} max_model_len=${MAX_MODEL_LEN} max_num_seqs=${MAX_NUM_SEQS} util=${GPU_MEM_UTIL}"
echo "[serve] log -> ${LOG}"

exec "${VENV_BIN}/vllm" serve "${MODEL}" \
  --host "${VLLM_HOST}" \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --enforce-eager \
  --disable-custom-all-reduce \
  "${SPEC_ARGS[@]}" \
  "${TRACE_ARGS[@]}" \
  ${SERVE_EXTRA_ARGS:-} \
  > "${LOG}" 2>&1

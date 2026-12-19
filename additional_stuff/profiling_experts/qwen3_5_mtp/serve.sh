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
#                        token/iteration commits, intended to approximate K=0
#                        greedy decoding while the drafter still runs its
#                        full K-step chain every iteration. NOT verified
#                        byte-identical to plain K=0 -- re-checked at K=8
#                        (Stage 9, 2026-09-16): 0/3 sampled prompts matched a
#                        real K=0 run exactly (divergence starting a few
#                        hundred chars in), consistent with Stage 8's K=4
#                        finding (1/9 matched). Each committed token is still
#                        a genuine greedy sample of the target model given
#                        its own prior output, so this is a real, coherent
#                        generation -- just not proven identical to a
#                        separate K=0 run of the same prompt. Root cause not
#                        conclusively diagnosed; leading candidate is
#                        floating-point drift between this mode's always-9-
#                        scheduled-tokens batch shape and K=0's 1-token
#                        decode shape taking different (not bit-exact)
#                        kernel code paths, amplified by greedy argmax.
#                        Requires VLLM_USE_V2_MODEL_RUNNER to stay unset/0 --
#                        the V2 model runner path has its own separate
#                        rejection sampler that does not read this flag. See
#                        vllm/config/speculative.py's force_zero_accept field.
#
# Extra vLLM args can be appended via SERVE_EXTRA_ARGS. Optional env (unset =
# vLLM default / previous behaviour): MAX_NUM_BATCHED_TOKENS,
# MTP_TRACE_PROMPT_TAIL (--mtp-trace-prompt-tail, keep the last N prompt rows),
# PREFIX_CACHING (1 / 0 -> --enable/--no-enable-prefix-caching), SERVE_LOG.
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
    --mtp-trace-prompt-tail "${MTP_TRACE_PROMPT_TAIL:-0}"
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

EXTRA_ARGS=()
[[ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]] && EXTRA_ARGS+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
[[ "${PREFIX_CACHING:-}" == 1 ]] && EXTRA_ARGS+=(--enable-prefix-caching)
[[ "${PREFIX_CACHING:-}" == 0 ]] && EXTRA_ARGS+=(--no-enable-prefix-caching)

LOG="${SERVE_LOG:-${SERVER_LOG_DIR}/serve_${TAG}.log}"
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
  "${EXTRA_ARGS[@]}" \
  ${SERVE_EXTRA_ARGS:-} \
  > "${LOG}" 2>&1

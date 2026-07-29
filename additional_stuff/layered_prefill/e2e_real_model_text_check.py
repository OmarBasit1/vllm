#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Like e2e_real_model_smoke.py but with real, in-distribution English
prompts instead of random token ids -- random-garbage prompts on a real
*trained* model can make greedy argmax numerically borderline (small
logit margins) even for the *same* expert_cache configuration run twice
(hit/miss-order-dependent bf16 summation is inherent to expert_cache,
independent of layered prefill), which would confound a mismatch there
with an actual layered-prefill bug. Real text should have much larger
logit margins and be robust to that noise, isolating whether layered
prefill itself is the problem.
"""

import argparse

from vllm import LLM, SamplingParams


PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
    "The quick brown fox jumps over the lazy",
    "Water boils at 100 degrees Celsius at sea level because",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    ap.add_argument("--predictor-artifacts", default="/export3/obasit/ClusterMoE/qwen3_coder")
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--layers-per-group", type=int, default=4)
    ap.add_argument("--layered-min-prompt-tokens", type=int, default=2)
    args = ap.parse_args()

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    common_kwargs = dict(
        model=args.model,
        max_model_len=8192,
        gpu_memory_utilization=0.87,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_batched_tokens=8192,
        enforce_eager=True,
        offload_backend="expert_cache",
        expert_cache_capacity=3072,
        expert_cache_predict_k=-1,
        expert_cache_prefetch_horizon=1,
        expert_cache_budget_gb=27,
        expert_cache_params=["w13_weight", "w2_weight"],
        expert_cache_predictor_artifacts=args.predictor_artifacts,
        seed=1234,
    )

    def run(enable_layered: bool):
        llm = LLM(
            enable_layered_prefill=enable_layered,
            layered_layers_per_group=args.layers_per_group,
            layered_min_prompt_tokens=args.layered_min_prompt_tokens,
            **common_kwargs,
        )
        outs = llm.generate(PROMPTS, sampling_params=sp)
        return [o.outputs[0].text for o in outs]

    print("=== baseline (expert_cache, layered prefill OFF) ===")
    baseline = run(False)
    print("=== layered prefill ON (expert_cache) ===")
    layered = run(True)

    for i, (p, b, l) in enumerate(zip(PROMPTS, baseline, layered)):
        print(f"[{i}] prompt: {p!r}")
        print(f"    baseline: {b!r}")
        print(f"    layered:  {l!r}")

    mismatches = [i for i, (b, l) in enumerate(zip(baseline, layered)) if b != l]
    if mismatches:
        raise SystemExit(f"FAIL: mismatches at indices {mismatches}")
    print(f"PASS: all {len(PROMPTS)} real-text prompts match on the real 30B model + expert_cache")


if __name__ == "__main__":
    main()

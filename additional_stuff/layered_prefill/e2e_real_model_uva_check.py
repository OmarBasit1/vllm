#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic: same real-model real-text check as
e2e_real_model_text_check.py, but with the UVA offload backend instead of
expert_cache. UVA has no shared cross-layer residency state, no eviction,
no async prefetch/predictor -- if layered prefill is correct here but not
with expert_cache, that pins the bug to expert_cache's stateful
assumptions rather than layered_prefill.py itself."""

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
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--layers-per-group", type=int, default=4)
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
        offload_backend="uva",
        cpu_offload_gb=27,
        cpu_offload_params=["w13_weight", "w2_weight"],
        layered_min_prompt_tokens=2,
        seed=1234,
    )

    def run(enable_layered: bool):
        llm = LLM(
            enable_layered_prefill=enable_layered,
            layered_layers_per_group=args.layers_per_group,
            **common_kwargs,
        )
        outs = llm.generate(PROMPTS, sampling_params=sp)
        return [o.outputs[0].text for o in outs]

    print("=== baseline (UVA, layered prefill OFF) ===")
    baseline = run(False)
    print("=== layered prefill ON (UVA) ===")
    layered = run(True)

    for i, (p, b, l) in enumerate(zip(PROMPTS, baseline, layered)):
        print(f"[{i}] prompt: {p!r}")
        print(f"    baseline: {b!r}")
        print(f"    layered:  {l!r}")

    mismatches = [i for i, (b, l) in enumerate(zip(baseline, layered)) if b != l]
    if mismatches:
        raise SystemExit(f"FAIL: mismatches at indices {mismatches}")
    print(f"PASS: all {len(PROMPTS)} prompts match on the real 30B model + UVA offload")


if __name__ == "__main__":
    main()

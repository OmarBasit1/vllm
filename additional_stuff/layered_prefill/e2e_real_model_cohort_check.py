#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 6 Stage 1 real-model correctness check: several long, layered-
eligible prompts submitted together with `layered_max_inflight > 1`, on the
real 30B model with real trained weights (UVA offload -- deterministic, no
expert_cache hit/miss-order noise, isolating cohort-admission correctness
specifically, same reasoning as e2e_real_model_uva_check.py).

This is the real-model analog of e2e_cohort_check.py's tiny-model test:
proves that N genuinely co-resident layered requests (same cohort, sub-
passes interleaved within the same engine iterations) don't corrupt each
other's KV writes or executor stash, at real activation magnitudes and
real weights -- exactly the scale Phase 4a's bug only manifested at.
"""

import argparse

from vllm import LLM, SamplingParams

PROMPTS = [
    "The history of the Roman Empire spans over a thousand years, beginning "
    "with the founding of the city of Rome and ending with the fall of "
    "Constantinople. During this time, Rome grew from a small settlement",
    "Machine learning models are trained by adjusting their internal "
    "parameters to minimize a loss function computed over a training "
    "dataset. This process, known as gradient descent, iteratively updates",
    "The Pacific Ocean is the largest and deepest of Earth's oceanic "
    "divisions. It extends from the Arctic Ocean in the north to the "
    "Southern Ocean in the south, and is bounded by Asia and Australia",
    "Photosynthesis is the process by which green plants and some other "
    "organisms use sunlight to synthesize nutrients from carbon dioxide "
    "and water. Photosynthesis in plants generally involves the green",
    "The stock market is a collection of exchanges where activities like "
    "buying, selling, and issuance of shares of publicly-held companies "
    "take place. Such financial activities are conducted through",
    "In computer science, a binary search tree is a rooted binary tree "
    "data structure where each internal node stores a key greater than "
    "all keys in its left subtree and less than all keys in its right",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--layers-per-group", type=int, default=4)
    ap.add_argument("--max-inflight", type=int, default=3)
    args = ap.parse_args()

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    common_kwargs = dict(
        model=args.model,
        max_model_len=8192,
        gpu_memory_utilization=0.87,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_batched_tokens=8192,
        max_num_seqs=8,
        enforce_eager=True,
        offload_backend="uva",
        cpu_offload_gb=27,
        cpu_offload_params=["w13_weight", "w2_weight"],
        layered_min_prompt_tokens=20,
        seed=1234,
    )

    def run(enable_layered: bool, max_inflight: int):
        llm = LLM(
            enable_layered_prefill=enable_layered,
            layered_layers_per_group=args.layers_per_group,
            layered_max_inflight=max_inflight,
            **common_kwargs,
        )
        outs = llm.generate(PROMPTS, sampling_params=sp)
        return [o.outputs[0].text for o in outs]

    print("=== baseline (UVA, layered prefill OFF) ===")
    baseline = run(False, max_inflight=1)
    print(f"=== layered prefill ON, layered_max_inflight={args.max_inflight} (cohort) ===")
    cohort = run(True, max_inflight=args.max_inflight)

    for i, (p, b, c) in enumerate(zip(PROMPTS, baseline, cohort)):
        print(f"[{i}] prompt: {p[:50]!r}...")
        print(f"    baseline: {b!r}")
        print(f"    cohort:   {c!r}")

    mismatches = [i for i, (b, c) in enumerate(zip(baseline, cohort)) if b != c]
    if mismatches:
        raise SystemExit(
            f"FAIL: cohort admission (max_inflight={args.max_inflight}) "
            f"diverged from baseline at {mismatches}/{len(PROMPTS)} prompts"
        )
    print(
        f"PASS: all {len(PROMPTS)} prompts match baseline with "
        f"layered_max_inflight={args.max_inflight} on the real 30B model + UVA"
    )


if __name__ == "__main__":
    main()

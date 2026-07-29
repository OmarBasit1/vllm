#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 end-to-end correctness check for layered prefill (see
agents_verticle_slicing/PLAN.md and TODO.md).

Unlike equivalence_check.py (which drives LayeredPrefillExecutor directly
via collective_rpc, bypassing the scheduler), this exercises the *real*
scheduler path: RequestStatus.LAYERED_PREFILLING admission, the
`_schedule_layered` group-cursor advance, and the "finish step" handoff --
via nothing but the normal `LLM.generate()` API with
`enable_layered_prefill=True`.

Compares greedy-sampled output tokens for the same prompts with layered
prefill on vs. off. Since layered prefill only changes *how* the prompt's
KV cache is computed (never what), greedy output must be identical (up to
bf16/MoE-kernel-order noise, which should not change the argmax token for
a reasonably-peaked tiny-model distribution across a short generation).

Usage:
    python additional_stuff/layered_prefill/e2e_check.py \
        --model /path/to/tiny_qwen3_moe
"""

import argparse

from vllm import LLM, SamplingParams


def _make_prompts(prompt_len: int, n: int, seed: int) -> list[list[int]]:
    import random

    rng = random.Random(seed)
    return [[rng.randrange(0, 50000) for _ in range(prompt_len)] for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-len", type=int, default=20)
    ap.add_argument("--num-prompts", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--layers-per-group", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    prompts = _make_prompts(args.prompt_len, args.num_prompts, args.seed)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    def run(enable_layered: bool) -> list[list[int]]:
        llm = LLM(
            model=args.model,
            load_format="dummy",
            enforce_eager=True,
            max_model_len=512,
            max_num_seqs=8,
            gpu_memory_utilization=0.3,
            dtype="bfloat16",
            enable_layered_prefill=enable_layered,
            layered_layers_per_group=args.layers_per_group,
            layered_min_prompt_tokens=2,
            seed=1234,
        )
        outs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            sampling_params=sp,
        )
        return [list(o.outputs[0].token_ids) for o in outs]

    print("=== running WITHOUT layered prefill (baseline) ===")
    baseline = run(False)
    print("=== running WITH layered prefill ===")
    layered = run(True)

    print(f"baseline: {baseline}")
    print(f"layered:  {layered}")

    mismatches = [
        i for i, (b, layered_out) in enumerate(zip(baseline, layered)) if b != layered_out
    ]
    if mismatches:
        raise SystemExit(
            f"FAIL: {len(mismatches)}/{len(prompts)} prompts produced "
            f"different greedy output with layered prefill on vs. off: "
            f"{mismatches}"
        )
    print(f"PASS: all {len(prompts)} prompts match between layered on/off")


if __name__ == "__main__":
    main()

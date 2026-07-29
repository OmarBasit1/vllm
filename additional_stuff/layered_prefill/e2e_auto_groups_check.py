#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 3 check for layered_auto_groups_target_tokens: prompts of very
different lengths get different layers_per_group in the same engine run
(exercises the per-layers_per_group executor cache in gpu_model_runner,
not just the single-static-value path Phase 2's tests used)."""

import argparse

from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--target-tokens", type=int, default=5)
    args = ap.parse_args()

    import random

    rng = random.Random(11)
    # Widely different lengths -> widely different num_groups/layers_per_group
    # under the adaptive policy (target_tokens=5 on an 8-layer tiny model).
    lengths = [6, 15, 40, 100]
    prompts = [[rng.randrange(0, 50000) for _ in range(n)] for n in lengths]
    sp = SamplingParams(temperature=0.0, max_tokens=6)

    def run(enable_layered: bool, auto_target: int):
        llm = LLM(
            model=args.model,
            load_format="dummy",
            enforce_eager=True,
            max_model_len=512,
            max_num_seqs=4,
            gpu_memory_utilization=0.3,
            dtype="bfloat16",
            enable_layered_prefill=enable_layered,
            layered_min_prompt_tokens=2,
            layered_auto_groups_target_tokens=auto_target,
            seed=42,
        )
        outs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts], sampling_params=sp
        )
        return [list(o.outputs[0].token_ids) for o in outs]

    baseline = run(False, 0)
    layered_auto = run(True, args.target_tokens)

    print(f"lengths:      {lengths}")
    print(f"baseline:     {baseline}")
    print(f"layered_auto: {layered_auto}")

    mismatches = [
        i for i, (b, r) in enumerate(zip(baseline, layered_auto)) if b != r
    ]
    if mismatches:
        raise SystemExit(f"FAIL: mismatches at indices {mismatches}")
    print(
        f"PASS: all {len(prompts)} prompts match with adaptive "
        f"layered_auto_groups_target_tokens={args.target_tokens}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 mixed-eligibility check: some prompts are long enough for the
layered path, others are below layered_min_prompt_tokens and must take the
normal path in the *same* engine instance, concurrently. Validates that
the two admission paths coexist correctly (not just layered-prefill in
isolation, as in e2e_check.py)."""

import argparse

from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers-per-group", type=int, default=3)
    args = ap.parse_args()

    import random

    rng = random.Random(7)
    # Mix of short (below threshold -> normal path) and long (-> layered
    # path) prompts, threshold set at 20 tokens.
    lengths = [5, 30, 8, 45, 3, 60, 15, 25]
    prompts = [[rng.randrange(0, 50000) for _ in range(n)] for n in lengths]
    sp = SamplingParams(temperature=0.0, max_tokens=6)

    def run(enable_layered: bool):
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
            layered_min_prompt_tokens=20,
            seed=99,
        )
        outs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts], sampling_params=sp
        )
        return [list(o.outputs[0].token_ids) for o in outs]

    baseline = run(False)
    layered = run(True)

    print(f"lengths:  {lengths}")
    print(f"baseline: {baseline}")
    print(f"layered:  {layered}")

    mismatches = [i for i, (b, r) in enumerate(zip(baseline, layered)) if b != r]
    if mismatches:
        raise SystemExit(f"FAIL: mismatches at indices {mismatches}")
    print(f"PASS: all {len(prompts)} mixed-length prompts match "
          f"(lengths {lengths}, threshold 20)")


if __name__ == "__main__":
    main()

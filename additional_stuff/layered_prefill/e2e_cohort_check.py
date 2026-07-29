#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 6 Stage 1 end-to-end correctness check: layered prefill with
`layered_max_inflight > 1` (cohort admission, PLAN.md sec 10.2) through the
real scheduler + real `LLM.generate()` path.

`test_scheduler_layered_prefill.py` already proves the scheduling mechanism
itself (cohort formation, lockstep advancement, mid-cohort exclusion) at the
unit level with no model involved. This script's job is different: prove
end-to-end correctness through the full runner/executor path when N>1
requests are genuinely co-resident in `layered_prefill_states` and their
sub-passes interleave within the same engine iterations -- exactly what
Phase 4a's KV-cache-write bug would have broken had it still been present,
and exactly what a naive multi-request implementation could get wrong (e.g.
one request's group-N sub-pass corrupting another's stash).

Usage:
    python additional_stuff/layered_prefill/e2e_cohort_check.py \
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
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=6)
    ap.add_argument("--layers-per-group", type=int, default=3)
    ap.add_argument("--max-inflight", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    prompts = _make_prompts(args.prompt_len, args.num_prompts, args.seed)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    def run(enable_layered: bool, max_inflight: int) -> list[list[int]]:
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
            layered_max_inflight=max_inflight,
            seed=1234,
        )
        outs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            sampling_params=sp,
        )
        return [list(o.outputs[0].token_ids) for o in outs]

    print("=== baseline (layered prefill off) ===")
    baseline = run(False, max_inflight=1)
    print(f"=== layered prefill on, layered_max_inflight={args.max_inflight} (cohorts of up to {args.max_inflight}) ===")
    cohort = run(True, max_inflight=args.max_inflight)
    print("=== layered prefill on, layered_max_inflight=1 (regression check: unchanged from Phase 2/3) ===")
    single = run(True, max_inflight=1)

    print(f"baseline:            {baseline}")
    print(f"layered (cohort={args.max_inflight}): {cohort}")
    print(f"layered (inflight=1): {single}")

    mismatches_cohort = [
        i for i, (b, c) in enumerate(zip(baseline, cohort)) if b != c
    ]
    mismatches_single = [
        i for i, (b, s) in enumerate(zip(baseline, single)) if b != s
    ]

    failed = False
    if mismatches_single:
        print(
            f"FAIL: layered_max_inflight=1 diverged from baseline at "
            f"{mismatches_single} -- this would be a regression vs. Phase 2/3"
        )
        failed = True
    if mismatches_cohort:
        print(
            f"FAIL: cohort admission (max_inflight={args.max_inflight}) diverged "
            f"from baseline at {mismatches_cohort}/{args.num_prompts} prompts"
        )
        failed = True

    if failed:
        raise SystemExit("FAIL: see above")
    print(
        f"PASS: all {args.num_prompts} prompts match baseline at both "
        f"layered_max_inflight=1 and layered_max_inflight={args.max_inflight}"
    )


if __name__ == "__main__":
    main()

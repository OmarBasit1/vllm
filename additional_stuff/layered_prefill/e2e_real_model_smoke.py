#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 4 smoke test: layered prefill + the expert_cache offload backend
together, on the real Qwen3-Coder-30B-A3B-Instruct model (48 layers, 128
experts/layer) -- everything through Phase 3 was validated only on a tiny
8-layer synthetic model, so this is the first check at real scale (real
PCIe transfers, real predictor artifacts, real block counts).

Not a benchmark (see run_batch_sweep.sh / Phase 5 for that) -- just
correctness + "does it run without error" at scale, comparing greedy
output tokens with layered prefill on vs. off, same as e2e_check.py.
"""

import argparse

from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    ap.add_argument("--predictor-artifacts", default="/export3/obasit/ClusterMoE/qwen3_coder")
    ap.add_argument("--prompt-len", type=int, default=600)
    ap.add_argument("--num-prompts", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--layers-per-group", type=int, default=4)
    args = ap.parse_args()

    import random

    rng = random.Random(3)
    prompts = [
        [rng.randrange(0, 100000) for _ in range(args.prompt_len)]
        for _ in range(args.num_prompts)
    ]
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
        layered_min_prompt_tokens=2,
        seed=1234,
    )

    def run(enable_layered: bool):
        llm = LLM(
            enable_layered_prefill=enable_layered,
            layered_layers_per_group=args.layers_per_group,
            **common_kwargs,
        )
        outs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts], sampling_params=sp
        )
        return [list(o.outputs[0].token_ids) for o in outs]

    print("=== baseline (expert_cache, layered prefill OFF) ===")
    baseline = run(False)
    print("=== layered prefill ON (expert_cache) ===")
    layered = run(True)

    print(f"baseline: {baseline}")
    print(f"layered:  {layered}")

    mismatches = [i for i, (b, r) in enumerate(zip(baseline, layered)) if b != r]
    if mismatches:
        raise SystemExit(f"FAIL: mismatches at indices {mismatches}")
    print(f"PASS: all {len(prompts)} prompts match on the real 30B model + expert_cache")


if __name__ == "__main__":
    main()

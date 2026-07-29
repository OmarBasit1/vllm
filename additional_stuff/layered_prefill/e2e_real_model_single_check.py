#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic: ONE prompt at a time (no concurrent requests, so no other
request is ever decoding while this one is layered-prefilling) on the
real model, no offload backend at all (full GPU residency -- the model
fits at bf16 on a single A40 if we don't reserve much KV cache, since
30B*2 bytes = ~60GB... it does NOT fit in 46GB. Use UVA with a small
cpu_offload_gb instead, since UVA was already shown to reproduce the bug
and is architecturally simpler.) Isolates whether concurrency is required
to trigger the bug or whether even a single isolated request is broken."""

import argparse

from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--layers-per-group", type=int, default=4)
    ap.add_argument("--prompt", default="The capital of France is")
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
        outs = llm.generate([args.prompt], sampling_params=sp)
        return outs[0].outputs[0].text

    baseline = run(False)
    layered = run(True)

    print(f"prompt:   {args.prompt!r}")
    print(f"baseline: {baseline!r}")
    print(f"layered:  {layered!r}")

    if baseline != layered:
        raise SystemExit("FAIL: single-prompt (no concurrency) mismatch")
    print("PASS: single-prompt, no concurrency, matches")


if __name__ == "__main__":
    main()

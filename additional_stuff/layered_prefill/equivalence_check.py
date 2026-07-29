#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 1 correctness check for LayeredPrefillExecutor (see
agents_verticle_slicing/PLAN.md and TODO.md).

Runs entirely inside the worker process via `LLM.collective_rpc` so it
exercises the real, live `GPUModelRunner`: real attention-group builders,
real per-layer KV cache tensors, real block tables. Compares the final
(post-norm) hidden state produced by:

  (a) LayeredPrefillExecutor with 1 group (the whole model as a single
      "group" -- i.e. an ordinary, unsplit forward pass), against
  (b) LayeredPrefillExecutor with N>1 groups, run group-by-group with the
      (hidden, residual) stash carried across calls.

Both use independent, disjoint KV cache block ranges so there is no
cross-talk between them. If layer-group splitting + stash handoff is
correct, (a) and (b) must produce the same hidden state (up to bf16
associativity/MoE-wave-order noise).

Usage:
    python additional_stuff/layered_prefill/equivalence_check.py \
        --model /path/to/tiny_qwen3_moe --prompt-len 37 --layers-per-group 3
"""

import argparse

import torch

from vllm import LLM


def _run_check(worker, prompt_len: int, layers_per_group: int, seed: int):
    from vllm.v1.worker.layered_prefill import (
        LayeredPrefillExecutor,
        supports_layered_prefill,
    )

    runner = worker.model_runner
    model = runner.model
    if not supports_layered_prefill(model):
        return {"error": f"unsupported model type {type(model).__name__}"}

    kv_cache_groups = runner.kv_cache_config.kv_cache_groups
    if len(kv_cache_groups) != 1:
        return {"error": f"expected 1 kv cache group, got {len(kv_cache_groups)}"}
    block_size = kv_cache_groups[0].kv_cache_spec.block_size
    num_blocks = runner.kv_cache_config.num_blocks
    needed = -(-prompt_len // block_size)
    if 1 + 2 * needed > num_blocks:
        return {
            "error": (
                f"not enough KV blocks: need {2 * needed}, have {num_blocks - 1}"
            )
        }

    blocks_a = list(range(1, 1 + needed))
    blocks_b = list(range(1 + needed, 1 + 2 * needed))

    g = torch.Generator(device="cpu").manual_seed(seed)
    vocab_size = runner.model_config.get_vocab_size()
    token_ids = torch.randint(
        0, min(vocab_size, 50000), (prompt_len,), generator=g, dtype=torch.long
    ).to(runner.device)

    num_layers = model.model.end_layer - model.model.start_layer

    ref_exec = LayeredPrefillExecutor(runner, layers_per_group=num_layers)
    assert ref_exec.plan.num_groups == 1, ref_exec.plan.bounds
    ref_state = ref_exec.run_all_groups(token_ids, [blocks_a])
    ref_hidden, _ = model.model.norm(ref_state.hidden_states, ref_state.residual)

    grp_exec = LayeredPrefillExecutor(runner, layers_per_group=layers_per_group)
    grp_state = grp_exec.run_all_groups(token_ids, [blocks_b])
    grp_hidden, _ = model.model.norm(grp_state.hidden_states, grp_state.residual)

    diff = (ref_hidden.float() - grp_hidden.float()).abs()
    return {
        "num_groups": grp_exec.plan.num_groups,
        "bounds": grp_exec.plan.bounds,
        "max_abs_diff": diff.max().item(),
        "mean_abs_diff": diff.mean().item(),
        "ref_norm": ref_hidden.float().norm().item(),
        "allclose_1e-2": torch.allclose(
            ref_hidden.float(), grp_hidden.float(), atol=1e-2, rtol=1e-2
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-len", type=int, default=37)
    ap.add_argument("--layers-per-group", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    llm = LLM(
        model=args.model,
        load_format="dummy",
        enforce_eager=True,
        max_model_len=512,
        max_num_seqs=4,
        gpu_memory_utilization=0.3,
        dtype="bfloat16",
    )

    results = llm.collective_rpc(
        _run_check,
        args=(args.prompt_len, args.layers_per_group, args.seed),
    )
    for i, r in enumerate(results):
        print(f"[worker {i}] {r}")
        if "error" in r:
            raise SystemExit(f"worker {i} error: {r['error']}")
        if not r["allclose_1e-2"]:
            raise SystemExit(
                f"worker {i}: layered != reference "
                f"(max_abs_diff={r['max_abs_diff']}, ref_norm={r['ref_norm']})"
            )
    print("PASS: layered-prefill group execution matches unsplit reference")


if __name__ == "__main__":
    main()

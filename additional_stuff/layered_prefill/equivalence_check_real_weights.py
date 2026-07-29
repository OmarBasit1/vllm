#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Like equivalence_check.py but with REAL trained weights (not
`load_format="dummy"`, which fills weights from U(-1e-3, 1e-3) -- small
enough that hidden-state norms stay near-degenerate through 48 layers,
which turned out to make every dummy-weight diagnostic in this
investigation pass regardless of whether a real bug exists. This is the
same direct hidden-state comparison as equivalence_check.py (bypasses the
scheduler via collective_rpc), but on real weights, to check whether
LayeredPrefillExecutor itself diverges at real activation magnitudes."""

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
        "ref_absmax": ref_hidden.float().abs().max().item(),
        "allclose_1e-2": torch.allclose(
            ref_hidden.float(), grp_hidden.float(), atol=1e-2, rtol=1e-2
        ),
        "allclose_1e-1": torch.allclose(
            ref_hidden.float(), grp_hidden.float(), atol=1e-1, rtol=1e-1
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    ap.add_argument("--prompt-len", type=int, default=50)
    ap.add_argument("--layers-per-group", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    llm = LLM(
        model=args.model,
        enforce_eager=True,
        max_model_len=512,
        max_num_seqs=4,
        gpu_memory_utilization=0.87,
        dtype="bfloat16",
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        offload_backend="uva",
        cpu_offload_gb=27,
        cpu_offload_params=["w13_weight", "w2_weight"],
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
            print(
                f"worker {i}: MISMATCH at atol=1e-2 "
                f"(max_abs_diff={r['max_abs_diff']}, ref_norm={r['ref_norm']}, "
                f"ref_absmax={r['ref_absmax']})"
            )
    if all(r.get("allclose_1e-2") for r in results):
        print("PASS: layered-prefill group execution matches unsplit reference")
    else:
        raise SystemExit("FAIL: see mismatch details above")


if __name__ == "__main__":
    main()

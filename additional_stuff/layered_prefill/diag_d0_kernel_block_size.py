#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 4a diagnostic D0: check whether the real runner's resolved
`kernel_block_size` per KV-cache-group differs from the manager
`block_size` -- `build_single_seq_attn_metadata()`
(vllm/v1/worker/layered_prefill.py) hardcodes
`kernel_block_size=block_size`, which is wrong if they differ. Cheap
config-only check via collective_rpc, no forward passes."""

import argparse

from vllm import LLM


def _check(worker):
    runner = worker.model_runner
    kv_cache_groups = runner.kv_cache_config.kv_cache_groups
    out = {
        "kernel_block_sizes": list(runner._kernel_block_sizes),
        "manager_block_sizes": [
            g.kv_cache_spec.block_size for g in kv_cache_groups
        ],
        "slot_mapping_modes": [
            str(m) for m in getattr(runner, "_init_slot_mapping_modes", [])
        ],
        "num_kv_cache_groups": len(kv_cache_groups),
        "attn_backends": [
            [type(ag.backend).__name__ for ag in group]
            for group in runner.attn_groups
        ],
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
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

    results = llm.collective_rpc(_check)
    for i, r in enumerate(results):
        print(f"[worker {i}] {r}")
        ks = r["kernel_block_sizes"]
        ms = r["manager_block_sizes"]
        if ks != ms:
            print(
                f"worker {i}: MISMATCH kernel_block_sizes={ks} != "
                f"manager_block_sizes={ms} -- build_single_seq_attn_metadata's "
                "hardcoded kernel_block_size=block_size is WRONG"
            )
        else:
            print(f"worker {i}: kernel_block_size == manager_block_size ({ks})")


if __name__ == "__main__":
    main()

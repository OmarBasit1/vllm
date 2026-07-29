#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 4a diagnostic D3: byte-level KV cache inspection across the
write-then-separate-read seam.

D2 proved: writing L tokens via LayeredPrefillExecutor and reading out the
last position WITHIN THE SAME forward call matches the real engine's
ground truth exactly. e2e_real_model_single_check.py (layers_per_group=48,
i.e. a SINGLE group -- no multi-group splitting) proved: writing L-1
tokens via the executor, then letting the real scheduler's finish step
read the L-th token via a SEPARATE later execute_model call, produces
garbled output. So the seam is specifically "write via executor, read via
a separate subsequent call."

This script reproduces that exact seam directly (bypassing the scheduler
via collective_rpc, for full control) and inspects raw layer-0 KV cache
tensor bytes before/after the separate continuation read, to see whether
the continuation call's own write corrupts/overwrites the just-written
context KV (wrong slot_mapping) or whether the context KV is intact and
the read/attention itself is what's wrong.
"""

import argparse

import torch

from vllm import LLM


def _build_continuation_attn_metadata(runner, position, seq_len, block_ids):
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.worker.block_table import BlockTable, SlotMappingMode

    num_tokens = position.shape[0]
    device = runner.device
    query_start_loc = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
    query_start_loc_cpu = query_start_loc.cpu()
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    is_prefilling = torch.tensor([False], device=device)

    kv_cache_groups = runner.kv_cache_config.kv_cache_groups
    group_spec = kv_cache_groups[0].kv_cache_spec
    block_size = group_spec.block_size
    req_block_ids = block_ids[0]

    block_table = BlockTable(
        block_size=block_size,
        max_num_reqs=1,
        max_num_blocks_per_req=max(1, len(req_block_ids)),
        max_num_batched_tokens=num_tokens,
        pin_memory=False,
        device=device,
        kernel_block_size=block_size,
        cp_kv_cache_interleave_size=1,
        slot_mapping_mode=SlotMappingMode.TOKEN_TO_KV_SLOT,
    )
    block_table.add_row(list(req_block_ids), 0)
    block_table.commit_block_table(1)
    block_table.compute_slot_mapping(1, query_start_loc, position)

    common = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=seq_lens,
        num_reqs=1,
        num_actual_tokens=num_tokens,
        max_query_len=num_tokens,
        max_seq_len=seq_len,
        block_table_tensor=block_table.get_device_tensor(1),
        slot_mapping=block_table.slot_mapping.gpu[:num_tokens],
        causal=True,
        is_prefilling=is_prefilling,
        positions=position,
    )

    attn_metadata = {}
    slot_mapping_by_layer = {}
    for attn_group in runner.attn_groups[0]:
        builder = attn_group.get_metadata_builder(0)
        md = builder.build(common_prefix_len=0, common_attn_metadata=common)
        for layer_name in attn_group.layer_names:
            attn_metadata[layer_name] = md
            slot_mapping_by_layer[layer_name] = common.slot_mapping
    return (
        attn_metadata,
        slot_mapping_by_layer,
        common.slot_mapping.clone(),
        common.block_table_tensor.clone(),
    )


def _run_check(worker, token_ids_list: list[int]):
    from vllm.forward_context import set_forward_context
    from vllm.v1.worker.layered_prefill import (
        LayeredPrefillExecutor,
        supports_layered_prefill,
    )

    runner = worker.model_runner
    model = runner.model
    if not supports_layered_prefill(model):
        return {"error": f"unsupported model type {type(model).__name__}"}

    block_size = runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
    L = len(token_ids_list)
    needed = -(-(L - 1) // block_size)
    blocks_a = list(range(1, 1 + needed))

    token_ids = torch.tensor(token_ids_list, dtype=torch.long, device=runner.device)
    num_layers = model.model.end_layer - model.model.start_layer

    # --- write context tokens 0..L-2 via one unsplit executor call ---
    exec_ = LayeredPrefillExecutor(runner, layers_per_group=num_layers)
    exec_.run_all_groups(token_ids[: L - 1], [blocks_a])

    layer0_attn = model.model.layers[0].self_attn.attn
    kv_before = layer0_attn.kv_cache[blocks_a].clone().float()

    # --- separate later call: continuation query for token L-1 ---
    last_token = token_ids[L - 1 : L]
    last_position = torch.tensor([L - 1], device=runner.device, dtype=torch.int64)
    finish_attn_metadata, finish_slot_mapping_by_layer, slot_mapping, block_table_tensor = (
        _build_continuation_attn_metadata(runner, last_position, L, [blocks_a])
    )

    with set_forward_context(
        finish_attn_metadata,
        runner.vllm_config,
        num_tokens=1,
        slot_mapping=finish_slot_mapping_by_layer,
    ):
        hidden = model.model.embed_input_ids(last_token)
        residual = None
        for layer in model.model.layers:
            hidden, residual = layer(last_position, hidden, residual)
    finish_hidden, _ = model.model.norm(hidden, residual)
    finish_logits = model.compute_logits(finish_hidden)
    finish_token = finish_logits.argmax(dim=-1).item()

    kv_after = layer0_attn.kv_cache[blocks_a].clone().float()

    # Context positions 0..L-2 should be UNTOUCHED by the continuation call
    # (which only writes its own new token's K/V at position L-1's slot).
    ctx_diff = (kv_after - kv_before).abs()
    per_block_max_diff = ctx_diff.amax(dim=(1, 2, 3)).tolist()

    new_tok_block = (L - 1) // block_size
    new_tok_offset = (L - 1) % block_size
    ctx_diff_excl_new_slot = ctx_diff.clone()
    ctx_diff_excl_new_slot[new_tok_block, :, new_tok_offset, :] = 0.0

    # Reference (independent, unsplit, ALL L tokens in one shot) for a
    # sanity check on the write itself and the final answer.
    blocks_ref = list(range(1 + needed, 1 + 2 * needed))
    ref_exec = LayeredPrefillExecutor(runner, layers_per_group=num_layers)
    ref_state = ref_exec.run_all_groups(token_ids, [blocks_ref])
    ref_hidden, _ = model.model.norm(ref_state.hidden_states, ref_state.residual)
    ref_logits = model.compute_logits(ref_hidden[-1:])
    ref_token = ref_logits.argmax(dim=-1).item()

    return {
        "L": L,
        "block_size": block_size,
        "blocks_a": blocks_a,
        "new_tok_block": new_tok_block,
        "new_tok_offset": new_tok_offset,
        "per_block_max_diff_after_continuation": per_block_max_diff,
        "max_unexpected_ctx_corruption": ctx_diff_excl_new_slot.max().item(),
        "finish_token": finish_token,
        "ref_token": ref_token,
        "match": finish_token == ref_token,
        "slot_mapping": slot_mapping.tolist(),
        "block_table_row0": block_table_tensor[0].tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    ap.add_argument("--prompt", default="The capital of France is")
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
    tokenizer = llm.get_tokenizer()
    token_ids = tokenizer.encode(args.prompt)

    results = llm.collective_rpc(_run_check, args=(list(token_ids),))
    for i, r in enumerate(results):
        print(f"[worker {i}] {r}")
        if "error" in r:
            raise SystemExit(f"worker {i} error: {r['error']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Direct test of the "finish step" mechanism in isolation (bypasses the
scheduler via collective_rpc, like equivalence_check.py): after writing KV
for tokens 0..L-2 via LayeredPrefillExecutor, manually run ONE more
attention step for token L-1 (a 1-token "continuation" query attending
over the just-written KV, exactly what Phase 2's finish step relies on
the normal scheduling path to do) and compare its logits/argmax against
an unsplit reference that runs all L tokens in one forward pass and reads
out the last position.

This isolates whether the layered-write-then-continuation-query pattern
itself is sound (independent of the real scheduler's NewRequestData/
input_batch plumbing, which every prior test in this investigation
conflated with this mechanism).
"""

import argparse

import torch

from vllm import LLM


def _build_continuation_attn_metadata(runner, position: torch.Tensor, seq_len: int, block_ids):
    """Like layered_prefill.build_single_seq_attn_metadata, but for a
    *continuation* query (1 new token attending over `seq_len` total
    context, where `seq_len > len(position)`) -- the helper in
    layered_prefill.py hardcodes seq_len == num_query_tokens, which only
    holds for a fresh prefill/layer-group call, not this "finish step"
    pattern."""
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
    return attn_metadata, slot_mapping_by_layer


def _run_check(worker, prompt_len: int, layers_per_group: int, seed: int):
    from vllm.v1.worker.layered_prefill import (
        LayeredPrefillExecutor,
        supports_layered_prefill,
    )
    from vllm.forward_context import set_forward_context

    runner = worker.model_runner
    model = runner.model
    if not supports_layered_prefill(model):
        return {"error": f"unsupported model type {type(model).__name__}"}

    kv_cache_groups = runner.kv_cache_config.kv_cache_groups
    block_size = kv_cache_groups[0].kv_cache_spec.block_size
    num_blocks = runner.kv_cache_config.num_blocks
    L = prompt_len  # full sequence length including the "finish" token
    needed = -(-L // block_size)
    if 1 + 3 * needed > num_blocks:
        return {"error": f"not enough KV blocks: need {3 * needed}"}

    blocks_ref = list(range(1, 1 + needed))
    blocks_layered = list(range(1 + needed, 1 + 2 * needed))

    g = torch.Generator(device="cpu").manual_seed(seed)
    vocab_size = runner.model_config.get_vocab_size()
    all_token_ids = torch.randint(
        0, min(vocab_size, 50000), (L,), generator=g, dtype=torch.long
    ).to(runner.device)

    num_layers = model.model.end_layer - model.model.start_layer

    # --- Reference: run all L tokens in ONE unsplit forward pass ---
    ref_exec = LayeredPrefillExecutor(runner, layers_per_group=num_layers)
    ref_state = ref_exec.run_all_groups(all_token_ids, [blocks_ref])
    ref_hidden, _ = model.model.norm(ref_state.hidden_states, ref_state.residual)
    ref_logits = model.compute_logits(ref_hidden[-1:])
    ref_token = ref_logits.argmax(dim=-1).item()

    # --- Layered: write KV for tokens 0..L-2 via N groups, then a
    # separate 1-token continuation query for token L-1 attending over
    # that KV (the "finish step" pattern) ---
    layered_exec = LayeredPrefillExecutor(runner, layers_per_group=layers_per_group)
    layered_exec.run_all_groups(all_token_ids[: L - 1], [blocks_layered])

    last_token = all_token_ids[L - 1 : L]
    last_position = torch.tensor([L - 1], device=runner.device, dtype=torch.int64)
    # Continuation query: seq_len=L (full context), query_start_loc=[0,1],
    # positions=[L-1] -- attends over all L KV positions, of which 0..L-2
    # were just written by the layered groups above and L-1 is written by
    # this call itself.
    finish_attn_metadata, finish_slot_mapping = _build_continuation_attn_metadata(
        runner, last_position, L, [blocks_layered]
    )

    with set_forward_context(
        finish_attn_metadata,
        runner.vllm_config,
        num_tokens=1,
        slot_mapping=finish_slot_mapping,
    ):
        hidden = model.model.embed_input_ids(last_token)
        residual = None
        for layer in model.model.layers:
            hidden, residual = layer(last_position, hidden, residual)
    finish_hidden, _ = model.model.norm(hidden, residual)
    finish_logits = model.compute_logits(finish_hidden)
    finish_token = finish_logits.argmax(dim=-1).item()

    diff = (ref_hidden[-1:].float() - finish_hidden.float()).abs()

    # --- Control: SAME continuation-query pattern, but the context
    # (tokens 0..L-2) was written by a single UNSPLIT call (not N
    # layered groups), on its own dedicated block range. If this control
    # ALSO diverges from ref_token, the bug is in
    # _build_continuation_attn_metadata / the continuation-query pattern
    # itself, not specific to multi-group layered writes. If the control
    # MATCHES ref_token, the bug is specifically about reading back KV
    # written across multiple separate layered group calls.
    blocks_control = list(range(1 + 2 * needed, 1 + 3 * needed))
    control_exec = LayeredPrefillExecutor(runner, layers_per_group=num_layers)
    control_exec.run_all_groups(all_token_ids[: L - 1], [blocks_control])
    control_attn_metadata, control_slot_mapping = _build_continuation_attn_metadata(
        runner, last_position, L, [blocks_control]
    )
    with set_forward_context(
        control_attn_metadata,
        runner.vllm_config,
        num_tokens=1,
        slot_mapping=control_slot_mapping,
    ):
        c_hidden = model.model.embed_input_ids(last_token)
        c_residual = None
        for layer in model.model.layers:
            c_hidden, c_residual = layer(last_position, c_hidden, c_residual)
    control_hidden, _ = model.model.norm(c_hidden, c_residual)
    control_logits = model.compute_logits(control_hidden)
    control_token = control_logits.argmax(dim=-1).item()

    return {
        "ref_token": ref_token,
        "finish_token": finish_token,
        "control_token": control_token,
        "match": ref_token == finish_token,
        "control_match": ref_token == control_token,
        "max_abs_diff": diff.max().item(),
        "ref_norm": ref_hidden[-1:].float().norm().item(),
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
        _run_check, args=(args.prompt_len, args.layers_per_group, args.seed)
    )
    for i, r in enumerate(results):
        print(f"[worker {i}] {r}")
        if "error" in r:
            raise SystemExit(f"worker {i} error: {r['error']}")
    all_match = all(r["match"] for r in results)
    all_control_match = all(r["control_match"] for r in results)
    print(f"layered-write continuation query matches ref: {all_match}")
    print(f"unsplit-write continuation query (control) matches ref: {all_control_match}")
    if all_match:
        print("PASS: finish-step continuation query matches unsplit reference")
    else:
        raise SystemExit("FAIL: finish-step continuation query diverges")


if __name__ == "__main__":
    main()

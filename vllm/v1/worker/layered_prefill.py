# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer-group prefill sub-pass executor ("layered prefill", arXiv:2510.08055).

Phase 1 scope (see agents_verticle_slicing/PLAN.md): a standalone executor
that runs a fixed prompt through one contiguous range of decoder layers at a
time, stashing `(hidden_states, residual)` between groups so a caller can
interleave other work (decode iterations) between group calls. This bypasses
`GPUModelRunner.execute_model`'s normal path entirely: no `input_batch`
membership, no sampling, no `SchedulerOutput`. Not yet wired into the
scheduler -- that is Phase 2.
"""

from dataclasses import dataclass, field

import torch

from vllm.forward_context import set_forward_context
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import EncoderOnlyAttentionSpec, UniformTypeKVCacheSpecs
from vllm.v1.worker.block_table import BlockTable, SlotMappingMode

# Decoder classes shaped like Qwen3MoeModel: an `embed_input_ids` entry
# point, a flat `layers` sequence, and a final `norm`, with each layer
# callable as `layer(positions, hidden_states, residual) -> (hidden, residual)`.
_REQUIRED_INNER_MODEL_ATTRS = ("embed_input_ids", "layers", "norm")


def supports_layered_prefill(model: torch.nn.Module) -> bool:
    """True if `model.model` exposes the embed/layers/norm shape this
    executor drives directly."""
    inner = getattr(model, "model", None)
    if inner is None:
        return False
    return all(hasattr(inner, attr) for attr in _REQUIRED_INNER_MODEL_ATTRS)


@dataclass
class LayerGroupPlan:
    """Contiguous decoder-layer index ranges, one executed per iteration."""

    bounds: list[tuple[int, int]]  # [(start, end), ...], end exclusive

    @classmethod
    def make(cls, num_layers: int, layers_per_group: int) -> "LayerGroupPlan":
        if layers_per_group <= 0:
            raise ValueError(
                f"layers_per_group must be >= 1, got {layers_per_group}"
            )
        bounds = [
            (start, min(start + layers_per_group, num_layers))
            for start in range(0, num_layers, layers_per_group)
        ]
        return cls(bounds=bounds)

    @classmethod
    def make_auto(
        cls, num_layers: int, prompt_len: int, target_tokens: int
    ) -> "LayerGroupPlan":
        """Paper's sec 4.4 policy mapped onto the layer axis: size the
        number of groups so per-iteration prefill work approximately
        matches a `target_tokens`-token chunk, i.e.
        `N_lg = max(1, ceil(prompt_len / target_tokens))`, then split the
        model into that many roughly-equal contiguous layer groups."""
        if target_tokens <= 0:
            raise ValueError(f"target_tokens must be >= 1, got {target_tokens}")
        num_groups = max(1, -(-prompt_len // target_tokens))
        num_groups = min(num_groups, num_layers)
        layers_per_group = -(-num_layers // num_groups)
        return cls.make(num_layers, layers_per_group)

    @property
    def num_groups(self) -> int:
        return len(self.bounds)


def build_single_seq_attn_metadata(
    runner,
    positions: torch.Tensor,
    block_ids: list[list[int]],
) -> tuple[dict, dict]:
    """Build a per-layer `AttentionMetadata` dict for one pure-prefill
    sequence of `len(positions)` tokens, plus the matching per-layer
    slot-mapping dict `set_forward_context` needs.

    Reuses the model runner's live attention-group builders and persistent
    per-layer KV cache tensors -- the same objects the normal
    `execute_model` path uses -- scoped to a single ad hoc request that
    never joins `input_batch`. `block_ids` is per-KV-cache-group (mirrors
    `NewRequestData.block_ids`); a single-group model (e.g. Qwen3-MoE, one
    full-attention KV cache group) passes a length-1 list.

    Returns `(attn_metadata, slot_mapping_by_layer)`. The second dict must
    be passed as `set_forward_context(..., slot_mapping=slot_mapping_by_layer)`:
    `unified_kv_cache_update` (vllm/model_executor/layers/attention/attention.py)
    reads the actual KV-cache write target from
    `get_forward_context().slot_mapping[layer_name]` -- a field separate
    from `AttentionMetadata`/`CommonAttentionMetadata.slot_mapping` -- and
    silently skips the cache write for any layer missing from it. Mirrors
    `GPUModelRunner._get_slot_mappings`'s `slot_mappings_by_layer`
    construction (same slot_mapping tensor broadcast to every layer_name in
    its KV-cache group).
    """
    num_tokens = positions.shape[0]
    device = runner.device
    # Build on CPU and copy up, rather than the other way round: a
    # `.cpu()` here is a device sync on every admission, which with cohort
    # admission means one sync per member per cohort.
    query_start_loc_cpu = torch.tensor([0, num_tokens], dtype=torch.int32)
    query_start_loc = query_start_loc_cpu.to(device, non_blocking=True)
    seq_lens = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    is_prefilling = torch.tensor([True], device=device)

    attn_metadata: dict = {}
    slot_mapping_by_layer: dict = {}
    kv_cache_groups = runner.kv_cache_config.kv_cache_groups
    for kv_cache_gid, group_spec in enumerate(kv_cache_groups):
        kv_cache_spec = group_spec.kv_cache_spec
        if isinstance(kv_cache_spec, EncoderOnlyAttentionSpec):
            continue
        req_block_ids = block_ids[kv_cache_gid]
        block_size = kv_cache_spec.block_size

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
        block_table.compute_slot_mapping(1, query_start_loc, positions)
        slot_mapping = block_table.slot_mapping.gpu[:num_tokens]

        common = CommonAttentionMetadata(
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            seq_lens=seq_lens,
            num_reqs=1,
            num_actual_tokens=num_tokens,
            max_query_len=num_tokens,
            max_seq_len=num_tokens,
            block_table_tensor=block_table.get_device_tensor(1),
            slot_mapping=slot_mapping,
            causal=True,
            is_prefilling=is_prefilling,
            positions=positions,
        )

        for attn_group in runner.attn_groups[kv_cache_gid]:
            builder = attn_group.get_metadata_builder(0)
            md = builder.build(common_prefix_len=0, common_attn_metadata=common)
            for layer_name in attn_group.layer_names:
                attn_metadata[layer_name] = md
                slot_mapping_by_layer[layer_name] = slot_mapping

    return attn_metadata, slot_mapping_by_layer


@dataclass
class LayeredPrefillState:
    """Per-request state carried between group calls: the token/block
    identity (fixed for the request's whole layered-prefill lifetime) plus
    the running `(hidden_states, residual)` stash and next-group cursor."""

    token_ids: torch.Tensor
    positions: torch.Tensor
    attn_metadata: dict
    slot_mapping_by_layer: dict
    next_group: int = 0
    hidden_states: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    done: bool = False
    _extra: dict = field(default_factory=dict)


class LayeredPrefillExecutor:
    """Runs a prompt through the decoder stack one contiguous layer group
    at a time, stashing `(hidden_states, residual)` between groups.

    Mirrors the per-layer loop in e.g. `Qwen3MoeModel.forward`, but lets the
    caller stop and resume at arbitrary layer-group boundaries across
    separate calls -- so a normal decode iteration can run in between (see
    PLAN.md sec 3.1/3.3). Bound to one live `GPUModelRunner`; stateless
    across requests (all per-request state lives in `LayeredPrefillState`).
    """

    def __init__(self, runner, layers_per_group: int):
        model = runner.model
        if not supports_layered_prefill(model):
            raise ValueError(
                f"{type(model).__name__} does not expose the "
                "embed_input_ids/layers/norm shape LayeredPrefillExecutor "
                "requires."
            )
        inner = model.model
        if getattr(inner, "start_layer", 0) != 0:
            raise ValueError(
                "LayeredPrefillExecutor requires a single pipeline-parallel "
                f"rank (start_layer={inner.start_layer})"
            )
        self.runner = runner
        self.model = model
        self.inner = inner
        num_layers = inner.end_layer - inner.start_layer
        self.num_layers = num_layers
        self.plan = LayerGroupPlan.make(num_layers, layers_per_group)

    def start(
        self,
        token_ids: torch.Tensor,
        block_ids: list[list[int]],
    ) -> LayeredPrefillState:
        """Build the (reused-every-group) attention metadata for `token_ids`
        and return a fresh state at group 0. Attention metadata depends
        only on the token/block identity, which is fixed for the whole
        prompt across every group -- so it is built exactly once here, not
        per group call."""
        num_tokens = token_ids.shape[0]
        positions = torch.arange(
            num_tokens, device=self.runner.device, dtype=torch.int64
        )
        attn_metadata, slot_mapping_by_layer = build_single_seq_attn_metadata(
            self.runner, positions, block_ids
        )
        return LayeredPrefillState(
            token_ids=token_ids,
            positions=positions,
            attn_metadata=attn_metadata,
            slot_mapping_by_layer=slot_mapping_by_layer,
        )

    def run_next_group(self, state: LayeredPrefillState) -> LayeredPrefillState:
        """Execute `state.next_group` (embedding the prompt first if this is
        group 0) and advance the cursor. Mutates and returns `state`."""
        if state.done:
            raise RuntimeError("LayeredPrefillState already finished all groups")
        start, end = self.plan.bounds[state.next_group]
        num_tokens = state.token_ids.shape[0]

        hidden = state.hidden_states
        residual = state.residual
        with set_forward_context(
            state.attn_metadata,
            self.runner.vllm_config,
            num_tokens=num_tokens,
            slot_mapping=state.slot_mapping_by_layer,
        ):
            if hidden is None:
                hidden = self.inner.embed_input_ids(state.token_ids)
            for layer_idx in range(start, end):
                layer = self.inner.layers[layer_idx]
                hidden, residual = layer(state.positions, hidden, residual)

        state.hidden_states = hidden
        state.residual = residual
        state.next_group += 1
        state.done = state.next_group >= self.plan.num_groups
        return state

    def run_all_groups(
        self,
        token_ids: torch.Tensor,
        block_ids: list[list[int]],
    ) -> LayeredPrefillState:
        """Convenience for testing/offline use: run every group back to
        back in one call (no decode interleaving). Production usage (Phase
        2) calls `start()` once and `run_next_group()` once per engine
        iteration instead."""
        state = self.start(token_ids, block_ids)
        while not state.done:
            self.run_next_group(state)
        return state

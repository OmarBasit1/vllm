"""Stage 7 Phase D feature builders, restricted to horizon<=1 (Decision 7i).
Every feature here is available at the moment iteration t begins (i.e. from
state as of the end of iteration t-1) -- PLAN.md Decision 7g's hard
constraint. Naming keeps the original f-numbering where a group survives the
K=1 restriction; f1/f2 (multi-step drafter hidden) collapse into f3 at K=1
and are dropped as redundant.

Dimensions (num_layers=40, num_experts=256, k=8, W=3):
  f3            drafter_hidden                 2048
  f5            current_topk multihot           10240  (40 x 256)
  f6            history multihot                30720  (3 x 40 x 256) -- NOT
                raw ids (960 = 3x40x8): raw expert ids fed as unnormalized
                floats is a broken representation (found via the Phase D
                scan, 2026-09-11 -- see FEATURE_DIMS comment), same class of
                bug as Stage 6's `mlp_position` loss blowup but categorical
                rather than merely unscaled
  f_drafter     drafter_topk multihot             256  (single vector, not
                per-layer -- the drafter has no native layer structure)
  f_meta        workload onehot + position + accept-so-far context   ~5-8
  fX            concatenation of all of the above
"""
from __future__ import annotations

import numpy as np

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.models import NUM_EXPERTS, NUM_LAYERS, TOPK  # noqa: E402
from stage6.tune import workload_onehot  # noqa: E402


def multihot_single(ids: np.ndarray, num_experts: int = NUM_EXPERTS) -> np.ndarray:
    """ids: (N, k) -> (N, num_experts) multi-hot, NOT per-layer."""
    n, k = ids.shape
    out = np.zeros((n, num_experts), dtype=np.float32)
    out[np.arange(n)[:, None], ids] = 1.0
    return out


def multihot_per_layer(ids: np.ndarray, num_experts: int = NUM_EXPERTS) -> np.ndarray:
    """ids: (N, layers, k) -> (N, layers * num_experts) multi-hot, flattened."""
    n, layers, k = ids.shape
    out = np.zeros((n, layers, num_experts), dtype=np.float32)
    sample_idx = np.arange(n)[:, None, None]
    layer_idx = np.arange(layers)[None, :, None]
    out[sample_idx, layer_idx, ids] = 1.0
    return out.reshape(n, -1)


FEATURE_DIMS = {
    "f3_drafter_hidden": 2048,
    "f5_current_topk": NUM_LAYERS * NUM_EXPERTS,
    # BUGFIX (2026-09-11, found via the Phase D scan): the original
    # implementation fed raw expert ids (0-255) into a Linear layer as
    # unnormalized floats -- the same representational error as Stage 6's
    # `mlp_position` loss blowup, but worse here since ids are categorical,
    # not an unscaled-but-meaningful magnitude. `history_only` scored 0.112
    # AP, worse than `drafter_topk_only` (0.240) despite carrying far more
    # raw information, and `kitchen_sink` collapsed to match it instead of
    # benefiting from its other (good) ingredients -- multihot per W-slot,
    # matching f5's convention, fixes the representation.
    "f6_history_multihot": 3 * NUM_LAYERS * NUM_EXPERTS,
    "f_drafter_topk": NUM_EXPERTS,
    "f_meta": None,  # depends on n_workloads, filled in at build time
    # gate_input: continuous hidden state that fed the MoE gate for current_topk's
    # routing, AT REGISTRATION time (t-1) -- same causal timing as f5, just richer
    # (continuous, not discretized to top-8 ids). SUBSAMPLED to every_n=4 layers
    # (10 of 40) at collection time -- a real, permanent limitation of the
    # existing corpus, not a choice made here. Dim depends on n_gate_layers in
    # the actual data, filled in at build time (see group_in_dim).
    "f_gate_input": None,
}


def build_feature(name: str, arrays: dict) -> np.ndarray:
    if name == "f3_drafter_hidden":
        return arrays["drafter_hidden"].astype(np.float32)
    if name == "f5_current_topk":
        return multihot_per_layer(arrays["current_topk"])
    if name == "f6_history_multihot":
        n, w, layers, k = arrays["history_topk"].shape
        parts = [multihot_per_layer(arrays["history_topk"][:, i, :, :]) for i in range(w)]
        return np.concatenate(parts, axis=1)
    if name == "f_drafter_topk":
        return multihot_single(arrays["drafter_topk"])
    if name == "f_meta":
        wl = workload_onehot(arrays["workload"])
        pos = arrays["position"].astype(np.float32)
        pos_norm = (pos / 1000.0)[:, None]
        pos_log = np.log1p(np.maximum(pos, 0)).astype(np.float32)[:, None] / 10.0
        accepted = arrays["accepted"].astype(np.float32)[:, None]
        return np.concatenate([wl, pos_norm, pos_log, accepted], axis=1)
    if name == "f_gate_input":
        n = arrays["target_gate_input"].shape[0]
        return arrays["target_gate_input"].astype(np.float32).reshape(n, -1)
    raise ValueError(name)


FEATURE_GROUPS = {
    "drafter_hidden_only": ["f3_drafter_hidden"],
    "current_topk_only": ["f5_current_topk"],
    "history_only": ["f6_history_multihot"],
    "drafter_topk_only": ["f_drafter_topk"],
    "drafter_hidden_plus_current": ["f3_drafter_hidden", "f5_current_topk"],
    "kitchen_sink": ["f3_drafter_hidden", "f5_current_topk", "f6_history_multihot", "f_drafter_topk", "f_meta"],
    "gate_input_only": ["f_gate_input"],
    "drafter_hidden_plus_current_plus_gate": ["f3_drafter_hidden", "f5_current_topk", "f_gate_input"],
}


def build_group(group: str, arrays: dict) -> np.ndarray:
    parts = [build_feature(name, arrays) for name in FEATURE_GROUPS[group]]
    return np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]


def group_in_dim(group: str, arrays: dict) -> int:
    dims = 0
    for name in FEATURE_GROUPS[group]:
        if name == "f_meta":
            dims += len(set(arrays["workload"].tolist())) + 3
        elif name == "f_gate_input":
            _, n_gate_layers, hidden = arrays["target_gate_input"].shape
            dims += n_gate_layers * hidden
        else:
            dims += FEATURE_DIMS[name]
    return dims

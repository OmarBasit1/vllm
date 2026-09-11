"""Stage 7 Phase C: metrics for the union target. PLAN.md Decision 7e.

Target cardinality is variable (8-16 at the K=1 restriction), so a fixed
top-8 hit-rate is meaningless here -- AP is budget-free and appropriate,
coverage@M gives the deployment-facing reading at a chosen prefetch budget.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def average_precision_per_layer(scores: np.ndarray, true_union: np.ndarray) -> np.ndarray:
    """scores: (N, layers, num_experts) float (logits or probabilities --
    AP is rank-based, so monotonic transforms don't matter).
    true_union: (N, layers, num_experts) bool/uint8.
    Returns (layers,) micro-AP: all N samples' (expert, label) pairs for a
    layer are pooled into one ranking problem, matching how a real deployment
    would rank "which experts to prefetch this layer" across the whole
    request stream, not per-sample.
    """
    n, layers, num_experts = scores.shape
    out = np.empty(layers, dtype=np.float64)
    for l in range(layers):
        y_true = true_union[:, l, :].reshape(-1).astype(np.int8)
        y_score = scores[:, l, :].reshape(-1)
        if y_true.sum() == 0:
            out[l] = float("nan")
            continue
        out[l] = average_precision_score(y_true, y_score)
    return out


def coverage_at_m(scores: np.ndarray, true_union: np.ndarray, m: int) -> np.ndarray:
    """Per-sample, per-layer coverage@M = |top-M(scores) ∩ true_union| / |true_union|.
    Returns (N, layers) array.
    """
    n, layers, num_experts = scores.shape
    top_m = np.argsort(-scores, axis=-1)[..., :m]  # (N, layers, m)
    pred = np.zeros_like(true_union, dtype=bool)
    sample_idx = np.arange(n)[:, None, None]
    layer_idx = np.arange(layers)[None, :, None]
    pred[sample_idx, layer_idx, top_m] = True
    inter = (pred & true_union.astype(bool)).sum(axis=-1)
    true_card = np.maximum(true_union.astype(bool).sum(axis=-1), 1)
    return inter / true_card


def summarize(scores: np.ndarray, true_union: np.ndarray, m_values: tuple[int, ...] = (8, 16, 24, 32, 40, 48, 64)) -> dict:
    ap = average_precision_per_layer(scores, true_union)
    out = {
        "ap_mean": float(np.nanmean(ap)),
        "ap_per_layer": ap.tolist(),
    }
    for m in m_values:
        cov = coverage_at_m(scores, true_union, m)
        out[f"coverage_at_{m}_mean"] = float(cov.mean())
    return out

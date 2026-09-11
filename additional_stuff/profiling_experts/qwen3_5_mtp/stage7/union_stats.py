"""Stage 7 Phase A + B: size the union-of-experts problem before training
anything, and score the zero-cost baselines (PLAN.md Decision 7e/7f), all
restricted to horizon<=1 (Decision 7i). CPU only.

Phase A: per-layer union cardinality distribution (|bonus_topk ∪ draft1_topk|),
broken out overall, by layer, by workload, and by whether draft_1 was accepted.

Phase B: four zero-cost baselines, each scored by coverage@|true union| (i.e.
at the predicted set's OWN size, not a fixed budget, since baselines differ in
how large a set they predict):
  B1 persistence      -- predict iteration t's union as the PRIOR iteration's
                          observed union (current_topk broadcast is not
                          available at K=1 restriction in the same way, so
                          this uses current_topk, the bonus-token routing
                          known at registration time, i.e. iteration t-1's
                          actual routing, replicated across all 40 layers is
                          wrong -- current_topk already IS per-layer, so B1
                          predicts current_topk directly, per layer, as a
                          size-8 set. See note in the function.)
  B2 persistence+hist -- union of the last W history iterations' current_topk
  B3 frequency prior  -- globally most-used experts per layer (train-set only)
  B4 drafter routing  -- the drafter's own drafter_topk, broadcast to all
                          40 layers (it has no per-layer structure)

Usage:
  python -m stage7.union_stats --traces-root DIR --out OUT.json
      [--max-per-workload N]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage7.dataset import UnionSample, stream_union_samples, union_multihot  # noqa: E402
from stage6.tune import request_grouped_split  # noqa: E402
from stage6.models import NUM_EXPERTS, NUM_LAYERS, TOPK  # noqa: E402


def collect(traces_root: str, max_per_workload: int | None) -> list[UnionSample]:
    samples: list[UnionSample] = []
    for wl_dir in sorted(glob.glob(os.path.join(traces_root, "*"))):
        if not os.path.isdir(wl_dir):
            continue
        workload = os.path.basename(wl_dir)
        t0 = time.time()
        n_before = len(samples)
        for s in stream_union_samples(wl_dir, workload, max_horizon=1, max_samples=max_per_workload):
            samples.append(s)
        print(f"[{workload}] collected {len(samples) - n_before} samples in {time.time()-t0:.1f}s", flush=True)
    return samples


def build_arrays(samples: list[UnionSample]) -> dict:
    n = len(samples)
    bonus_topk = np.stack([s.bonus_topk.astype(np.int64) for s in samples])
    draft1_topk = np.stack([s.draft1_topk.astype(np.int64) for s in samples])
    current_topk = np.stack([s.current_topk.astype(np.int64) for s in samples])
    drafter_topk = np.stack(
        [s.drafter_topk.astype(np.int64) if s.drafter_topk is not None else np.zeros(TOPK, dtype=np.int64)
         for s in samples]
    )
    history_topk = np.stack([s.history_topk.astype(np.int64) for s in samples])
    history_len = np.array([s.history_len for s in samples], dtype=np.int64)
    accepted = np.array([s.accepted for s in samples], dtype=bool)
    workload = np.array([s.workload for s in samples])
    request_id = np.array([s.request_id for s in samples])
    return {
        "bonus_topk": bonus_topk, "draft1_topk": draft1_topk, "current_topk": current_topk,
        "drafter_topk": drafter_topk, "history_topk": history_topk, "history_len": history_len,
        "accepted": accepted, "workload": workload, "request_id": request_id,
    }


def cardinality_stats(union: np.ndarray) -> dict:
    """union: (N, layers, num_experts) uint8. Returns per-sample-per-layer
    cardinality distribution stats."""
    card = union.sum(axis=-1)  # (N, layers)
    flat = card.reshape(-1).astype(np.int64)
    return {
        "mean": float(flat.mean()), "std": float(flat.std()),
        "min": int(flat.min()), "max": int(flat.max()),
        "p50": float(np.percentile(flat, 50)), "p90": float(np.percentile(flat, 90)),
        "p95": float(np.percentile(flat, 95)), "p99": float(np.percentile(flat, 99)),
        "frac_no_overlap_i.e._card16": float((card == 16).mean()),
        "frac_full_overlap_i.e._card8": float((card == 8).mean()),
        "per_layer_mean": card.mean(axis=0).tolist(),
    }


def coverage_at_own_size(pred_multihot: np.ndarray, true_union: np.ndarray) -> np.ndarray:
    """pred_multihot, true_union: (N, layers, num_experts) uint8/bool.
    Returns (N, layers) coverage = |pred ∩ true| / |true|, using the
    predicted set exactly as given (no top-M truncation) -- baselines predict
    sets of their own natural size, so this compares like-for-like on
    coverage while separately reporting each baseline's predicted set size.
    """
    inter = (pred_multihot.astype(bool) & true_union.astype(bool)).sum(axis=-1)
    true_card = true_union.astype(bool).sum(axis=-1)
    true_card = np.maximum(true_card, 1)
    return inter / true_card


def ids_to_multihot(ids: np.ndarray, num_experts: int = NUM_EXPERTS) -> np.ndarray:
    """ids: (N, layers, k) -> (N, layers, num_experts) uint8 multi-hot."""
    n, layers, k = ids.shape
    out = np.zeros((n, layers, num_experts), dtype=np.uint8)
    sample_idx = np.arange(n)[:, None, None]
    layer_idx = np.arange(layers)[None, :, None]
    out[sample_idx, layer_idx, ids] = 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-workload", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("=== collecting union samples (horizon<=1) ===", flush=True)
    t0 = time.time()
    samples = collect(args.traces_root, args.max_per_workload)
    print(f"total samples: {len(samples)} ({time.time()-t0:.1f}s)", flush=True)
    arrays = build_arrays(samples)
    del samples
    n = arrays["bonus_topk"].shape[0]
    n_unique_reqs = len(set(arrays["request_id"].tolist()))
    print(f"n_samples={n} n_unique_requests={n_unique_reqs}", flush=True)

    print("=== building union labels ===", flush=True)
    true_union = union_multihot(arrays["bonus_topk"], arrays["draft1_topk"])
    print(f"true_union shape={true_union.shape} dtype={true_union.dtype} "
          f"bytes={true_union.nbytes/1e9:.2f}GB", flush=True)

    results: dict = {"n_samples": n, "n_unique_requests": n_unique_reqs, "max_horizon": 1}

    # ---- Phase A: cardinality ----
    print("=== Phase A: union cardinality ===", flush=True)
    results["cardinality_overall"] = cardinality_stats(true_union)
    print(f"  overall: mean={results['cardinality_overall']['mean']:.2f} "
          f"p50={results['cardinality_overall']['p50']} p95={results['cardinality_overall']['p95']} "
          f"max={results['cardinality_overall']['max']}", flush=True)

    results["cardinality_by_workload"] = {}
    for wl in sorted(set(arrays["workload"].tolist())):
        mask = arrays["workload"] == wl
        results["cardinality_by_workload"][wl] = cardinality_stats(true_union[mask])
        print(f"  {wl}: mean={results['cardinality_by_workload'][wl]['mean']:.2f}", flush=True)

    results["cardinality_by_accepted"] = {}
    for acc_val, label in [(True, "draft1_accepted"), (False, "draft1_rejected")]:
        mask = arrays["accepted"] == acc_val
        if mask.sum() == 0:
            continue
        results["cardinality_by_accepted"][label] = cardinality_stats(true_union[mask])
        print(f"  {label} (n={int(mask.sum())}): mean={results['cardinality_by_accepted'][label]['mean']:.2f}",
              flush=True)

    # ---- request-grouped split for baselines (train stats only used for B3) ----
    train_idx, val_idx, test_idx = request_grouped_split(arrays["request_id"], seed=args.seed)
    print(f"split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)

    # ---- Phase B: baselines, scored on test split ----
    print("=== Phase B: zero-cost baselines (test split) ===", flush=True)
    baselines: dict = {}

    # B1: persistence -- predict the CURRENT (pre-registration, iteration t-1)
    # bonus-token routing as a stand-in for iteration t's union. This is a
    # size-8-per-layer prediction (current_topk already has per-layer
    # structure, unlike drafter_topk).
    pred_b1 = ids_to_multihot(arrays["current_topk"])
    cov_b1 = coverage_at_own_size(pred_b1, true_union)
    baselines["B1_persistence_current_topk"] = {
        "predicted_set_size_per_layer": TOPK,
        "coverage_mean": float(cov_b1[test_idx].mean()),
        "coverage_p50": float(np.percentile(cov_b1[test_idx], 50)),
    }

    # B2: persistence + history -- union of the last W (<=3) prior iterations'
    # current_topk, plus the immediate current_topk itself. Larger predicted
    # set, should cover more; reported set size is measured, not assumed,
    # since history_len varies (early in a request, fewer entries).
    hist = arrays["history_topk"]  # (N, W, layers, k)
    n_layers = hist.shape[2]
    pred_b2 = np.zeros((n, n_layers, NUM_EXPERTS), dtype=np.uint8)
    sample_idx = np.arange(n)[:, None, None]
    layer_idx = np.arange(n_layers)[None, :, None]
    pred_b2[sample_idx, layer_idx, arrays["current_topk"]] = 1
    for w in range(hist.shape[1]):
        pred_b2[sample_idx, layer_idx, hist[:, w, :, :]] = 1
    cov_b2 = coverage_at_own_size(pred_b2, true_union)
    b2_set_size = pred_b2.sum(axis=-1).mean()
    baselines["B2_persistence_or_history"] = {
        "predicted_set_size_per_layer_mean": float(b2_set_size),
        "coverage_mean": float(cov_b2[test_idx].mean()),
        "coverage_p50": float(np.percentile(cov_b2[test_idx], 50)),
    }

    # B3: static frequency prior -- top-8 globally most-used experts per
    # layer, computed from the TRAIN split only.
    train_union = true_union[train_idx]
    freq = train_union.sum(axis=0)  # (layers, num_experts)
    top8_per_layer = np.argsort(-freq, axis=-1)[:, :TOPK]  # (layers, 8)
    pred_b3 = np.zeros((n, n_layers, NUM_EXPERTS), dtype=np.uint8)
    pred_b3[:, np.arange(n_layers)[:, None], top8_per_layer] = 1
    cov_b3 = coverage_at_own_size(pred_b3, true_union)
    baselines["B3_static_frequency_prior"] = {
        "predicted_set_size_per_layer": TOPK,
        "coverage_mean": float(cov_b3[test_idx].mean()),
        "coverage_p50": float(np.percentile(cov_b3[test_idx], 50)),
    }

    # B4: drafter's own routing (drafter_topk), broadcast across all 40
    # layers -- it has no native per-layer structure.
    pred_b4 = np.zeros((n, n_layers, NUM_EXPERTS), dtype=np.uint8)
    drafter_broadcast = np.broadcast_to(arrays["drafter_topk"][:, None, :], (n, n_layers, TOPK))
    pred_b4[sample_idx, layer_idx, drafter_broadcast] = 1
    cov_b4 = coverage_at_own_size(pred_b4, true_union)
    baselines["B4_drafter_routing_broadcast"] = {
        "predicted_set_size_per_layer": TOPK,
        "coverage_mean": float(cov_b4[test_idx].mean()),
        "coverage_p50": float(np.percentile(cov_b4[test_idx], 50)),
    }

    for name, b in baselines.items():
        print(f"  {name}: set_size~{b.get('predicted_set_size_per_layer', b.get('predicted_set_size_per_layer_mean')):.1f} "
              f"coverage_mean={b['coverage_mean']:.4f}", flush=True)

    results["baselines"] = baselines
    results["split_sizes"] = {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)}

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

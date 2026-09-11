"""Stage 4 orchestrator: stream samples from all available Stage 3 traces,
build feature/label tensors, train the model catalog, and evaluate the
horizon sweep + feature ablation + accepted/rejected split.

Usage: python run_ablation.py --traces-root DIR --out results.json
       [--max-samples N] [--seed 0]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage4.dataset import Sample, stream_samples  # noqa: E402
from stage4.models import (  # noqa: E402
    NUM_EXPERTS,
    NUM_LAYERS,
    TOPK,
    MultiLayerHead,
    hit_rate,
    multihot_from_topk,
    predict_topk,
    topk_from_scores,
    train_model,
)

EARLY_LAYERS = list(range(0, 13))
MID_LAYERS = list(range(13, 27))
LATE_LAYERS = list(range(27, 40))


def collect_all_samples(traces_root: str, max_per_workload: int) -> list[Sample]:
    samples: list[Sample] = []
    for wl_dir in sorted(glob.glob(os.path.join(traces_root, "*"))):
        if not os.path.isdir(wl_dir):
            continue
        workload = os.path.basename(wl_dir)
        t0 = time.time()
        n_before = len(samples)
        for s in stream_samples(wl_dir, workload, max_samples=max_per_workload):
            samples.append(s)
        print(
            f"[{workload}] collected {len(samples) - n_before} samples in {time.time() - t0:.1f}s",
            flush=True,
        )
    return samples


def build_arrays(samples: list[Sample]):
    n = len(samples)
    true_topk = np.stack([s.true_topk.astype(np.int64) for s in samples])  # (n,40,8)
    current_topk = np.stack([s.current_topk.astype(np.int64) for s in samples])
    drafter_hidden = np.stack(
        [
            s.drafter_hidden.astype(np.float32)
            if s.drafter_hidden is not None
            else np.zeros(2048, dtype=np.float32)
            for s in samples
        ]
    )
    drafter_topk = np.stack(
        [
            s.drafter_topk.astype(np.int64)
            if s.drafter_topk is not None
            else np.zeros(TOPK, dtype=np.int64)
            for s in samples
        ]
    )
    horizon = np.array([s.horizon for s in samples], dtype=np.int64)
    accepted = np.array([s.accepted for s in samples], dtype=bool)
    workload = np.array([s.workload for s in samples])
    return {
        "true_topk": true_topk,
        "current_topk": current_topk,
        "drafter_hidden": drafter_hidden,
        "drafter_topk": drafter_topk,
        "horizon": horizon,
        "accepted": accepted,
        "workload": workload,
    }


def workload_onehot(workload: np.ndarray) -> np.ndarray:
    uniq = sorted(set(workload.tolist()))
    idx = {w: i for i, w in enumerate(uniq)}
    out = np.zeros((len(workload), len(uniq)), dtype=np.float32)
    for i, w in enumerate(workload):
        out[i, idx[w]] = 1.0
    return out


def sliced_metrics(rates: np.ndarray, arrays: dict, split_idx: np.ndarray) -> dict:
    """rates: (n, 40) per-sample per-layer hit rate for the eval split.
    split_idx: indices into the *full* arrays corresponding to this eval split.
    """
    horizon = arrays["horizon"][split_idx]
    accepted = arrays["accepted"][split_idx]

    def summarize(mask=None):
        r = rates if mask is None else rates[mask]
        if r.shape[0] == 0:
            return None
        return {
            "n": int(r.shape[0]),
            "overall": float(r.mean()),
            "early_layers": float(r[:, EARLY_LAYERS].mean()),
            "mid_layers": float(r[:, MID_LAYERS].mean()),
            "late_layers": float(r[:, LATE_LAYERS].mean()),
        }

    out = {"overall": summarize()}
    for h in sorted(set(horizon.tolist())):
        out[f"horizon_{h}"] = summarize(horizon == h)
    out["accepted"] = summarize(accepted)
    out["rejected"] = summarize(~accepted)
    return out


def evaluate_static_features(name: str, pred_topk_full: np.ndarray, arrays: dict, test_idx: np.ndarray, results: dict):
    rates = hit_rate(pred_topk_full[test_idx], arrays["true_topk"][test_idx])
    results[name] = sliced_metrics(rates, arrays, test_idx)
    print(f"  {name}: overall hit-rate={results[name]['overall']['overall']:.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-workload", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print("=== collecting samples ===", flush=True)
    samples = collect_all_samples(args.traces_root, args.max_per_workload)
    print(f"total samples: {len(samples)}", flush=True)
    if len(samples) < 200:
        print("Not enough samples yet, exiting.", flush=True)
        json.dump({"error": "insufficient_samples", "n": len(samples)}, open(args.out, "w"))
        return

    arrays = build_arrays(samples)
    n = len(samples)
    perm = np.random.permutation(n)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]
    print(f"split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)

    y_full = multihot_from_topk(arrays["true_topk"], NUM_EXPERTS)  # (n,40,256)

    results: dict = {
        "n_samples": n,
        "workload_counts": {w: int((arrays["workload"] == w).sum()) for w in sorted(set(arrays["workload"].tolist()))},
        "horizon_counts": {int(h): int((arrays["horizon"] == h).sum()) for h in sorted(set(arrays["horizon"].tolist()))},
        "accepted_frac": float(arrays["accepted"].mean()),
        "models": {},
    }

    # ---- Baselines (no training) ----
    print("=== baseline: static frequency prior ===", flush=True)
    train_freq_counts = y_full[train_idx].sum(axis=0)  # (40,256)
    freq_top8 = np.argsort(-train_freq_counts, axis=-1)[:, :TOPK]  # (40,8)
    freq_pred_full = np.broadcast_to(freq_top8[None, :, :], (n, NUM_LAYERS, TOPK))
    evaluate_static_features("static_freq_prior", freq_pred_full, arrays, test_idx, results["models"])
    freq_top16 = np.argsort(-train_freq_counts, axis=-1)[:, :16]
    freq_pred16_full = np.broadcast_to(freq_top16[None, :, :], (n, NUM_LAYERS, 16))
    rates16 = hit_rate(freq_pred16_full[test_idx], arrays["true_topk"][test_idx])
    results["models"]["static_freq_prior"]["recall_at_16"] = sliced_metrics(rates16, arrays, test_idx)

    print("=== baseline: persistence (current_topk as prediction) ===", flush=True)
    evaluate_static_features("persistence_current_topk", arrays["current_topk"], arrays, test_idx, results["models"])

    print("=== baseline: drafter's own topk broadcast to all layers (zero-shot) ===", flush=True)
    drafter_bcast = np.broadcast_to(
        arrays["drafter_topk"][:, None, :], (n, NUM_LAYERS, TOPK)
    )
    evaluate_static_features("drafter_topk_zeroshot", drafter_bcast, arrays, test_idx, results["models"])

    # ---- Learned models ----
    current_multihot = multihot_from_topk(arrays["current_topk"], NUM_EXPERTS).reshape(n, -1)  # (n, 40*256)
    drafter_multihot = multihot_from_topk(
        np.broadcast_to(arrays["drafter_topk"][:, None, :], (n, NUM_LAYERS, TOPK)), NUM_EXPERTS
    ).reshape(n, -1)
    wl_onehot = workload_onehot(arrays["workload"])

    feature_variants = {
        "linear_drafter_hidden": (arrays["drafter_hidden"], None),
        "mlp_drafter_hidden": (arrays["drafter_hidden"], 512),
        "mlp_current_topk_only": (current_multihot, 256),
        "mlp_kitchen_sink": (
            np.concatenate([arrays["drafter_hidden"], current_multihot, drafter_multihot, wl_onehot], axis=1),
            512,
        ),
    }

    for name, (X, hidden) in feature_variants.items():
        print(f"=== model: {name} (hidden={hidden}) ===", flush=True)
        model = MultiLayerHead(in_dim=X.shape[1], hidden=hidden)
        train_model(
            model,
            X[train_idx],
            y_full[train_idx],
            X[val_idx],
            y_full[val_idx],
            epochs=args.epochs,
        )
        pred = predict_topk(model, X[test_idx], k=TOPK)
        rates = hit_rate(pred, arrays["true_topk"][test_idx])
        results["models"][name] = sliced_metrics(rates, arrays, test_idx)
        print(f"  {name}: overall hit-rate={results['models'][name]['overall']['overall']:.3f}", flush=True)

        pred16 = predict_topk(model, X[test_idx], k=16)
        rates16 = hit_rate(pred16, arrays["true_topk"][test_idx])
        results["models"][name]["recall_at_16"] = sliced_metrics(rates16, arrays, test_idx)
        print(f"  {name}: recall@16={results['models'][name]['recall_at_16']['overall']['overall']:.3f}", flush=True)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

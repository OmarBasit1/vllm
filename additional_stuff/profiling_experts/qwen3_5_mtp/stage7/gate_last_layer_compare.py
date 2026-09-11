"""Ad hoc follow-up to stage7/scan.py's gate_input experiment: a small,
targeted collection (50 requests/workload, MTP_TRACE_GATE_INPUT_MODE=first_last
-- see run_stage7_lastlayer_collect.sh) captured gate_input at layer 0 AND the
true last layer (39), unlike Stage 5's every_n=4 corpus which stops at layer
36. This script isolates the layer-39 slice and compares three groups on that
small, consistent dataset, with proper standardization (fit on train only) so
the two different continuous blocks (drafter_hidden vs. gate_input, different
source modules, no reason to share scale) can't dominate each other:

  gate_last_layer_only                 -- just the layer-39 gate_input (2048-d)
  drafter_hidden_plus_current          -- the existing Stage 7 winner (unchanged)
  drafter_hidden_plus_current_plus_gate_last -- winner + layer-39 gate_input

Also supports a --big-model flag: bumps hidden/depth for the combined group
only, to check whether the small SCAN_CFG architecture (not the feature
itself) is the bottleneck if the combined group underperforms, mirroring the
same caveat raised for stage7/scan.py's kitchen_sink and gate_input_only runs.

Usage:
  python -m stage7.gate_last_layer_compare --traces-root DIR --out OUT.json
      [--big-hidden 1024] [--big-depth 2] [--max-epochs 40] [--patience 5]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage7.dataset import UnionSample, stream_union_samples, union_multihot  # noqa: E402
from stage7.metrics import summarize  # noqa: E402
from stage6.tune import request_grouped_split  # noqa: E402
from stage6.models import TunableHead, train_with_early_stopping  # noqa: E402

SCAN_CFG = {"hidden": 256, "depth": 1, "dropout": 0.1, "lr": 1e-3, "batch_size": 256, "weight_decay": 0.0}


def collect(traces_root: str) -> list[UnionSample]:
    samples: list[UnionSample] = []
    for wl_dir in sorted(glob.glob(os.path.join(traces_root, "*"))):
        if not os.path.isdir(wl_dir):
            continue
        workload = os.path.basename(wl_dir)
        t0 = time.time()
        n_before = len(samples)
        for s in stream_union_samples(wl_dir, workload, max_horizon=1, max_samples=None):
            samples.append(s)
        print(f"[{workload}] collected {len(samples) - n_before} samples in {time.time()-t0:.1f}s", flush=True)
    return samples


def build_arrays(samples: list[UnionSample]) -> dict:
    n = len(samples)
    bonus_topk = np.stack([s.bonus_topk.astype(np.int64) for s in samples])
    draft1_topk = np.stack([s.draft1_topk.astype(np.int64) for s in samples])
    current_topk = np.stack([s.current_topk.astype(np.int64) for s in samples])
    drafter_hidden = np.stack(
        [s.drafter_hidden.astype(np.float32) if s.drafter_hidden is not None
         else np.zeros(2048, dtype=np.float32) for s in samples]
    )
    workload = np.array([s.workload for s in samples])
    request_id = np.array([s.request_id for s in samples])
    has_gate = np.array([s.target_gate_input is not None for s in samples], dtype=bool)
    if not has_gate.all():
        raise SystemExit(
            f"expected gate_input on every sample (first_last mode), got "
            f"{int(has_gate.sum())}/{n} -- collection may have used a different mode"
        )
    gate_layers = samples[0].gate_input_layers  # constant across the corpus
    for s in samples:
        assert list(s.gate_input_layers) == list(gate_layers), "gate_input_layers not constant across corpus"
    last_layer_idx = int(np.argmax(gate_layers))
    last_layer = int(gate_layers[last_layer_idx])
    target_gate_input = np.stack([s.target_gate_input.astype(np.float32) for s in samples])
    gate_last = target_gate_input[:, last_layer_idx, :]  # (N, 2048)
    print(f"gate_input_layers={list(gate_layers)} -> using index {last_layer_idx} (layer {last_layer})", flush=True)
    return {
        "bonus_topk": bonus_topk, "draft1_topk": draft1_topk, "current_topk": current_topk,
        "drafter_hidden": drafter_hidden, "gate_last": gate_last,
        "workload": workload, "request_id": request_id, "last_layer": last_layer,
    }


def multihot_per_layer(ids: np.ndarray, num_experts: int) -> np.ndarray:
    n, layers, k = ids.shape
    out = np.zeros((n, layers, num_experts), dtype=np.float32)
    sample_idx = np.arange(n)[:, None, None]
    layer_idx = np.arange(layers)[None, :, None]
    out[sample_idx, layer_idx, ids] = 1.0
    return out.reshape(n, -1)


def standardize(train_x: np.ndarray, *other_x: np.ndarray) -> tuple:
    """z-score, fit on train only. Guards against zero-variance dims (constant
    features would otherwise divide by ~0 and blow up)."""
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std = np.maximum(std, 1e-6)
    out = [(train_x - mean) / std]
    for x in other_x:
        out.append((x - mean) / std)
    return tuple(out)


def _predict(model, X: np.ndarray, device: str, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    xt = torch.from_numpy(X).float()
    outs = []
    with torch.no_grad():
        for start in range(0, xt.shape[0], batch_size):
            xb = xt[start:start + batch_size].to(device)
            outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def run_group(name: str, X: np.ndarray, true_union: np.ndarray, bonus_topk: np.ndarray,
              train_idx, val_idx, test_idx,
              cfg: dict, max_epochs: int, patience: int, device: str, seed: int) -> dict:
    t0 = time.time()
    model, hist = train_with_early_stopping(
        in_dim=X.shape[1], hidden=cfg["hidden"], depth=cfg["depth"], dropout=cfg["dropout"],
        lr=cfg["lr"], weight_decay=cfg["weight_decay"], batch_size=cfg["batch_size"],
        x_train=X[train_idx], y_train=true_union[train_idx],
        x_val=X[val_idx], y_val=true_union[val_idx], true_topk_val=bonus_topk[val_idx],
        max_epochs=max_epochs, patience=patience, device=device, seed=seed, verbose=False,
    )
    scores = _predict(model, X[test_idx], device)
    m = summarize(scores, true_union[test_idx].astype(np.uint8))
    m["in_dim"] = X.shape[1]
    m["cfg"] = cfg
    m["best_epoch"] = hist["best_epoch"]
    m["n_epochs_run"] = hist["n_epochs_run"]
    m["train_time_s"] = time.time() - t0
    print(f"  [{name}] cfg={cfg} in_dim={X.shape[1]} -> AP={m['ap_mean']:.4f} "
          f"cov@8={m['coverage_at_8_mean']:.4f} cov@16={m['coverage_at_16_mean']:.4f} "
          f"(best_epoch={m['best_epoch']+1}/{m['n_epochs_run']}, {m['train_time_s']:.1f}s)", flush=True)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--big-hidden", type=int, default=1024)
    ap.add_argument("--big-depth", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    print("=== collecting union samples (horizon<=1, gate_input_mode=first_last corpus) ===", flush=True)
    samples = collect(args.traces_root)
    print(f"total samples: {len(samples)}", flush=True)
    arrays = build_arrays(samples)
    del samples
    n = arrays["bonus_topk"].shape[0]
    n_unique_reqs = len(set(arrays["request_id"].tolist()))
    print(f"n_samples={n} n_unique_requests={n_unique_reqs} last_layer={arrays['last_layer']}", flush=True)

    from stage6.models import NUM_EXPERTS
    true_union = union_multihot(arrays["bonus_topk"], arrays["draft1_topk"], NUM_EXPERTS).astype(np.float32)
    f5_current = multihot_per_layer(arrays["current_topk"], NUM_EXPERTS)

    train_idx, val_idx, test_idx = request_grouped_split(arrays["request_id"], seed=args.seed)
    print(f"split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise SystemExit(f"empty split with this tiny corpus: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    # Standardize BOTH continuous blocks independently (fit on train only) so
    # neither's raw magnitude can dominate the other when concatenated --
    # drafter_hidden and gate_last come from different modules with no reason
    # to share scale. f5_current is already a bounded 0/1 multi-hot, left as-is.
    dh_train, dh_val, dh_test = standardize(
        arrays["drafter_hidden"][train_idx], arrays["drafter_hidden"][val_idx], arrays["drafter_hidden"][test_idx]
    )
    gl_train, gl_val, gl_test = standardize(
        arrays["gate_last"][train_idx], arrays["gate_last"][val_idx], arrays["gate_last"][test_idx]
    )
    drafter_hidden_std = np.zeros_like(arrays["drafter_hidden"])
    drafter_hidden_std[train_idx], drafter_hidden_std[val_idx], drafter_hidden_std[test_idx] = dh_train, dh_val, dh_test
    gate_last_std = np.zeros_like(arrays["gate_last"])
    gate_last_std[train_idx], gate_last_std[val_idx], gate_last_std[test_idx] = gl_train, gl_val, gl_test

    X_gate_only = gate_last_std
    X_winner = np.concatenate([drafter_hidden_std, f5_current], axis=1)
    X_combined = np.concatenate([drafter_hidden_std, f5_current, gate_last_std], axis=1)

    results: dict = {
        "n_samples": n, "n_unique_requests": n_unique_reqs, "last_layer": arrays["last_layer"],
        "split_sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "normalization": "z-score per feature dim, fit on train split only, applied to drafter_hidden and gate_last independently before concatenation",
        "groups": {},
    }

    bonus_topk = arrays["bonus_topk"]
    print("\n=== SCAN_CFG (small, fixed) ===", flush=True)
    results["groups"]["gate_last_layer_only"] = run_group(
        "gate_last_layer_only", X_gate_only, true_union, bonus_topk, train_idx, val_idx, test_idx,
        SCAN_CFG, args.max_epochs, args.patience, args.device, args.seed)
    results["groups"]["drafter_hidden_plus_current"] = run_group(
        "drafter_hidden_plus_current", X_winner, true_union, bonus_topk, train_idx, val_idx, test_idx,
        SCAN_CFG, args.max_epochs, args.patience, args.device, args.seed)
    results["groups"]["drafter_hidden_plus_current_plus_gate_last"] = run_group(
        "drafter_hidden_plus_current_plus_gate_last", X_combined, true_union, bonus_topk, train_idx, val_idx, test_idx,
        SCAN_CFG, args.max_epochs, args.patience, args.device, args.seed)

    big_cfg = {**SCAN_CFG, "hidden": args.big_hidden, "depth": args.big_depth}
    print(f"\n=== bigger model for the combined (higher-dim) group: {big_cfg} ===", flush=True)
    results["groups"]["drafter_hidden_plus_current_plus_gate_last_BIGMODEL"] = run_group(
        "drafter_hidden_plus_current_plus_gate_last_BIGMODEL", X_combined, true_union, bonus_topk, train_idx, val_idx, test_idx,
        big_cfg, args.max_epochs, args.patience, args.device, args.seed)
    print(f"\n=== bigger model, winner too (fair comparison at matched capacity) ===", flush=True)
    results["groups"]["drafter_hidden_plus_current_BIGMODEL"] = run_group(
        "drafter_hidden_plus_current_BIGMODEL", X_winner, true_union, bonus_topk, train_idx, val_idx, test_idx,
        big_cfg, args.max_epochs, args.patience, args.device, args.seed)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

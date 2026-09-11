"""Stage 7 Phase D: feature x model scan, restricted to horizon<=1
(Decision 7i). Cheap and broad, not tuned (Decision 7h) -- one fixed small
model per feature group, on a corpus subset, to rank which features carry
signal over the B1-B4 baselines (stage7_union_stats.json) before tuning
anything.

Usage:
  python -m stage7.scan --traces-root DIR --out OUT.json --device cuda
      [--groups g1,g2,...] [--max-per-workload N] [--max-epochs 15] [--patience 3]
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
from stage7.features import FEATURE_GROUPS, build_group, group_in_dim  # noqa: E402
from stage7.metrics import summarize  # noqa: E402
from stage6.tune import request_grouped_split  # noqa: E402
from stage6.models import (  # noqa: E402
    NUM_EXPERTS,
    TOPK,
    TunableHead,
    VOCAB_SIZE,
    EmbedHead,
    train_embed_model,
    train_with_early_stopping,
)

# Fixed, small model for every plain feature group -- this is a ranking scan,
# not a tuning run (Decision 7h: don't tune before the scan says what survives).
SCAN_CFG = {"hidden": 256, "depth": 1, "dropout": 0.1, "lr": 1e-3, "batch_size": 1024, "weight_decay": 0.0}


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
    drafter_hidden = np.stack(
        [s.drafter_hidden.astype(np.float32) if s.drafter_hidden is not None
         else np.zeros(2048, dtype=np.float32) for s in samples]
    )
    drafter_topk = np.stack(
        [s.drafter_topk.astype(np.int64) if s.drafter_topk is not None else np.zeros(TOPK, dtype=np.int64)
         for s in samples]
    )
    history_topk = np.stack([s.history_topk.astype(np.int64) for s in samples])
    draft_token_id = np.array(
        [s.draft_token_id if s.draft_token_id is not None else 0 for s in samples], dtype=np.int64
    )
    position = np.array([s.position for s in samples], dtype=np.int64)
    accepted = np.array([s.accepted for s in samples], dtype=bool)
    workload = np.array([s.workload for s in samples])
    request_id = np.array([s.request_id for s in samples])
    has_gate_input = np.array([s.target_gate_input is not None for s in samples], dtype=bool)
    if has_gate_input.all():
        gate_shape = samples[0].target_gate_input.shape
    elif has_gate_input.any():
        gate_shape = next(s.target_gate_input.shape for s in samples if s.target_gate_input is not None)
    else:
        gate_shape = (10, 2048)
    target_gate_input = np.stack(
        [s.target_gate_input.astype(np.float32) if s.target_gate_input is not None
         else np.zeros(gate_shape, dtype=np.float32) for s in samples]
    )
    return {
        "bonus_topk": bonus_topk, "draft1_topk": draft1_topk, "current_topk": current_topk,
        "drafter_hidden": drafter_hidden, "drafter_topk": drafter_topk, "history_topk": history_topk,
        "draft_token_id": draft_token_id, "position": position, "accepted": accepted,
        "workload": workload, "request_id": request_id,
        "target_gate_input": target_gate_input, "has_gate_input": has_gate_input,
    }


def _batched_predict_scores(model, X: np.ndarray, device: str, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    xt = torch.from_numpy(X).float()
    outs = []
    with torch.no_grad():
        for start in range(0, xt.shape[0], batch_size):
            xb = xt[start:start + batch_size].to(device)
            outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def _batched_predict_scores_embed(model, ids: np.ndarray, device: str, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    idt = torch.from_numpy(ids).long()
    outs = []
    with torch.no_grad():
        for start in range(0, idt.shape[0], batch_size):
            ib = idt[start:start + batch_size].to(device)
            outs.append(model(ib).cpu().numpy())
    return np.concatenate(outs, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default=",".join(list(FEATURE_GROUPS.keys()) + ["draft_token_embed"]))
    ap.add_argument("--max-per-workload", type=int, default=150000)
    ap.add_argument("--max-epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--metrics-subset", type=int, default=30000, help="test samples used for the AP computation (speed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    groups = args.groups.split(",")

    print("=== collecting union samples (horizon<=1) ===", flush=True)
    t0 = time.time()
    samples = collect(args.traces_root, args.max_per_workload)
    print(f"total samples: {len(samples)} ({time.time()-t0:.1f}s)", flush=True)
    arrays = build_arrays(samples)
    del samples
    n = arrays["bonus_topk"].shape[0]
    n_unique_reqs = len(set(arrays["request_id"].tolist()))
    print(f"n_samples={n} n_unique_requests={n_unique_reqs}", flush=True)

    # If any requested group depends on gate_input, restrict the WHOLE corpus
    # (every group in this run, not just the gate ones) to samples that
    # actually have it -- so the comparison across groups is on one identical,
    # consistent sample set, never gate_input_only scored on an easier/harder
    # subset than the others.
    if any("gate" in g for g in groups):
        frac = float(arrays["has_gate_input"].mean())
        print(f"gate_input available for {frac:.4f} of samples "
              f"({int(arrays['has_gate_input'].sum())}/{n})", flush=True)
        if not arrays["has_gate_input"].all():
            keep = arrays["has_gate_input"]
            arrays = {k: v[keep] for k, v in arrays.items()}
            n = arrays["bonus_topk"].shape[0]
            n_unique_reqs = len(set(arrays["request_id"].tolist()))
            print(f"restricted to gate_input-available subset: n_samples={n} "
                  f"n_unique_requests={n_unique_reqs}", flush=True)

    true_union = union_multihot(arrays["bonus_topk"], arrays["draft1_topk"]).astype(np.float32)
    print(f"true_union bytes={true_union.nbytes/1e9:.2f}GB", flush=True)

    train_idx, val_idx, test_idx = request_grouped_split(arrays["request_id"], seed=args.seed)
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise SystemExit(f"empty split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    print(f"split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)

    rng = np.random.RandomState(args.seed)
    metrics_test_idx = test_idx if len(test_idx) <= args.metrics_subset else rng.choice(
        test_idx, size=args.metrics_subset, replace=False
    )

    results: dict = {"n_samples": n, "n_unique_requests": n_unique_reqs,
                      "max_per_workload": args.max_per_workload,
                      "split_sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
                      "metrics_test_size": len(metrics_test_idx), "groups": {}}

    for group in groups:
        print(f"\n########## GROUP: {group} ##########", flush=True)
        t1 = time.time()
        if group == "draft_token_embed":
            model = EmbedHead(VOCAB_SIZE, embed_dim=48, hidden=256).to(args.device)
            model = train_embed_model(
                model, arrays["draft_token_id"][train_idx], true_union[train_idx],
                epochs=args.max_epochs, lr=1e-3, batch_size=1024, device=args.device,
            )
            scores = _batched_predict_scores_embed(model, arrays["draft_token_id"][metrics_test_idx], args.device)
            m = summarize(scores, true_union[metrics_test_idx].astype(np.uint8))
            m["in_dim"] = f"embed({VOCAB_SIZE}x48)"
            m["train_time_s"] = time.time() - t1
        else:
            X = build_group(group, arrays)
            in_dim = group_in_dim(group, arrays)
            print(f"  in_dim={in_dim}  X.shape={X.shape}", flush=True)
            model, hist = train_with_early_stopping(
                in_dim=in_dim, hidden=SCAN_CFG["hidden"], depth=SCAN_CFG["depth"], dropout=SCAN_CFG["dropout"],
                lr=SCAN_CFG["lr"], weight_decay=SCAN_CFG["weight_decay"], batch_size=SCAN_CFG["batch_size"],
                x_train=X[train_idx], y_train=true_union[train_idx],
                x_val=X[val_idx], y_val=true_union[val_idx], true_topk_val=arrays["bonus_topk"][val_idx],
                max_epochs=args.max_epochs, patience=args.patience, device=args.device, seed=args.seed, verbose=False,
            )
            scores = _batched_predict_scores(model, X[metrics_test_idx], args.device)
            m = summarize(scores, true_union[metrics_test_idx].astype(np.uint8))
            m["in_dim"] = in_dim
            m["best_epoch"] = hist["best_epoch"]
            m["n_epochs_run"] = hist["n_epochs_run"]
            m["train_time_s"] = time.time() - t1
            del X
        print(f"  -> AP={m['ap_mean']:.4f}  cov@8={m['coverage_at_8_mean']:.4f} "
              f"cov@16={m['coverage_at_16_mean']:.4f} cov@32={m['coverage_at_32_mean']:.4f} "
              f"({m['train_time_s']:.1f}s)", flush=True)
        results["groups"][group] = m

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

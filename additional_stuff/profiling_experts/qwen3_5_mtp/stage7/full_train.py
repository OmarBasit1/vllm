"""Stage 7 Phase E: full-corpus confirmation training for the winning
feature group + tuned hyperparameters (from stage7/tune.py). Restricted to
horizon<=1 (Decision 7i).

Builds features AND the union target lazily, per mini-batch, from the
compact raw arrays -- materializing some feature groups directly at full
corpus scale (~980K samples) would be large (e.g. history_only's 30720-dim
float32 matrix would be ~120GB; even current_topk_only's 10240-dim would be
~40GB), the same class of problem stage6/full_train.py solved for
mlp_kitchen_sink. Reuses stage7/features.py's build_group() UNCHANGED by
constructing a small per-batch "arrays" dict view (slicing every array by
the batch indices) -- build_group() only ever indexes into whatever arrays
dict it's given, so this requires no changes to features.py.

Usage:
  python -m stage7.full_train --traces-root DIR --group GROUP \
      --tuning-results stage7_tuning_GROUP.json --out OUT.json \
      --device cuda:0 [--max-epochs 40] [--patience 5] [--seed 0]
      [--max-per-workload N]   # override for smoke-testing; default = all
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import torch
import torch.nn as nn

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage7.scan import collect, build_arrays  # noqa: E402
from stage7.dataset import union_multihot  # noqa: E402
from stage7.features import build_group, group_in_dim  # noqa: E402
from stage7.metrics import summarize, coverage_at_m  # noqa: E402
from stage6.tune import request_grouped_split, sample_level_split  # noqa: E402
from stage6.models import TunableHead  # noqa: E402


def slice_arrays(arrays: dict, idx: np.ndarray) -> dict:
    return {k: v[idx] for k, v in arrays.items()}


def build_batch_X(group: str, arrays: dict, idx: np.ndarray) -> np.ndarray:
    return build_group(group, slice_arrays(arrays, idx))


def fast_val_score(model: nn.Module, group: str, arrays: dict, val_idx: np.ndarray,
                    true_union_u8: np.ndarray, device: str, m: int = 16, batch_size: int = 4096) -> float:
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(val_idx), batch_size):
            bidx = val_idx[start:start + batch_size]
            xb = torch.from_numpy(build_batch_X(group, arrays, bidx)).float().to(device)
            scores.append(model(xb).cpu().numpy())
    scores = np.concatenate(scores, axis=0)
    cov = coverage_at_m(scores, true_union_u8[val_idx], m)
    return float(cov.mean())


def batched_predict(model: nn.Module, group: str, arrays: dict, idx: np.ndarray,
                     device: str, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, len(idx), batch_size):
            bidx = idx[start:start + batch_size]
            xb = torch.from_numpy(build_batch_X(group, arrays, bidx)).float().to(device)
            outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_lazy(group: str, arrays: dict, true_union_u8: np.ndarray,
                train_idx: np.ndarray, val_idx: np.ndarray, cfg: dict,
                max_epochs: int, patience: int, device: str, seed: int, verbose: bool = True) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    in_dim = group_in_dim(group, arrays)
    model = TunableHead(in_dim, cfg["hidden"], cfg["depth"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    batch_size = cfg["batch_size"]
    n_train = len(train_idx)

    best_val = -1.0
    best_state = None
    best_epoch = -1
    epochs_since_improve = 0
    history: dict = {"train_loss": [], "val_coverage_16": [], "epoch_time_s": []}

    for epoch in range(max_epochs):
        model.train()
        perm = rng.permutation(n_train)
        total_loss = 0.0
        t0 = time.time()
        for start in range(0, n_train, batch_size):
            bidx = train_idx[perm[start:start + batch_size]]
            xb = torch.from_numpy(build_batch_X(group, arrays, bidx)).float().to(device)
            yb = torch.from_numpy(true_union_u8[bidx]).float().to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(bidx)
        train_loss = total_loss / n_train
        val_score = fast_val_score(model, group, arrays, val_idx, true_union_u8, device)
        elapsed = time.time() - t0
        history["train_loss"].append(train_loss)
        history["val_coverage_16"].append(val_score)
        history["epoch_time_s"].append(elapsed)
        if verbose:
            print(f"    epoch {epoch+1}/{max_epochs} train_loss={train_loss:.4f} "
                  f"val_cov16={val_score:.4f} ({elapsed:.1f}s)", flush=True)
        if val_score > best_val:
            best_val = val_score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= patience:
                if verbose:
                    print(f"    early stop at epoch {epoch+1} (best epoch {best_epoch+1}, "
                          f"val_cov16={best_val:.4f})", flush=True)
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_coverage_16"] = best_val
    history["n_epochs_run"] = len(history["train_loss"])
    return model, history


def load_winning_config(tuning_results_path: str, group: str) -> dict:
    with open(tuning_results_path) as f:
        results = json.load(f)
    return results["groups"][group]["winning_config"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--group", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tuning-results", default=None)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--max-per-workload", type=int, default=None, help="default: all samples (full corpus)")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--leakage-check", action="store_true")
    args = ap.parse_args()

    if args.tuning_results:
        cfg = load_winning_config(args.tuning_results, args.group)
    else:
        cfg = {"hidden": args.hidden, "depth": args.depth, "dropout": args.dropout,
               "lr": args.lr, "batch_size": args.batch_size, "weight_decay": args.weight_decay}
        if any(v is None for k, v in cfg.items() if k != "hidden"):
            raise SystemExit("either --tuning-results or explicit --depth/--dropout/--lr/--batch-size/--weight-decay required")
    print(f"[{args.group}] config: {cfg}", flush=True)

    print("=== collecting union samples (horizon<=1) ===", flush=True)
    t0 = time.time()
    samples = collect(args.traces_root, args.max_per_workload)
    print(f"total samples: {len(samples)} ({time.time()-t0:.1f}s)", flush=True)
    arrays = build_arrays(samples)
    del samples
    n = arrays["bonus_topk"].shape[0]
    n_unique_reqs = len(set(arrays["request_id"].tolist()))
    print(f"n_samples={n} n_unique_requests={n_unique_reqs}", flush=True)

    true_union_u8 = union_multihot(arrays["bonus_topk"], arrays["draft1_topk"])
    print(f"true_union bytes={true_union_u8.nbytes/1e9:.2f}GB", flush=True)

    train_idx, val_idx, test_idx = request_grouped_split(arrays["request_id"], seed=args.seed)
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise SystemExit(f"empty split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    print(f"request-grouped split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)

    t1 = time.time()
    model, hist = train_lazy(args.group, arrays, true_union_u8, train_idx, val_idx, cfg,
                              args.max_epochs, args.patience, args.device, args.seed, verbose=True)
    train_time = time.time() - t1

    scores_test = batched_predict(model, args.group, arrays, test_idx, args.device)
    m_test = summarize(scores_test, true_union_u8[test_idx])
    print(f"[{args.group}] FULL-CORPUS test AP={m_test['ap_mean']:.4f} "
          f"cov@8={m_test['coverage_at_8_mean']:.4f} cov@16={m_test['coverage_at_16_mean']:.4f} "
          f"cov@32={m_test['coverage_at_32_mean']:.4f}", flush=True)

    results = {
        "group": args.group, "config": cfg, "n_samples": n, "n_unique_requests": n_unique_reqs,
        "max_per_workload": args.max_per_workload,
        "split_sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "val_coverage_16_history": hist["val_coverage_16"], "best_epoch": hist["best_epoch"],
        "n_epochs_run": hist["n_epochs_run"], "best_val_coverage_16": hist["best_val_coverage_16"],
        "train_time_s": train_time, "test_metrics": m_test, "device": args.device,
    }

    if args.leakage_check:
        s_train, s_val, s_test = sample_level_split(n, seed=args.seed)
        t2 = time.time()
        m3, h3 = train_lazy(args.group, arrays, true_union_u8, s_train, s_val, cfg,
                             args.max_epochs, args.patience, args.device, args.seed, verbose=False)
        scores3 = batched_predict(m3, args.group, arrays, s_test, args.device)
        m3_test = summarize(scores3, true_union_u8[s_test])
        results["sample_level_split_test_metrics"] = m3_test
        results["leakage_delta_ap"] = m3_test["ap_mean"] - m_test["ap_mean"]
        results["leakage_check_train_time_s"] = time.time() - t2
        print(f"[{args.group}] FULL-CORPUS sample-level-split test AP={m3_test['ap_mean']:.4f} "
              f"(delta: {results['leakage_delta_ap']:+.4f})", flush=True)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

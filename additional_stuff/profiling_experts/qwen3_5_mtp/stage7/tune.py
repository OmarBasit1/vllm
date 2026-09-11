"""Stage 7 Phase E: tune the feature groups that survived the Phase D scan.
Random hyperparameter search (PLAN.md Decision 6c's space, reused per
Decision 7h), request-grouped 70/15/15 split, validation-driven early
stopping, 3-seed rerun of the winner, and a sample-level-split leakage
comparison. Restricted to horizon<=1 (Decision 7i).

Per-epoch model selection uses coverage@16 (fast, pure numpy) rather than AP
(sklearn, expensive to run every epoch across a large val set) -- full AP is
computed ONCE at the end, on the test split, for the winning config. This
mirrors stage6/tune.py's choice of a fast per-epoch proxy metric.

Usage:
  python -m stage7.tune --traces-root DIR --out OUT.json --groups g1,g2
      [--max-per-workload N] [--n-configs 16] [--max-epochs 40] [--patience 5]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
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


def fast_val_score(model: nn.Module, X_val: np.ndarray, true_union_val_u8: np.ndarray,
                    device: str, m: int = 16, batch_size: int = 4096) -> float:
    model.eval()
    xt = torch.from_numpy(X_val).float()
    scores = []
    with torch.no_grad():
        for start in range(0, xt.shape[0], batch_size):
            xb = xt[start:start + batch_size].to(device)
            scores.append(model(xb).cpu().numpy())
    scores = np.concatenate(scores, axis=0)
    cov = coverage_at_m(scores, true_union_val_u8, m)
    return float(cov.mean())


def predict_scores(model: nn.Module, X: np.ndarray, device: str, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    xt = torch.from_numpy(X).float()
    outs = []
    with torch.no_grad():
        for start in range(0, xt.shape[0], batch_size):
            xb = xt[start:start + batch_size].to(device)
            outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def sample_config(rng: random.Random) -> dict:
    lr = 10 ** rng.uniform(math.log10(3e-4), math.log10(3e-3))
    batch_size = rng.choice([256, 512, 1024])
    weight_decay = rng.choice([0.0, 1e-5, 1e-4])
    depth = rng.choice([0, 1, 2, 3])
    if depth == 0:
        hidden, dropout = None, 0.0
    else:
        hidden = rng.choice([256, 512, 1024, 2048])
        dropout = rng.choice([0.0, 0.1, 0.2])
    return {"hidden": hidden, "depth": depth, "dropout": dropout, "lr": lr,
            "batch_size": batch_size, "weight_decay": weight_decay}


def train_with_early_stopping_stage7(
    in_dim: int, cfg: dict,
    x_train: np.ndarray, y_train_u8: np.ndarray,
    x_val: np.ndarray, y_val_u8: np.ndarray,
    max_epochs: int, patience: int, device: str, seed: int, verbose: bool = True,
) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    model = TunableHead(in_dim, cfg["hidden"], cfg["depth"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(x_train).float()
    n = xt.shape[0]
    batch_size = cfg["batch_size"]

    best_val = -1.0
    best_state = None
    best_epoch = -1
    epochs_since_improve = 0
    history: dict = {"train_loss": [], "val_coverage_16": []}

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = xt[idx].to(device)
            yb = torch.from_numpy(y_train_u8[idx.numpy()]).float().to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.shape[0]
        train_loss = total_loss / n
        val_score = fast_val_score(model, x_val, y_val_u8, device)
        history["train_loss"].append(train_loss)
        history["val_coverage_16"].append(val_score)
        if verbose:
            print(f"    epoch {epoch+1}/{max_epochs} train_loss={train_loss:.4f} val_cov16={val_score:.4f}", flush=True)
        if val_score > best_val:
            best_val = val_score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= patience:
                if verbose:
                    print(f"    early stop at epoch {epoch+1} (best epoch {best_epoch+1}, val_cov16={best_val:.4f})", flush=True)
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_coverage_16"] = best_val
    history["n_epochs_run"] = len(history["train_loss"])
    return model, history


def run_group_search(group: str, X: np.ndarray, true_union_u8: np.ndarray,
                      train_idx: np.ndarray, val_idx: np.ndarray,
                      n_configs: int, max_epochs: int, patience: int, device: str, seed: int) -> dict:
    in_dim = X.shape[1]
    rng = random.Random(seed)
    configs = [sample_config(rng) for _ in range(n_configs)]
    results = []
    best = None
    for i, cfg in enumerate(configs):
        print(f"=== [{group}] config {i+1}/{n_configs}: {cfg} ===", flush=True)
        t0 = time.time()
        model, hist = train_with_early_stopping_stage7(
            in_dim, cfg, X[train_idx], true_union_u8[train_idx], X[val_idx], true_union_u8[val_idx],
            max_epochs, patience, device, seed, verbose=False,
        )
        elapsed = time.time() - t0
        entry = {"config": cfg, "best_val_coverage_16": hist["best_val_coverage_16"],
                  "best_epoch": hist["best_epoch"], "n_epochs_run": hist["n_epochs_run"], "train_time_s": elapsed}
        results.append(entry)
        print(f"    -> val_cov16={hist['best_val_coverage_16']:.4f} "
              f"(epoch {hist['best_epoch']+1}/{hist['n_epochs_run']}, {elapsed:.1f}s)", flush=True)
        if best is None or hist["best_val_coverage_16"] > best["hist"]["best_val_coverage_16"]:
            best = {"config": cfg, "model": model, "hist": hist}
    return {"group": group, "all_configs": results, "winning_config": best["config"],
            "winning_val_coverage_16": best["hist"]["best_val_coverage_16"], "_winner_model": best["model"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--max-per-workload", type=int, default=150000)
    ap.add_argument("--n-configs", type=int, default=16)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    groups = args.groups.split(",")

    random.seed(args.seed)
    np.random.seed(args.seed)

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
    print(f"split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)

    results: dict = {"n_samples": n, "n_unique_requests": n_unique_reqs,
                      "max_per_workload": args.max_per_workload, "n_configs": args.n_configs,
                      "max_epochs": args.max_epochs, "patience": args.patience, "groups": {}}

    for group in groups:
        print(f"\n########## GROUP: {group} ##########", flush=True)
        t1 = time.time()
        X = build_group(group, arrays)
        search = run_group_search(group, X, true_union_u8, train_idx, val_idx,
                                   args.n_configs, args.max_epochs, args.patience, args.device, args.seed)
        winner_model = search.pop("_winner_model")

        # Touch test split ONCE with the full metrics harness (AP + coverage@M).
        scores_test = predict_scores(winner_model, X[test_idx], args.device)
        m_test = summarize(scores_test, true_union_u8[test_idx])
        search["test_metrics_single_run"] = m_test
        print(f"[{group}] winning config test AP={m_test['ap_mean']:.4f} "
              f"cov@8={m_test['coverage_at_8_mean']:.4f} cov@16={m_test['coverage_at_16_mean']:.4f} "
              f"cov@32={m_test['coverage_at_32_mean']:.4f}", flush=True)

        # 3-seed spread, same winning hyperparameters, request-grouped split.
        seed_scores = [m_test["ap_mean"]]
        for extra_seed in (1, 2):
            m2, h2 = train_with_early_stopping_stage7(
                X.shape[1], search["winning_config"], X[train_idx], true_union_u8[train_idx],
                X[val_idx], true_union_u8[val_idx], args.max_epochs, args.patience, args.device, extra_seed, verbose=False,
            )
            scores2 = predict_scores(m2, X[test_idx], args.device)
            ap2 = float(summarize(scores2, true_union_u8[test_idx])["ap_mean"])
            seed_scores.append(ap2)
            print(f"[{group}] seed={extra_seed} test AP={ap2:.4f}", flush=True)
        search["seed_ap_scores"] = seed_scores
        search["test_ap_mean"] = float(np.mean(seed_scores))
        search["test_ap_std"] = float(np.std(seed_scores))

        # Sample-level-split leakage comparison, same winning hyperparameters.
        s_train, s_val, s_test = sample_level_split(n, seed=args.seed)
        m3, h3 = train_with_early_stopping_stage7(
            X.shape[1], search["winning_config"], X[s_train], true_union_u8[s_train],
            X[s_val], true_union_u8[s_val], args.max_epochs, args.patience, args.device, args.seed, verbose=False,
        )
        scores3 = predict_scores(m3, X[s_test], args.device)
        m3_test = summarize(scores3, true_union_u8[s_test])
        search["sample_level_split_test_metrics"] = m3_test
        search["leakage_delta_ap"] = m3_test["ap_mean"] - m_test["ap_mean"]
        print(f"[{group}] sample-level-split test AP={m3_test['ap_mean']:.4f} "
              f"(delta: {search['leakage_delta_ap']:+.4f})", flush=True)

        search["group_wall_time_s"] = time.time() - t1
        results["groups"][group] = search
        del X

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

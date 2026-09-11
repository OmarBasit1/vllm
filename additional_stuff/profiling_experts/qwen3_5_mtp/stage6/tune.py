"""Stage 6 detailed tuning: random hyperparameter search (val-driven
selection, early stopping), request-grouped 70/15/15 split, multi-seed
spread, and a sample-level-split leakage comparison -- for the three
finalists picked from the quick scan: linear_drafter_hidden,
mlp_drafter_hidden, mlp_kitchen_sink. Implements PLAN.md's Stage 6 Decisions
6a-6c.

Usage:
  python -m stage6.tune --traces-root DIR --out results.json
      [--max-per-workload N] [--n-configs 16] [--max-epochs 40] [--patience 5]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.dataset import Sample, stream_samples  # noqa: E402
from stage6.models import (  # noqa: E402
    NUM_EXPERTS,
    NUM_LAYERS,
    TOPK,
    hit_rate,
    multihot_from_topk,
    predict_topk,
    topk_from_scores,
    train_with_early_stopping,
)


def collect_light_samples(traces_root: str, max_per_workload: int) -> list[Sample]:
    """Same join logic as stage6.dataset.stream_samples, but the caller only
    keeps the fields these 3 finalists need -- avoids materializing the
    (10,2048) gate_input / (3,40,8) history arrays this tuning run doesn't
    use (would be tens of GB at this scale for no benefit).
    """
    samples: list[Sample] = []
    for wl_dir in sorted(glob.glob(os.path.join(traces_root, "*"))):
        if not os.path.isdir(wl_dir):
            continue
        workload = os.path.basename(wl_dir)
        t0 = time.time()
        n_before = len(samples)
        for s in stream_samples(wl_dir, workload, max_samples=max_per_workload):
            s.target_gate_input = None  # drop immediately, not needed here
            s.gate_input_layers = None
            samples.append(s)
        print(f"[{workload}] collected {len(samples) - n_before} samples in {time.time()-t0:.1f}s", flush=True)
    return samples


def build_core_arrays(samples: list[Sample]) -> dict:
    n = len(samples)
    true_topk = np.stack([s.true_topk.astype(np.int64) for s in samples])
    current_topk = np.stack([s.current_topk.astype(np.int64) for s in samples])
    drafter_hidden = np.stack(
        [s.drafter_hidden.astype(np.float32) if s.drafter_hidden is not None
         else np.zeros(2048, dtype=np.float32) for s in samples]
    )
    drafter_topk = np.stack(
        [s.drafter_topk.astype(np.int64) if s.drafter_topk is not None
         else np.zeros(TOPK, dtype=np.int64) for s in samples]
    )
    horizon = np.array([s.horizon for s in samples], dtype=np.int64)
    accepted = np.array([s.accepted for s in samples], dtype=bool)
    workload = np.array([s.workload for s in samples])
    request_id = np.array([s.request_id for s in samples])
    return {
        "true_topk": true_topk, "current_topk": current_topk,
        "drafter_hidden": drafter_hidden, "drafter_topk": drafter_topk,
        "horizon": horizon, "accepted": accepted,
        "workload": workload, "request_id": request_id,
    }


def workload_onehot(workload: np.ndarray) -> np.ndarray:
    uniq = sorted(set(workload.tolist()))
    idx = {w: i for i, w in enumerate(uniq)}
    out = np.zeros((len(workload), len(uniq)), dtype=np.float32)
    for i, w in enumerate(workload):
        out[i, idx[w]] = 1.0
    return out


def request_grouped_split(request_id: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """70/15/15 by REQUEST count (PLAN.md Decision 6a) -- all samples from
    one request land in the same split, so consecutive decode iterations
    (which share a prompt/topic/autocorrelated hidden state) never straddle
    the train/test boundary.
    """
    uniq_reqs = sorted(set(request_id.tolist()))
    rng = random.Random(seed)
    rng.shuffle(uniq_reqs)
    n_req = len(uniq_reqs)
    n_train_req = int(n_req * 0.7)
    n_val_req = int(n_req * 0.15)
    train_reqs = set(uniq_reqs[:n_train_req])
    val_reqs = set(uniq_reqs[n_train_req:n_train_req + n_val_req])
    test_reqs = set(uniq_reqs[n_train_req + n_val_req:])

    is_train = np.array([r in train_reqs for r in request_id])
    is_val = np.array([r in val_reqs for r in request_id])
    is_test = np.array([r in test_reqs for r in request_id])
    train_idx = np.nonzero(is_train)[0]
    val_idx = np.nonzero(is_val)[0]
    test_idx = np.nonzero(is_test)[0]
    return train_idx, val_idx, test_idx


def sample_level_split(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_train = int(n * 0.7)
    n_val = int(n * 0.85)
    return perm[:n_train], perm[n_train:n_val], perm[n_val:]


# ---------------------------------------------------------------------------
# Per-family feature builders and search spaces (PLAN.md Decision 6c)
# ---------------------------------------------------------------------------

def build_features(family: str, arrays: dict) -> np.ndarray:
    n = arrays["true_topk"].shape[0]
    if family == "linear_drafter_hidden" or family == "mlp_drafter_hidden":
        return arrays["drafter_hidden"]
    if family == "mlp_kitchen_sink":
        current_multihot = multihot_from_topk(arrays["current_topk"], NUM_EXPERTS).reshape(n, -1)
        drafter_multihot = multihot_from_topk(
            np.broadcast_to(arrays["drafter_topk"][:, None, :], (n, NUM_LAYERS, TOPK)), NUM_EXPERTS
        ).reshape(n, -1)
        wl_onehot = workload_onehot(arrays["workload"])
        return np.concatenate([arrays["drafter_hidden"], current_multihot, drafter_multihot, wl_onehot], axis=1)
    raise ValueError(family)


def sample_config(family: str, rng: random.Random) -> dict:
    lr = 10 ** rng.uniform(math.log10(3e-4), math.log10(3e-3))
    batch_size = rng.choice([256, 512, 1024])
    weight_decay = rng.choice([0.0, 1e-5, 1e-4])
    if family == "linear_drafter_hidden":
        return {"hidden": None, "depth": 0, "dropout": 0.0, "lr": lr,
                "batch_size": batch_size, "weight_decay": weight_decay}
    hidden = rng.choice([256, 512, 1024, 2048])
    depth = rng.choice([1, 2, 3])
    dropout = rng.choice([0.0, 0.1, 0.2])
    return {"hidden": hidden, "depth": depth, "dropout": dropout, "lr": lr,
            "batch_size": batch_size, "weight_decay": weight_decay}


def run_family_search(
    family: str, X: np.ndarray, arrays: dict,
    train_idx: np.ndarray, val_idx: np.ndarray,
    n_configs: int, max_epochs: int, patience: int, device: str, seed: int,
) -> dict:
    y_full = multihot_from_topk(arrays["true_topk"], NUM_EXPERTS)
    rng = random.Random(seed)
    configs = [sample_config(family, rng) for _ in range(n_configs)]
    results = []
    best = None
    for i, cfg in enumerate(configs):
        print(f"=== [{family}] config {i+1}/{n_configs}: {cfg} ===", flush=True)
        t0 = time.time()
        model, hist = train_with_early_stopping(
            in_dim=X.shape[1], hidden=cfg["hidden"], depth=cfg["depth"], dropout=cfg["dropout"],
            lr=cfg["lr"], weight_decay=cfg["weight_decay"], batch_size=cfg["batch_size"],
            x_train=X[train_idx], y_train=y_full[train_idx],
            x_val=X[val_idx], y_val=y_full[val_idx], true_topk_val=arrays["true_topk"][val_idx],
            max_epochs=max_epochs, patience=patience, device=device, seed=seed, verbose=False,
        )
        elapsed = time.time() - t0
        entry = {
            "config": cfg, "best_val_hit_rate": hist["best_val_hit_rate"],
            "best_epoch": hist["best_epoch"], "n_epochs_run": hist["n_epochs_run"],
            "train_time_s": elapsed,
        }
        results.append(entry)
        print(f"    -> val_hit={hist['best_val_hit_rate']:.4f} "
              f"(epoch {hist['best_epoch']+1}/{hist['n_epochs_run']}, {elapsed:.1f}s)", flush=True)
        if best is None or hist["best_val_hit_rate"] > best["hist"]["best_val_hit_rate"]:
            best = {"config": cfg, "model": model, "hist": hist}

    return {"family": family, "all_configs": results, "winning_config": best["config"],
            "winning_val_hit_rate": best["hist"]["best_val_hit_rate"], "_winner_model": best["model"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-workload", type=int, default=100000)
    ap.add_argument("--n-configs", type=int, default=16)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--families", default="linear_drafter_hidden,mlp_drafter_hidden,mlp_kitchen_sink")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print("=== collecting samples ===", flush=True)
    samples = collect_light_samples(args.traces_root, args.max_per_workload)
    print(f"total samples: {len(samples)}", flush=True)
    arrays = build_core_arrays(samples)
    del samples
    n = arrays["true_topk"].shape[0]
    n_unique_reqs = len(set(arrays["request_id"].tolist()))
    print(f"n_samples={n} n_unique_requests={n_unique_reqs}", flush=True)

    train_idx, val_idx, test_idx = request_grouped_split(arrays["request_id"], seed=args.seed)
    print(f"request-grouped split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} "
          f"(by request: {int(n_unique_reqs*0.7)}/{int(n_unique_reqs*0.15)}/"
          f"{n_unique_reqs - int(n_unique_reqs*0.7) - int(n_unique_reqs*0.15)})", flush=True)
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise SystemExit(
            f"Request-grouped split produced an empty partition (train={len(train_idx)}, "
            f"val={len(val_idx)}, test={len(test_idx)}) from only {n_unique_reqs} unique "
            f"requests -- --max-per-workload is too small relative to how many decode "
            f"iterations a single request contributes (thousands, at Stage 5's EOS-terminated "
            f"lengths). Raise --max-per-workload so enough distinct requests are sampled."
        )

    y_full = multihot_from_topk(arrays["true_topk"], NUM_EXPERTS)

    results: dict = {
        "n_samples": n, "n_unique_requests": n_unique_reqs,
        "max_per_workload": args.max_per_workload, "n_configs": args.n_configs,
        "max_epochs": args.max_epochs, "patience": args.patience,
        "split_sizes_request_grouped": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "families": {},
    }

    families = args.families.split(",")
    for family in families:
        print(f"\n########## FAMILY: {family} ##########", flush=True)
        t0 = time.time()
        X = build_features(family, arrays)
        search = run_family_search(family, X, arrays, train_idx, val_idx,
                                    args.n_configs, args.max_epochs, args.patience, args.device, args.seed)
        winner_model = search.pop("_winner_model")

        # Touch test split ONCE, with the winning config's already-trained model.
        pred_test = predict_topk(winner_model, X[test_idx], k=TOPK, device=args.device)
        test_rates = hit_rate(pred_test, arrays["true_topk"][test_idx])
        search["test_hit_rate_single_run"] = float(test_rates.mean())
        print(f"[{family}] winning config test hit-rate (request-grouped, single seed): "
              f"{search['test_hit_rate_single_run']:.4f}", flush=True)

        # 3-seed spread, request-grouped split, winning hyperparameters.
        seed_scores = [search["test_hit_rate_single_run"]]  # seed 0 already done above
        for extra_seed in (1, 2):
            m2, h2 = train_with_early_stopping(
                in_dim=X.shape[1], hidden=search["winning_config"]["hidden"],
                depth=search["winning_config"]["depth"], dropout=search["winning_config"]["dropout"],
                lr=search["winning_config"]["lr"], weight_decay=search["winning_config"]["weight_decay"],
                batch_size=search["winning_config"]["batch_size"],
                x_train=X[train_idx], y_train=y_full[train_idx],
                x_val=X[val_idx], y_val=y_full[val_idx], true_topk_val=arrays["true_topk"][val_idx],
                max_epochs=args.max_epochs, patience=args.patience, device=args.device,
                seed=extra_seed, verbose=False,
            )
            pred2 = predict_topk(m2, X[test_idx], k=TOPK, device=args.device)
            r2 = float(hit_rate(pred2, arrays["true_topk"][test_idx]).mean())
            seed_scores.append(r2)
            print(f"[{family}] seed={extra_seed} test hit-rate={r2:.4f}", flush=True)
        search["seed_scores"] = seed_scores
        search["test_hit_rate_mean"] = float(np.mean(seed_scores))
        search["test_hit_rate_std"] = float(np.std(seed_scores))

        # Sample-level-split leakage comparison, SAME winning hyperparameters,
        # fresh split + fresh training (PLAN.md Decision 6a).
        s_train, s_val, s_test = sample_level_split(n, seed=args.seed)
        m3, h3 = train_with_early_stopping(
            in_dim=X.shape[1], hidden=search["winning_config"]["hidden"],
            depth=search["winning_config"]["depth"], dropout=search["winning_config"]["dropout"],
            lr=search["winning_config"]["lr"], weight_decay=search["winning_config"]["weight_decay"],
            batch_size=search["winning_config"]["batch_size"],
            x_train=X[s_train], y_train=y_full[s_train],
            x_val=X[s_val], y_val=y_full[s_val], true_topk_val=arrays["true_topk"][s_val],
            max_epochs=args.max_epochs, patience=args.patience, device=args.device,
            seed=args.seed, verbose=False,
        )
        pred3 = predict_topk(m3, X[s_test], k=TOPK, device=args.device)
        sample_split_hit = float(hit_rate(pred3, arrays["true_topk"][s_test]).mean())
        search["sample_level_split_test_hit_rate"] = sample_split_hit
        search["leakage_delta"] = sample_split_hit - search["test_hit_rate_single_run"]
        print(f"[{family}] sample-level-split test hit-rate: {sample_split_hit:.4f} "
              f"(delta vs request-grouped: {search['leakage_delta']:+.4f})", flush=True)

        search["family_wall_time_s"] = time.time() - t0
        results["families"][family] = search
        del X

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

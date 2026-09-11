"""Full-dataset confirmation training for one Stage 6 finalist, using the
winning hyperparameters chosen by stage6/tune.py's search (run on a 300K
sample subset). This trains that same config on the FULL Stage 5 export
(~3.92M samples).

Why this can't just reuse tune.py's arrays/build_features as-is: at full
scale, precomputing the multi-hot target array (n, 40, 256) float32 for
3.92M samples is ~160GB, and mlp_kitchen_sink's precomputed multi-hot
feature matrix would be ~350GB -- both blow past available host RAM. This
script keeps only the compact per-sample arrays resident (true_topk,
current_topk, drafter_topk as int64; drafter_hidden as float32, ~32GB) and
expands to multi-hot on the fly, per mini-batch, during training and eval.

Usage:
  python -m stage6.full_train --traces-root DIR --family FAMILY \
      --tuning-results stage6_tuning_results.json --out OUT.json \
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

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.tune import (  # noqa: E402
    collect_light_samples,
    build_core_arrays,
    workload_onehot,
    request_grouped_split,
    sample_level_split,
)
from stage6.models import (  # noqa: E402
    NUM_EXPERTS,
    NUM_LAYERS,
    TOPK,
    TunableHead,
    hit_rate,
    multihot_from_topk,
    topk_from_scores,
)


def in_dim_for(family: str) -> int:
    if family in ("linear_drafter_hidden", "mlp_drafter_hidden"):
        return 2048
    if family == "mlp_kitchen_sink":
        return 2048 + NUM_LAYERS * NUM_EXPERTS * 2 + 3
    raise ValueError(family)


def build_batch_features(family: str, arrays: dict, idx: np.ndarray, wl_onehot_full: np.ndarray) -> np.ndarray:
    if family in ("linear_drafter_hidden", "mlp_drafter_hidden"):
        return arrays["drafter_hidden"][idx]
    if family == "mlp_kitchen_sink":
        n = len(idx)
        current_multihot = multihot_from_topk(arrays["current_topk"][idx], NUM_EXPERTS).reshape(n, -1)
        drafter_topk_b = arrays["drafter_topk"][idx]
        drafter_multihot = multihot_from_topk(
            np.broadcast_to(drafter_topk_b[:, None, :], (n, NUM_LAYERS, TOPK)), NUM_EXPERTS
        ).reshape(n, -1)
        return np.concatenate(
            [arrays["drafter_hidden"][idx], current_multihot, drafter_multihot, wl_onehot_full[idx]], axis=1
        )
    raise ValueError(family)


def batched_predict(model: nn.Module, family: str, arrays: dict, wl_onehot_full: np.ndarray,
                     idx: np.ndarray, device: str, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, len(idx), batch_size):
            bidx = idx[start:start + batch_size]
            xb = torch.from_numpy(build_batch_features(family, arrays, bidx, wl_onehot_full)).float().to(device)
            logits = model(xb).cpu().numpy()
            outs.append(topk_from_scores(logits, TOPK))
    return np.concatenate(outs, axis=0)


def train_lazy(
    family: str, arrays: dict, wl_onehot_full: np.ndarray,
    train_idx: np.ndarray, val_idx: np.ndarray, cfg: dict,
    max_epochs: int, patience: int, device: str, seed: int, verbose: bool = True,
) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    in_dim = in_dim_for(family)
    model = TunableHead(in_dim, cfg["hidden"], cfg["depth"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    batch_size = cfg["batch_size"]
    n_train = len(train_idx)

    best_val_hit = -1.0
    best_state = None
    best_epoch = -1
    epochs_since_improve = 0
    history: dict = {"train_loss": [], "val_hit_rate": [], "epoch_time_s": []}

    for epoch in range(max_epochs):
        model.train()
        perm = rng.permutation(n_train)
        total_loss = 0.0
        t0 = time.time()
        for start in range(0, n_train, batch_size):
            bidx = train_idx[perm[start:start + batch_size]]
            xb = torch.from_numpy(build_batch_features(family, arrays, bidx, wl_onehot_full)).float().to(device)
            yb = torch.from_numpy(multihot_from_topk(arrays["true_topk"][bidx], NUM_EXPERTS)).float().to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(bidx)
        train_loss = total_loss / n_train

        pred_val = batched_predict(model, family, arrays, wl_onehot_full, val_idx, device)
        val_hit = float(hit_rate(pred_val, arrays["true_topk"][val_idx]).mean())
        elapsed = time.time() - t0
        history["train_loss"].append(train_loss)
        history["val_hit_rate"].append(val_hit)
        history["epoch_time_s"].append(elapsed)
        if verbose:
            print(f"    epoch {epoch+1}/{max_epochs} train_loss={train_loss:.4f} "
                  f"val_hit={val_hit:.4f} ({elapsed:.1f}s)", flush=True)

        if val_hit > best_val_hit:
            best_val_hit = val_hit
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= patience:
                if verbose:
                    print(f"    early stop at epoch {epoch+1} (best epoch {best_epoch+1}, "
                          f"val_hit={best_val_hit:.4f})", flush=True)
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_hit_rate"] = best_val_hit
    history["n_epochs_run"] = len(history["train_loss"])
    return model, history


def load_winning_config(tuning_results_path: str, family: str) -> dict:
    with open(tuning_results_path) as f:
        results = json.load(f)
    return results["families"][family]["winning_config"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--family", required=True,
                     choices=["linear_drafter_hidden", "mlp_drafter_hidden", "mlp_kitchen_sink"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tuning-results", default=None,
                     help="path to stage6_tuning_results.json; winning config for --family is read from it")
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--max-per-workload", type=int, default=None, help="default: all samples (full dataset)")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--leakage-check", action="store_true",
                     help="also run the sample-level-split leakage comparison (one extra full training run)")
    args = ap.parse_args()

    if args.tuning_results:
        cfg = load_winning_config(args.tuning_results, args.family)
    else:
        required = ["hidden", "depth", "dropout", "lr", "batch_size", "weight_decay"]
        cli_vals = {"hidden": args.hidden, "depth": args.depth, "dropout": args.dropout,
                    "lr": args.lr, "batch_size": args.batch_size, "weight_decay": args.weight_decay}
        if any(cli_vals[k] is None for k in required if k != "hidden"):
            raise SystemExit("either --tuning-results or explicit --depth/--dropout/--lr/--batch-size/--weight-decay required")
        cfg = cli_vals
    print(f"[{args.family}] config: {cfg}", flush=True)

    print("=== collecting samples ===", flush=True)
    t0 = time.time()
    samples = collect_light_samples(args.traces_root, args.max_per_workload)
    print(f"total samples: {len(samples)} ({time.time()-t0:.1f}s)", flush=True)
    arrays = build_core_arrays(samples)
    del samples
    n = arrays["true_topk"].shape[0]
    n_unique_reqs = len(set(arrays["request_id"].tolist()))
    print(f"n_samples={n} n_unique_requests={n_unique_reqs}", flush=True)
    wl_onehot_full = workload_onehot(arrays["workload"]) if args.family == "mlp_kitchen_sink" else None

    train_idx, val_idx, test_idx = request_grouped_split(arrays["request_id"], seed=args.seed)
    print(f"request-grouped split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} "
          f"(by request: {int(n_unique_reqs*0.7)}/{int(n_unique_reqs*0.15)}/"
          f"{n_unique_reqs - int(n_unique_reqs*0.7) - int(n_unique_reqs*0.15)})", flush=True)
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise SystemExit(f"empty split partition: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    t1 = time.time()
    model, hist = train_lazy(args.family, arrays, wl_onehot_full, train_idx, val_idx, cfg,
                              args.max_epochs, args.patience, args.device, args.seed, verbose=True)
    train_time = time.time() - t1

    pred_test = batched_predict(model, args.family, arrays, wl_onehot_full, test_idx, args.device)
    test_hit = float(hit_rate(pred_test, arrays["true_topk"][test_idx]).mean())
    print(f"[{args.family}] FULL-DATA test hit-rate (request-grouped): {test_hit:.4f}", flush=True)

    results = {
        "family": args.family, "config": cfg, "n_samples": n, "n_unique_requests": n_unique_reqs,
        "max_per_workload": args.max_per_workload,
        "split_sizes_request_grouped": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "val_hit_rate_history": hist["val_hit_rate"], "best_epoch": hist["best_epoch"],
        "n_epochs_run": hist["n_epochs_run"], "best_val_hit_rate": hist["best_val_hit_rate"],
        "train_time_s": train_time, "test_hit_rate_request_grouped": test_hit,
        "device": args.device,
    }

    if args.leakage_check:
        s_train, s_val, s_test = sample_level_split(n, seed=args.seed)
        t2 = time.time()
        m3, h3 = train_lazy(args.family, arrays, wl_onehot_full, s_train, s_val, cfg,
                             args.max_epochs, args.patience, args.device, args.seed, verbose=False)
        pred3 = batched_predict(m3, args.family, arrays, wl_onehot_full, s_test, args.device)
        sample_split_hit = float(hit_rate(pred3, arrays["true_topk"][s_test]).mean())
        results["sample_level_split_test_hit_rate"] = sample_split_hit
        results["leakage_delta"] = sample_split_hit - test_hit
        results["leakage_check_train_time_s"] = time.time() - t2
        print(f"[{args.family}] FULL-DATA sample-level-split test hit-rate: {sample_split_hit:.4f} "
              f"(delta: {results['leakage_delta']:+.4f})", flush=True)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

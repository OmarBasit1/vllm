"""Per-horizon comparison: is h=1 (the drafter's 1-token-ahead proposal) more
predictable than h=4 (its 4-token-ahead proposal)?

Stage 4/6's pooled models train on all horizons together and never break the
result out by horizon. This trains the SAME architecture/hyperparameters
(the two completed Stage 6 winners) SEPARATELY on each horizon's own samples,
so the h=1..4 numbers are directly comparable and not an artifact of pooling.

Uses the FULL Stage 5 corpus (all workloads, no --max-per-workload cap by
default) via stage6/full_train.py's lazy per-batch multi-hot expansion, since
even per-horizon the target array would be tens of GB if materialized whole.

One request-grouped 70/15/15 split is computed ONCE over the pooled corpus
(so it's consistent across horizons -- a request's samples land in the same
partition regardless of which horizon they're filtered to), then each
horizon's train/val/test indices are the intersection of that split with
horizon == h.

Usage:
  python -m stage6.horizon_sweep --traces-root DIR --out OUT.json \
      --device cuda --families linear_drafter_hidden,mlp_drafter_hidden
      [--max-per-workload N] [--max-epochs 40] [--patience 5] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.tune import collect_light_samples, build_core_arrays, request_grouped_split  # noqa: E402
from stage6.full_train import train_lazy, batched_predict  # noqa: E402
from stage6.models import NUM_EXPERTS, TOPK, hit_rate  # noqa: E402

# Winning hyperparameters from the completed Stage 6 search (300K-sample
# subset, logs/stage6_tune.log) -- reused as-is rather than re-searching per
# horizon, so this is a controlled comparison of the SAME model, not a
# confound of also re-tuning per horizon.
WINNING_CONFIGS = {
    "linear_drafter_hidden": {
        "hidden": None, "depth": 0, "dropout": 0.0,
        "lr": 0.00034625881845260946, "batch_size": 1024, "weight_decay": 0.0,
    },
    "mlp_drafter_hidden": {
        "hidden": 512, "depth": 1, "dropout": 0.2,
        "lr": 0.00046578805418168043, "batch_size": 1024, "weight_decay": 0.0,
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default="linear_drafter_hidden,mlp_drafter_hidden")
    ap.add_argument("--max-per-workload", type=int, default=None, help="default: all samples")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    families = args.families.split(",")

    print("=== collecting samples (all horizons pooled) ===", flush=True)
    t0 = time.time()
    samples = collect_light_samples(args.traces_root, args.max_per_workload)
    print(f"total samples: {len(samples)} ({time.time()-t0:.1f}s)", flush=True)
    arrays = build_core_arrays(samples)
    del samples
    n = arrays["true_topk"].shape[0]
    n_unique_reqs = len(set(arrays["request_id"].tolist()))
    print(f"n_samples={n} n_unique_requests={n_unique_reqs}", flush=True)

    train_idx, val_idx, test_idx = request_grouped_split(arrays["request_id"], seed=args.seed)
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise SystemExit(f"empty split partition: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    print(f"pooled request-grouped split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)

    horizon = arrays["horizon"]
    horizons = sorted(set(horizon.tolist()))
    print(f"horizons present: {horizons}", flush=True)

    results: dict = {
        "n_samples": n, "n_unique_requests": n_unique_reqs,
        "max_per_workload": args.max_per_workload, "horizons": horizons,
        "families": {},
    }

    for family in families:
        cfg = WINNING_CONFIGS[family]
        print(f"\n########## FAMILY: {family}  config={cfg} ##########", flush=True)
        family_results = {}
        for h in horizons:
            h_mask = horizon == h
            tr_h = train_idx[h_mask[train_idx]]
            va_h = val_idx[h_mask[val_idx]]
            te_h = test_idx[h_mask[test_idx]]
            accept_rate = float(arrays["accepted"][np.concatenate([tr_h, va_h, te_h])].mean())
            print(f"--- horizon={h}  n_train={len(tr_h)} n_val={len(va_h)} n_test={len(te_h)} "
                  f"accept_rate={accept_rate:.3f} ---", flush=True)
            if len(tr_h) == 0 or len(va_h) == 0 or len(te_h) == 0:
                print(f"    SKIP horizon={h}: empty split", flush=True)
                continue
            t1 = time.time()
            model, hist = train_lazy(family, arrays, None, tr_h, va_h, cfg,
                                      args.max_epochs, args.patience, args.device, args.seed, verbose=False)
            pred_test = batched_predict(model, family, arrays, None, te_h, args.device)
            test_hit = float(hit_rate(pred_test, arrays["true_topk"][te_h]).mean())
            elapsed = time.time() - t1
            print(f"    -> val_hit={hist['best_val_hit_rate']:.4f} (epoch {hist['best_epoch']+1}/"
                  f"{hist['n_epochs_run']})  test_hit={test_hit:.4f}  ({elapsed:.1f}s)", flush=True)
            family_results[str(h)] = {
                "n_train": int(len(tr_h)), "n_val": int(len(va_h)), "n_test": int(len(te_h)),
                "accept_rate": accept_rate,
                "val_hit_rate": hist["best_val_hit_rate"], "best_epoch": hist["best_epoch"],
                "n_epochs_run": hist["n_epochs_run"], "test_hit_rate": test_hit,
                "train_time_s": elapsed,
            }
        results["families"][family] = {"config": cfg, "by_horizon": family_results}

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

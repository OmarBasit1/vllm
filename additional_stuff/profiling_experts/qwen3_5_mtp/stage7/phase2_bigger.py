"""Decision 7k Phase 2: bigger-model screening + GPU cost, using the exact
production model class and training loop (`stage7.horizon_models` /
`stage7.token_predictor`) -- this reuses train_one/Data/EvalSet unchanged so
results are directly comparable to v1's numbers, just with a different
--hidden/--depth/--lr instead of the v1 winning config.

Usage:
  python -m stage7.phase2_bigger --cache-root DIR --H 1 --device cuda:0 \
      --hidden 8192 --depth 3 --out OUT.json [--lr 3e-4] [--dropout 0.1]
      [--batch-size 512] [--max-per-workload N] [--max-epochs 30] [--patience 3]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.tune import request_grouped_split  # noqa: E402
from stage7.gpu_profile import profile_model  # noqa: E402
from stage7.horizon_models import (  # noqa: E402
    Data,
    EvalSet,
    WORKLOADS,
    ap_per_layer,
    load_cache,
    metrics,
    score_token,
    token_names,
    train_one,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-per-workload", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--val-select-n", type=int, default=60000)
    args = ap.parse_args()
    H, dev = args.H, args.device
    names = token_names(H)
    cfg = {"hidden": args.hidden, "depth": args.depth, "dropout": args.dropout,
           "lr": args.lr, "batch_size": args.batch_size, "weight_decay": args.weight_decay}
    tag = f"H{H}_hidden{args.hidden}x{args.depth}_lr{args.lr:.0e}"
    t_start = time.time()

    arrays = load_cache(args.cache_root, H, args.max_per_workload)
    tr_np, va_np, te_np = request_grouped_split(arrays["rid"], seed=0)
    keep = arrays["nrows"] >= H
    tr_np, va_np, te_np = tr_np[keep[tr_np]], va_np[keep[va_np]], te_np[keep[te_np]]
    print(f"{tag}: train={len(tr_np)} val={len(va_np)} test={len(te_np)}", flush=True)
    data = Data(arrays, H, dev)
    del arrays

    tr = torch.from_numpy(tr_np).to(dev)
    te_idx = torch.from_numpy(te_np).to(dev)
    rng = np.random.RandomState(0)
    va_sel = torch.from_numpy(np.sort(rng.choice(va_np, size=min(args.val_select_n, len(va_np)), replace=False))).to(dev)
    va = EvalSet(data, va_sel)
    te = EvalSet(data, te_idx)

    torch.cuda.reset_peak_memory_stats(dev)
    model, init_kwargs, hist = train_one(data, cfg, H, True, tr, va, args.max_epochs, args.patience, args.seed, tag)
    peak_train_mb = torch.cuda.max_memory_allocated(dev) / 2**20
    print(f"==> [{tag}] best_val_ap={hist['best_val_ap']:.4f} params={hist['n_params']/1e6:.1f}M "
          f"epoch {hist['best_epoch']}/{hist['n_epochs_run']} peak_train_mem={peak_train_mb:.0f}MB", flush=True)

    per_token = {}
    for j in range(data.T):
        s = score_token(model, data, te.rows[j], j, H)
        per_token[names[j]] = {k: v for k, v in metrics(s, te.y[j], dev).items() if k != "ap_per_layer"}
        del s
    mean_ap = float(np.mean([v["ap_mean"] for v in per_token.values()]))
    print(f"[{tag}] test per-token AP={[round(per_token[n]['ap_mean'], 4) for n in names]} mean={mean_ap:.4f}", flush=True)

    # Free the full training-subset cache, AND the model's leftover .grad
    # tensors from the last training step (train_one's loop never calls
    # zero_grad after its final iteration, so every parameter still holds a
    # full extra copy of itself in .grad) -- torch.cuda.max_memory_allocated
    # counts everything already resident plus new allocations, so either one
    # left in place roughly doubles the model's apparent inference footprint.
    model.zero_grad(set_to_none=True)
    del data, tr, te_idx, va, te, va_sel
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    prof = profile_model(model, H, dev)
    print(f"[{tag}] inference mem bs1={prof['inference_memory_mb_fp32']['1']}MB "
          f"bs32={prof['inference_memory_mb_fp32']['32']}MB latency={prof['latency_ms']['batch1_fp32_median']}ms",
          flush=True)

    res = {"tag": tag, "H": H, "config": cfg, "init_kwargs": init_kwargs,
           "best_epoch": hist["best_epoch"], "n_epochs_run": hist["n_epochs_run"],
           "best_val_ap": hist["best_val_ap"], "peak_train_memory_mb": round(peak_train_mb, 1),
           "test_per_token": per_token, "test_ap_mean_over_tokens": mean_ap,
           "gpu_profile": prof, "wall_time_s": time.time() - t_start}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"wrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

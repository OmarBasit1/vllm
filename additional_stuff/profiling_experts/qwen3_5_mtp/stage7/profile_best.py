"""GPU cost of the round-3 winning configuration (drafter_hidden +
soft-weighted last_accepted_topk + draft_token_ids), H=1..4.

Memory and latency depend only on the architecture and batch size, not on
trained weight values, so H=2..4 are profiled from freshly-constructed
models even though only H=1 has been trained with these features.

Same methodology as stage7/gpu_profile.py (Phase 2), so numbers are directly
comparable to the shipped v1 costs: fp32 throughout (the model computes in
fp32 regardless of stored dtype), peak = torch.cuda.max_memory_allocated,
latency = median of 200 timed batch-1 calls after 20 warmup, synchronized.

Usage: python -m stage7.profile_best --device cuda:0 [--out OUT.json]
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import torch

from stage7.phase_extras_screen import WIN_CFG, ExtrasPredictor


@torch.no_grad()
def profile(H: int, device: str, feats=("draft_ids", "soft_w"), batch_sizes=(1, 8, 32)) -> dict:
    n_steps = 1 if H == 1 else H
    model = ExtrasPredictor(horizon=H, n_hidden_steps=n_steps, hidden=WIN_CFG["hidden"],
                            depth=WIN_CFG["depth"], dropout=WIN_CFG["dropout"],
                            use_draft_ids="draft_ids" in feats,
                            use_soft_w="soft_w" in feats).to(device).float().eval()
    n_params = sum(p.numel() for p in model.parameters())
    emb = model.embed.weight.numel() if "draft_ids" in feats else 0
    out = {"H": H, "features": sorted(feats), "n_params": n_params,
           "n_params_embedding": emb, "n_params_mlp": n_params - emb,
           "weight_mb_fp32": round(n_params * 4 / 2**20, 1),
           "weight_mb_fp16_storage_only": round(n_params * 2 / 2**20, 1),
           "peak_inference_mb_fp32": {}, "latency_ms": {}}

    def inputs(b):
        hid = torch.randn(b, n_steps, model.drafter_dim if hasattr(model, "drafter_dim") else 2048,
                          device=device)
        r = torch.randint(0, model.num_experts, (b, model.num_layers, 8), device=device)
        w = torch.rand(b, model.num_layers, 8, device=device)
        d = torch.randint(0, 260_000, (b, H), device=device)
        return hid, r, None, d, None, w, None

    for b in batch_sizes:
        args = inputs(b)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
        model(*args)
        torch.cuda.synchronize()
        out["peak_inference_mb_fp32"][str(b)] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)

    args = inputs(1)
    for _ in range(20):
        model(*args)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        model(*args)
    torch.cuda.synchronize()
    out["latency_ms"]["batch1_fp32_median"] = round((time.perf_counter() - t0) / 200 * 1000, 3)
    del model, args
    gc.collect(); torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = []
    for H in (1, 2, 3, 4):
        r = profile(H, args.device)
        res.append(r)
        print(f"H={H}: params={r['n_params']/1e6:.1f}M (mlp {r['n_params_mlp']/1e6:.1f}M + "
              f"embed {r['n_params_embedding']/1e6:.1f}M)  weights_fp32={r['weight_mb_fp32']}MB  "
              f"peak_b1={r['peak_inference_mb_fp32']['1']}MB  peak_b32={r['peak_inference_mb_fp32']['32']}MB  "
              f"lat_b1={r['latency_ms']['batch1_fp32_median']}ms", flush=True)
    # baseline (shipped v1 feature set) for comparison
    print("--- shipped-v1 feature set, same recipe, for comparison ---", flush=True)
    for H in (1, 4):
        r = profile(H, args.device, feats=())
        res.append(r)
        print(f"H={H} (no extras): params={r['n_params']/1e6:.1f}M  weights_fp32={r['weight_mb_fp32']}MB  "
              f"peak_b1={r['peak_inference_mb_fp32']['1']}MB  lat_b1={r['latency_ms']['batch1_fp32_median']}ms",
              flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()

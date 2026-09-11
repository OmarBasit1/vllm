"""GPU inference cost + memory footprint for every model in the Stage 6
quick-scan leaderboard.

Latency and resident memory depend only on architecture (input/hidden/output
dims), not on trained weight VALUES, so this reconstructs each model's exact
architecture from run_quick_scan.py's own model catalog (matched by name) and
profiles it directly -- no need to retrain or reload checkpoints.

Batch=1 is the realistic regime: routing prediction happens once per decode
step per in-flight request, not in a big offline batch.

Usage:
  python -m stage6.profile_cost --out cost.json
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.models import CombinedHead, EmbedHead, MultiLayerHead, NUM_EXPERTS, NUM_LAYERS, VOCAB_SIZE
from stage6.run_quick_scan import EMBED_DIM

# (in_dim, hidden) for every plain MultiLayerHead model in the quick-scan
# leaderboard, exactly as constructed in run_quick_scan.py.
PLAIN_MODELS = {
    "linear_drafter_hidden": (2048, None),
    "mlp_drafter_hidden": (2048, 512),
    "mlp_current_topk_only": (NUM_LAYERS * NUM_EXPERTS, 256),          # 10240
    "mlp_kitchen_sink": (2048 + NUM_LAYERS * NUM_EXPERTS * 2 + 3, 512),  # drafter_hidden + current_multihot + drafter_multihot + wl_onehot(3)
    "mlp_drafter_weighted_probs": (NUM_EXPERTS, 128),
    "mlp_gate_input_subsampled": (10 * 2048, 512),                      # 10 captured layers x hidden 2048
    "mlp_history_window": (3 * NUM_LAYERS * 8, 256),                    # W=3 x 40 layers x k=8
    "mlp_position": (2, 32),
    "mlp_everything": (2048 + NUM_LAYERS * NUM_EXPERTS * 2 + NUM_EXPERTS + 10 * 2048 + 3 * NUM_LAYERS * 8 + 2 + 3, 512),
}

# Zero-cost lookup/broadcast baselines: no forward pass, just an array index.
BASELINE_MODELS = ["static_freq_prior", "persistence_current_topk", "drafter_topk_zeroshot"]

N_WARMUP = 20
N_REPS = 200


def bytes_to_mb(b: int) -> float:
    return b / (1024 * 1024)


def profile_plain(name: str, in_dim: int, hidden: int | None, device: str) -> dict:
    model = MultiLayerHead(in_dim=in_dim, hidden=hidden).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    weight_bytes_fp32 = n_params * 4
    weight_bytes_fp16 = n_params * 2

    x = torch.randn(1, in_dim, device=device)
    with torch.no_grad():
        for _ in range(N_WARMUP):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        lat = []
        for _ in range(N_REPS):
            t0 = time.perf_counter()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    gpu_mem_mb = None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            model(x)
        torch.cuda.synchronize()
        gpu_mem_mb = bytes_to_mb(torch.cuda.max_memory_allocated())

    return {
        "in_dim": in_dim,
        "hidden": hidden,
        "n_params": n_params,
        "weight_mb_fp32": bytes_to_mb(weight_bytes_fp32),
        "weight_mb_fp16": bytes_to_mb(weight_bytes_fp16),
        "gpu_resident_mb_measured": gpu_mem_mb,
        "latency_ms_median": lat[len(lat) // 2],
        "latency_ms_p99": lat[int(len(lat) * 0.99)],
    }


def profile_embed(name: str, device: str, cont_dim: int | None = None, hidden: int = 256) -> dict:
    if cont_dim is None:
        model = EmbedHead(VOCAB_SIZE, EMBED_DIM, hidden=hidden).to(device).eval()
        x = (torch.randint(0, VOCAB_SIZE, (1,), device=device),)
    else:
        model = CombinedHead(cont_dim, VOCAB_SIZE, EMBED_DIM, hidden=hidden).to(device).eval()
        x = (torch.randn(1, cont_dim, device=device), torch.randint(0, VOCAB_SIZE, (1,), device=device))

    n_params = sum(p.numel() for p in model.parameters())
    embed_params = VOCAB_SIZE * EMBED_DIM
    weight_bytes_fp32 = n_params * 4
    weight_bytes_fp16 = n_params * 2

    with torch.no_grad():
        for _ in range(N_WARMUP):
            model(*x)
        if device == "cuda":
            torch.cuda.synchronize()
        lat = []
        for _ in range(N_REPS):
            t0 = time.perf_counter()
            model(*x)
            if device == "cuda":
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    gpu_mem_mb = None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            model(*x)
        torch.cuda.synchronize()
        gpu_mem_mb = bytes_to_mb(torch.cuda.max_memory_allocated())

    return {
        "in_dim": f"embed({VOCAB_SIZE}x{EMBED_DIM})" + (f"+cont({cont_dim})" if cont_dim else ""),
        "n_params": n_params,
        "embed_table_params": embed_params,
        "embed_table_mb_fp32": bytes_to_mb(embed_params * 4),
        "weight_mb_fp32": bytes_to_mb(weight_bytes_fp32),
        "weight_mb_fp16": bytes_to_mb(weight_bytes_fp16),
        "gpu_resident_mb_measured": gpu_mem_mb,
        "latency_ms_median": lat[len(lat) // 2],
        "latency_ms_p99": lat[int(len(lat) * 0.99)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = ap.parse_args()

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    print(f"profiling on device={device}", flush=True)

    results: dict = {"device": device, "n_warmup": N_WARMUP, "n_reps": N_REPS, "models": {}}

    for name in BASELINE_MODELS:
        results["models"][name] = {
            "in_dim": "-", "n_params": 0, "weight_mb_fp32": 0.0, "weight_mb_fp16": 0.0,
            "gpu_resident_mb_measured": 0.0, "latency_ms_median": 0.0, "latency_ms_p99": 0.0,
            "note": "lookup/broadcast only, no model forward pass",
        }
        print(f"  {name}: zero-cost baseline", flush=True)

    for name, (in_dim, hidden) in PLAIN_MODELS.items():
        r = profile_plain(name, in_dim, hidden, device)
        results["models"][name] = r
        print(f"  {name}: params={r['n_params']:,} weight_mb_fp16={r['weight_mb_fp16']:.2f} "
              f"gpu_mb={r['gpu_resident_mb_measured']} lat_p50={r['latency_ms_median']:.3f}ms "
              f"lat_p99={r['latency_ms_p99']:.3f}ms", flush=True)

    r = profile_embed("draft_token_embed_only", device, cont_dim=None, hidden=256)
    results["models"]["draft_token_embed_only"] = r
    print(f"  draft_token_embed_only: params={r['n_params']:,} weight_mb_fp16={r['weight_mb_fp16']:.2f} "
          f"gpu_mb={r['gpu_resident_mb_measured']} lat_p50={r['latency_ms_median']:.3f}ms", flush=True)

    everything_cont_dim = PLAIN_MODELS["mlp_everything"][0]
    r = profile_embed("mlp_everything_plus_embed", device, cont_dim=everything_cont_dim, hidden=512)
    results["models"]["mlp_everything_plus_embed"] = r
    print(f"  mlp_everything_plus_embed: params={r['n_params']:,} weight_mb_fp16={r['weight_mb_fp16']:.2f} "
          f"gpu_mb={r['gpu_resident_mb_measured']} lat_p50={r['latency_ms_median']:.3f}ms", flush=True)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

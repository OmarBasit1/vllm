"""Round 5 #2c: batch-1 GPU cost of the joint transformer vs the per-H MLPs.

Same method as stage7/gpu_profile.py (architecture-only -- latency and memory
do not depend on trained weight values; 20 warmup + 200 timed calls,
CUDA-synchronised) so rows are comparable with the Session 14 table, plus:

  * p50 / p99 per call (each call timed with CUDA events), not only the mean
  * bf16 weights, not only fp32
  * CUDA-graph replay: at batch 1 a 4-layer transformer is launch-bound
    (dozens of small kernels), so eager timing overstates what a captured
    graph -- the way it would run inside vLLM's decode loop -- would cost
  * the prior lookup as it would run in deployment: a GPU gather from the
    (20000,40,8) table through an id->row LUT, timed separately

Every model takes its real inputs (scatter blocks are built inside forward, so
they are in the timing). MUST run on an idle GPU: numbers taken next to a
training job are inflated (Session 14's H4 4.49ms vs 3.3ms).

  python -m stage9.profile_joint --device cuda:0 --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage9.train_k8 import (L, WIN_CFG, JointPredictor, Predictor,  # noqa: E402
                             PRIOR_PATH)

FEATS = frozenset({"prior", "draft_ids", "soft_w"})

CONFIGS = {
    "mlp_H1": dict(arch="mlp", H=1),
    "mlp_H4": dict(arch="mlp", H=4),
    "joint_H1_d1024": dict(arch="joint", H=1),
    "joint_H8_d1024": dict(arch="joint", H=8),
    "joint_H8_d1024_router": dict(arch="joint", H=8, head="router"),
    "joint_H8_d1536": dict(arch="joint", H=8, d_model=1536),
    "joint_H8_top32ctx": dict(arch="joint", H=8, ctx="top32"),
    "joint_H8_nctx3": dict(arch="joint", H=8, n_ctx=3),
    # Decision 7Q: the selected no-embedding, context-as-bonus training
    # stack. At fixed d=1024, head count changes neither projection nor FFN
    # parameter shapes, so depth is the parameter-saving axis.
    "joint_H8_d1024_l4_h8_noembed": dict(arch="joint", H=8, d_model=1024, n_layers=4, n_heads=8,
                                          mask="all", ctx="top32", bonus_slot="ctx", drop_draft_embed=True),
    "joint_H8_d1024_l3_h8_noembed": dict(arch="joint", H=8, d_model=1024, n_layers=3, n_heads=8,
                                          mask="all", ctx="top32", bonus_slot="ctx", drop_draft_embed=True),
    "joint_H8_d1024_l3_h4_noembed": dict(arch="joint", H=8, d_model=1024, n_layers=3, n_heads=4,
                                          mask="all", ctx="top32", bonus_slot="ctx", drop_draft_embed=True),
    "joint_H8_d1024_l2_h8_noembed": dict(arch="joint", H=8, d_model=1024, n_layers=2, n_heads=8,
                                          mask="all", ctx="top32", bonus_slot="ctx", drop_draft_embed=True),
    "joint_H8_d1024_l2_h4_noembed": dict(arch="joint", H=8, d_model=1024, n_layers=2, n_heads=4,
                                          mask="all", ctx="top32", bonus_slot="ctx", drop_draft_embed=True),
}


def build(cfg: dict):
    H, head = cfg["H"], cfg.get("head", "dense")
    if cfg["arch"] == "mlp":
        return Predictor(H, H, WIN_CFG["hidden"], WIN_CFG["depth"], WIN_CFG["dropout"], FEATS, head=head)
    return JointPredictor(H, H, FEATS, d_model=cfg.get("d_model", 1024),
                          n_layers=cfg.get("n_layers", 4), n_heads=cfg.get("n_heads", 8),
                          head=head, mask=cfg.get("mask", "full"), ctx=cfg.get("ctx", "top8"),
                          n_ctx=cfg.get("n_ctx", 1), bonus_slot=cfg.get("bonus_slot", "learned"),
                          drop_draft_embed=cfg.get("drop_draft_embed", False))


def inputs(H: int, b: int, dev: str):
    # built on the CPU: a CUDA RNG call after a graph capture raises
    # "Offset increment outside graph capture"
    r = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8).to(dev)  # noqa: E731
    f = lambda *s: torch.rand(*s).half().to(dev)  # noqa: E731
    # full input tuple in Data.x order; models ignore what they do not use
    return (torch.randn(b, H, 2048).half().to(dev), r(b, L, 8), f(b, L, 8), None,
            r(b, L, 32), f(b, L, 32),                                # top-32 ctx (#2e)
            r(b, H, L, 8), f(b, H, L, 8), torch.randint(0, 250_000, (b, H), dtype=torch.int32).to(dev),
            None, None, None, None, None,
            r(b, 2, L, 8), f(b, 2, L, 8))                            # older real tokens (#2e)


def time_fn(fn, n_warm=20, n=200) -> dict:
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    ts = np.array(ts)
    return {"p50_ms": round(float(np.median(ts)), 4), "p99_ms": round(float(np.percentile(ts, 99)), 4),
            "mean_ms": round(float(ts.mean()), 4)}


@torch.inference_mode()
def profile(name: str, cfg: dict, dev: str) -> dict:
    torch.cuda.empty_cache()
    m = build(cfg).to(dev).eval()
    n_params = sum(p.numel() for p in m.parameters())
    x = inputs(cfg["H"], 1, dev)
    out = {"config": cfg, "n_params": n_params,
           "weight_mb_fp32": round(n_params * 4 / 2**20, 1),
           "weight_mb_bf16": round(n_params * 2 / 2**20, 1)}

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    base = torch.cuda.memory_allocated(dev)
    m(*x)
    torch.cuda.synchronize()
    out["peak_mem_mb_fp32"] = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1)
    out["activation_mb_fp32"] = round((torch.cuda.max_memory_allocated(dev) - base) / 2**20, 2)

    # BF16 weights match serving. Autocast supplies BF16 kernel inputs while
    # retaining the model's FP32 feature normalization.
    bf16 = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    fp32 = lambda: torch.autocast("cuda", enabled=False)  # noqa: E731

    def add_eager_timing(tag, model, ctx) -> None:
        with ctx():
            out[f"eager_{tag}"] = time_fn(lambda: model(*x))

    add_eager_timing("fp32", m, fp32)
    del m
    torch.cuda.empty_cache()

    # Build BF16 separately. Copying a resident FP32 model makes the peak
    # include both weight sets and is not a deployment footprint.
    mb = build(cfg).to(dev).to(torch.bfloat16).eval()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    bf16_base = torch.cuda.memory_allocated(dev)
    with bf16():
        mb(*x)
    torch.cuda.synchronize()
    out["peak_mem_mb_bf16"] = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1)
    out["activation_mb_bf16"] = round((torch.cuda.max_memory_allocated(dev) - bf16_base) / 2**20, 2)
    add_eager_timing("bf16", mb, bf16)
    del mb, x
    torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def profile_graph(cfg: dict, dev: str) -> dict:
    """Time graph replays after every model's eager memory has been sampled.

    CUDA graph pools can remain allocated after ``del graph``. Keeping graph
    capture out of ``profile`` ensures that a prior configuration's pool never
    appears in another configuration's peak-allocation measurement.
    """
    torch.cuda.empty_cache()
    x = inputs(cfg["H"], 1, dev)
    out = {}
    bf16 = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    fp32 = lambda: torch.autocast("cuda", enabled=False)  # noqa: E731
    for tag, dtype, ctx in (("fp32", None, fp32), ("bf16", torch.bfloat16, bf16)):
        model = build(cfg).to(dev)
        if dtype is not None:
            model = model.to(dtype)
        model.eval()
        try:                                              # capture once, then replay
            # The Transformer inference fast path checks masks on the host,
            # which invalidates capture, so retain the regular tensor path.
            torch.backends.mha.set_fastpath_enabled(False)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), ctx():
                for _ in range(3):
                    model(*x)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), ctx():
                model(*x)
            out[f"cudagraph_{tag}"] = time_fn(g.replay)
            del g
        except Exception as e:  # noqa: BLE001 -- report, don't abort the sweep
            out[f"cudagraph_{tag}"] = {"error": f"{type(e).__name__}: {e}"[:300]}
        finally:
            torch.backends.mha.set_fastpath_enabled(True)
        del model
        torch.cuda.empty_cache()
    del x
    return out


@torch.inference_mode()
def profile_prior_lookup(dev: str, H: int = 8) -> dict:
    z = np.load(PRIOR_PATH)
    ids = torch.from_numpy(z["ids"].astype(np.int64))
    lut = torch.full((int(ids.max()) + 2,), len(ids), dtype=torch.int64)
    lut[ids] = torch.arange(len(ids))
    topk = torch.cat([torch.from_numpy(z["topk"]), torch.from_numpy(z["fallback_ids"])[None]]).to(dev)
    freq = torch.cat([torch.from_numpy(z["freq"]), torch.from_numpy(z["fallback"])[None]]).to(dev)
    lut = lut.to(dev)
    d = torch.randint(0, int(ids.max()), (1, H)).to(dev)

    def f():
        row = lut[d.clamp(max=len(lut) - 1)]
        return topk[row], freq[row]
    return {"H": H, "table_mb": round((topk.numel() + freq.numel() * 2 + lut.numel() * 8) / 2**20, 1),
            "eager": time_fn(f)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="comma list of config names")
    a = ap.parse_args()
    names = a.only.split(",") if a.only else list(CONFIGS)
    busy = os.popen("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits").read().split()
    res = {"gpu_util_at_start_pct": busy, "models": {}, "note": "valid only if every GPU was idle"}
    # First record every eager peak before graph capture allocates any graph
    # pools. Then time graph replay in a separate pass.
    for n in names:
        res["models"][n] = profile(n, CONFIGS[n], a.device)
    for n in names:
        res["models"][n].update(profile_graph(CONFIGS[n], a.device))
    for n in names:
        r = res["models"][n]
        print(f"{n:24s} {r['n_params']/1e6:6.1f}M  eager fp32 {r['eager_fp32']['p50_ms']:.3f}ms  "
              f"bf16 {r['eager_bf16']['p50_ms']:.3f}ms  "
              f"graph fp32 {r['cudagraph_fp32'].get('p50_ms')}ms  graph bf16 {r['cudagraph_bf16'].get('p50_ms')}ms  "
              f"peak fp32/bf16 {r['peak_mem_mb_fp32']}/{r['peak_mem_mb_bf16']}MB", flush=True)
    res["prior_lookup"] = profile_prior_lookup(a.device)
    print("prior lookup", res["prior_lookup"])
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()

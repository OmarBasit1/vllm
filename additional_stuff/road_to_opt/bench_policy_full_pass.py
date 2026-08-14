#!/usr/bin/env python
"""agents_road_to_OPT ROUND 4 -- FULL per-pass policy cost.

`bench_score_overhead.py` (round 3) timed `score()` ONLY. That is an
incomplete picture of what a policy costs the engine, and the round-4 live
runs proved it: fitting a PCIe cost-per-miss line through the two hook-free
built-ins (`lru/lfu` and `opt`, which have empty `_stateful_policies` and so
run no per-step hooks at all) predicts `moe_forward_ms` exactly for those
two, but UNDER-predicts every custom policy by 25-34 ms/pass -- roughly 5x
what `score()` alone can account for at ~46 `score()` calls/pass.

The missing cost is the per-step/per-pass BOOKKEEPING the vectorized-policy
hooks do, which the engine calls independently of eviction:

  `on_reference(key_ids, hit_mask, ctx)`  -- from `_GlobalExpertCache.bump()`,
      ONCE PER LAYER-STEP (48/pass here), for EVERY policy in
      `_stateful_policies`. `_ReuseStatsBase` uses it for pass-boundary
      detection and `_cur_pass_seen` maintenance.
  `_on_pass_complete` -> `_refresh()`  -- once per pass, but it recomputes
      derived per-key state across the FULL 6144-key domain (ring-buffer
      window counts, then a `cell_index` gather into the learned-gap table).

This script times one full simulated decode pass end to end -- 48
`on_reference` calls (one of which crosses the pass boundary and triggers
`_refresh`) plus 46 `score()` calls against a realistic capacity-sized
candidate list -- so the total is directly comparable to the per-pass
`moe_forward_ms` excess measured live.

Usage:
    python bench_policy_full_pass.py [--capacity 1843] [--passes 200]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/export2/obasit/ClusterMoE")
sys.path.insert(0, "/export2/obasit/ClusterMoE/vllm-MoE")

from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
    EvictionContext,
    VictimFeatures,
    create_eviction,
)

NUM_LAYERS = 48
NUM_EXPERTS = 128
REFS_PER_LAYER = 25          # this study's measured mean (~24.5)
SCORE_CALLS_PER_PASS = 46    # measured live: loads_with_eviction/passes
WARMUP_PASSES = 300


def _load(spec: str):
    import importlib

    if ":" not in spec:
        return create_eviction(spec)
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)()


def _refs(rng, layer):
    return (layer * NUM_EXPERTS + rng.choice(
        NUM_EXPERTS, size=REFS_PER_LAYER, replace=False
    )).astype(np.int64)


def run_one(spec: str, capacity: int, passes: int, tick0: int = 0):
    rng = np.random.default_rng(0)
    pol = _load(spec)
    for hook, arg in (("bind_num_experts", NUM_EXPERTS), ("bind_capacity", capacity)):
        if hasattr(pol, hook):
            getattr(pol, hook)(arg)

    stateful = hasattr(type(pol), "on_reference") and (
        type(pol).on_reference.__qualname__.split(".")[0]
        not in ("VectorizedEvictionPolicy",)
    )

    tick = tick0
    # ---- warm up online state past the 128-pass ring window ----
    for p in range(WARMUP_PASSES):
        for ly in range(NUM_LAYERS):
            tick += 1
            ctx = EvictionContext(cur_layer_idx=ly, num_layers=NUM_LAYERS,
                                  tick=tick, max_freq=max(2, tick // 100))
            ids = _refs(rng, ly)
            pol.on_reference(ids, np.ones(ids.size, dtype=bool), ctx)

    # ---- realistic candidate list for score(), same as _pick_victims_fast ----
    cand = rng.choice(NUM_LAYERS * NUM_EXPERTS, size=capacity, replace=False)
    layer_idx = (cand // NUM_EXPERTS).astype(np.int64)
    keys = [(f"model.layers.{L}.mlp.experts", int(g))
            for L, g in zip(layer_idx, cand % NUM_EXPERTS)]
    f = VictimFeatures(
        layer_idx=layer_idx,
        last_used=rng.uniform(1, max(2, tick), size=capacity),
        freq=rng.integers(1, 50, size=capacity).astype(np.float64),
        episode_start=rng.uniform(1, max(2, tick), size=capacity),
        key_id=cand.astype(np.int64),
    )

    ref_ns, score_ns, pass_ns = [], [], []
    for p in range(passes):
        t_pass = time.perf_counter()
        for ly in range(NUM_LAYERS):
            tick += 1
            ctx = EvictionContext(cur_layer_idx=ly, num_layers=NUM_LAYERS,
                                  tick=tick, max_freq=max(2, tick // 100))
            ids = _refs(rng, ly)
            t = time.perf_counter()
            pol.on_reference(ids, np.ones(ids.size, dtype=bool), ctx)
            ref_ns.append((time.perf_counter() - t) * 1e9)
        ctx = EvictionContext(cur_layer_idx=NUM_LAYERS // 2, num_layers=NUM_LAYERS,
                              tick=tick, max_freq=max(2, tick // 100))
        for _ in range(SCORE_CALLS_PER_PASS):
            t = time.perf_counter()
            pol.score(keys, f, ctx)
            score_ns.append((time.perf_counter() - t) * 1e9)
        pass_ns.append((time.perf_counter() - t_pass) * 1e9)

    return {
        "stateful": stateful,
        "ref_us": float(np.median(ref_ns)) / 1e3,
        "score_us": float(np.median(score_ns)) / 1e3,
        "ref_total_ms": float(np.median(ref_ns)) * NUM_LAYERS / 1e6,
        "score_total_ms": float(np.median(score_ns)) * SCORE_CALLS_PER_PASS / 1e6,
        "pass_ms": float(np.median(pass_ns)) / 1e6,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capacity", type=int, default=1843)
    ap.add_argument("--passes", type=int, default=200)
    args = ap.parse_args()

    specs = [
        ("lru", "lru"),
        ("lfu", "lfu"),
        ("WindowRate (R1)", "policies_predictive:WindowRateEviction"),
        ("LearnedGap (R2)", "policies_learned:LearnedGapEviction"),
        ("FusedLive (R4)", "policies_fused:FusedLiveEviction"),
    ]
    if os.environ.get("VLLM_EXPERT_CACHE_ORACLE_TABLE"):
        specs.insert(2, ("OPT (Belady)", "opt"))

    print(f"capacity={args.capacity} passes={args.passes} "
          f"({NUM_LAYERS} on_reference + {SCORE_CALLS_PER_PASS} score per pass)\n")
    print("%-18s %11s %11s %13s %13s %12s" % (
        "policy", "on_ref us", "score us", "on_ref ms/pass", "score ms/pass",
        "TOTAL ms/pass"))
    print("-" * 84)
    for name, spec in specs:
        try:
            r = run_one(spec, args.capacity, args.passes)
        except Exception as e:  # noqa: BLE001
            print("%-18s SKIP (%s)" % (name, str(e)[:50]))
            continue
        print("%-18s %11.2f %11.2f %13.2f %13.2f %12.2f" % (
            name, r["ref_us"], r["score_us"], r["ref_total_ms"],
            r["score_total_ms"], r["pass_ms"]))
    print("\nCompare TOTAL ms/pass against the live-measured `moe_forward_ms` excess")
    print("over the lru/opt PCIe line (PROGRESS.md ROUND 4): WindowRate +25.5,")
    print("LearnedGap +26.6, FusedLive +33.9 ms/pass.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""agents_road_to_OPT ROUND 4 -- the REAL fast-path cost: full
`_pick_victims_fast`, not just `score()`.

Round 3's `bench_score_overhead.py` timed `score()` in isolation and round 4's
`bench_policy_full_pass.py` added the `on_reference`/`_refresh` hooks. Neither
explains the live `moe_forward_ms` excess (25-34 ms/pass over the PCIe line
fitted through the two hook-free built-ins). Both benchmarks miss the same
thing, because both call `score()` directly with a PRE-BUILT `VictimFeatures`.

The engine does not get it pre-built. `_GlobalExpertCache._pick_victims_fast`
(expert_cache.py) rebuilds it on EVERY eviction call, and each field a policy
declares in `features` costs its own `np.fromiter` over a Python generator
with a per-candidate dict lookup across the whole ~1.8k-candidate resident
set. Feature declarations are NOT equal across the policies compared live:

    BeladyEviction (opt)     {"layer_idx"}                        1 gather
    LRUEviction              {"last_used"}                        1 gather
    LFUEviction              {"freq"}                             1 gather
    WindowRate / LearnedGap /
    FusedLive                {"layer_idx","last_used","freq"}     3 gathers

So the custom policies pay 2 extra full-candidate-set Python gathers per
eviction call that the built-ins never pay -- a cost attributable purely to
the `features` declaration, invisible to any benchmark that skips the gather.

This script drives the REAL `_GlobalExpertCache._pick_victims_fast` against a
realistically-populated cache, so the number it reports is what the engine
actually spends: keys-list build + feature gathers + `score()` +
horizon split + selection.

Usage:
    python bench_pick_victims_full.py [--capacity 1843] [--reps 200]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/export2/obasit/ClusterMoE")
sys.path.insert(0, "/export2/obasit/ClusterMoE/vllm-MoE")

from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
    EvictionContext,
    _GlobalExpertCache,
    create_eviction,
)

NUM_LAYERS = 48
NUM_EXPERTS = 128
REFS_PER_LAYER = 25
WARMUP_PASSES = 300
EVICT_COUNT = 8  # typical per-load eviction batch


def _load(spec: str):
    import importlib

    if ":" not in spec:
        return create_eviction(spec)
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)()


def build_cache(policy, capacity: int):
    """A `_GlobalExpertCache` with `capacity` slots all occupied, layer map
    populated -- enough for `_pick_victims_fast` to run for real. Avoids
    `register_layer`/`build_pool` (which need real tensors); populates the
    same bookkeeping those would leave behind."""
    cache = _GlobalExpertCache(
        param_names=["w13_weight"],
        pool_experts=capacity,
        global_num_experts=NUM_EXPERTS,
        device=torch.device("cpu"),
        eviction=policy,
        per_expert_bytes=4,
    )
    cache._layer_idx_of = {f"model.layers.{i}.mlp.experts": i for i in range(NUM_LAYERS)}
    rng = np.random.default_rng(0)
    flat = rng.choice(NUM_LAYERS * NUM_EXPERTS, size=capacity, replace=False)
    for slot, kid in enumerate(flat):
        key = (f"model.layers.{kid // NUM_EXPERTS}.mlp.experts", int(kid % NUM_EXPERTS))
        cache.slot_to_key[slot] = key
        cache.key_to_slot[key] = slot
        cache._occupied_slots.add(slot)
        cache._free_slots_set.discard(slot)
        cache.freq[key] = int(rng.integers(1, 50))
        cache.last_used[key] = int(rng.integers(1, 10000))
        cache.slot_load_tick[slot] = int(rng.integers(1, 10000))
    cache._tick = 10000
    cache._max_freq = 50
    # Round 4b: slots were occupied by hand, not via `_copy_into`, so resync
    # the slot-indexed mirrors `_pick_victims_fast` reads.
    cache._rebuild_slot_arrays()
    return cache


def run_one(spec: str, capacity: int, reps: int):
    pol = _load(spec)
    for hook, arg in (("bind_num_experts", NUM_EXPERTS), ("bind_capacity", capacity)):
        if hasattr(pol, hook):
            getattr(pol, hook)(arg)

    rng = np.random.default_rng(1)
    tick = 0
    for _ in range(WARMUP_PASSES):
        for ly in range(NUM_LAYERS):
            tick += 1
            ctx = EvictionContext(cur_layer_idx=ly, num_layers=NUM_LAYERS,
                                  tick=tick, max_freq=max(2, tick // 100))
            ids = (ly * NUM_EXPERTS + rng.choice(
                NUM_EXPERTS, size=REFS_PER_LAYER, replace=False)).astype(np.int64)
            pol.on_reference(ids, np.ones(ids.size, dtype=bool), ctx)

    cache = build_cache(pol, capacity)
    ctx = EvictionContext(cur_layer_idx=17, num_layers=NUM_LAYERS,
                          tick=10000, max_freq=50)

    for _ in range(5):
        cache._pick_victims_fast(EVICT_COUNT, set(), ctx, pol)

    ns = []
    for _ in range(reps):
        t = time.perf_counter()
        out = cache._pick_victims_fast(EVICT_COUNT, set(), ctx, pol)
        ns.append((time.perf_counter() - t) * 1e9)
        assert out is not None and len(out) == EVICT_COUNT
    a = np.array(ns)
    return {
        "n_feats": len(pol.features),
        "feats": ",".join(sorted(pol.features)) or "(none)",
        "median_us": float(np.median(a)) / 1e3,
        "p90_us": float(np.percentile(a, 90)) / 1e3,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capacity", type=int, default=1843)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--calls-per-pass", type=float, default=46.0,
                     help="live-measured loads_with_eviction/passes")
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

    print(f"REAL _pick_victims_fast, capacity={args.capacity}, "
          f"{args.calls_per_pass:.0f} calls/pass (live-measured)\n")
    print("%-18s %3s %-34s %11s %11s %13s" % (
        "policy", "#f", "features gathered", "median us", "p90 us", "ms/pass"))
    print("-" * 100)
    base = None
    out = {}
    for name, spec in specs:
        try:
            r = run_one(spec, args.capacity, args.reps)
        except Exception as e:  # noqa: BLE001
            print("%-18s SKIP (%s)" % (name, str(e)[:60]))
            continue
        ms_pass = r["median_us"] * args.calls_per_pass / 1e3
        out[name] = ms_pass
        if base is None:
            base = ms_pass
        print("%-18s %3d %-34s %11.2f %11.2f %13.2f" % (
            name, r["n_feats"], r["feats"], r["median_us"], r["p90_us"], ms_pass))

    print("\n=== per-pass cost ABOVE the lru baseline (what the custom policy adds) ===")
    live_excess = {"WindowRate (R1)": 25.5, "LearnedGap (R2)": 26.6, "FusedLive (R4)": 33.9}
    for name, ms in out.items():
        extra = ms - out.get("lru", 0.0)
        le = live_excess.get(name)
        tail = ("   live excess=%5.1f ms/pass  -> explains %3.0f%%"
                % (le, 100.0 * extra / le)) if le else ""
        print("  %-18s +%6.2f ms/pass%s" % (name, extra, tail))


if __name__ == "__main__":
    main()

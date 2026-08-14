#!/usr/bin/env python
"""agents_road_to_OPT ROUND 3 -- fast-path overhead check.

Every policy in this study runs inside `score()`, called from
`_pick_victims_fast` on EVERY eviction event with `keys` = essentially all
currently-RESIDENT keys (`expert_cache.py:1270-1276`: occupied slots minus
the current step's pins) -- i.e. an O(capacity) candidate list, ~1843-3072
here, not a handful. At decode-only hit rates in the 0.68-0.90 range a large
fraction of the ~24.5 references/pass are misses needing this call, so
`score()` sits squarely on the hot path this study's own live GATE runs
measure TPOT/throughput against. This script times it directly instead of
inferring cost from an offline hit-rate number.

Methodology: warm each policy's online state with ~300 passes of synthetic
decode-shaped traffic (>128 passes so the ring-buffer policies are past
their own warm-up), then call `score()` repeatedly against a REALISTIC
resident-set candidate list (size = capacity, `VictimFeatures` populated the
same way `_pick_victims_fast` populates it) and report wall-clock ns/call
and ns/candidate (median, p90, p99 over many reps). `lru`/`lfu` (the
built-ins, O(1) arithmetic, no gather beyond what `VictimFeatures` already
does) are the near-zero-overhead reference point every custom policy here
is compared against.

Usage:
    python bench_score_overhead.py [--capacity 1843] [--reps 200]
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
    LFUEviction,
    LRUEviction,
    VictimFeatures,
    create_eviction,
)

NUM_LAYERS = 48
NUM_EXPERTS = 128
WARMUP_PASSES = 300
REFS_PER_LAYER = 25  # ~24.5, this study's measured mean


def _load(spec: str):
    import importlib

    if ":" not in spec:
        return create_eviction(spec)
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)()


def _warm_up(pol, rng: np.random.Generator) -> int:
    """Feed WARMUP_PASSES of synthetic decode traffic through on_reference,
    matching real per-layer-step call granularity. Returns the final tick."""
    if hasattr(pol, "bind_num_experts"):
        pol.bind_num_experts(NUM_EXPERTS)
    if hasattr(pol, "bind_capacity"):
        pol.bind_capacity(1843)
    tick = 0
    for _p in range(WARMUP_PASSES):
        for ly in range(NUM_LAYERS):
            gids = rng.choice(NUM_EXPERTS, size=REFS_PER_LAYER, replace=False)
            key_ids = ly * NUM_EXPERTS + gids
            tick += 1
            ctx = EvictionContext(cur_layer_idx=ly, num_layers=NUM_LAYERS,
                                   tick=tick, max_freq=WARMUP_PASSES)
            pol.on_reference(key_ids, np.ones(len(key_ids), dtype=bool), ctx)
    return tick


def _make_candidates(capacity: int, rng: np.random.Generator):
    """A realistic resident-set candidate list: `capacity` distinct
    (int, int) keys spread across all 48 layers, proportional to their real
    per-layer footprint share -- mirrors `VictimFeatures` population in
    `_pick_victims_fast` (freq/last_used/layer_idx gathered fresh)."""
    n_keys = NUM_LAYERS * NUM_EXPERTS
    key_ids = rng.choice(n_keys, size=capacity, replace=False)
    key_ids.sort()
    layer_idx = (key_ids // NUM_EXPERTS).astype(np.int64)
    gids = key_ids % NUM_EXPERTS
    keys = [(f"model.layers.{int(ly)}.mlp.experts", int(g)) for ly, g in zip(layer_idx, gids)]
    last_used = rng.integers(1, 12000, size=capacity).astype(np.float64)
    freq = rng.integers(1, 50, size=capacity).astype(np.float64)
    f = VictimFeatures(freq=freq, last_used=last_used, layer_idx=layer_idx,
                       key_id=key_ids.astype(np.int64))
    return keys, f


def bench_one(name: str, spec: str, env: dict[str, str], capacity: int, reps: int,
              seed: int = 0) -> dict:
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        rng = np.random.default_rng(seed)
        pol = _load(spec)
        tick = _warm_up(pol, rng)
        keys, f = _make_candidates(capacity, rng)
        ctx = EvictionContext(cur_layer_idx=NUM_LAYERS - 1, num_layers=NUM_LAYERS,
                               tick=tick, max_freq=WARMUP_PASSES)

        # one untimed call to pay for any first-call lazy compilation/alloc
        _ = pol.score(keys, f, ctx)

        times_ns = np.empty(reps, dtype=np.float64)
        for r in range(reps):
            t0 = time.perf_counter_ns()
            out = pol.score(keys, f, ctx)
            times_ns[r] = time.perf_counter_ns() - t0
        assert out.shape == (capacity,)

        return {
            "name": name,
            "median_ns": float(np.median(times_ns)),
            "p90_ns": float(np.percentile(times_ns, 90)),
            "p99_ns": float(np.percentile(times_ns, 99)),
            "ns_per_candidate": float(np.median(times_ns) / capacity),
        }
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capacity", type=int, default=1843)
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()

    LGP = "/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/learned_gap_table.npz"
    PRED = "/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/piece_ab/predictions.npz"
    HAWKEYE = f"/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/hawkeye/hawkeye_table_cap{args.capacity}.npz"

    configs = [
        ("lru (baseline)", "lru", {}),
        ("lfu (baseline)", "lfu", {}),
        ("WindowRateEviction (round 1, shipped)", "policies_predictive:WindowRateEviction",
         {"VLLM_RGP_WINDOW": "32", "VLLM_RGP_HORIZON_PASSES": "16", "VLLM_RGP_TIEBREAK": "lru"}),
        ("LearnedGapEviction (round 2)", "policies_learned:LearnedGapEviction",
         {"VLLM_LGP_TABLE": LGP, "VLLM_RGP_HORIZON_PASSES": "16", "VLLM_RGP_TIEBREAK": "lru"}),
        ("FusedContinuousEviction (round 3)", "policies_fused:FusedContinuousEviction",
         {"VLLM_FUSED_LGP_TABLE": LGP, "VLLM_FUSED_PRED": PRED, "VLLM_FUSED_DEMOTE": "0"}),
    ]
    if os.path.exists(HAWKEYE):
        configs.append((
            "HawkeyeEviction (round 3, rec-C)", "policies_hawkeye:HawkeyeEviction",
            {"VLLM_HK_TABLE": HAWKEYE},
        ))
    else:
        print(f"(skipping HawkeyeEviction -- {HAWKEYE} not built yet)")

    print(f"\ncapacity={args.capacity} candidates/call, {args.reps} reps, "
          f"warm-up={WARMUP_PASSES} passes\n")
    print(f"{'policy':<38} {'median us':>10} {'p90 us':>10} {'p99 us':>10} {'ns/cand':>10}")
    results = []
    for name, spec, env in configs:
        r = bench_one(name, spec, env, args.capacity, args.reps)
        results.append(r)
        print(f"{name:<38} {r['median_ns']/1e3:>10.1f} {r['p90_ns']/1e3:>10.1f} "
              f"{r['p99_ns']/1e3:>10.1f} {r['ns_per_candidate']:>10.1f}")

    base = next(r for r in results if r["name"].startswith("lru"))
    print(f"\noverhead vs lru baseline (median):")
    for r in results:
        mult = r["median_ns"] / base["median_ns"]
        print(f"  {r['name']:<38} {mult:>6.2f}x")


if __name__ == "__main__":
    main()

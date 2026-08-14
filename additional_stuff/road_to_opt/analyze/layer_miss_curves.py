#!/usr/bin/env python
"""agents_road_to_OPT/PLAN.md ROUND 2 Phase 8a -- GATE 8a, the kill gate for
per-layer utility partitioning.

Round 1's "Dropped" table killed `ProportionalQuotaEviction` because the
per-layer DEMAND ratio is only 1.12, so a demand-proportional quota is
nearly the uniform quota. That is not a refutation of UCP-style partitioning
(Qureshi & Patt, MICRO'06), which allocates by MARGINAL UTILITY -- the slope
of each layer's miss curve -- not by demand. A layer whose working set
already fits, or whose curve is flat because it is hopeless, should cede
slots regardless of how much it demands. Two layers can have identical
demand and completely different utility.

This script measures that directly, with no simulation:

1. Per-layer miss-ratio curves via LRU stack distance (Mattson). Each layer's
   key space is only `num_experts` wide, so exact stack distances come from a
   small recency list rather than the usual Fenwick-tree machinery.
2. The EXACT optimal partition by dynamic programming (min-plus convolution
   over layers), not UCP's greedy lookahead heuristic. Using the true optimum
   makes the kill gate as strong as possible: if even a perfect partition
   barely beats uniform, no online partitioning scheme can rescue it.
3. GATE 8a verdict: does the optimal partition move >= `--gate-realloc`
   (default 15%) of slots AND predict >= `--gate-miss` (default 1%) fewer
   total misses than uniform?

BATCHED-REFERENCE SEMANTICS: within one pass, a layer's `needed` experts are
required SIMULTANEOUSLY, so all of them are scored against the recency state
as it stood BEFORE the pass, and only then promoted. Scoring them
sequentially would fabricate intra-pass reuse that the hardware never sees.

MODEL CAVEAT (state it in any write-up): a per-layer stack-distance MRC
models each layer as owning a private cache of `c` slots for the whole run.
The real cache is global and a layer only executes once per pass. This is the
standard UCP modelling assumption and is what a quota policy would actually
enforce, but it is an approximation -- which is precisely why GATE 8a is a
GO/NO-GO diagnostic rather than a predicted hit rate.

Usage:
    python analyze/layer_miss_curves.py TRACE.jsonl --capacity 1843 \\
        [--num-layers 48] [--num-experts 128] [--top 10]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from build_affinity_table import _iter_decode_passes  # noqa: E402


def stack_distance_histogram(
    passes: list[np.ndarray], layer: int, num_experts: int
) -> tuple[np.ndarray, int, int]:
    """Returns (hist, n_cold, n_refs) where `hist[d]` counts references whose
    LRU stack distance was exactly `d` (0 = most-recently-used), `n_cold`
    counts first-ever references (infinite distance), and `n_refs` is the
    total. A reference with distance `d` HITS in a private cache of size `c`
    iff `d < c`.
    """
    recency: list[int] = []  # MRU first, length <= num_experts
    hist = np.zeros(num_experts + 1, dtype=np.int64)
    n_cold = 0
    n_refs = 0
    seen = np.zeros(num_experts, dtype=bool)

    for p in passes:
        needed = np.flatnonzero(p[layer])
        if needed.size == 0:
            continue
        # Score every key in this pass against the PRE-pass recency state.
        for e in needed:
            n_refs += 1
            if not seen[e]:
                n_cold += 1
                continue
            hist[recency.index(e)] += 1
        # Then promote them all to MRU (order within the batch is arbitrary
        # and does not affect any distance measured above).
        for e in needed:
            if seen[e]:
                recency.remove(e)
            else:
                seen[e] = True
            recency.insert(0, int(e))
    return hist, n_cold, n_refs


def misses_by_capacity(hist: np.ndarray, n_cold: int, num_experts: int) -> np.ndarray:
    """`out[c]` = absolute miss count for a private LRU cache of `c` slots,
    for c in 0..num_experts. Misses = cold misses + references whose stack
    distance was >= c."""
    # tail[c] = sum(hist[c:])
    tail = np.concatenate([np.cumsum(hist[::-1])[::-1], [0]])
    return (tail[: num_experts + 1] + n_cold).astype(np.float64)


def optimal_partition(miss_curves: np.ndarray, capacity: int) -> np.ndarray:
    """Exact min-total-miss allocation by DP (min-plus convolution).

    `miss_curves[l, a]` = misses of layer `l` given `a` slots. Returns the
    per-layer allocation summing to <= capacity. O(num_layers * capacity *
    num_experts), vectorized over capacity.
    """
    num_layers, n_alloc = miss_curves.shape
    max_a = n_alloc - 1
    INF = np.inf
    dp = np.full(capacity + 1, INF)
    dp[0] = 0.0
    choice = np.zeros((num_layers, capacity + 1), dtype=np.int16)

    for l in range(num_layers):
        new = np.full(capacity + 1, INF)
        best_a = np.zeros(capacity + 1, dtype=np.int16)
        for a in range(0, min(max_a, capacity) + 1):
            cand = np.full(capacity + 1, INF)
            cand[a:] = dp[: capacity + 1 - a] + miss_curves[l, a]
            better = cand < new
            new = np.where(better, cand, new)
            best_a = np.where(better, np.int16(a), best_a)
        dp = new
        choice[l] = best_a

    alloc = np.zeros(num_layers, dtype=np.int64)
    c = int(np.argmin(dp))  # allow leaving slots unused if that is optimal
    for l in range(num_layers - 1, -1, -1):
        a = int(choice[l, c])
        alloc[l] = a
        c -= a
    return alloc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--capacity", type=int, required=True)
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--gate-realloc", type=float, default=0.15)
    ap.add_argument("--gate-miss", type=float, default=0.01)
    args = ap.parse_args()

    print(f"loading decode passes from {args.trace} ...")
    passes = list(_iter_decode_passes(args.trace, args.num_layers, args.num_experts))
    print(f"loaded {len(passes)} decode passes")

    miss_curves = np.zeros((args.num_layers, args.num_experts + 1), dtype=np.float64)
    n_refs_per_layer = np.zeros(args.num_layers, dtype=np.int64)
    for l in range(args.num_layers):
        hist, n_cold, n_refs = stack_distance_histogram(passes, l, args.num_experts)
        miss_curves[l] = misses_by_capacity(hist, n_cold, args.num_experts)
        n_refs_per_layer[l] = n_refs
        if (l + 1) % 12 == 0:
            print(f"  stack distances: layer {l + 1}/{args.num_layers}")

    per_layer_uniform = args.capacity // args.num_layers
    uniform = np.full(args.num_layers, per_layer_uniform, dtype=np.int64)
    uniform[: args.capacity - per_layer_uniform * args.num_layers] += 1
    uniform_misses = miss_curves[np.arange(args.num_layers), uniform].sum()

    alloc = optimal_partition(miss_curves, args.capacity)
    opt_misses = miss_curves[np.arange(args.num_layers), alloc].sum()

    realloc = np.abs(alloc - uniform).sum() / 2.0
    realloc_frac = realloc / max(1, args.capacity)
    miss_red = (uniform_misses - opt_misses) / max(1.0, uniform_misses)

    # Marginal utility at the uniform operating point: how many misses does
    # one more slot save this layer? This is UCP's actual decision variable.
    mu = np.array(
        [
            miss_curves[l, min(uniform[l], args.num_experts)]
            - miss_curves[l, min(uniform[l] + 1, args.num_experts)]
            for l in range(args.num_layers)
        ]
    )

    print(f"\ncapacity={args.capacity}  uniform per-layer={per_layer_uniform}")
    print(f"total refs={n_refs_per_layer.sum()}")
    print(f"\nuniform-partition misses  = {uniform_misses:,.0f}")
    print(f"optimal-partition misses  = {opt_misses:,.0f}")
    print(f"miss reduction            = {100 * miss_red:.3f}%")
    print(f"slots reallocated         = {realloc:.0f} ({100 * realloc_frac:.2f}% of capacity)")

    print(f"\nmarginal utility at uniform allocation (misses saved by +1 slot):")
    print(f"  mean={mu.mean():.1f}  std={mu.std():.1f}  min={mu.min():.1f}  max={mu.max():.1f}"
          f"  max/min ratio={mu.max() / max(mu.min(), 1e-9):.2f}")

    order = np.argsort(-np.abs(alloc - uniform))[: args.top]
    print(f"\ntop {args.top} layers by |optimal - uniform| allocation:")
    print(f"{'layer':>6} {'uniform':>8} {'optimal':>8} {'delta':>7} {'marg.util':>10} {'refs':>9}")
    for l in order:
        print(f"{l:>6} {uniform[l]:>8} {alloc[l]:>8} {alloc[l] - uniform[l]:>+7} "
              f"{mu[l]:>10.1f} {n_refs_per_layer[l]:>9}")

    gate = (realloc_frac >= args.gate_realloc) and (miss_red >= args.gate_miss)
    print(f"\nGATE 8a (realloc >= {100 * args.gate_realloc:.0f}% AND miss reduction >= "
          f"{100 * args.gate_miss:.0f}%): {'PASS' if gate else 'FAIL'}")
    if not gate:
        print("  -> per-layer WS imbalance is NOT exploitable for ALLOCATION; "
              "Phase 8 stops here per PLAN.md's kill criterion.")

    np.savez(
        Path(args.trace).parent / f"layer_miss_curves_cap{args.capacity}.npz",
        miss_curves=miss_curves,
        uniform=uniform,
        optimal=alloc,
        marginal_utility=mu,
        n_refs_per_layer=n_refs_per_layer,
    )


if __name__ == "__main__":
    main()

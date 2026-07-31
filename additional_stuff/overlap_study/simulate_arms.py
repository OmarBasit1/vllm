#!/usr/bin/env python
"""Phase 3: replay an oracle-routing trace (Phase 1's
VLLM_EXPERT_CACHE_TRACE_ROUTING output, or `gen_synthetic_trace.py`'s
stand-in) through two arms and report per-step miss counts:

  Arm A -- prefetch-only (idealized): zero retention, M = |needed| every
           step, always.
  Arm B -- prefetch + cache, Bélády eviction, at each of `--capacities`
           (fractions of num_layers * num_experts global key-space): the
           true offline-optimal policy for an oracle predictor -- evicts
           whichever resident key's next use is farthest in the future (or
           never recurs). This is the upper bound on what ANY eviction
           policy (LRU/LFU/MRU/etc.) can achieve on this trace, so if the
           cache doesn't clear the overlap bar even under Bélády, no
           realizable policy will either.

Keys are (layer_idx, gid) pairs, matching `_GlobalExpertCache`'s actual
pooling granularity (an expert's weights are layer-specific; gid alone is
not a unique key).

Output: CSV with one row per (regime label from filename, n, arm, capacity),
average miss count and hit rate over all steps EXCLUDING the first full pass
per `n` (compulsory-miss cold start; steady-state is what a long-running
server experiences almost all the time).
"""

import argparse
import bisect
import csv
import json
from collections import defaultdict


def load_trace(path: str) -> dict[int, list[dict]]:
    by_n: dict[int, list[dict]] = defaultdict(list)
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            by_n[rec["n"]].append(rec)
    return by_n


def simulate_belady(steps: list[frozenset], capacity: int) -> list[int]:
    """Returns per-step miss count under offline-optimal (Bélády) eviction."""
    next_use: dict[object, list[int]] = defaultdict(list)
    for t, keys in enumerate(steps):
        for k in keys:
            next_use[k].append(t)

    def next_occurrence(key, t: int) -> int:
        times = next_use[key]
        i = bisect.bisect_right(times, t)
        return times[i] if i < len(times) else float("inf")

    resident: set = set()
    misses = []
    for t, needed in enumerate(steps):
        miss_keys = needed - resident
        misses.append(len(miss_keys))
        free = capacity - len(resident)
        need_evict = max(0, len(miss_keys) - free)
        if need_evict:
            candidates = list(resident - needed)
            candidates.sort(key=lambda k: next_occurrence(k, t), reverse=True)
            for victim in candidates[:need_evict]:
                resident.discard(victim)
        resident |= miss_keys
    return misses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument(
        "--capacities",
        type=str,
        default="0.05,0.10,0.25,0.50,0.80",
        help="fractions of num_layers*num_experts global key-space",
    )
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--out", default="sim_arms.csv")
    args = ap.parse_args()

    global_keys = args.num_layers * args.num_experts
    capacities = [float(x) for x in args.capacities.split(",")]

    by_n = load_trace(args.trace)
    rows = []
    for n, records in sorted(by_n.items()):
        steps = [
            frozenset((r["layer_idx"], g) for g in r["needed"]) for r in records
        ]
        num_layers_seen = args.num_layers
        warmup_steps = num_layers_seen  # skip first full pass (cold start)
        eval_steps = steps[warmup_steps:] if len(steps) > warmup_steps else steps

        # Arm A: prefetch-only, stateless.
        a_misses = [len(s) for s in eval_steps]
        a_avg = sum(a_misses) / len(a_misses)
        a_needed_avg = sum(len(s) for s in eval_steps) / len(eval_steps)
        rows.append(
            {
                "n": n,
                "arm": "prefetch_only",
                "capacity_frac": "",
                "capacity_keys": "",
                "avg_needed": a_needed_avg,
                "avg_misses": a_avg,
                "hit_rate": 0.0,
            }
        )

        for frac in capacities:
            cap = max(1, int(round(frac * global_keys)))
            all_misses = simulate_belady(steps, cap)
            eval_misses = all_misses[warmup_steps:] if len(steps) > warmup_steps else all_misses
            b_avg = sum(eval_misses) / len(eval_misses)
            needed_avg = sum(len(s) for s in eval_steps) / len(eval_steps)
            hit_rate = 1.0 - (b_avg / needed_avg if needed_avg else 0.0)
            rows.append(
                {
                    "n": n,
                    "arm": "cache_belady",
                    "capacity_frac": frac,
                    "capacity_keys": cap,
                    "avg_needed": needed_avg,
                    "avg_misses": b_avg,
                    "hit_rate": hit_rate,
                }
            )
        print(
            f"n={n}: needed/step={a_needed_avg:.1f}  "
            f"prefetch_only_misses={a_avg:.1f}  "
            + "  ".join(
                f"cap={f:.0%} hit_rate={r['hit_rate']:.3f}"
                for f, r in zip(capacities, rows[-len(capacities):])
            )
        )

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Phase 1 (stand-in): generate a synthetic oracle-routing trace by sampling
i.i.d. uniform top-k routing per token, absent a real captured serving trace.

IMPORTANT CAVEAT: real MoE routing has skew and temporal locality (popular
experts recur across tokens/steps) that i.i.d. uniform sampling has none of.
This makes the Bélády-cache arm in `simulate_arms.py` a CONSERVATIVE
(worst-case-for-the-cache) estimate when fed this trace -- a real trace
(captured via VLLM_EXPERT_CACHE_TRACE_ROUTING=1 on a live `vllm serve` run,
see the offloader's `_trace_routing` flag) would very likely show the cache
performing at least this well, plausibly better. Treat results from this
trace as a lower bound on cache benefit, not the final answer.

Output: JSONL, one record per (pass, layer_idx): {"n": N, "pass": p,
"layer_idx": l, "needed": [gid, ...]} in strict trace order.
"""

import argparse
import json
import random


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-grid", type=str, required=True)
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument(
        "--passes-per-n",
        type=int,
        default=50,
        help="consecutive full forward passes per N, to give a cache "
        "something to hold across steps",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="synthetic_trace.jsonl")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    n_grid = [int(x) for x in args.n_grid.split(",")]

    with open(args.out, "w") as f:
        for n in n_grid:
            for p in range(args.passes_per_n):
                for layer_idx in range(args.num_layers):
                    needed: set[int] = set()
                    for _ in range(n):
                        needed.update(
                            rng.sample(range(args.num_experts), args.top_k)
                        )
                    f.write(
                        json.dumps(
                            {
                                "n": n,
                                "pass": p,
                                "layer_idx": layer_idx,
                                "needed": sorted(needed),
                            }
                        )
                        + "\n"
                    )
    print(f"Wrote synthetic trace to {args.out}")


if __name__ == "__main__":
    main()

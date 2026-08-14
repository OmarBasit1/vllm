#!/usr/bin/env python
"""agents_road_to_OPT ROUND 3, idea #8 -- CHECK THE THEORY before building
anything: does an expert ranked 9-32 in the router's OWN top-32 this pass
(the "near miss" band, below the top-8 that actually gets computed) carry
USABLE signal about whether it will be NEEDED (top-8 again) at the SAME
layer next pass -- above the random baseline?

`predictions.npz`'s `behind[p, L]` is exactly this: layer L's own router
top-32 at pass p, rank-ordered (`torch.topk`'s descending-value order,
confirmed in `build_piece_ab_trace.py`). Ground truth is `trace.jsonl`'s
own `needed` field at pass p+1, layer L (the ACTUAL top-8 union across the
4 co-scheduled tokens). No new capture -- both already exist on disk from
the Piece A/B capture.

If recall-by-rank decays to baseline by rank ~12, the "rank 9-12 near-miss"
theory is false and idea #8 should NOT be built as scoped. If it stays well
above baseline out past rank 20+, there's real free signal sitting in
scores the engine already discards below the top-8.

Usage:
    python analyze/router_nearmiss_check.py
"""

import json
import sys
from pathlib import Path

import numpy as np

PAB = "/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/piece_ab"
NUM_LAYERS = 48
NUM_EXPERTS = 128


def load_needed(trace_path: str) -> np.ndarray:
    """(P, L, num_experts) bool: was expert e actually needed at pass p,
    layer L (the union top-8 across the 4 co-scheduled tokens)."""
    rows = []
    cur = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
    prev_layer = -1
    seen_any = False
    with open(trace_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") != "step" or "needed" not in rec:
                continue
            L = rec["layer_idx"]
            if L <= prev_layer and seen_any:
                rows.append(cur.copy())
                cur = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
            prev_layer = L
            seen_any = True
            if L < NUM_LAYERS:
                idx = np.fromiter(rec["needed"], dtype=np.int64, count=len(rec["needed"]))
                cur[L, idx] = True
    if seen_any:
        rows.append(cur)  # keep the final pass too (unlike _iter_decode_passes -- we align by index below)
    return np.stack(rows)


def main() -> None:
    d = np.load(f"{PAB}/predictions.npz")
    behind = d["behind"].astype(np.int64)  # (P, L, 32), rank-ordered
    P, L, K = behind.shape
    print(f"predictions: {P} passes x {L} layers x top-{K}")

    needed = load_needed(f"{PAB}/trace.jsonl")  # (P', L, num_experts)
    n_pass = min(P, needed.shape[0] - 1)  # need pass p+1 to exist
    print(f"needed (ground truth): {needed.shape[0]} passes; using {n_pass} aligned pairs")

    base_rate = needed[1 : n_pass + 1].mean(axis=(0, 2)).mean()  # avg fraction of experts needed per layer
    # more precise base rate: mean number needed per layer / num_experts
    n_needed_per_layer = needed[1 : n_pass + 1].sum(axis=2).mean()
    base_rate = n_needed_per_layer / NUM_EXPERTS
    print(f"\nbase rate (P(expert e needed at layer L, pass p+1), unconditional): {base_rate:.4f}")
    print(f"  (~{n_needed_per_layer:.1f} of {NUM_EXPERTS} experts needed per layer-step on average)\n")

    hits = np.zeros(K, dtype=np.int64)
    tot = np.zeros(K, dtype=np.int64)
    for p in range(n_pass):
        gt = needed[p + 1]  # (L, num_experts) bool -- ground truth for NEXT pass
        for ly in range(L):
            ranked = behind[p, ly]  # (K,) gids, rank 0 = highest score
            hit = gt[ly, ranked]  # (K,) bool
            hits += hit
            tot += 1

    recall_by_rank = hits / np.maximum(tot, 1)
    lift_by_rank = recall_by_rank / base_rate

    print(f"{'rank (0-indexed)':>18} {'P(hit)':>10} {'lift vs base':>14}")
    for r in range(K):
        marker = ""
        if r == 7:
            marker = "  <- rank 8 (top-8 boundary, what the engine actually computes)"
        elif 8 <= r <= 11:
            marker = "  <- 'near miss' band (idea #8's theory)"
        print(f"{r:>18} {recall_by_rank[r]:>10.4f} {lift_by_rank[r]:>13.2f}x{marker}")

    print(f"\nmean recall ranks 0-7   (top-8):   {recall_by_rank[:8].mean():.4f} "
          f"({lift_by_rank[:8].mean():.2f}x base)")
    print(f"mean recall ranks 8-11  (near-miss): {recall_by_rank[8:12].mean():.4f} "
          f"({lift_by_rank[8:12].mean():.2f}x base)")
    print(f"mean recall ranks 12-31 (far tail): {recall_by_rank[12:].mean():.4f} "
          f"({lift_by_rank[12:].mean():.2f}x base)")

    verdict_lift = lift_by_rank[8:12].mean()
    print(f"\nVERDICT: near-miss band lift = {verdict_lift:.2f}x base rate.")
    if verdict_lift >= 1.5:
        print("Real signal above baseline -- idea #8 (continuous router soft-mass) is worth building.")
    else:
        print("Close to baseline -- idea #8 as scoped (near-miss band specifically) is NOT worth "
              "building; any residual signal likely already captured by round 2/3's rate-based tables.")


if __name__ == "__main__":
    main()

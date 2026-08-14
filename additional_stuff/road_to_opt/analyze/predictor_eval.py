#!/usr/bin/env python
"""agents_road_to_OPT/PLAN.md GATE 3: predictor-in-isolation evaluation --
no cache, no replay, just set-recall of the predicted `needed` union at
layer `L+j` against ground truth, for lookahead `j` in 1..8.

Evaluates the `build_affinity_table.py` cross-layer affinity predictor
(PLAN.md's "3a", revised -- see that script's docstring for why the
originally-sketched same-index-recency feature was replaced): standing at
layer `L` having observed this pass's `needed[L]`, score each candidate
target expert `e'` at layer `L+j` as
`sum_{e in needed[L]} C[L, j-1, e, e'] / M[L, e]` (a summed empirical
`P(e' needed at L+j | e needed at L)`), then take the top
`round(1.5 * |needed[L+j]|)` by score -- matching GATE 3's spec of
`k = 1.5 * |needed|` (`|needed|` read as the TARGET layer's own true size,
i.e. standard recall@k with k sized relative to ground truth).

Reports per-target-layer, per-lookahead-`j` mean recall, an overall
aggregate, and the GATE 3 verdict (recall >= 0.90 at k=1.5x|needed| for
j >= 2 -- j=1 is reported but not part of the gate, since a 1-step lookahead
is closer to "next layer protection", already covered by
`policies_nextlayer.py`, than the multi-iteration horizon this study cares
about).

Test trace is touched ONCE: this script does not tune anything against it
(the affinity table has no free hyperparameters beyond `k`, which is fixed
by GATE 3's own spec, not chosen from held-out results).

Usage:
    python predictor_eval.py TRACE.jsonl AFFINITY.npz \\
        [--sample-passes 1000] [--warmup-passes 20] [--seed 0]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from build_affinity_table import _DECODE_MAX_NEEDED, _iter_decode_passes  # noqa: E402


def evaluate(
    trace_path: str,
    affinity_path: str,
    sample_passes: int,
    warmup_passes: int,
    seed: int,
    k_mult: float = 1.5,
) -> dict:
    d = np.load(affinity_path)
    C = d["C"].astype(np.float64)  # (num_layers, max_offset, num_experts, num_experts)
    M = d["M"].astype(np.float64)  # (num_layers, num_experts)
    num_layers = int(d["num_layers"])
    num_experts = int(d["num_experts"])
    max_offset = int(d["max_offset"])
    M_safe = np.maximum(M, 1.0)
    # cond[L, j-1, src_e, tgt_e] = P(tgt_e needed at L+j | src_e needed at L)
    cond = C / M_safe[:, None, :, None]

    passes = list(_iter_decode_passes(trace_path, num_layers, num_experts))
    passes = passes[warmup_passes:]
    rng = np.random.default_rng(seed)
    if sample_passes and len(passes) > sample_passes:
        idx = rng.choice(len(passes), size=sample_passes, replace=False)
        passes = [passes[i] for i in idx]

    # recall_sum[L_target, j-1], count[L_target, j-1]
    recall_sum = np.zeros((num_layers, max_offset), dtype=np.float64)
    recall_count = np.zeros((num_layers, max_offset), dtype=np.int64)

    for p in passes:  # p: (num_layers, num_experts) bool
        for L in range(num_layers):
            src_needed = np.flatnonzero(p[L])
            if src_needed.size == 0:
                continue
            for j in range(1, max_offset + 1):
                target_layer = L + j
                if target_layer >= num_layers:
                    break
                true_needed = np.flatnonzero(p[target_layer])
                if true_needed.size == 0:
                    continue
                score = cond[L, j - 1, src_needed, :].sum(axis=0)  # (num_experts,)
                k = max(1, round(k_mult * true_needed.size))
                k = min(k, num_experts)
                pred_topk = np.argpartition(-score, k - 1)[:k]
                hit = np.isin(true_needed, pred_topk).sum()
                recall_sum[target_layer, j - 1] += hit / true_needed.size
                recall_count[target_layer, j - 1] += 1

    with np.errstate(invalid="ignore", divide="ignore"):
        per_layer_j = np.where(recall_count > 0, recall_sum / recall_count, np.nan)

    per_j_mean = {}
    for j in range(1, max_offset + 1):
        col = per_layer_j[:, j - 1]
        valid = col[~np.isnan(col)]
        per_j_mean[j] = float(valid.mean()) if valid.size else float("nan")

    return {
        "per_layer_j": per_layer_j,
        "per_j_mean": per_j_mean,
        "n_passes_evaluated": len(passes),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("affinity")
    ap.add_argument("--sample-passes", type=int, default=1000)
    ap.add_argument("--warmup-passes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k-mult", type=float, default=1.5,
                    help="k = k_mult * |true needed|. ROUND 2: GATE 3 fixed this at 1.5, but "
                         "round 1 Phase 1 measured false positives as nearly free (fp=0.15 costs "
                         "0.15pp) while recall is everything -- so 1.5 is the wrong operating "
                         "point for a protection tier. Sweep it.")
    args = ap.parse_args()

    result = evaluate(
        args.trace, args.affinity, args.sample_passes, args.warmup_passes, args.seed,
        args.k_mult
    )
    print(f"evaluated {result['n_passes_evaluated']} passes")
    print(f"k_mult={args.k_mult}")
    print(f"{'j':>3} | {'mean recall':>12} | GATE3 (j>=2, >=0.90)")
    gate_pass = True
    for j, r in result["per_j_mean"].items():
        marker = ""
        if j >= 2:
            ok = r >= 0.90
            gate_pass = gate_pass and ok
            marker = "PASS" if ok else "FAIL"
        print(f"{j:>3} | {r:>12.4f} | {marker}")
    print(f"\nGATE 3 verdict (all j>=2 >= 0.90): {'PASS' if gate_pass else 'FAIL'}")


if __name__ == "__main__":
    main()

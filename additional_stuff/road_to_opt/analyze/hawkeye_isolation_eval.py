#!/usr/bin/env python
"""agents_road_to_OPT ROUND 3, Recommendation C -- GATE-7-style isolation
check, BEFORE trusting any offline sweep: does `HawkeyeEviction`'s
capacity-aware `P(hit)` rank candidates better than `LearnedGapEviction`'s
capacity-blind `D` at predicting the SAME ground truth (real OPT-hit,
`build_hawkeye_table.simulate_capacity`) -- on the DEV split, never the
test trace, exactly GATE 7's own discipline
(`exp53/cap1843/cap30_B_batch{2,8}`, same traces LGP was dev-evaluated on).

Metric: AUC of each candidate ranking (`P(hit)` for Hawkeye, `-D` for LGP,
since smaller `D` should mean "hits sooner") against the real binary
OPT-hit label, at the SAME capacity the Hawkeye table was fit for (1843).

Usage:
    python analyze/hawkeye_isolation_eval.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, "/export2/obasit/ClusterMoE")
sys.path.insert(0, "/export2/obasit/ClusterMoE/vllm-MoE")

from build_hawkeye_table import simulate_capacity  # noqa: E402

DEV_TRACES = [
    "/export3/obasit/ClusterMoE/experiments/exp53_capacity_batch_sweep/cap1843/cap30_B_batch2",
    "/export3/obasit/ClusterMoE/experiments/exp53_capacity_batch_sweep/cap1843/cap30_B_batch8",
]
CAPACITY = 1843
HAWKEYE_TABLE = f"/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/hawkeye/hawkeye_table_cap{CAPACITY}.npz"
LGP_TABLE = "/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/learned_gap_table.npz"


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney U / rank-sum AUC, no sklearn (not installed in this
    env, per this study's standing constraint)."""
    order = np.argsort(scores, kind="stable")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    sorted_scores = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            avg = ranks[order[i:j]].mean()
            ranks[order[i:j]] = avg
        i = j
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    sum_ranks_pos = ranks[pos].sum()
    u = sum_ranks_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def main() -> None:
    p_hit = np.load(HAWKEYE_TABLE)["p_hit"].astype(np.float64)
    median_gap = np.load(LGP_TABLE)["median_gap"].astype(np.float64)

    all_cells, all_labels = [], []
    for d in DEV_TRACES:
        print(f"simulating {d} ...")
        _, _, n_rows, cells, labels = simulate_capacity(
            f"{d}/trace.jsonl", f"{d}/oracle_table.npz", CAPACITY,
            num_layers=48, num_experts=128, sample_stride=4, return_rows=True,
        )
        print(f"  +{n_rows:,} rows")
        all_cells.append(cells)
        all_labels.append(labels)
    cells = np.concatenate(all_cells)
    labels = np.concatenate(all_labels)
    print(f"\ntotal dev rows: {len(cells):,}, true hit rate (this population): "
          f"{labels.mean():.4f}")

    hk_score = p_hit[cells]
    D = median_gap[cells]
    lgp_score = np.where(np.isfinite(D), -D, -1.0e9)  # smaller D -> higher score

    auc_hk = auc(hk_score, labels)
    auc_lgp = auc(lgp_score, labels)
    print(f"\nAUC (predict real OPT-hit@cap{CAPACITY}, same dev rows, same 4 features):")
    print(f"  HawkeyeEviction  P(hit)  AUC = {auc_hk:.4f}")
    print(f"  LearnedGapEviction  -D   AUC = {auc_lgp:.4f}")
    print(f"  delta = {auc_hk - auc_lgp:+.4f}")

    if auc_hk > auc_lgp:
        print("\nGATE (isolation): Hawkeye's capacity-aware label ranks better -- PROCEED to policy sweep.")
    else:
        print("\nGATE (isolation): Hawkeye's capacity-aware label does NOT rank better -- "
              "recommend NOT building further on this without revisiting the approach.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""agents_road_to_OPT: direct correlation study between TRAILING-window
reuse rate (what `WindowRateEviction` actually observes, causal) and
NEXT-window reuse rate (what `oracle_local`/`OracleLocalRateEviction`
cheats by reading, non-causal) -- the question is whether recent past
locality is actually predictive of near-future locality, or whether
`WindowRateEviction`'s win over LRU/LFU (Phase 2, GATE 2) could instead be
explained by something else.

For every key `(layer, expert)` and every decode-pass index `t` with a full
window on both sides, computes:
  past_count[t, key]   = # of the W passes in [t-W, t)   that reference key
  future_count[t, key] = # of the W passes in [t, t+W)   that reference key
via a padded-cumsum trick (no explicit windowing loop). Reports, per window
size W:
  - Pearson r (all (t,key) pairs -- includes trivial "both zero" agreement,
    which is itself part of the locality story: a key cold in the recent
    past really is usually cold in the near future too)
  - Pearson r restricted to pairs where past_count>0 OR future_count>0
    (removes the trivial double-zero mass, tests the graded relationship)
  - mean future_count by past_count decile (monotonicity check, printed as
    a table -- the most intuitive confirmation)

Trace is this study's single canonical trace (byte-identical `needed`
sequence across all 3 capacities per PLAN.md's Assets section), so this
analysis is capacity-invariant -- it characterizes the WORKLOAD, not any
particular cache policy.

Usage:
    python analyze/past_future_correlation.py TRACE.jsonl \\
        [--windows 4,8,16,32,64] [--warmup-passes 20]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from build_affinity_table import _iter_decode_passes  # noqa: E402


def _load_matrix(trace_path: str, num_layers: int, num_experts: int) -> np.ndarray:
    """Returns (T, num_layers*num_experts) bool, one row per decode pass."""
    rows = [p.reshape(-1) for p in _iter_decode_passes(trace_path, num_layers, num_experts)]
    return np.stack(rows)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum()) * np.sqrt((b * b).sum())
    if denom == 0:
        return float("nan")
    return float((a * b).sum() / denom)


def analyze(matrix: np.ndarray, W: int, warmup: int) -> dict:
    T, K = matrix.shape
    M = matrix.astype(np.float32)
    cs = np.concatenate([np.zeros((1, K), dtype=np.float64), np.cumsum(M, axis=0, dtype=np.float64)])
    # cs[i] = sum of rows [0, i)
    lo = max(warmup, W)
    hi = T - W
    if hi <= lo:
        raise ValueError(f"trace too short for W={W} (T={T})")
    t_idx = np.arange(lo, hi)
    past = cs[t_idx] - cs[t_idx - W]        # rows [t-W, t)
    future = cs[t_idx + W] - cs[t_idx]      # rows [t, t+W)

    past_flat = past.reshape(-1)
    future_flat = future.reshape(-1)

    r_all = _pearson(past_flat, future_flat)
    nonzero_mask = (past_flat > 0) | (future_flat > 0)
    r_nonzero = _pearson(past_flat[nonzero_mask], future_flat[nonzero_mask])

    # decile table on past_count where past_count > 0 (deciles of a mostly-
    # small-integer count are coarse; use unique-value bins instead)
    pv = past_flat[past_flat >= 0]
    uniq_vals = np.unique(pv[: min(pv.size, 2_000_000)])
    if uniq_vals.size > 12:
        edges = np.quantile(pv, np.linspace(0, 1, 11))
        edges = np.unique(edges)
    else:
        edges = np.concatenate([uniq_vals, [uniq_vals[-1] + 1]])
    bin_idx = np.clip(np.searchsorted(edges, past_flat, side="right") - 1, 0, len(edges) - 2)
    bin_table = []
    for b in range(len(edges) - 1):
        sel = bin_idx == b
        n = int(sel.sum())
        if n == 0:
            continue
        bin_table.append(
            (float(edges[b]), float(edges[b + 1]), n, float(future_flat[sel].mean()))
        )

    return {
        "W": W,
        "n_pairs": int(past_flat.size),
        "frac_past_zero": float((past_flat == 0).mean()),
        "r_all": r_all,
        "r_nonzero_either": r_nonzero,
        "n_nonzero_either": int(nonzero_mask.sum()),
        "bin_table": bin_table,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--windows", default="4,8,16,32,64")
    ap.add_argument("--warmup-passes", type=int, default=20)
    args = ap.parse_args()

    windows = [int(w) for w in args.windows.split(",")]
    print(f"loading decode passes from {args.trace} ...")
    matrix = _load_matrix(args.trace, args.num_layers, args.num_experts)
    print(f"loaded {matrix.shape[0]} decode passes x {matrix.shape[1]} keys "
          f"({args.num_layers}x{args.num_experts})")

    print(f"\n{'W':>4} | {'r (all pairs)':>14} | {'r (nonzero either)':>19} | {'frac past=0':>11} | n_pairs")
    results = []
    for W in windows:
        res = analyze(matrix, W, args.warmup_passes)
        results.append(res)
        print(f"{W:>4} | {res['r_all']:>14.4f} | {res['r_nonzero_either']:>19.4f} | "
              f"{res['frac_past_zero']:>11.4f} | {res['n_pairs']}")

    # Print the monotonicity table for the study's deployed W=32 (or the
    # closest swept value) as the most intuitive confirmation.
    target_w = min(windows, key=lambda w: abs(w - 32))
    res = next(r for r in results if r["W"] == target_w)
    print(f"\nmean future_count(W={target_w}) by past_count(W={target_w}) bucket "
          f"(monotonic increase = direct confirmation of correlation):")
    print(f"{'past_count range':>20} | {'n':>10} | {'mean future_count':>18}")
    for lo, hi, n, mean_fut in res["bin_table"]:
        print(f"[{lo:>7.1f}, {hi:>7.1f}) | {n:>10} | {mean_fut:>18.4f}")


if __name__ == "__main__":
    main()

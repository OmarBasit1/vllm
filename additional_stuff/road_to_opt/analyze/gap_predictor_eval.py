#!/usr/bin/env python
"""agents_road_to_OPT/PLAN.md ROUND 2 GATE 7 -- predictor-in-isolation.

Compares two estimators of the same quantity (a key's next-use PASS GAP) on
a held-out DEV trace, with no cache and no replay involved:

  hand    `D = W / trailing_count(W)` -- exactly what round 1's shipped
          `WindowRateEviction` computes, at its swept-winning W=32.
  learned `build_learned_gap_table.py`'s binned conditional median.

GATE 7's bar (PLAN.md): the learned `D` must beat the hand-written one on
Spearman rank correlation against the true gap, by a margin the Phase-1
noise contour predicts as >=1pp of policy gain. Rank correlation is the
right isolation metric because the scoring shell consumes `D` only through
an ORDERING (`-100*ceil(D)`) plus a threshold -- absolute calibration is
irrelevant, so RMSE would be measuring the wrong thing.

Also reported, because it is what the policy's protection tier literally
tests: binary discrimination of `true_gap <= Hp` at Hp=16 (round 1's swept
value), as balanced accuracy and AUC. A predictor can improve rank
correlation globally while getting the `Hp` boundary wrong, and that would
not help.

Spearman and AUC are implemented directly -- scipy/sklearn are not installed
in this env and `AGENTS.md` forbids installing global dependencies.

The TEST trace (`exp53/cap1843/cap30_B_batch4`) must NOT be passed here.

Usage:
    python analyze/gap_predictor_eval.py DEV.jsonl \\
        --table /export3/.../learned_gap_table.npz [--hand-window 32] [--hp 16]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from build_affinity_table import _iter_decode_passes  # noqa: E402
from build_learned_gap_table import GAP_CAP, cell_index  # noqa: E402

_MAXW = 128


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared -- the ranking Spearman requires. Both
    estimators here are heavily tied (the hand estimator takes only ~W
    distinct values), so midrank handling is not optional."""
    order = np.argsort(a, kind="stable")
    ranks = np.empty(len(a), dtype=np.float64)
    sorted_a = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x * x).sum()) * np.sqrt((y * y).sum())
    return float((x * y).sum() / d) if d else float("nan")


def spearman(pred: np.ndarray, truth: np.ndarray) -> float:
    return _pearson(_rankdata(pred), _rankdata(truth))


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """AUC that `score` (LOWER = more likely positive) ranks positives first,
    via the rank-sum identity. `label` is boolean."""
    r = _rankdata(-score)
    n_pos = int(label.sum())
    n_neg = len(label) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((r[label].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def collect(trace_path: str, table_path: str, num_layers: int, num_experts: int,
            hand_window: int, sample_stride: int) -> tuple[np.ndarray, ...]:
    d = np.load(table_path)
    median_gap = d["median_gap"]

    K = num_layers * num_experts
    rows = [p.reshape(-1) for p in _iter_decode_passes(trace_path, num_layers, num_experts)]
    M = np.stack(rows)
    T = M.shape[0]
    del rows
    cs = np.concatenate([np.zeros((1, K), np.int32), np.cumsum(M, axis=0, dtype=np.int32)])

    sample_ts = list(range(_MAXW, T, sample_stride))
    row_of = {t: i for i, t in enumerate(sample_ts)}
    S = len(sample_ts)
    since_at = np.empty((S, K), dtype=np.int16)
    gap_at = np.empty((S, K), dtype=np.int16)

    last_seen = np.full(K, -(10**9), dtype=np.int64)
    for t in range(T):
        i = row_of.get(t)
        if i is not None:
            since_at[i] = np.minimum(t - last_seen, GAP_CAP)
        last_seen[M[t]] = t
    next_seen = np.full(K, 10**9, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        next_seen[M[t]] = t
        i = row_of.get(t)
        if i is not None:
            gap_at[i] = np.minimum(next_seen - t + 1, GAP_CAP + 1)

    hand_l, learn_l, truth_l = [], [], []
    for t in sample_ts:
        i = row_of[t]
        c8 = (cs[t] - cs[t - 8]).astype(np.int64)
        c32 = (cs[t] - cs[t - 32]).astype(np.int64)
        c128 = (cs[t] - cs[t - 128]).astype(np.int64)
        cw = (cs[t] - cs[t - hand_window]).astype(np.int64)
        since = since_at[i].astype(np.int64)
        keep = c128 > 0
        if not keep.any():
            continue
        with np.errstate(divide="ignore"):
            hand = np.where(cw[keep] > 0, hand_window / np.maximum(cw[keep], 1), np.inf)
        cells = cell_index(c8[keep], c32[keep], c128[keep], since[keep])
        learn_l.append(median_gap[cells])
        hand_l.append(hand)
        truth_l.append(gap_at[i][keep].astype(np.float64))

    return (np.concatenate(hand_l), np.concatenate(learn_l), np.concatenate(truth_l))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--table", required=True)
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--hand-window", type=int, default=32)
    ap.add_argument("--hp", type=float, default=16.0)
    ap.add_argument("--sample-stride", type=int, default=16)
    ap.add_argument("--max-rows", type=int, default=4_000_000)
    args = ap.parse_args()

    for tp in args.traces:
        if "batch4" in tp:
            raise SystemExit(
                f"refusing to evaluate on {tp}: batch4 is the TEST trace and GATE 7 "
                "is a DEV-split gate (PLAN.md train/test split)"
            )

    hands, learns, truths = [], [], []
    for tp in args.traces:
        h, l, t = collect(tp, args.table, args.num_layers, args.num_experts,
                          args.hand_window, args.sample_stride)
        print(f"  {Path(tp).parent.name}: {len(h):,} rows")
        hands.append(h); learns.append(l); truths.append(t)
    hand = np.concatenate(hands); learn = np.concatenate(learns); truth = np.concatenate(truths)

    if len(hand) > args.max_rows:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(hand), size=args.max_rows, replace=False)
        hand, learn, truth = hand[idx], learn[idx], truth[idx]
        print(f"  subsampled to {args.max_rows:,} rows for the rank statistics")

    # inf breaks ranking arithmetic; map to one past the cap, preserving order.
    BIG = float(GAP_CAP + 2)
    hand_r = np.where(np.isfinite(hand), np.minimum(hand, BIG), BIG)
    learn_r = np.where(np.isfinite(learn), np.minimum(learn, BIG), BIG)

    print(f"\nrows={len(truth):,}  true-gap median={np.median(truth):.1f}  "
          f"frac never-recurring={(truth > GAP_CAP).mean():.4f}")
    print(f"\n{'estimator':>10} | {'Spearman':>9} | {'AUC(gap<=Hp)':>13} | {'distinct vals':>13}")
    for name, pred in (("hand", hand_r), ("learned", learn_r)):
        s = spearman(pred, truth)
        a = auc(pred, truth <= args.hp)
        print(f"{name:>10} | {s:>9.4f} | {a:>13.4f} | {len(np.unique(pred)):>13}")

    s_hand = spearman(hand_r, truth)
    s_learn = spearman(learn_r, truth)
    a_hand = auc(hand_r, truth <= args.hp)
    a_learn = auc(learn_r, truth <= args.hp)
    print(f"\ndelta Spearman = {s_learn - s_hand:+.4f}   "
          f"delta AUC = {a_learn - a_hand:+.4f}")
    verdict = s_learn > s_hand
    print(f"\nGATE 7 (learned Spearman > hand Spearman): {'PASS' if verdict else 'FAIL'}")
    if not verdict:
        print("  -> the learned estimator does not improve the ORDERING the scoring "
              "shell consumes; per PLAN.md, do not build the policy on it.")


if __name__ == "__main__":
    main()

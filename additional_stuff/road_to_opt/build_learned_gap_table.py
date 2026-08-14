#!/usr/bin/env python
"""agents_road_to_OPT/PLAN.md ROUND 2 Phase 7a -- fit the learned reuse-gap
estimator that replaces `D = W/count` inside `WindowRateEviction`'s scoring
shell.

WHY A TABLE AND NOT A GBDT. PLAN.md permits a trained model provided it stays
pure-numpy and tiny enough to evaluate inside `score()`. Neither sklearn nor
scipy is installed in the `vllm-moe-expert-cache` env and `AGENTS.md` forbids
installing global dependencies, so a tree ensemble would mean hand-rolling
both the fit and a numpy tree-export. A binned conditional-expectation table
is strictly better here anyway: it is non-parametric (captures any
interaction between the count features for free), it is exact rather than
approximated, it evaluates as a single fancy-index gather, and it is the
same shape of artifact Mockingjay (HPCA'22) actually ships -- a table of
predicted reuse distances indexed by cheap online features.

TARGET. For key `k` at pass boundary `t`, the label is the true next-use
PASS GAP: `1 + (t' - t)` where `t'` is the first pass at or after `t` that
references `k`, and `inf` if it never recurs. The `1 +` puts the label on
exactly the same footing as `D = W/count`, which is bounded to `[1, W]` when
finite -- so the learned value is a drop-in for `D` with no rescaling.

FEATURES (all strictly causal -- computed only from passes `< t`):
  c8    trailing count over the last 8 passes    (0..8, exact)
  c32   trailing count over the last 32 passes   (binned to 9)
  c128  trailing count over the last 128 passes  (binned to 6)
  since passes since the last reference          (binned to 8)
-> 9 * 9 * 6 * 8 = 3,888 cells, which stays densely populated at this
study's sample counts. `(layer, expert)` IDENTITY IS DELIBERATELY EXCLUDED:
round 1 measured a PERFECT stationary-popularity oracle at 0.6759, BELOW
plain LRU's 0.6883, so identity is anti-informative here -- and it is also
the largest leakage surface between the fit and test traces.

Each cell stores the MEDIAN label, accumulated through a capped histogram
(gap 1..255 plus a "never" bucket) so memory stays bounded regardless of
sample count. Median rather than mean because the label distribution is
heavy-tailed -- a handful of never-recurring keys would drag a mean far past
the `Hp` decision boundary that actually matters.

Fit traces per PLAN.md's split (different capacity AND different workloads
from the test trace):
  exp52_workingset_probes/diversity_sweep/cap1536/cap25_B_{sharegpt454,diverse454}

Usage:
    python build_learned_gap_table.py FIT1.jsonl [FIT2.jsonl ...] \\
        --out /export3/.../learned_gap_table.npz [--sample-stride 4]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_affinity_table import _iter_decode_passes  # noqa: E402

# Feature binning. Edges are RIGHT-open upper bounds; `np.searchsorted`
# maps a raw count to its bin. Kept module-level and exported into the npz
# so `policies_learned.py` cannot drift from the fit-time definition.
C32_EDGES = np.array([1, 2, 3, 5, 8, 12, 18, 26], dtype=np.int64)      # -> 9 bins
C128_EDGES = np.array([1, 4, 12, 32, 80], dtype=np.int64)              # -> 6 bins
SINCE_EDGES = np.array([1, 2, 3, 5, 9, 17, 33], dtype=np.int64)        # -> 8 bins

N_C8 = 9
N_C32 = len(C32_EDGES) + 1
N_C128 = len(C128_EDGES) + 1
N_SINCE = len(SINCE_EDGES) + 1
N_CELLS = N_C8 * N_C32 * N_C128 * N_SINCE

GAP_CAP = 255  # labels are clipped here; bucket GAP_CAP+1 == "never recurs"
N_BUCKETS = GAP_CAP + 2

_WINDOWS = (8, 32, 128)
_MAXW = max(_WINDOWS)


def cell_index(c8: np.ndarray, c32: np.ndarray, c128: np.ndarray,
               since: np.ndarray) -> np.ndarray:
    """Flat cell index from raw feature values. Shared by fit and inference
    -- `policies_learned.py` imports THIS function rather than reimplementing
    the binning."""
    b8 = np.minimum(c8, N_C8 - 1)
    b32 = np.searchsorted(C32_EDGES, c32, side="right")
    b128 = np.searchsorted(C128_EDGES, c128, side="right")
    bs = np.searchsorted(SINCE_EDGES, since, side="right")
    return ((b8 * N_C32 + b32) * N_C128 + b128) * N_SINCE + bs


def accumulate(trace_path: str, num_layers: int, num_experts: int,
               sample_stride: int, hist: np.ndarray) -> int:
    """Streams one trace, accumulating `hist[cell, bucket]` counts.

    Holds the full (passes x keys) bit matrix for the trace so trailing and
    forward statistics are both plain array arithmetic -- 53k passes x 6144
    keys is 326 MB as bool, and only one trace is resident at a time.
    """
    K = num_layers * num_experts
    rows = [p.reshape(-1) for p in _iter_decode_passes(trace_path, num_layers, num_experts)]
    if not rows:
        return 0
    M = np.stack(rows)
    T = M.shape[0]
    del rows

    # cs[i] = count over passes [0, i) -> trailing window counts by difference
    cs = np.concatenate([np.zeros((1, K), np.int32), np.cumsum(M, axis=0, dtype=np.int32)])

    # `since` needs a forward sweep and `gap` a backward one, but only the
    # SAMPLED passes are ever used -- materializing the full (T, K) arrays
    # would cost ~1.5 GB on the fit traces. Store only sampled rows, as
    # int16 (GAP_CAP + 1 = 256 fits).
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

    n_rows = 0
    for t in sample_ts:
        i = row_of[t]
        c8 = (cs[t] - cs[t - 8]).astype(np.int64)
        c32 = (cs[t] - cs[t - 32]).astype(np.int64)
        c128 = (cs[t] - cs[t - 128]).astype(np.int64)
        since = since_at[i].astype(np.int64)
        # Restrict to the plausible RESIDENT population: a key untouched for
        # the whole 128-pass window is not a realistic eviction candidate,
        # and including those millions of rows would let "never seen" swamp
        # every cell it lands in.
        keep = c128 > 0
        if not keep.any():
            continue
        cells = cell_index(c8[keep], c32[keep], c128[keep], since[keep])
        labels = gap_at[i][keep].astype(np.int64)
        np.add.at(hist, (cells, labels), 1)
        n_rows += int(keep.sum())
    return n_rows


def median_from_hist(hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell median label, plus the per-cell sample count. Cells with no
    samples get `nan` and are filled by the caller."""
    return quantile_from_hist(hist, 0.5)


def quantile_from_hist(hist: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """ROUND 10 Track B3: per-cell q-quantile label (0<q<1), same
    cumulative-histogram method as `median_from_hist` (q=0.5). A higher
    quantile (p75/p90) is still a robust, non-parametric summary but sits
    further into the tail than the median -- motivated by
    `tier_decision_audit.py`'s finding that the fitted table's ~35 distinct
    median values collapse too many residents onto one `ceil(D)` level."""
    counts = hist.sum(axis=1)
    cdf = np.cumsum(hist, axis=1)
    thresh = counts[:, None] * q
    idx = (cdf >= thresh).argmax(axis=1).astype(np.float64)
    idx[counts == 0] = np.nan
    return idx, counts


def logmean_from_hist(hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ROUND 10 Track B3: per-cell exp(mean(log(label))) -- a summary that,
    unlike the median, is sensitive to the MAGNITUDE of the tail (not just
    its rank), but unlike the arithmetic mean isn't dominated by the
    GAP_CAP+1 "never recurs" bucket (log-compression shrinks its leverage).
    Bucket 0 is sliced off first (labels are always >=1, so it is always
    empty) to avoid a `0 * log(0)` -> nan term."""
    counts = hist.sum(axis=1)
    h = hist[:, 1:]
    buckets = np.arange(1, hist.shape[1], dtype=np.float64)
    log_b = np.log(buckets)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_log = (h * log_b[None, :]).sum(axis=1) / counts
    idx = np.exp(mean_log)
    idx[counts == 0] = np.nan
    return idx, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--sample-stride", type=int, default=4)
    ap.add_argument(
        "--statistic", default="median", choices=("median", "p75", "p90", "logmean"),
        help="ROUND 10 Track B3: per-cell summary of the label distribution "
             "(default 'median', matching every table built before ROUND 10)",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    hist = np.zeros((N_CELLS, N_BUCKETS), dtype=np.int64)
    total = 0
    for tp in args.traces:
        n = accumulate(tp, args.num_layers, args.num_experts, args.sample_stride, hist)
        total += n
        print(f"  {tp}: +{n:,} rows (cumulative {total:,})")

    if args.statistic == "median":
        med, counts = median_from_hist(hist)
    elif args.statistic == "p75":
        med, counts = quantile_from_hist(hist, 0.75)
    elif args.statistic == "p90":
        med, counts = quantile_from_hist(hist, 0.90)
    else:
        med, counts = logmean_from_hist(hist)
    populated = int((counts > 0).sum())
    global_med = float(np.nanmedian(med))
    med_filled = np.where(np.isnan(med), global_med, med)
    # A label of GAP_CAP+1 means "never recurs" -> map to inf so the policy's
    # `D <= Hp` test excludes it, exactly as `D = W/count` does for count 0.
    med_filled = np.where(med_filled >= GAP_CAP + 1, np.inf, med_filled)

    np.savez(
        args.out,
        median_gap=med_filled.astype(np.float64),
        cell_counts=counts,
        c32_edges=C32_EDGES,
        c128_edges=C128_EDGES,
        since_edges=SINCE_EDGES,
        n_c8=N_C8, n_c32=N_C32, n_c128=N_C128, n_since=N_SINCE,
        gap_cap=GAP_CAP,
        n_rows=total,
    )
    print(f"\n{total:,} rows -> {populated}/{N_CELLS} cells populated "
          f"({100 * populated / N_CELLS:.1f}%), global median gap {global_med:.1f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

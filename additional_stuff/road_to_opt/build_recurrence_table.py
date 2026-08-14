#!/usr/bin/env python
"""agents_road_to_OPT ROUND 2 "PIECE B" -- fit the causal predictor for
"will this expert be needed at its OWN layer in the NEXT pass?"

WHY THIS EXACT QUESTION. Phase 10's `VLLM_OIC_SIDE` decomposition split
GATE 6b's headroom into two halves. The `behind` half -- worth +1.28pp /
+0.93pp / +0.54pp with a perfect oracle, the LARGER of the two -- is
entirely this binary question, and it needs no model internals and no GPU
capture: a key at layer `L' <= L` has next-use distance `d = 48 - (L - L')`
exactly when it recurs next pass, and `d` is then known for free from layer
positions alone. **The only unknown is WHETHER it recurs.** So the whole
half reduces to a per-key binary classifier, and `d` supplies the ordering.

DIFFERENCE FROM `build_learned_gap_table.py`. That table regresses a general
next-use GAP and is consumed through a `D <= Hp` threshold. This one
predicts a probability for a specific, much narrower event, and crucially
adds the single most informative feature available -- **whether the key was
already used in the CURRENT pass** -- which the gap table cannot use because
it refreshes only at pass boundaries. At score time that flag is live in
`_ReuseStatsBase._cur_pass_seen`, so the feature is genuinely causal.

FEATURES (all causal, all live at score time):
  used_now  was this key referenced in the current, partially-executed pass
  c8        trailing count over the last 8 passes   (0..8, exact)
  c32       trailing count over the last 32 passes  (binned to 9)
  since     passes since the last reference         (binned to 8)
-> 2 * 9 * 9 * 8 = 1,296 cells, each storing P(needed next pass).
`(layer, expert)` identity is excluded for the same reason as everywhere in
this study: round 1 measured a perfect stationary-popularity oracle BELOW
plain LRU.

Fit on PLAN.md's fit split (different capacity and workloads from the test
trace).

Usage:
    python build_recurrence_table.py FIT1.jsonl [FIT2.jsonl ...] \\
        --out /export3/.../recurrence_table.npz [--sample-stride 2]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_affinity_table import _iter_decode_passes  # noqa: E402

C32_EDGES = np.array([1, 2, 3, 5, 8, 12, 18, 26], dtype=np.int64)   # -> 9 bins
SINCE_EDGES = np.array([1, 2, 3, 5, 9, 17, 33], dtype=np.int64)     # -> 8 bins
N_USED, N_C8 = 2, 9
N_C32 = len(C32_EDGES) + 1
N_SINCE = len(SINCE_EDGES) + 1
N_CELLS = N_USED * N_C8 * N_C32 * N_SINCE
_MAXW = 128
SINCE_CAP = 255


def cell_index(used_now: np.ndarray, c8: np.ndarray, c32: np.ndarray,
               since: np.ndarray) -> np.ndarray:
    """Shared by fit and inference -- `policies_recurrence.py` imports THIS
    rather than reimplementing the binning."""
    b8 = np.minimum(c8, N_C8 - 1)
    b32 = np.searchsorted(C32_EDGES, c32, side="right")
    bs = np.searchsorted(SINCE_EDGES, since, side="right")
    return ((used_now.astype(np.int64) * N_C8 + b8) * N_C32 + b32) * N_SINCE + bs


def accumulate(trace_path: str, num_layers: int, num_experts: int,
               sample_stride: int, pos: np.ndarray, tot: np.ndarray) -> int:
    K = num_layers * num_experts
    rows = [p.reshape(-1) for p in _iter_decode_passes(trace_path, num_layers, num_experts)]
    if len(rows) < _MAXW + 2:
        return 0
    M = np.stack(rows)
    T = M.shape[0]
    del rows
    cs = np.concatenate([np.zeros((1, K), np.int32), np.cumsum(M, axis=0, dtype=np.int32)])

    sample_ts = list(range(_MAXW, T - 1, sample_stride))
    row_of = {t: i for i, t in enumerate(sample_ts)}
    since_at = np.empty((len(sample_ts), K), dtype=np.int16)
    last_seen = np.full(K, -(10**9), dtype=np.int64)
    for t in range(T):
        i = row_of.get(t)
        if i is not None:
            since_at[i] = np.minimum(t - last_seen, SINCE_CAP)
        last_seen[M[t]] = t

    n = 0
    for t in sample_ts:
        i = row_of[t]
        # Features use passes [t-W, t) PLUS this pass's own observation, which
        # is exactly what the policy sees mid-pass via `_cur_pass_seen`.
        c8 = (cs[t] - cs[t - 8]).astype(np.int64)
        c32 = (cs[t] - cs[t - 32]).astype(np.int64)
        c128 = (cs[t] - cs[t - 128]).astype(np.int64)
        used_now = M[t]
        since = since_at[i].astype(np.int64)
        keep = c128 > 0  # the plausible-resident population, as elsewhere
        if not keep.any():
            continue
        cells = cell_index(used_now[keep], c8[keep], c32[keep], since[keep])
        label = M[t + 1][keep]  # needed at its own layer in the NEXT pass
        np.add.at(tot, cells, 1)
        np.add.at(pos, cells[label], 1)
        n += int(keep.sum())
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--sample-stride", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pos = np.zeros(N_CELLS, dtype=np.int64)
    tot = np.zeros(N_CELLS, dtype=np.int64)
    total = 0
    for tp in args.traces:
        n = accumulate(tp, args.num_layers, args.num_experts, args.sample_stride, pos, tot)
        total += n
        print(f"  {tp}: +{n:,} rows (cumulative {total:,})")

    base = float(pos.sum() / max(1, tot.sum()))
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(tot > 0, pos / np.maximum(tot, 1), base)
    populated = int((tot > 0).sum())

    np.savez(args.out, p_recur=p.astype(np.float64), cell_counts=tot,
             c32_edges=C32_EDGES, since_edges=SINCE_EDGES,
             n_used=N_USED, n_c8=N_C8, n_c32=N_C32, n_since=N_SINCE,
             base_rate=base, n_rows=total)
    print(f"\n{total:,} rows -> {populated}/{N_CELLS} cells populated, "
          f"base recurrence rate {base:.4f}")
    print(f"  P(recur) range over populated cells: "
          f"{p[tot > 0].min():.4f} .. {p[tot > 0].max():.4f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

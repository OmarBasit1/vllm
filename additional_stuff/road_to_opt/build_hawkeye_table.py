#!/usr/bin/env python
"""agents_road_to_OPT ROUND 3, Recommendation C test -- Hawkeye-style
CAPACITY-AWARE binary hit/miss labels, replacing `LearnedGapEviction`'s
capacity-BLIND continuous median-gap regression.

Deliberately isolates ONE variable: same 4 causal features as
`build_learned_gap_table.py` (c8/c32/c128/since, same binning, same
`cell_index`), different LABEL. `LearnedGapEviction` regresses the median
next-use PASS GAP -- a quantity that means the same thing at every capacity,
so the table cannot express "this gap is fine at cap50 but too long at
cap30". Hawkeye's actual idea (ISCA'16): label each reference with whether
the offline-OPTIMAL policy, AT THE DEPLOYMENT CAPACITY, would have kept it
resident until its next use, and learn THAT.

Label, for a causal feature snapshot at pass `t` (features from strictly
BEFORE `t`, exactly `build_learned_gap_table.py`'s convention so the two
tables cannot drift apart on what "before" means): was the SAME key's
occurrence at `next_seen[key]` (its next reference at or after `t`, same
backward-sweep definition as `gap_at`) a HIT under a REAL simulation of
`BeladyEviction` (decode bucket) / `lfu` (prefill bucket) at capacity `C`?
Uses the actual `ReplayCache` + `BeladyEviction` engine -- the SAME proven
machinery every "opt/lfu" ceiling number in this whole study is built from,
not a hand-rolled approximation -- driven over the RAW trace (mixed steps
included, for correct residency dynamics) in ONE forward pass, while the
SAME loop also builds the causal `M`/`since`/`next_seen` machinery for
decode-shaped passes only (inlines `build_affinity_table.py`'s
`_iter_decode_passes` pass-buffering rule so decode-pass indices trivially
line up with the hit/miss recording -- no separate synchronized loops).

Prefill uses `lfu` throughout (matching every actually-deployed policy in
this study, e.g. `--expert-cache-eviction-policy-prefill lfu`), so the
resulting label answers "would decode-optimal Belady beat the causal
`D<=Hp` rule, under the SAME prefill policy every candidate uses" -- exactly
this study's own "opt/lfu" ceiling framing.

ONE table PER CAPACITY (1843/2458/3072) -- capacity-dependence is the whole
point; `LearnedGapEviction`'s single table used at all three is exactly
what this is testing against.

Scope note: fit on ONE trace (`cap25_B_sharegpt454`, not both fit traces
`LearnedGapEviction` used) to keep the Belady simulation's wall-clock cost
bounded for this exploratory test -- state this if promoting past a first
look.

Usage:
    python build_hawkeye_table.py TRACE.jsonl ORACLE_TABLE.npz \\
        --capacities 1843 2458 3072 --out-prefix .../hawkeye_table
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/export2/obasit/ClusterMoE")
sys.path.insert(0, "/export2/obasit/ClusterMoE/vllm-MoE")

from build_learned_gap_table import GAP_CAP, N_CELLS, cell_index  # noqa: E402
from replay_sim import ReplayCache  # noqa: E402
from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
    BeladyEviction,
    create_eviction,
)

_DECODE_MAX_NEEDED = 35
_MAXW = 128


def simulate_capacity(
    trace_path: str,
    oracle_table_path: str,
    capacity: int,
    num_layers: int,
    num_experts: int,
    sample_stride: int,
    return_rows: bool = False,
):
    """Returns `(hit_count, tot_count, n_rows)` per-cell histograms by
    default. With `return_rows=True`, ALSO returns `(cells, labels)` raw
    per-sampled-row arrays (same cells `LearnedGapEviction`'s table uses,
    since both share `cell_index`) -- for isolation evals that need to look
    up MULTIPLE tables against the identical ground truth, not just build
    one."""
    K = num_layers * num_experts
    cache = ReplayCache(
        capacity, num_layers, num_experts,
        eviction=BeladyEviction(oracle_table_path),
        eviction_prefill=create_eviction("lfu"),
    )

    M_rows: list[np.ndarray] = []
    H_rows: list[np.ndarray] = []
    cur_seen = np.zeros(K, dtype=bool)
    cur_hit = np.zeros(K, dtype=bool)
    cur_ok = True
    seen_any = False
    prev_layer_idx = -1

    with open(trace_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") != "step" or "needed" not in rec:
                continue
            layer_idx = rec["layer_idx"]
            if layer_idx <= prev_layer_idx and seen_any:
                if cur_ok:
                    M_rows.append(cur_seen.copy())
                    H_rows.append(cur_hit.copy())
                cur_seen[:] = False
                cur_hit[:] = False
                cur_ok = True
            prev_layer_idx = layer_idx
            seen_any = True
            needed = rec["needed"]
            bucket = rec.get("bucket", "decode")
            btype = rec.get("btype", "unclassified")
            if len(needed) > _DECODE_MAX_NEEDED:
                cur_ok = False
            if layer_idx < num_layers:
                resident_before = cache.resident
                for g in needed:
                    kid = layer_idx * num_experts + g
                    cur_seen[kid] = True
                    cur_hit[kid] = (layer_idx, g) in resident_before
            cache.step(layer_idx, needed, bucket, btype)
    # ragged final pass intentionally dropped, matches _iter_decode_passes

    M = np.stack(M_rows)
    H = np.stack(H_rows)
    del M_rows, H_rows
    T = M.shape[0]
    tot_hits = cache.hits
    tot_misses = cache.misses
    print(
        f"    decode-shaped passes: {T}, opt(decode)/lfu(prefill) overall "
        f"hit_rate@cap{capacity} = {tot_hits / max(1, tot_hits + tot_misses):.4f}"
    )

    cs = np.concatenate([np.zeros((1, K), np.int32), np.cumsum(M, axis=0, dtype=np.int32)])
    sample_ts = list(range(_MAXW, T, sample_stride))
    row_of = {t: i for i, t in enumerate(sample_ts)}
    S = len(sample_ts)
    since_at = np.empty((S, K), dtype=np.int16)

    last_seen = np.full(K, -(10**9), dtype=np.int64)
    for t in range(T):
        i = row_of.get(t)
        if i is not None:
            since_at[i] = np.minimum(t - last_seen, GAP_CAP)
        last_seen[M[t]] = t

    next_seen = np.full(K, 10**9, dtype=np.int64)
    hit_label_at = np.empty((S, K), dtype=bool)
    key_idx_all = np.arange(K)
    for t in range(T - 1, -1, -1):
        next_seen[M[t]] = t
        i = row_of.get(t)
        if i is not None:
            valid = next_seen < T
            lbl = np.zeros(K, dtype=bool)
            lbl[valid] = H[next_seen[valid], key_idx_all[valid]]
            hit_label_at[i] = lbl

    hit_count = np.zeros(N_CELLS, dtype=np.int64)
    tot_count = np.zeros(N_CELLS, dtype=np.int64)
    n_rows = 0
    row_cells: list[np.ndarray] = []
    row_labels: list[np.ndarray] = []
    for t in sample_ts:
        i = row_of[t]
        c8 = (cs[t] - cs[t - 8]).astype(np.int64)
        c32 = (cs[t] - cs[t - 32]).astype(np.int64)
        c128 = (cs[t] - cs[t - 128]).astype(np.int64)
        since = since_at[i].astype(np.int64)
        keep = c128 > 0
        if not keep.any():
            continue
        cells = cell_index(c8[keep], c32[keep], c128[keep], since[keep])
        labels = hit_label_at[i][keep].astype(np.int64)
        np.add.at(tot_count, cells, 1)
        np.add.at(hit_count, cells, labels)
        n_rows += int(keep.sum())
        if return_rows:
            row_cells.append(cells)
            row_labels.append(labels)
    if return_rows:
        all_cells = np.concatenate(row_cells) if row_cells else np.array([], dtype=np.int64)
        all_labels = np.concatenate(row_labels) if row_labels else np.array([], dtype=np.int64)
        return hit_count, tot_count, n_rows, all_cells, all_labels
    return hit_count, tot_count, n_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("oracle_table")
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--sample-stride", type=int, default=4)
    ap.add_argument("--capacities", type=int, nargs="+", default=[1843, 2458, 3072])
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()

    for cap in args.capacities:
        print(f"[cap{cap}] simulating opt(decode)/lfu(prefill) over {args.trace} ...")
        hit_count, tot_count, n_rows = simulate_capacity(
            args.trace, args.oracle_table, cap,
            args.num_layers, args.num_experts, args.sample_stride,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            p_hit = np.where(tot_count > 0, hit_count / np.maximum(tot_count, 1), np.nan)
        populated = int((tot_count > 0).sum())
        global_p = float(np.nanmean(p_hit))
        p_filled = np.where(np.isnan(p_hit), global_p, p_hit)

        out_path = f"{args.out_prefix}_cap{cap}.npz"
        np.savez(
            out_path,
            p_hit=p_filled.astype(np.float64),
            cell_counts=tot_count,
            capacity=np.array(cap, dtype=np.int64),
            n_rows=np.array(n_rows, dtype=np.int64),
        )
        print(
            f"  {n_rows:,} rows -> {populated}/{N_CELLS} cells populated, "
            f"global P(hit)={global_p:.4f} -> {out_path}"
        )


if __name__ == "__main__":
    main()

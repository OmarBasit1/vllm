#!/usr/bin/env python3
"""agents_horizon_opt_MTP 7G G2: do prefetch copies delay demand copies?

From an nsys capture of a `V4p` cell (`run_cell.py --run-type P`), every
host->device copy is labelled by the NVTX range its API call was made in:
`ec: fc_prefetch` -> prefetch, `ec: copy_submit` -> demand (decode `load()`),
anything else -> other. A demand batch (one `ec: copy_submit` range) is
**blocked** when the copy just before its first copy on the same stream is a
prefetch copy that ends after the batch was submitted and the demand copy
starts right behind it (gap < `--gap-us`): the copy engine was busy with
prefetch when demand arrived. Blocked time = that prefetch's end - submit
(an upper bound: the demand copy may also wait for compute via its fork
event). Also prints a few layers' copy timelines relative to `ec: entry`.

    python p7g_profile.py g2/p_b1/profile.nsys-rep [--layers 4] [--out g2.json]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

from profile_attr import STEP, has_table, to_sqlite

H2D = 1


def label_of(ranges, names, tid):
    """Sorted (start, end, idx) per name on the engine thread."""
    out = {}
    for n in names:
        iv = sorted((s, e) for s, e, t, g in ranges if t == n and g == tid)
        out[n] = np.array(iv, dtype=np.int64).reshape(-1, 2)
    return out


def inside(iv: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Index of the interval of `iv` (sorted, non-overlapping) containing each
    t, -1 if none."""
    if len(iv) == 0:
        return np.full(len(t), -1)
    i = np.searchsorted(iv[:, 0], t, side="right") - 1
    ok = (i >= 0) & (t <= iv[np.maximum(i, 0), 1])
    return np.where(ok, i, -1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rep")
    ap.add_argument("--gap-us", type=float, default=3.0)
    ap.add_argument("--layers", type=int, default=4, help="layer timelines to print")
    ap.add_argument("--out")
    a = ap.parse_args()
    con = sqlite3.connect(to_sqlite(Path(a.rep)))
    strings = dict(con.execute("select id, value from StringIds"))
    ranges = [
        (s, e, t or strings.get(tid, ""), g)
        for s, e, t, tid, g in con.execute(
            "select start, end, coalesce(text, ''), textId, globalTid from NVTX_EVENTS "
            "where end is not null and eventType in (59, 60)")
    ]
    tid = next(r[3] for r in ranges if r[2] == STEP)
    R = label_of(ranges, ("ec: fc_prefetch", "ec: copy_submit", "ec: entry"), tid)
    api = dict(
        (c, s) for s, c, g in con.execute(
            "select start, correlationId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME")
        if g == tid
    )
    assert has_table(con, "CUPTI_ACTIVITY_KIND_MEMCPY")
    mc = np.array([
        (s, e, st, api.get(c, -1))
        for s, e, st, c, k in con.execute(
            "select start, end, streamId, correlationId, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY")
        if k == H2D
    ], dtype=np.int64).reshape(-1, 4)
    sub = mc[:, 3]
    pf = inside(R["ec: fc_prefetch"], sub) >= 0
    dm_batch = inside(R["ec: copy_submit"], sub)
    dm = dm_batch >= 0
    kind = np.where(pf, 1, np.where(dm, 2, 0))  # 1 prefetch, 2 demand, 0 other
    dur = (mc[:, 1] - mc[:, 0]) / 1e3
    res = {
        "h2d_copies": {"prefetch": int(pf.sum()), "demand": int(dm.sum()), "other": int((kind == 0).sum())},
        "copy_ms": {"prefetch": float(dur[pf].sum() / 1e3), "demand": float(dur[dm].sum() / 1e3)},
        "us_per_copy": {"prefetch": float(dur[pf].mean()) if pf.any() else 0.0,
                        "demand": float(dur[dm].mean()) if dm.any() else 0.0},
    }
    # demand batches vs the copy just ahead of them on their stream
    blocked, blocked_us, n_batches, waits = 0, 0.0, 0, []
    for st in np.unique(mc[:, 2]):
        idx = np.flatnonzero(mc[:, 2] == st)
        idx = idx[np.argsort(mc[idx, 0])]
        seen = set()
        for pos, j in enumerate(idx):
            if kind[j] != 2 or dm_batch[j] in seen:
                continue
            seen.add(dm_batch[j])
            n_batches += 1
            t_sub = R["ec: copy_submit"][dm_batch[j], 0]
            waits.append((mc[j, 0] - t_sub) / 1e3)
            if pos == 0:
                continue
            p = idx[pos - 1]
            if kind[p] == 1 and mc[p, 1] > t_sub and (mc[j, 0] - mc[p, 1]) / 1e3 < a.gap_us:
                blocked += 1
                blocked_us += (mc[p, 1] - t_sub) / 1e3
    w = np.array(waits)
    res["demand_batches"] = n_batches
    res["blocked_batches"] = blocked
    res["blocked_frac"] = blocked / max(n_batches, 1)
    res["blocked_ms"] = blocked_us / 1e3
    res["blocked_ms_frac_of_copy"] = res["blocked_ms"] / max(res["copy_ms"]["demand"] + res["copy_ms"]["prefetch"], 1e-9)
    res["submit_to_start_us"] = {"p50": float(np.percentile(w, 50)), "p90": float(np.percentile(w, 90)),
                                 "p99": float(np.percentile(w, 99))} if len(w) else {}
    print(json.dumps(res, indent=1))
    # a few layer timelines (mid-capture), times in us from the layer entry
    ent = R["ec: entry"]
    mid = len(ent) // 2
    shown = 0
    for i in range(mid, len(ent) - 1):
        lo, hi = ent[i, 0], ent[i + 1, 0]
        sel = np.flatnonzero((sub >= lo) & (sub < hi) & (kind > 0))
        if not (kind[sel] == 1).any() or not (kind[sel] == 2).any():
            continue
        print(f"-- layer window {i}: {(hi - lo) / 1e3:.0f} us to next entry")
        for j in sel[np.argsort(mc[sel, 0])]:
            print(f"   {'PF' if kind[j] == 1 else 'DM'} submit {(sub[j] - lo) / 1e3:7.1f}  "
                  f"gpu {(mc[j, 0] - lo) / 1e3:7.1f} .. {(mc[j, 1] - lo) / 1e3:7.1f}")
        nxt = np.flatnonzero((sub >= hi) & (kind == 2))
        if len(nxt):
            j = nxt[0]
            print(f"   next layer's first DM submit {(sub[j] - lo) / 1e3:7.1f}  gpu {(mc[j, 0] - lo) / 1e3:7.1f}")
        shown += 1
        if shown >= a.layers:
            break
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 6 B0: GPU activity intervals, CUDA API waits
and per-layer critical paths from an nsys capture (`run_cell.py --run-type P`
with the `ec: *` / `moe: *` NVTX ranges).

Intervals are unioned on one timeline (never summed across streams):
  sm      = any kernel/memset running;  h2d = any host->device copy;
  both    = sm and h2d;                 idle = neither (inside whole steps).
Per range (innermost NVTX range on the engine thread): CPU wall, launches,
and time inside blocking CUDA APIs (host waiting on the GPU).
Per layer (from one `ec: entry` to the next): CPU wall, H2D experts/bytes,
SM-active and copy-active time inside the layer window, classified all-hit
(no `ec: load` range) or miss.

    python profile_timeline.py cells/A1base_P_b1/profile.nsys-rep [--out tl.json]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

from profile_attr import STEP, has_table, to_sqlite

BLOCKING = ("Synchronize", "cudaMemcpy_", "cudaMemcpy_v")  # + sync D2H cudaMemcpyAsync below
H2D, D2H, D2D = 1, 2, 8


def union_len(iv: np.ndarray) -> float:
    if len(iv) == 0:
        return 0.0
    iv = iv[np.argsort(iv[:, 0])]
    tot, cs, ce = 0, iv[0, 0], iv[0, 1]
    for s, e in iv[1:]:
        if s > ce:
            tot += ce - cs
            cs, ce = s, e
        elif e > ce:
            ce = e
    return float(tot + ce - cs)


def merge(iv: np.ndarray) -> np.ndarray:
    if len(iv) == 0:
        return iv.reshape(0, 2)
    iv = iv[np.argsort(iv[:, 0])]
    out = [list(iv[0])]
    for s, e in iv[1:]:
        if s > out[-1][1]:
            out.append([s, e])
        elif e > out[-1][1]:
            out[-1][1] = e
    return np.array(out, dtype=np.int64)


def clip_len(merged: np.ndarray, lo: int, hi: int) -> float:
    """Length of `merged` (disjoint, sorted) inside [lo, hi)."""
    if len(merged) == 0:
        return 0.0
    s = np.clip(merged[:, 0], lo, hi)
    e = np.clip(merged[:, 1], lo, hi)
    return float((e - s).sum())


def intersect(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        s, e = max(a[i, 0], b[j, 0]), min(a[i, 1], b[j, 1])
        if s < e:
            out.append((s, e))
        if a[i, 1] < b[j, 1]:
            i += 1
        else:
            j += 1
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def load(db: Path) -> dict:
    con = sqlite3.connect(db)
    strings = dict(con.execute("select id, value from StringIds"))
    nv = con.execute(
        "select start, end, coalesce(text, ''), textId, globalTid from NVTX_EVENTS "
        "where end is not null and eventType in (59, 60)"
    ).fetchall()
    ranges = [(s, e, t or strings.get(tid, ""), g) for s, e, t, tid, g in nv]
    api = con.execute(
        "select start, end, correlationId, globalTid, nameId from CUPTI_ACTIVITY_KIND_RUNTIME"
    ).fetchall()
    api = [(s, e, c, g, strings.get(n, str(n))) for s, e, c, g, n in api]
    kern = np.array(con.execute(
        "select start, end, streamId, correlationId from CUPTI_ACTIVITY_KIND_KERNEL"
    ).fetchall(), dtype=np.int64).reshape(-1, 4)
    mset = np.zeros((0, 4), dtype=np.int64)
    if has_table(con, "CUPTI_ACTIVITY_KIND_MEMSET"):
        mset = np.array(con.execute(
            "select start, end, streamId, correlationId from CUPTI_ACTIVITY_KIND_MEMSET"
        ).fetchall(), dtype=np.int64).reshape(-1, 4)
    mcpy = np.array(con.execute(
        "select start, end, streamId, correlationId, copyKind, bytes, srcKind, dstKind "
        "from CUPTI_ACTIVITY_KIND_MEMCPY"
    ).fetchall(), dtype=np.int64).reshape(-1, 8)
    return {"ranges": ranges, "api": api, "kern": kern, "mset": mset, "mcpy": mcpy}


def analyse(d: dict) -> dict:
    ranges = d["ranges"]
    steps = sorted(r[0] for r in ranges if r[2] == STEP)
    if len(steps) < 4:
        raise SystemExit(f"only {len(steps)} engine steps captured")
    engine_tid = next(r[3] for r in ranges if r[2] == STEP)
    kern, mset, mcpy = d["kern"], d["mset"], d["mcpy"]
    # CUPTI records can stop mid-capture (nsys stall at cudaProfilerStop,
    # Phase 6 B0) while NVTX continues: keep the leading whole steps whose
    # kernel count is complete.
    per = np.histogram(kern[:, 0], bins=np.array(steps, dtype=np.int64))[0]
    full = per >= 0.5 * per.max()
    last = int(np.argmin(full)) if not full.all() else len(full)
    steps_all = len(steps) - 2
    steps = steps[: last + 1]
    if len(steps) < 4:
        raise SystemExit(f"only {len(steps)} steps with complete GPU records")
    lo, hi = steps[1], steps[-1]
    n_steps = len(steps) - 2
    step_ms = np.diff(np.array(steps[1:], dtype=np.float64)) / 1e6
    sm = merge(np.concatenate([kern[:, :2], mset[:, :2]]))
    h2d = merge(mcpy[mcpy[:, 4] == H2D][:, :2])
    anyc = merge(mcpy[:, :2])
    busy = merge(np.concatenate([sm, anyc]))
    both = intersect(sm, h2d)
    win = hi - lo
    tl = {
        "sm_ms": clip_len(sm, lo, hi) / 1e6 / n_steps,
        "h2d_ms": clip_len(h2d, lo, hi) / 1e6 / n_steps,
        "sm_and_h2d_ms": clip_len(both, lo, hi) / 1e6 / n_steps,
        "any_copy_ms": clip_len(anyc, lo, hi) / 1e6 / n_steps,
        "idle_ms": (win - clip_len(busy, lo, hi)) / 1e6 / n_steps,
    }
    sel = (mcpy[:, 0] >= lo) & (mcpy[:, 0] < hi)
    copies = {}
    for kind, name in ((H2D, "h2d"), (D2H, "d2h"), (D2D, "d2d")):
        m = mcpy[sel & (mcpy[:, 4] == kind)]
        if len(m):
            dur = (m[:, 1] - m[:, 0]).sum() / 1e9
            copies[name] = {"n_per_step": len(m) / n_steps, "mb_per_step": m[:, 5].sum() / 1e6 / n_steps,
                            "gbps_while_active": float(m[:, 5].sum() / 1e9 / dur) if dur else None,
                            "bytes_hist": {str(b): int(c) for b, c in zip(*np.unique(m[:, 5], return_counts=True))
                                           if c > n_steps // 4}}

    # innermost engine-thread range per API call
    eng = sorted([r for r in ranges if r[3] == engine_tid], key=lambda r: r[0] - r[1])
    api = sorted([a for a in d["api"] if a[3] == engine_tid and lo <= a[0] < hi])
    api_t = np.array([a[0] for a in api], dtype=np.int64)
    label = ["(none)"] * len(api)
    for s, e, name, _ in eng:  # longest first; inner ranges overwrite
        a0, a1 = np.searchsorted(api_t, s), np.searchsorted(api_t, e)
        for i in range(a0, a1):
            label[i] = name
    d2h_sync_corr = set(mcpy[(mcpy[:, 4] == D2H) & (mcpy[:, 7] != 1)][:, 3].tolist())  # to pageable
    per_range = defaultdict(lambda: {"calls": 0, "cpu_ms": 0.0, "launches": 0, "wait_ms": 0.0, "api_ms": 0.0})
    for s, e, name, g in ranges:
        if g == engine_tid and lo <= s < hi:
            per_range[name]["calls"] += 1
            per_range[name]["cpu_ms"] += (e - s) / 1e6
    api_tot = defaultdict(lambda: [0, 0.0])
    for (s, e, c, _, nm), lab in zip(api, label):
        r = per_range[lab]
        r["api_ms"] += (e - s) / 1e6
        base = nm.split("_v")[0]
        api_tot[base][0] += 1
        api_tot[base][1] += (e - s) / 1e6
        if "Launch" in nm:
            r["launches"] += 1
        if any(b in nm for b in BLOCKING) or ("cudaMemcpyAsync" in nm and c in d2h_sync_corr):
            r["wait_ms"] += (e - s) / 1e6
    ranges_out = {k: {kk: (vv / n_steps) for kk, vv in v.items()}
                  for k, v in sorted(per_range.items(), key=lambda kv: -kv[1]["cpu_ms"])}
    api_out = {k: {"n_per_step": v[0] / n_steps, "ms_per_step": v[1] / n_steps}
               for k, v in sorted(api_tot.items(), key=lambda kv: -kv[1][1])[:15]}

    # per layer windows
    entries = sorted(r for r in ranges if r[2] == "ec: entry" and r[3] == engine_tid and lo <= r[0] < hi)
    loads = sorted(r[0] for r in ranges if r[2] == "ec: load" and r[3] == engine_tid)
    load_t = np.array(loads, dtype=np.int64)
    corr_t = {c: s for s, e, c, g, nm in d["api"]}
    h2d_m = mcpy[mcpy[:, 4] == H2D]
    h2d_launch_t = np.array([corr_t.get(int(c), -1) for c in h2d_m[:, 3]], dtype=np.int64)
    step_arr = np.array(steps, dtype=np.int64)
    layers = []
    for i in range(len(entries) - 1):
        s0, s1 = entries[i][0], entries[i + 1][0]
        if np.searchsorted(step_arr, s0) != np.searchsorted(step_arr, s1):
            continue  # crosses a step boundary (last layer -> sampler etc.)
        has_load = np.searchsorted(load_t, s0) != np.searchsorted(load_t, s1)
        m = (h2d_launch_t >= s0) & (h2d_launch_t < s1)
        layers.append((s0, s1, bool(has_load), int(m.sum()), int(h2d_m[m, 5].sum()),
                       clip_len(sm, s0, s1), clip_len(h2d, s0, s1)))
    lay = np.array([(s1 - s0, hl, n, b, a, c) for s0, s1, hl, n, b, a, c in layers],
                   dtype=np.float64).reshape(-1, 6)
    per_layer = {}
    for cls, mask in (("all_hit", lay[:, 1] == 0), ("miss", lay[:, 1] == 1)):
        x = lay[mask]
        if not len(x):
            continue
        per_layer[cls] = {
            "n_per_step": len(x) / n_steps,
            "wall_ms_median": float(np.median(x[:, 0]) / 1e6), "wall_ms_p95": float(np.percentile(x[:, 0], 95) / 1e6),
            "wall_ms_mean": float(x[:, 0].mean() / 1e6),
            "h2d_copies_mean": float(x[:, 2].mean()), "h2d_mb_mean": float(x[:, 3].mean() / 1e6),
            "sm_ms_mean": float(x[:, 4].mean() / 1e6), "h2d_active_ms_mean": float(x[:, 5].mean() / 1e6),
        }
    # chronological critical path of one median layer per class
    paths = {}
    for cls, want in (("all_hit", False), ("miss", True)):
        cand = [L for L in layers if L[2] == want]
        if not cand:
            continue
        cand.sort(key=lambda L: L[1] - L[0])
        s0, s1 = cand[len(cand) // 2][:2]
        ev = []
        for s, e, name, g in ranges:
            if g == engine_tid and s0 <= s < s1 and name != STEP:
                ev.append(((s - s0) / 1e3, (e - s) / 1e3, "cpu", name))
        for arr, tag in ((kern, "gpu kernel"), (mcpy, "gpu copy")):
            m = arr[(arr[:, 0] >= s0) & (arr[:, 0] < s1)]
            for row in m:
                ev.append(((row[0] - s0) / 1e3, (row[1] - row[0]) / 1e3, tag, f"stream {row[2]}"))
        ev.sort()
        # compress runs of kernels into blocks
        out, blk = [], None
        for t, dur, kind, name in ev:
            if kind == "gpu kernel":
                if blk and t - (blk[0] + blk[1]) < 5:
                    blk[1] = t + dur - blk[0]
                    blk[3] += 1
                    continue
                if blk:
                    out.append(f"{blk[0]:8.1f} us  +{blk[1]:7.1f}  gpu kernels x{blk[3]}")
                blk = [t, dur, kind, 1]
                continue
            if blk:
                out.append(f"{blk[0]:8.1f} us  +{blk[1]:7.1f}  gpu kernels x{blk[3]}")
                blk = None
            out.append(f"{t:8.1f} us  +{dur:7.1f}  {kind}: {name}")
        if blk:
            out.append(f"{blk[0]:8.1f} us  +{blk[1]:7.1f}  gpu kernels x{blk[3]}")
        paths[cls] = {"wall_us": (s1 - s0) / 1e3, "events": out}

    return {
        "n_steps": n_steps, "n_steps_captured": steps_all,
        "step_wall_ms": {"mean": float(step_ms.mean()), "median": float(np.median(step_ms)),
                         "p95": float(np.percentile(step_ms, 95))},
        "timeline_ms_per_step": tl, "copies": copies,
        "layers_per_step": len(layers) / n_steps, "per_layer": per_layer,
        "ranges_per_step": ranges_out, "api_per_step": api_out, "critical_path": paths,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", type=Path)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = analyse(load(to_sqlite(a.report)))
    print(f"steps={res['n_steps']} (of {res['n_steps_captured']} with NVTX) step wall {res['step_wall_ms']}")
    print("timeline ms/step:", {k: round(v, 3) for k, v in res["timeline_ms_per_step"].items()})
    print("copies:", json.dumps(res["copies"]))
    print("per layer:", json.dumps(res["per_layer"], indent=1))
    print(f"{'range':34s} {'calls':>6s} {'cpu ms':>8s} {'wait ms':>8s} {'api ms':>8s} {'launch':>7s}")
    for k, v in res["ranges_per_step"].items():
        print(f"{k[:34]:34s} {v['calls']:6.1f} {v['cpu_ms']:8.3f} {v['wait_ms']:8.3f} {v['api_ms']:8.3f} {v['launches']:7.1f}")
    print("top CUDA APIs/step:")
    for k, v in res["api_per_step"].items():
        print(f"  {k:40s} n={v['n_per_step']:8.1f} ms={v['ms_per_step']:8.3f}")
    for cls, p in res["critical_path"].items():
        print(f"\n--- median {cls} layer ({p['wall_us']:.0f} us) ---")
        print("\n".join(p["events"][:80]))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

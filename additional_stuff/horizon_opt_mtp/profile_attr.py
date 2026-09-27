#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 5d O0: per-step CPU/GPU attribution from an
nsys capture made by `run_cell.py --run-type P` (vLLM NVTX scopes on).

Every CUDA runtime call is attributed to the innermost NVTX range open on its
thread when it was issued; every kernel / memcpy / memset to the call that
launched it (correlation id; graph nodes inherit their `cudaGraphLaunch`).
Per range name it reports, per engine step (a `gpu_model_runner: preprocess`
start): CPU wall (the range's own duration), GPU busy time of the work it
launched, split by stream, and the top kernels. GPU time is summed kernel
duration, not critical-path time: side-stream work overlaps the main stream.

    python profile_attr.py cells/A3g_b1/profile.nsys-rep [--out attr.json]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

NSYS = "/usr/local/cuda-12.9/bin/nsys"
STEP = "gpu_model_runner: preprocess"


def to_sqlite(rep: Path) -> Path:
    db = rep.with_suffix(".sqlite")
    if not db.exists():
        subprocess.run([NSYS, "export", "--type", "sqlite", "--force-overwrite", "true",
                        "-o", str(db), str(rep)], check=True, stdout=subprocess.DEVNULL)
    return db


def has_table(con, name: str) -> bool:
    return con.execute("select 1 from sqlite_master where type='table' and name=?", (name,)).fetchone() is not None


def load(db: Path) -> dict:
    con = sqlite3.connect(db)
    strings = dict(con.execute("select id, value from StringIds"))
    nv = con.execute(
        "select start, end, coalesce(text, ''), textId, globalTid from NVTX_EVENTS "
        "where end is not null and eventType in (59, 60)"
    ).fetchall()
    ranges = [(s, e, t or strings.get(tid, ""), g) for s, e, t, tid, g in nv]
    api = np.array(con.execute(
        "select start, end, correlationId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"
    ).fetchall(), dtype=np.int64).reshape(-1, 4)
    work = []  # (start, end, stream, correlationId, name)
    for s, e, st, c, n in con.execute(
        "select start, end, streamId, correlationId, coalesce(demangledName, shortName) "
        "from CUPTI_ACTIVITY_KIND_KERNEL"
    ):
        work.append((s, e, st, c, strings.get(n, str(n))))
    for tab, label in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
        if has_table(con, tab):
            kind = "copyKind" if label == "memcpy" else "0"
            for s, e, st, c, k in con.execute(
                f"select start, end, streamId, correlationId, {kind} from {tab}"
            ):
                work.append((s, e, st, c, f"[{label} kind={k}]"))
    return {"ranges": ranges, "api": api, "work": work}


def attribute(d: dict) -> dict:
    ranges, api = d["ranges"], d["api"]
    # innermost range per API call: paint longest ranges first
    label = np.full(len(api), -1, dtype=np.int64)
    names = sorted({r[2] for r in ranges})
    nid = {n: i for i, n in enumerate(names)}
    by_tid: dict[int, np.ndarray] = {}
    order = np.lexsort((api[:, 0], api[:, 3]))
    api_s = api[order]
    for tid in np.unique(api_s[:, 3]):
        sel = np.nonzero(api_s[:, 3] == tid)[0]
        by_tid[int(tid)] = sel
    for s, e, name, tid in sorted(ranges, key=lambda r: r[0] - r[1]):  # longest first
        sel = by_tid.get(tid)
        if sel is None:
            continue
        t = api_s[sel, 0]
        lo, hi = np.searchsorted(t, s), np.searchsorted(t, e)
        label[order[sel[lo:hi]]] = nid[name]
    corr_label = dict(zip(api[:, 2].tolist(), label.tolist()))
    steps = sorted(r[0] for r in ranges if r[2] == STEP)
    if len(steps) < 3:
        raise SystemExit(f"only {len(steps)} engine steps captured")
    t_lo, t_hi = steps[1], steps[-1]  # whole steps only
    n_steps = len(steps) - 2
    cpu = defaultdict(float)
    cnt = defaultdict(int)
    for s, e, name, _ in ranges:
        if t_lo <= s < t_hi:
            cpu[name] += (e - s) / 1e6
            cnt[name] += 1
    gpu = defaultdict(lambda: defaultdict(float))
    kern = defaultdict(lambda: defaultdict(float))
    stream_busy = defaultdict(float)
    for s, e, st, c, n in d["work"]:
        if not (t_lo <= s < t_hi):
            continue
        li = corr_label.get(c, -1)
        name = names[li] if li >= 0 else "(no range)"
        dt = (e - s) / 1e6
        gpu[name][st] += dt
        kern[name][n] += dt
        stream_busy[st] += dt
    step_ms = np.diff(np.array(steps, dtype=np.float64)) / 1e6
    out = {
        "n_steps": n_steps,
        "step_wall_ms": {"mean": float(step_ms[1:-1].mean()), "median": float(np.median(step_ms[1:-1]))},
        "stream_busy_ms_per_step": {str(k): v / n_steps for k, v in sorted(stream_busy.items())},
        "ranges": {},
    }
    for name in sorted(set(cpu) | set(gpu), key=lambda n: -(cpu.get(n, 0) + sum(gpu[n].values()))):
        top = sorted(kern[name].items(), key=lambda kv: -kv[1])[:8]
        out["ranges"][name] = {
            "calls_per_step": cnt.get(name, 0) / n_steps,
            "cpu_ms_per_step": cpu.get(name, 0.0) / n_steps,
            "gpu_ms_per_step": {str(k): v / n_steps for k, v in gpu[name].items()},
            "top_kernels_ms_per_step": [[k[:110], v / n_steps] for k, v in top],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", type=Path)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = attribute(load(to_sqlite(a.report)))
    print(f"steps={res['n_steps']} step wall mean={res['step_wall_ms']['mean']:.2f} ms "
          f"median={res['step_wall_ms']['median']:.2f}; stream busy/step: "
          + ", ".join(f"s{k}={v:.2f}" for k, v in res["stream_busy_ms_per_step"].items()))
    print(f"{'range':44s} {'calls':>6s} {'cpu ms':>8s}  gpu ms by stream")
    for name, r in res["ranges"].items():
        g = " ".join(f"s{k}={v:.3f}" for k, v in sorted(r["gpu_ms_per_step"].items()))
        print(f"{name[:44]:44s} {r['calls_per_step']:6.1f} {r['cpu_ms_per_step']:8.3f}  {g}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

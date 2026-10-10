#!/usr/bin/env python3
"""Phase 7H H2: where an engine step's time goes, from an nsys capture
(`run_cell.py --run-type P --nsys-graph-trace graph`) of a bs1 decode run.

Cycles run from one decode step range (`execute_context_0(0)_generation_*`,
engine thread) to the next, so sampling, drafting and scheduling count. Per cycle:
  - wall: step range length, and the gap to the next step (scheduler/output);
  - host time inside each NVTX range name on the engine thread (inclusive;
    ranges of one name never nest), and outside every named range;
  - CUDA runtime API time on the engine thread by call name;
  - GPU busy time (union of kernels+memcpys) per stream, inside the step.
Prints per-step means; `--json` writes them.

    python p7h_profile.py p_l2-c5120/profile.nsys-rep [p_v4k2-c5120/profile.nsys-rep ...]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np


def to_sqlite(rep: Path) -> Path:
    db = rep.with_suffix(".sqlite")
    if not db.exists():
        subprocess.run(["nsys", "export", "--type", "sqlite", "-o", str(db), str(rep)],
                       check=True, capture_output=True)
    return db


def union_len(iv: list[tuple[int, int]]) -> int:
    if not iv:
        return 0
    iv.sort()
    tot, cs, ce = 0, iv[0][0], iv[0][1]
    for s, e in iv[1:]:
        if s > ce:
            tot += ce - cs
            cs, ce = s, e
        elif e > ce:
            ce = e
    return tot + ce - cs


def analyse(rep: Path) -> dict:
    con = sqlite3.connect(to_sqlite(rep))
    q = con.execute
    strings = dict(q("select id, value from StringIds"))
    nv = [(s, e, tid, t if t is not None else strings.get(tid_text, ""))
          for s, e, tid, t, tid_text in
          q("select start, end, globalTid, text, textId from NVTX_EVENTS where end is not null")]
    steps = sorted((s, e, tid) for s, e, tid, t in nv
                   if t.startswith("execute_context_0(0)_generation"))
    if not steps:
        raise SystemExit(f"{rep}: no decode step ranges")
    eng = steps[0][2]
    steps = [(s, e) for s, e, tid in steps if tid == eng]
    # a cycle runs from one decode step's start to the next one's (sampling,
    # drafting, forecast and scheduling sit between the step ranges)
    starts = np.array([s for s, _ in steps[:-1]])
    fwd_ends = np.array([e for _, e in steps[:-1]])
    ends = np.array([s for s, _ in steps[1:]])

    def step_of(t: int) -> int:
        i = int(np.searchsorted(starts, t, side="right")) - 1
        return i if i >= 0 and t < ends[i] else -1

    n = len(starts)
    host = defaultdict(float)
    covered = [[] for _ in range(n)]
    for s, e, tid, t in nv:
        if tid != eng or t.startswith("execute_context") or not t:
            continue
        i = step_of(s)
        if i < 0:
            continue
        host[t] += (min(e, ends[i]) - s) / 1e6
        covered[i].append((s, min(e, ends[i])))
    named = sum(union_len(c) for c in covered) / 1e6
    api = defaultdict(float)
    api_n = defaultdict(int)
    rt = "CUPTI_ACTIVITY_KIND_RUNTIME"
    for s, e, nid in q(f"select start, end, nameId from {rt} where globalTid = ?", (eng,)):
        if step_of(s) >= 0:
            name = strings.get(nid, str(nid))
            api[name] += (e - s) / 1e6
            api_n[name] += 1
    gpu = defaultdict(list)
    for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY",
                  "CUPTI_ACTIVITY_KIND_MEMSET"):
        try:
            rows = q(f"select start, end, streamId from {table}").fetchall()
        except sqlite3.OperationalError:
            continue
        for s, e, st in rows:
            i = step_of(s)
            if i >= 0:
                gpu[f"{table.rsplit('_', 1)[1].lower()}@s{st}"].append((s, e))
    gpu_busy = {k: union_len(v) / 1e6 / n for k, v in gpu.items()}
    all_gpu = union_len([x for v in gpu.values() for x in v]) / 1e6 / n
    wall = float((ends - starts).mean() / 1e6)
    gaps = (ends - fwd_ends) / 1e6
    return {
        "steps": n,
        "step_ms": wall,
        "after_forward_ms": float(gaps.mean()),
        "host_named_ms": named / n,
        "host_unnamed_ms": wall - named / n,
        "host_by_range_ms": {k: v / n for k, v in sorted(host.items(), key=lambda x: -x[1])},
        "api_ms": {k: api[k] / n for k in sorted(api, key=lambda k: -api[k])[:15]},
        "api_calls": {k: api_n[k] / n for k in sorted(api, key=lambda k: -api[k])[:15]},
        "gpu_busy_ms": dict(sorted(gpu_busy.items(), key=lambda x: -x[1])),
        "gpu_busy_any_ms": all_gpu,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+", type=Path)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    res = {r.parent.name: analyse(r) for r in a.reports}
    for name, r in res.items():
        print(f"\n## {name}: {r['steps']} decode cycles, {r['step_ms']:.2f} ms/cycle "
              f"({r['after_forward_ms']:.2f} after the forward), GPU busy {r['gpu_busy_any_ms']:.2f} ms")
        print(f"host in named ranges {r['host_named_ms']:.2f} ms, outside {r['host_unnamed_ms']:.2f} ms")
        print("ranges:", ", ".join(f"{k} {v:.2f}" for k, v in list(r["host_by_range_ms"].items())[:16]))
        print("CUDA API:", ", ".join(f"{k} {v:.2f} ({r['api_calls'][k]:.0f})"
                                     for k, v in r["api_ms"].items()))
        print("GPU busy by stream:", ", ".join(f"{k} {v:.2f}" for k, v in r["gpu_busy_ms"].items()))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

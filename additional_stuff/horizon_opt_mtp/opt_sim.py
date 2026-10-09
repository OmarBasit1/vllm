#!/usr/bin/env python3
"""Offline Belady (OPT) hit rate on a live run's exact demand sequence.

Reads the `step` records of a T-run trace (`VLLM_EXPERT_CACHE_TRACE` with
`VLLM_EXPERT_CACHE_TRACE_ROUTING`): per layer-step, the experts the forward
needed. Replays that sequence through the engine's own cache code
(`replay_forecast.EngineReplay`, i.e. `_GlobalExpertCache` with pinning and
the engine's victim selection) at each capacity, with

  lru  the engine's LRU (decode and prefill); at the trace's own capacity it
       must reproduce the live run's hits exactly (checked when --live-stats
       is given)
  opt  the engine's `BeladyEviction` (decode and prefill): on a miss, evict
       the unpinned resident expert whose next use is farthest away, with
       never-used-again experts first. Demand loads only (no prefetch).

The next-use table is built from the same records, 1-based to match the
replay tick (`bump` increments the tick before advancing the oracle).

    python opt_sim.py CELL/trace.jsonl --capacities 1152 384 --num-layers 30 \
        --num-experts 128 [--live-stats CELL/stats.json --live-capacity 1152] [--out x.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from replay_forecast import EngineReplay  # noqa: E402
from vllm.model_executor.offloader import expert_cache as ec  # noqa: E402


def read_steps(path: str) -> list[tuple[int, list[int], str]]:
    out = []
    with open(path) as f:
        for line in f:
            if '"type": "step"' not in line and '"type":"step"' not in line:
                continue
            r = json.loads(line)
            if r.get("type") == "step" and "needed" in r:
                out.append((r["layer_idx"], r["needed"], r["bucket"]))
    return out


def oracle_table(steps, num_experts: int, path: str) -> None:
    """CSR next-use table (`ec._OracleTable` format); step i is tick i + 1."""
    occ: dict[int, list[int]] = {}
    for i, (layer, gids, _) in enumerate(steps):
        for g in gids:
            occ.setdefault(layer * num_experts + g, []).append(i + 1)
    n_keys = (max(s[0] for s in steps) + 1) * num_experts
    start = np.zeros(n_keys + 1, np.int64)
    for k, v in occ.items():
        start[k + 1] = len(v)
    start = np.cumsum(start)
    flat = np.zeros(start[-1], np.int64)
    for k, v in occ.items():
        flat[start[k]:start[k] + len(v)] = v
    np.savez(path, occ_flat=flat, occ_start=start)


def run(steps, capacity: int, L: int, E: int, policy: str) -> dict:
    ec._ORACLE_TABLE_CACHE.clear()                    # a fresh pointer state per run
    er = EngineReplay(capacity, L, E, ec.create_eviction(policy), ec.create_eviction(policy))
    for layer, gids, bucket in steps:
        er.step(layer, gids, bucket)
    return er.summary()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--capacities", type=int, nargs="+", required=True)
    ap.add_argument("--num-layers", type=int, default=40)
    ap.add_argument("--num-experts", type=int, default=256)
    ap.add_argument("--policies", nargs="+", default=["lru", "opt"])
    ap.add_argument("--live-stats", default="", help="the trace's stats.json, to check the lru replay")
    ap.add_argument("--live-capacity", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    steps = read_steps(a.trace)
    with tempfile.TemporaryDirectory() as td:
        table = os.path.join(td, "oracle.npz")
        oracle_table(steps, a.num_experts, table)
        os.environ["VLLM_EXPERT_CACHE_ORACLE_TABLE"] = table
        res = {"trace": a.trace, "layer_steps": len(steps), "runs": []}
        for cap in a.capacities:
            for pol in a.policies:
                s = run(steps, cap, a.num_layers, a.num_experts, pol)
                s.update(capacity=cap, policy=pol)
                res["runs"].append(s)
                d = s["decode"]
                print(f"cap {cap:5d} {pol:4s}: decode hit {d['hit_rate']:.4f} ({d['hits']} / "
                      f"{d['hits'] + d['misses']}), overall {s['hit_rate']:.4f}  [{time.time() - t0:.0f}s]",
                      flush=True)
    if a.live_stats:
        live = json.loads(Path(a.live_stats).read_text())
        rep = next(r for r in res["runs"] if r["policy"] == "lru" and r["capacity"] == a.live_capacity)
        ld = live.get("bucket", {}).get("decode", {})
        res["lru_vs_live"] = {"replay_decode": [rep["decode"]["hits"], rep["decode"]["misses"]],
                              "live_decode": [ld.get("hits"), ld.get("misses")],
                              "equal": [rep["decode"]["hits"], rep["decode"]["misses"]]
                              == [ld.get("hits"), ld.get("misses")]}
        print("lru replay vs live:", res["lru_vs_live"], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""agents_horizon_opt_MTP 7C: why horizon-OPT barely helps at bs=1, and how
that depends on cache capacity (offline).

Demand: the Stage 9 verify-mode replay (K' verified drafts per step, as
`p7b_sim.py`), closed-loop batching at bs 1/2/4. Per (batch, capacity):

- LRU, OPT (Belady, true future, unlimited look-ahead) and horizon-OPT that
  sees the TRUE demand of the current step and the next H-1 steps
  (H = 1 ~ the live verify forecast, 2 ~ V4). `--recall` adds horizon-OPT
  H=2 with a noisy forecast (true set, each expert swapped for a random
  one of the same layer with probability 1-recall).
- Mechanism (Che's approximation): under LRU an expert survives about T_C
  steps after its last use (T_C = the step gap that splits reuses into
  LRU hits and misses at the simulated hit rate). An LRU miss can be saved
  by a policy that sees H steps ahead only if, when the expert is evicted
  (~T_C steps after its last use), its next use is at most H steps away:
  reuse gap in (T_C, T_C + H]. We report that share of LRU misses.

    python p7c_horizon_capacity.py --per-workload 150 --procs 24 --out x.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from p7b_sim import build, verify_units_ext
from p7_verify_sim import SIM

from expert_cache_sim import predictor as P  # noqa: E402
from expert_cache_sim.simulator import SimConfig, simulate  # noqa: E402
from expert_cache_sim.workload import KIND_DECODE, CompactTrace, make_request_order  # noqa: E402

DEMAND = {}  # batch -> (demand, committed); filled before the fork


def reuse_gaps(demand):
    """Step gap to the previous use of the same expert, for every decode
    reference (inf for a first use). Prefill references count as uses."""
    L = demand.n_layers
    counts = np.diff(demand.step_ptr)
    step = np.repeat(np.arange(len(counts)), counts)
    it = step // L
    key = demand.step_keys.astype(np.int64)
    o = np.lexsort((it, key))
    k2, i2 = key[o], it[o]
    gap = np.full(len(o), np.inf)
    same = k2[1:] == k2[:-1]
    gap[1:][same] = (i2[1:] - i2[:-1])[same]
    dec = demand.iter_kind[i2] == KIND_DECODE
    return gap[dec]


def run(job):
    b, cap, pol, h, rec = job
    demand, comm = DEMAND[b]
    if pol == "lru":
        res = simulate(demand, SimConfig(policy="lru", capacity=cap))
    elif pol == "opt":
        res = simulate(demand, SimConfig(policy="opt", capacity=cap), P.truth(demand))
    else:
        pred = P.truth(demand) if rec >= 1.0 else P.noisy_from_truth(demand, rec, 0.0, 0)
        res = simulate(demand, SimConfig(policy="horizon_opt", capacity=cap, horizon=h), pred)
    dec = demand.iter_kind == KIND_DECODE
    refs = np.diff(demand.step_ptr).reshape(demand.n_iters, demand.n_layers).sum(1)
    miss = np.asarray(res.iter_miss)
    n = int(dec.sum())
    return {"batch": b, "cap": cap, "policy": pol, "horizon": h, "recall": rec,
            "slots": res.capacity_slots, "decode_steps": n,
            "refs_per_step": float(refs[dec].sum() / n),
            "misses_per_step": float(miss[dec].sum() / n),
            "misses_per_token": float(miss[dec].sum() / comm[dec].sum()),
            "tokens_per_step": float(comm[dec].sum() / n),
            "decode_hit_rate": float(1 - miss[dec].sum() / refs[dec].sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", nargs="+", default=["verify_codegen", "verify_sharegpt", "verify_wildchat"])
    ap.add_argument("--per-workload", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--cap", type=float, nargs="+", default=[0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60])
    ap.add_argument("--horizon", type=int, nargs="+", default=[1, 2, 3, 5, 10, 20, 50])
    ap.add_argument("--recall", type=float, default=0.7)
    ap.add_argument("--recall-horizon", type=int, nargs="+", default=[2],
                    help="horizons that also run with the noisy (--recall) forecast")
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    traces = [CompactTrace.load(SIM / "data" / "compact" / "stage9" / f"{w}.npz") for w in a.workload]
    order = make_request_order(traces, None, a.seed, a.per_workload)
    units = [verify_units_ext(traces[ti], r, a.k) for ti, r in order]
    gaps = {}
    for b in a.batch:
        demand, comm, _, _ = build(units, b)
        DEMAND[b] = (demand, comm)
        gaps[b] = reuse_gaps(demand)
    print(f"{len(order)} requests, demand built ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    jobs = []
    for b in a.batch:
        for cap in a.cap:
            jobs += [(b, cap, "lru", 0, 1.0), (b, cap, "opt", 0, 1.0)]
            jobs += [(b, cap, "horizon_opt", h, 1.0) for h in a.horizon]
            if a.recall < 1.0:
                jobs += [(b, cap, "horizon_opt", h, a.recall) for h in a.recall_horizon]
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(run, jobs)):
            rows.append(r)
            print(f"[{i + 1}/{len(jobs)} {time.time() - t0:.0f}s] {json.dumps(r)}", file=sys.stderr, flush=True)
    # Che's approximation per (batch, capacity): the LRU hit rate splits the
    # sorted reuse gaps into hits (shortest) and misses; T_C = the gap at the
    # split. Rescuable within H = misses whose gap is at most T_C + H.
    mech = []
    for b in a.batch:
        g = np.sort(gaps[b])
        for cap in a.cap:
            lru = next(r for r in rows if r["batch"] == b and r["cap"] == cap and r["policy"] == "lru")
            hits = int(round(lru["decode_hit_rate"] * len(g)))
            n_miss = max(len(g) - hits, 1)
            tc = float(g[hits])
            row = {"batch": b, "cap": cap, "T_C_steps": tc, "lru_hit_rate": lru["decode_hit_rate"],
                   "cold_miss_share": float((~np.isfinite(g)).sum() / n_miss)}
            for h in a.horizon:
                row[f"rescuable_H{h}"] = float((np.searchsorted(g, tc + h, "right") - hits) / n_miss)
            mech.append(row)
    pct = {b: {q: float(np.percentile(gaps[b][np.isfinite(gaps[b])], q)) for q in (50, 75, 90, 95, 99)} for b in a.batch}
    Path(a.out).write_text(json.dumps({"args": vars(a), "rows": rows, "mechanism": mech, "gap_percentiles": pct}, indent=1))
    print(f"done {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()

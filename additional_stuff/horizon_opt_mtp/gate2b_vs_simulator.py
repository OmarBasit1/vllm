#!/usr/bin/env python3
"""agents_horizon_opt_MTP PLAN Gate 2b: D11 replay vs `simulator_for_caching`.

Both implementations consume the SAME objects: the simulator's Stage 9
draft-only demand (`build_sequential` / `build_batched`) and its trained-model
`BlockStream` (`sim_stage9_trained_heldout.build_blocks`). The simulator runs
`simulate()`; the replay converts each block to a uint16 depth mask installed
at its iteration's layer 0 (`T0 = t*40`, the engine tick there) and drives
the engine's own `_GlobalExpertCache` + `HorizonOPTEviction` through
`replay_forecast.EngineReplay`. Every step uses the horizon-OPT policy, as in
the simulator.

  --tiebreak key   ties by lower key id (the simulator's rule): must match
                   exactly
  --tiebreak slot  the engine's native order: the residual is tie order only

    python gate2b_vs_simulator.py --subset test --batch 1 --horizon 4 --tiebreak key slot
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SIM = Path("/export2/obasit/ClusterMoE/simulator_for_caching")
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import replay_forecast as rf  # noqa: E402
import sim_stage9_draft_only_baselines as base  # noqa: E402
import sim_stage9_trained_heldout as held  # noqa: E402
from expert_cache_sim.simulator import SimConfig, simulate  # noqa: E402
from expert_cache_sim.workload import CompactTrace, build_batched, build_sequential  # noqa: E402

L, E = 40, 256


def engine_replay(demand, blocks, capacity: int, tiebreak_key: bool) -> dict:
    ev = rf.HorizonOPTEviction(tiebreak_key_id=tiebreak_key)
    er = rf.EngineReplay(capacity, L, E, ev)
    bi = {int(t): b for b, t in enumerate(blocks.blk_iter)}
    sp, sk = demand.step_ptr, demand.step_keys
    t0 = time.time()
    for t in range(demand.n_iters):
        b = bi.get(t)
        if b is not None:
            lo, hi = int(blocks.blk_ptr[b]), int(blocks.blk_ptr[b + 1])
            keys = blocks.ent_key[lo:hi].astype(np.int64)
            depth = blocks.ent_step[lo:hi].astype(np.int64) // L - t
            assert (depth >= 0).all() and (depth < 16).all()
            mask = np.zeros(L * E, np.uint16)
            np.bitwise_or.at(mask, keys, (1 << depth).astype(np.uint16))
            er.install(mask, t * L)
        for layer in range(L):
            s = t * L + layer
            k = sk[sp[s]:sp[s + 1]]
            er.step(layer, (k - layer * E).tolist(), "decode")
        if t and t % 20000 == 0:
            print(f"  replay {t}/{demand.n_iters} iterations, {time.time()-t0:.0f}s", flush=True)
    return {"hits": er.hits["decode"], "refs": er.hits["decode"] + er.misses["decode"],
            "seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="test", choices=sorted(held.SUBSETS))
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--horizon", type=int, nargs="+", default=[4])
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--capacity", type=int, default=3072)
    ap.add_argument("--tiebreak", nargs="+", default=["key", "slot"], choices=["key", "slot"])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    workloads = list(base.DEFAULT_WORKLOADS)
    traces = [CompactTrace.load(base.DEFAULT_DATA / f"{n}.npz") for n in workloads]
    order = held.select_order(traces, workloads, a.subset)
    fetch = held.Fetch("trained", traces, workloads, a.m)
    results = []
    for batch in a.batch:
        demand = (build_sequential(traces, order, mode="ar", spec_k=8, include_mtp=False) if batch == 1
                  else build_batched(traces, order, batch, mode="ar", spec_k=8, include_mtp=False))
        for h in a.horizon:
            blocks = held.build_blocks(traces, order, demand.n_iters, h, batch, fetch)
            cfg = SimConfig(policy="horizon_opt", horizon=None, horizon_unit="layer",
                            capacity=a.capacity, engine="heap")
            r = simulate(demand, cfg, blocks)
            sim_hits = int(round(r.hit_rate_target * demand.n_refs))
            print(f"batch={batch} H={h}: simulator hit_rate_target={r.hit_rate_target:.6f} "
                  f"({demand.n_iters} iterations, {demand.n_refs} refs)", flush=True)
            for tb in a.tiebreak:
                rep = engine_replay(demand, blocks, a.capacity, tb == "key")
                hr = rep["hits"] / rep["refs"]
                rec = {"subset": a.subset, "requests": len(order), "batch": batch, "H": h, "m": a.m,
                       "tiebreak": tb, "sim_hit_rate": r.hit_rate_target, "sim_hits": sim_hits,
                       "replay_hit_rate": hr, "replay_hits": rep["hits"], "refs": rep["refs"],
                       "delta_pp": round(100 * (hr - r.hit_rate_target), 5),
                       "hit_count_diff": rep["hits"] - sim_hits, "replay_seconds": rep["seconds"]}
                results.append(rec)
                print(json.dumps(rec), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

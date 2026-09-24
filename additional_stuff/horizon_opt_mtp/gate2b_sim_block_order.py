#!/usr/bin/env python3
"""Gate 2b residual at batch >= 2: simulator_for_caching build_blocks emits
entries NOT ascending by step within a block (contribution-major), which
run_kernel_blocks cursor assumes; stale pnext over-protects consumed keys.
Re-simulating with entries sorted by step reproduces the engine replay exactly."""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import gate2b_vs_simulator as g
from expert_cache_sim.blocks import BlockStream
from expert_cache_sim.simulator import SimConfig, simulate
from expert_cache_sim.workload import CompactTrace, build_batched
traces = [CompactTrace.load(g.base.DEFAULT_DATA / f"{n}.npz") for n in g.base.DEFAULT_WORKLOADS]
order = g.held.select_order(traces, list(g.base.DEFAULT_WORKLOADS), "test")
fetch = g.held.Fetch("trained", traces, list(g.base.DEFAULT_WORKLOADS), 8)
demand = build_batched(traces, order, 2, mode="ar", spec_k=8, include_mtp=False)
b = g.held.build_blocks(traces, order, demand.n_iters, 4, 2, fetch)
blk = np.repeat(np.arange(len(b.blk_iter)), np.diff(b.blk_ptr))
bad = np.flatnonzero((np.diff(b.ent_step) < 0) & (blk[1:] == blk[:-1]))
print("descending steps inside a block:", len(bad), "blocks affected:", len(np.unique(blk[bad + 1])))
cfg = SimConfig(policy="horizon_opt", horizon=None, horizon_unit="layer", capacity=3072, engine="heap")
r0 = simulate(demand, cfg, b)
o = np.lexsort((b.ent_step, blk))  # stable sort by step within each block
b2 = BlockStream(b.blk_iter, b.blk_ptr, b.ent_step[o], b.ent_key[o], dict(b.meta))
r1 = simulate(demand, cfg, b2)
for name, r in (("as built", r0), ("sorted", r1)):
    print(f"{name:9s} hits={int(round(r.hit_rate_target * demand.n_refs))} hit_rate={r.hit_rate_target:.6f}")

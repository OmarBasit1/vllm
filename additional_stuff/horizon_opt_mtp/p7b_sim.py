#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 7B-0: offline estimate of horizon-OPT with
verified drafts (MTP spec decode) against LRU.

Demand: the Stage 9 verify-mode replay of `p7_verify_sim.py` (K' drafts per
step, rejected rows executed, closed-loop batching). Forecasts are rolling
blocks (`BlockStream`, one per decode iteration, visible until the next):

- `lru`         : no forecast.
- `v1`          : the block at decode iteration t covers iteration t's own
                  rows (bonus + K' drafts: all tokens are known when the step
                  starts; the forecast predicts their routing).
- `v2`          : v1 + the drafter's continuation past the verify window
                  (recorded chain rows 1+K'..6 after the step's first row,
                  target routing along the recorded chain) mapped to t+1.
                  Right when the step accepts everything, off-path otherwise.
- `h2`          : v1 + the TRUE rows of iteration t+1 (upper bound of any
                  beyond-window forecast).

Forecast rows are target-routing oracles; `--recall r` replaces each
forecast (step, expert) with a random expert of the same layer with
probability 1-r (keeps the set size: top-k predictions that miss). Prefill /
mixed iterations get an empty block (the engine forecasts decode only).
Policy with a forecast: the simulator's `horizon_opt` (forecast-protected
first, LRU otherwise).

    python p7b_sim.py --k 1 2 3 4 5 6 --batch 1 2 4 --recall 1.0 0.7 --out x.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from p7_verify_sim import SIM, ar_units  # noqa: F401  (sets sys.path)

from expert_cache_sim.blocks import blocks_from_bits  # noqa: E402
from expert_cache_sim.simulator import SimConfig, simulate  # noqa: E402
from expert_cache_sim.workload import (  # noqa: E402
    KIND_DECODE,
    KIND_MIXED,
    KIND_PREFILL,
    NUM_LAYERS,
    WORDS,
    CompactTrace,
    _finish,
    make_request_order,
    topk_to_bits,
)

DRAFT_DEPTH = 6  # the drafter's full chain in V2


def verify_units_ext(tr: CompactTrace, r: int, k: int):
    """As p7_verify_sim.verify_units, plus per unit the routing of the
    drafter's continuation past the verify window (V2 forecast rows)."""
    lo, hi = map(int, tr.req_iter_ptr[r:r + 2])
    remaining = tr.decode_limit(r)
    L = NUM_LAYERS
    zero = np.zeros((L, WORDS), np.uint64)
    bits, kind, rows, comm, ext = [], [], [], [], []
    for idx in range(lo, hi):
        a, b = map(int, tr.iter_tok_ptr[idx:idx + 2])
        if tr.iter_is_prefill[idx]:
            bits.append(topk_to_bits(tr.tok_topk[a:b]))
            kind.append(KIND_PREFILL); rows.append(b - a); comm.append(0); ext.append(zero)
            continue
        live = min(remaining, 1 + int(tr.iter_num_accepted[idx]))
        remaining -= live
        d = 0
        while d < live:
            executed = min(1 + k, b - a - d)
            committed = min(executed, live - d)
            bits.append(topk_to_bits(tr.tok_topk[a + d:a + d + executed]))
            e_lo, e_hi = a + d + executed, min(b, a + d + 1 + DRAFT_DEPTH)
            ext.append(topk_to_bits(tr.tok_topk[e_lo:e_hi]) if e_hi > e_lo else zero)
            kind.append(KIND_DECODE); rows.append(executed); comm.append(committed)
            d += committed
    return (np.stack(bits), np.array(kind, np.uint8), np.array(rows, np.int32),
            np.array(comm, np.int32), np.stack(ext))


def build(units, batch: int):
    """Closed-loop batching (as the simulator's `build_batched`), also summing
    committed tokens and OR-ing the V2 continuation rows per iteration."""
    L = NUM_LAYERS
    total = sum(len(u[1]) for u in units)
    cap = total // max(batch, 1) + max(len(u[1]) for u in units) + 1
    bits = np.zeros((cap, L, WORDS), np.uint64)
    ext = np.zeros((cap, L, WORDS), np.uint64)
    kind = np.zeros(cap, np.uint8)
    ntok = np.zeros(cap, np.int32)
    nreq = np.zeros(cap, np.int16)
    comm = np.zeros(cap, np.int32)
    slots = [None] * batch
    nxt = t = 0
    while True:
        for s in range(batch):
            if slots[s] is None and nxt < len(units):
                slots[s] = (nxt, 0)
                nxt += 1
        active = [s for s in range(batch) if slots[s] is not None]
        if not active:
            break
        pre = dec = False
        for s in active:
            ui, j = slots[s]
            ub, uk, ur, uc, ue = units[ui]
            bits[t] |= ub[j]
            ext[t] |= ue[j]
            ntok[t] += ur[j]
            comm[t] += uc[j]
            if uk[j] == KIND_PREFILL:
                pre = True
            else:
                dec = True
            j += 1
            slots[s] = (ui, j) if j < len(uk) else None
        kind[t] = KIND_MIXED if (pre and dec) else (KIND_PREFILL if pre else KIND_DECODE)
        nreq[t] = len(active)
        t += 1
    demand = _finish(bits[:t], kind[:t], ntok[:t], nreq[:t], {"batch": batch})
    return demand, comm[:t], bits[:t], ext[:t]


def make_blocks(demand, bits, ext, mode: str, recall: float, rng):
    n, L = demand.n_iters, demand.n_layers
    dec = demand.iter_kind == KIND_DECODE
    width = np.zeros(n, np.int64)
    rows = []
    for t in range(n):
        if not dec[t]:
            continue
        rows.append(bits[t])
        width[t] = 1
        if t + 1 < n and mode in ("v2", "h2"):
            rows.append(ext[t] if mode == "v2" else bits[t + 1])
            width[t] = 2
    blk = blocks_from_bits(np.arange(n), width, np.stack(rows), L, meta={"kind": mode})
    if recall < 1.0:
        swap = rng.random(len(blk.ent_key)) >= recall
        layer = blk.ent_key[swap] // 256
        blk.ent_key[swap] = (layer * 256 + rng.integers(0, 256, swap.sum())).astype(np.int32)
    return blk


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", nargs="+", default=["verify_codegen", "verify_sharegpt", "verify_wildchat"])
    ap.add_argument("--per-workload", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--cap", type=float, default=0.30)
    ap.add_argument("--modes", nargs="+", default=["v1", "v2", "h2"])
    ap.add_argument("--recall", type=float, nargs="+", default=[1.0, 0.7])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    traces = [CompactTrace.load(SIM / "data" / "compact" / "stage9" / f"{w}.npz") for w in a.workload]
    order = make_request_order(traces, None, a.seed, a.per_workload)
    print(f"{len(order)} requests ({time.time() - t0:.1f}s)", file=sys.stderr)
    rows = []
    for b in a.batch:
        for k in a.k:
            t1 = time.time()
            units = [verify_units_ext(traces[ti], r, k) for ti, r in order]
            demand, comm, bits, ext = build(units, b)
            dec = demand.iter_kind == KIND_DECODE
            refs = np.diff(demand.step_ptr).reshape(demand.n_iters, demand.n_layers).sum(1)
            n = int(dec.sum())
            runs = [("lru", 1.0, None)] + [(m, r, m) for m in a.modes for r in a.recall]
            for name, rec, mode in runs:
                if mode == "v2" and k >= DRAFT_DEPTH:
                    continue
                rng = np.random.default_rng(a.seed)
                if mode is None:
                    res = simulate(demand, SimConfig(policy="lru", capacity=a.cap))
                else:
                    blk = make_blocks(demand, bits, ext, mode, rec, rng)
                    res = simulate(demand, SimConfig(policy="horizon_opt", capacity=a.cap), blk)
                miss = np.asarray(res.iter_miss)
                row = {"k": k, "batch": b, "cap": a.cap, "forecast": name, "recall": rec,
                       "decode_steps": n,
                       "committed_per_req_step": float((comm[dec] / demand.iter_nreq[dec]).mean()),
                       "refs_per_step": float(refs[dec].sum() / n),
                       "misses_per_step": float(miss[dec].sum() / n),
                       "misses_per_token": float(miss[dec].sum() / comm[dec].sum()),
                       "decode_hit_rate": float(1 - miss[dec].sum() / refs[dec].sum())}
                rows.append(row)
                print(json.dumps(row), flush=True)
            print(f"  k={k} b={b} {time.time() - t1:.1f}s", file=sys.stderr)
    if a.out:
        Path(a.out).write_text(json.dumps({"args": vars(a), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

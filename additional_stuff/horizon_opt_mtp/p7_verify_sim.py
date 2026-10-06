#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 7A-0: offline estimate of verified
speculative decoding with the LRU expert cache.

Replays Stage 9 verify-mode traces (K=8, greedy verification) through the
simulator's LRU cache as if the engine verified only K' drafts per step.
Step boundaries are re-derived along each recorded iteration's committed
tokens, generalising the simulator's K'=1 rule (`_request_chain_units`):
a step executes the bonus row plus up to K' draft rows (rejected rows
included, since verification runs them) and commits the accepted prefix + 1.
The drafter's continuation along the recorded chain stands in for the
proposal a K'-step drafter would make from that position. At the end of a
fully accepted recorded chain a step may execute fewer than 1+K' rows
(slight under-estimate of demand). AR (K'=0) uses the simulator's exact
autoregressive reconstruction.

Per (K', batch, capacity): decode steps, committed tokens and routed rows
per step, unique expert references and LRU misses per step and per
committed token. `--fit` adds a step-time model fitted to measured A1-fast
TPOT: step_ms = F + a*refs + m*misses + drafter_ms_per_draft*K'.

    python p7_verify_sim.py --per-workload 200 --k 0 1 2 3 4 5 6 --batch 1 2 4 --out x.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SIM = Path("/export2/obasit/ClusterMoE/simulator_for_caching")
sys.path.insert(0, str(SIM))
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
    request_units,
    topk_to_bits,
)


def verify_units(tr: CompactTrace, r: int, k: int):
    """Units (bits [n, L, WORDS], kind, rows, committed) for K' = k drafts."""
    lo, hi = map(int, tr.req_iter_ptr[r:r + 2])
    remaining = tr.decode_limit(r)
    bits, kind, rows, comm = [], [], [], []
    for idx in range(lo, hi):
        a, b = map(int, tr.iter_tok_ptr[idx:idx + 2])
        if tr.iter_is_prefill[idx]:
            bits.append(topk_to_bits(tr.tok_topk[a:b]))
            kind.append(KIND_PREFILL); rows.append(b - a); comm.append(0)
            continue
        live = min(remaining, 1 + int(tr.iter_num_accepted[idx]))
        remaining -= live
        d = 0
        while d < live:
            executed = min(1 + k, b - a - d)
            committed = min(executed, live - d)
            bits.append(topk_to_bits(tr.tok_topk[a + d:a + d + executed]))
            kind.append(KIND_DECODE); rows.append(executed); comm.append(committed)
            d += committed
    L = NUM_LAYERS
    return (np.stack(bits) if bits else np.zeros((0, L, WORDS), np.uint64),
            np.array(kind, np.uint8), np.array(rows, np.int32), np.array(comm, np.int32))


def ar_units(tr: CompactTrace, r: int):
    u = request_units(tr, r, mode="ar")
    comm = np.where(u.kind == KIND_DECODE, 1, 0).astype(np.int32)
    return u.bits, u.kind, u.ntok, comm


def build(units, batch: int):
    """Closed-loop batching as the simulator's `build_batched`, also summing
    committed tokens per global iteration."""
    L = NUM_LAYERS
    total = sum(len(u[1]) for u in units)
    cap = total // max(batch, 1) + max(len(u[1]) for u in units) + 1
    bits = np.zeros((cap, L, WORDS), np.uint64)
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
            ub, uk, ur, uc = units[ui]
            bits[t] |= ub[j]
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
    return demand, comm[:t]


def run(traces, order, k: int, batch: int, caps: list[float]) -> list[dict]:
    units = [ar_units(traces[ti], r) if k == 0 else verify_units(traces[ti], r, k) for ti, r in order]
    demand, comm = build(units, batch)
    L = demand.n_layers
    step_refs = np.diff(demand.step_ptr).reshape(demand.n_iters, L).sum(1)
    dec = demand.iter_kind == KIND_DECODE
    out = []
    for cap in caps:
        res = simulate(demand, SimConfig(policy="lru", capacity=cap))
        miss = np.asarray(res.iter_miss)
        n = int(dec.sum())
        out.append({
            "k": k, "batch": batch, "cap": cap, "decode_steps": n,
            "committed_per_step": float(comm[dec].sum() / n),
            "committed_per_req_step": float((comm[dec] / demand.iter_nreq[dec]).mean()),
            "rows_per_step": float(demand.iter_ntok[dec].sum() / n),
            "refs_per_step": float(step_refs[dec].sum() / n),
            "misses_per_step": float(miss[dec].sum() / n),
            "misses_per_token": float(miss[dec].sum() / comm[dec].sum()),
            "refs_per_token": float(step_refs[dec].sum() / comm[dec].sum()),
            "decode_hit_rate": float(1 - miss[dec].sum() / step_refs[dec].sum()),
            "reqs_per_step": float(demand.iter_nreq[dec].mean()),
        })
    return out


def fit(rows: list[dict], measured: dict[int, float], m_fixed: float | None):
    """F, a (, m) from AR rows at cap 0.30 against measured A1-fast TPOT."""
    ar = {r["batch"]: r for r in rows if r["k"] == 0 and r["cap"] == 0.30}
    bs = sorted(b for b in measured if b in ar)
    if m_fixed is None:
        A = np.array([[1, ar[b]["refs_per_step"], ar[b]["misses_per_step"]] for b in bs])
        y = np.array([measured[b] for b in bs])
        F, a, m = np.linalg.lstsq(A, y, rcond=None)[0]
    else:
        A = np.array([[1, ar[b]["refs_per_step"]] for b in bs])
        y = np.array([measured[b] - m_fixed * ar[b]["misses_per_step"] for b in bs])
        (F, a), m = np.linalg.lstsq(A, y, rcond=None)[0], m_fixed
    return float(F), float(a), float(m)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", nargs="+", default=["verify_codegen", "verify_sharegpt", "verify_wildchat"])
    ap.add_argument("--per-workload", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--cap", type=float, nargs="+", default=[0.30, 0.50])
    ap.add_argument("--drafter-ms", type=float, default=1.95,
                    help="critical-path drafter cost per draft step (A2g - A1-fast at bs=1, K=6: 11.7 ms / 6)")
    ap.add_argument("--measured", default="1:40.92,2:68.58,4:134.78",
                    help="A1-fast TPOT at 30%% by batch (final30 grid) for the fit")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    traces = [CompactTrace.load(SIM / "data" / "compact" / "stage9" / f"{w}.npz") for w in a.workload]
    order = make_request_order(traces, None, a.seed, a.per_workload)
    print(f"{len(order)} requests from {a.workload} ({time.time() - t0:.1f}s)", file=sys.stderr)
    rows = []
    for b in a.batch:
        for k in a.k:
            t1 = time.time()
            for r in run(traces, order, k, b, a.cap):
                rows.append(r)
                print(json.dumps(r), flush=True)
            print(f"  k={k} b={b} {time.time() - t1:.1f}s", file=sys.stderr)
    measured = {int(x.split(":")[0]): float(x.split(":")[1]) for x in a.measured.split(",")}
    fits = {"m_fixed_0.26": fit(rows, measured, 0.26), "free": fit(rows, measured, None)}
    pred = []
    for name, (F, aa, m) in fits.items():
        for r in rows:
            if r["cap"] != 0.30:
                continue
            step = F + aa * r["refs_per_step"] + m * r["misses_per_step"] + a.drafter_ms * r["k"]
            pred.append({"fit": name, "k": r["k"], "batch": r["batch"], "step_ms": step,
                         "tpot_ms": step / r["committed_per_req_step"]})
    summary = {"args": vars(a), "fits": fits, "rows": rows, "pred": pred}
    for name, (F, aa, m) in fits.items():
        print(f"\nfit {name}: F={F:.2f} ms a={aa * 1e3:.2f} us/ref m={m:.3f} ms/miss", file=sys.stderr)
        for b in a.batch:
            line = " ".join(f"K{p['k']}:{p['tpot_ms']:.1f}" for p in pred if p["fit"] == name and p["batch"] == b)
            print(f"  bs={b} predicted TPOT {line}", file=sys.stderr)
    if a.out:
        Path(a.out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

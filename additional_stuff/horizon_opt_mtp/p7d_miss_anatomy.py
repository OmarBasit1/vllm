#!/usr/bin/env python3
"""agents_horizon_opt_MTP 7D-2: anatomy of decode misses, draft-only bs=1.

For every miss, look back at the moment its expert was last evicted (same
replay as `p7d_rare_experts.replay`, with the trained forecast blocks always
tracked). Classes:

- cold      : the expert was never resident before (no eviction to blame);
- reachable : the miss came within the forecast window of the eviction
              (miss iteration <= eviction iteration + H-1), split by whether
              the forecast in force at the eviction predicted the expert
              (predicted = evicted anyway; not predicted = predictor miss);
- beyond    : the miss came later than the window (no H-step forecast can
              know at eviction time).

Runs LRU (forecast only observed) and trained horizon-OPT, at 30% by
default; tables per "times used in the request" bin.

    python p7d_miss_anatomy.py --out x.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

from p7d_rare_experts import COUNT_BINS, INF, OUT, L, E, base, held  # noqa: F401
from expert_cache_sim.workload import KIND_DECODE, CompactTrace, build_sequential  # noqa: E402


@njit(cache=True)
def replay_evict(step_ptr, step_keys, n_iters, capacity, n_keys, score_lru, blk_iter, blk_ptr, ent_step, ent_key):
    """Rolling-block replay; score_lru=True evicts by LRU while still tracking
    the forecast. Per reference: hit, and for misses the iteration of the
    expert's last eviction (-1 = cold) and whether the forecast in force then
    predicted it."""
    n_steps = n_iters * L
    n_ref = step_keys.shape[0]
    hit = np.zeros(n_ref, np.uint8)
    ev_iter = np.full(n_ref, -1, np.int64)
    ev_pred = np.zeros(n_ref, np.uint8)
    slot_of = np.full(n_keys, -1, np.int64)
    slot_key = np.full(capacity, -1, np.int64)
    last_used = np.full(n_keys, -1, np.int64)
    pin = np.full(n_keys, -1, np.int64)
    pnext = np.full(n_keys, INF, np.int64)
    k_ev_iter = np.full(n_keys, -1, np.int64)
    k_ev_pred = np.zeros(n_keys, np.uint8)
    free = np.empty(capacity, np.int64)
    for i in range(capacity):
        free[i] = capacity - 1 - i
    n_free = capacity
    ent_next = np.full(ent_key.shape[0], -1, np.int64)
    first = np.full(n_keys, -1, np.int64)
    nb = 0
    cur_lo = 0
    cur_hi = 0
    cursor = 0
    n_blocks = blk_iter.shape[0]
    for s in range(n_steps):
        t = s // L
        l = s - t * L
        if l == 0 and nb < n_blocks and blk_iter[nb] == t:
            for i in range(cur_lo, cur_hi):
                pnext[ent_key[i]] = INF
            lo = blk_ptr[nb]
            hi = blk_ptr[nb + 1]
            for i in range(hi - 1, lo - 1, -1):
                k = ent_key[i]
                ent_next[i] = first[k]
                first[k] = i
            for i in range(lo, hi):
                k = ent_key[i]
                if first[k] >= 0:
                    pnext[k] = ent_step[first[k]]
                    first[k] = -1
            cur_lo = lo
            cur_hi = hi
            cursor = lo
            nb += 1
        a = step_ptr[s]
        b = step_ptr[s + 1]
        n_miss = 0
        for i in range(a, b):
            k = step_keys[i]
            pin[k] = s
            last_used[k] = s
            if slot_of[k] >= 0:
                hit[i] = 1
            else:
                n_miss += 1
                ev_iter[i] = k_ev_iter[k]
                ev_pred[i] = k_ev_pred[k]
        need = n_miss - n_free
        while need > 0:
            best = -1
            bs = 0
            for slot in range(capacity):
                k = slot_key[slot]
                if k < 0 or pin[k] == s:
                    continue
                p = pnext[k]
                if score_lru:
                    sc = last_used[k]
                else:
                    sc = -p if p < INF else OUT + last_used[k]
                if best < 0 or sc < bs or (sc == bs and k < best):
                    best = k
                    bs = sc
            if best < 0:
                break
            k_ev_iter[best] = t
            k_ev_pred[best] = 1 if pnext[best] < INF else 0
            slot = slot_of[best]
            slot_key[slot] = -1
            slot_of[best] = -1
            free[n_free] = slot
            n_free += 1
            need -= 1
        for i in range(a, b):
            k = step_keys[i]
            if slot_of[k] < 0 and n_free > 0:
                n_free -= 1
                slot = free[n_free]
                slot_key[slot] = k
                slot_of[k] = slot
        while cursor < cur_hi and ent_step[cursor] <= s:
            if ent_step[cursor] == s:
                k = ent_key[cursor]
                nx = ent_next[cursor]
                pnext[k] = ent_step[nx] if nx >= 0 else INF
            cursor += 1
    return hit, ev_iter, ev_pred


STATE = {}


def run(score_lru):
    d, blk = STATE["demand"], STATE["blocks"]
    t0 = time.time()
    out = replay_evict(d.step_ptr, d.step_keys, d.n_iters, STATE["capacity"], d.n_keys, score_lru,
                       blk.blk_iter, blk.blk_ptr, blk.ent_step, blk.ent_key)
    return score_lru, out, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="heldout", choices=sorted(held.SUBSETS))
    ap.add_argument("--cap", type=float, default=0.30)
    ap.add_argument("--horizon", type=int, default=7)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    workloads = list(base.DEFAULT_WORKLOADS)
    traces = [CompactTrace.load(base.DEFAULT_DATA / f"{w}.npz") for w in workloads]
    order = held.select_order(traces, workloads, a.subset)
    if a.limit:
        order = order[:a.limit]
    demand = build_sequential(traces, order, mode="ar", spec_k=8, include_mtp=False)
    n_units = []
    for ti, r in order:
        tr = traces[ti]
        lo, hi = map(int, tr.req_iter_ptr[r:r + 2])
        pre = int(tr.iter_is_prefill[lo:hi].sum())
        n_units.append((pre, min(hi - lo - pre, tr.decode_limit(r))))
    assert sum(p + q for p, q in n_units) == demand.n_iters
    counts = np.diff(demand.step_ptr)
    keys = demand.step_keys.astype(np.int64)
    ref_iter = np.repeat(np.arange(len(counts)), counts) // L
    ref_dec = demand.iter_kind[ref_iter] == KIND_DECODE
    ref_count = np.zeros(len(keys), np.int64)
    it0 = 0
    for p, q in n_units:
        d0, d1 = demand.step_ptr[(it0 + p) * L], demand.step_ptr[(it0 + p + q) * L]
        dk = keys[d0:d1]
        ref_count[d0:d1] = np.bincount(dk, minlength=L * E)[dk]
        it0 += p + q
    STATE["demand"] = demand
    STATE["capacity"] = int(round(a.cap * L * E))
    STATE["blocks"] = held.build_blocks(traces, order, demand.n_iters, a.horizon, 1,
                                        held.Fetch("trained", traces, workloads, a.m))
    print(f"{len(order)} requests, blocks built ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    res = {}
    with mp.get_context("fork").Pool(2) as pool:
        for score_lru, out, sec in pool.imap_unordered(run, [True, False]):
            res["lru" if score_lru else "trained"] = out
            print(f"{'lru' if score_lru else 'trained'} done ({sec:.0f}s)", file=sys.stderr, flush=True)

    tables = {}
    for pol, (hit, ev_iter, ev_pred) in res.items():
        miss = ref_dec & (hit == 0)
        gap = ref_iter - ev_iter  # iterations (= tokens) from eviction to the miss
        cold = miss & (ev_iter < 0)
        warm = miss & (ev_iter >= 0)
        reach = warm & (gap <= a.horizon - 1)
        beyond = warm & (gap > a.horizon - 1)
        tab = {}
        for name, lo, hi in [("all", 1, 1 << 30)] + [(f"{lo}-{hi}" if hi < 1 << 29 else f"{lo}+", lo, hi)
                                                   for lo, hi in COUNT_BINS]:
            sel = (ref_count >= lo) & (ref_count <= hi)
            nm = int((miss & sel).sum())
            g = gap[warm & sel]
            tab[name] = {
                "misses": nm, "hit_rate": float(1 - nm / max(int((ref_dec & sel).sum()), 1)),
                "cold": int((cold & sel).sum()) / max(nm, 1),
                "reachable_predicted": int((reach & sel & (ev_pred == 1)).sum()) / max(nm, 1),
                "reachable_not_predicted": int((reach & sel & (ev_pred == 0)).sum()) / max(nm, 1),
                "beyond_window": int((beyond & sel).sum()) / max(nm, 1),
                "evict_to_return_tokens_pct": {q: float(np.percentile(g, q)) for q in (10, 25, 50, 75, 90)} if len(g) else {},
            }
        tables[pol] = tab
    Path(a.out).write_text(json.dumps({"args": vars(a), "n_requests": len(order), "tables": tables}, indent=1))
    print(f"done ({time.time() - t0:.0f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()

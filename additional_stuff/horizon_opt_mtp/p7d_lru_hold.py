#!/usr/bin/env python3
"""agents_horizon_opt_MTP 7D-3: how long LRU keeps an expert after its last
use (draft-only, bs=1). Replays LRU (same eviction rule as the simulator)
and records, per eviction, iterations since the expert's last use (idle)
and since it was loaded (residency), and whether the evicting step was
prefill or decode.

    python p7d_lru_hold.py --cap 0.30 --out x.npz
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from numba import njit

from p7d_rare_experts import L, base, held  # noqa: F401
from expert_cache_sim.workload import KIND_DECODE, CompactTrace, build_sequential  # noqa: E402


@njit(cache=True)
def lru_evictions(step_ptr, step_keys, n_iters, iter_kind, capacity, n_keys, decode_kind):
    n_steps = n_iters * L
    slot_of = np.full(n_keys, -1, np.int64)
    slot_key = np.full(capacity, -1, np.int64)
    last_used = np.full(n_keys, -1, np.int64)
    loaded = np.full(n_keys, -1, np.int64)
    pin = np.full(n_keys, -1, np.int64)
    free = np.empty(capacity, np.int64)
    for i in range(capacity):
        free[i] = capacity - 1 - i
    n_free = capacity
    cap_ev = step_keys.shape[0]
    idle = np.empty(cap_ev, np.int32)
    resid = np.empty(cap_ev, np.int32)
    ev_dec = np.empty(cap_ev, np.uint8)
    n_ev = 0
    hits = 0
    for s in range(n_steps):
        t = s // L
        a = step_ptr[s]
        b = step_ptr[s + 1]
        n_miss = 0
        for i in range(a, b):
            k = step_keys[i]
            pin[k] = s
            last_used[k] = s
            if slot_of[k] >= 0:
                hits += 1
            else:
                n_miss += 1
        need = n_miss - n_free
        while need > 0:
            best = -1
            bs = 0
            for slot in range(capacity):
                k = slot_key[slot]
                if k < 0 or pin[k] == s:
                    continue
                sc = last_used[k]
                if best < 0 or sc < bs or (sc == bs and k < best):
                    best = k
                    bs = sc
            if best < 0:
                break
            idle[n_ev] = t - last_used[best] // L
            resid[n_ev] = t - loaded[best]
            ev_dec[n_ev] = 1 if iter_kind[t] == decode_kind else 0
            n_ev += 1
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
                loaded[k] = t
    return idle[:n_ev], resid[:n_ev], ev_dec[:n_ev], hits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="heldout", choices=sorted(held.SUBSETS))
    ap.add_argument("--cap", type=float, nargs="+", default=[0.30])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    workloads = list(base.DEFAULT_WORKLOADS)
    traces = [CompactTrace.load(base.DEFAULT_DATA / f"{w}.npz") for w in workloads]
    order = held.select_order(traces, workloads, a.subset)
    d = build_sequential(traces, order, mode="ar", spec_k=8, include_mtp=False)
    out = {}
    for cap in a.cap:
        idle, resid, dec, hits = lru_evictions(d.step_ptr, d.step_keys, d.n_iters, d.iter_kind,
                                               int(round(cap * L * 256)), d.n_keys, KIND_DECODE)
        tag = f"c{round(cap * 100)}"
        out[f"{tag}_idle"], out[f"{tag}_resid"], out[f"{tag}_decode"] = idle, resid, dec
        print(f"cap {cap}: {len(idle)} evictions ({dec.mean():.3f} in decode steps), hit {hits / d.n_refs:.4f}, "
              f"decode idle median {np.median(idle[dec == 1]):.0f} mean {idle[dec == 1].mean():.1f} ({time.time() - t0:.0f}s)",
              file=sys.stderr, flush=True)
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()

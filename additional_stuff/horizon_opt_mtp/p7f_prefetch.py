#!/usr/bin/env python3
"""agents_horizon_opt_MTP 7F: offline estimate of prefetching on top of
horizon-OPT with verified drafts, with a per-layer timeline (the simulator's
prefetch admits instantly; here transfers take time and share one bus).

Demand: the Stage 9 verify replay (`p7b_sim.build`, K verified drafts per
step, closed-loop batching). Forecasts per decode iteration t:
- F(t): the routing of iteration t's own rows (bonus + K drafts);
- N(t): the drafter's continuation past the verify window (rows K+1 ..
  min(2K+1, 8) of the recorded chain = V4 with --verify-k K) mapped to
  iteration t+1 (right when all K drafts are accepted, off-path otherwise).
Each forecast (step, expert) is swapped for a random expert of the same
layer with probability 1 - recall (set size kept: top-k that misses).
`ideal` = F(t) and the TRUE iteration t+1 demand, recall 1, at layer 0.

Timeline per decode iteration (A40/A10 fits from the live LRU cells):
layer l computes (fixed_in/L + t_ref * refs(t, l)) ms after its experts
are ready; the step ends with a serial tail (fixed - fixed_in + t_k * K).
One H2D bus, c ms per expert: a layer's missing experts load at the layer's
start (after the transfer in flight), before its compute. Prefetch
(forecast in layer order, current iteration first) uses the bus whenever
no demand load is waiting, from the forecast's arrival (start of layer
`lam`) on; an expert whose prefetch has not started by its layer's start
becomes a demand load; one in flight is waited for.
Eviction: LRU, or horizon-OPT = LRU over experts not protected by a
visible forecast (F(t) / N(t-1) for layers not yet run, N(t) for all);
in-flight and this layer-step's experts are never evicted.

TPOT = sum over decode iterations of step time x requests / committed tokens.

    python p7f_prefetch.py --k 2 --batch 1 --cap 0.30 --machine a40 --out x.json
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

import p7b_sim
from p7b_sim import build, verify_units_ext
from p7_verify_sim import SIM

from expert_cache_sim.workload import KIND_DECODE, WORDS, CompactTrace, bits_to_keys_csr, make_request_order  # noqa: E402

L = 40
E = 256
# live LRU cells, 7E: step_ms = fixed + t_ref * refs + c * misses + t_k * K
MACHINES = {"a40": dict(fixed=27.6, t_ref=0.0136, c=0.271, t_k=0.05),
            "a10": dict(fixed=31.1, t_ref=0.0197, c=0.245, t_k=0.94)}
# name -> (use F(t), use N(t), prefetch, forecast arrival layer, ideal, prefetch in the tail)
ARMS = {"lru": (0, 0, 0, 0, 0, 1), "h1": (1, 0, 0, 0, 0, 1), "h2": (1, 1, 0, 2, 0, 1),
        "h1+pf": (1, 0, 1, 0, 0, 1), "h2+pf": (1, 1, 1, 2, 0, 1), "h2+pf lam0": (1, 1, 1, 0, 0, 1),
        "ideal+pf": (1, 1, 1, 0, 1, 1),
        # no prefetch during the step's serial tail (sampling + drafter)
        "h2+pf notail": (1, 1, 1, 2, 0, 0),
        # next-iteration candidates only in the tail (none inside this step's layers)
        "h2+pf next-in-tail": (1, 1, 1, 2, 0, 2)}


@njit(cache=True)
def _push(hs, hk, hv, n, s, k, v):
    i = n
    hs[i] = s
    hk[i] = k
    hv[i] = v
    while i > 0:
        p = (i - 1) >> 1
        if hs[i] < hs[p] or (hs[i] == hs[p] and hk[i] < hk[p]):
            hs[i], hs[p] = hs[p], hs[i]
            hk[i], hk[p] = hk[p], hk[i]
            hv[i], hv[p] = hv[p], hv[i]
            i = p
        else:
            break
    return n + 1


@njit(cache=True)
def _pop(hs, hk, hv, n):
    n -= 1
    if n <= 0:
        return n
    hs[0] = hs[n]
    hk[0] = hk[n]
    hv[0] = hv[n]
    i = 0
    while True:
        a = 2 * i + 1
        if a >= n:
            break
        b = a + 1
        c = a
        if b < n and (hs[b] < hs[a] or (hs[b] == hs[a] and hk[b] < hk[a])):
            c = b
        if hs[c] < hs[i] or (hs[c] == hs[i] and hk[c] < hk[i]):
            hs[i], hs[c] = hs[c], hs[i]
            hk[i], hk[c] = hk[c], hk[i]
            hv[i], hv[c] = hv[c], hv[i]
            i = c
        else:
            break
    return n


@njit(cache=True)
def run(step_ptr, step_keys, iter_kind, nreq, comm, n_iters, capacity, n_keys,
        fc_ptr, fc_keys, nx_ptr, nx_keys, use_cur, use_next, prefetch, lam,
        fixed_in, t_ref, tail_ms, c, tail_pf=1, replace=0):
    slot_used = 0
    resident = np.zeros(n_keys, np.uint8)
    last_used = np.zeros(n_keys, np.int64)
    ver = np.zeros(n_keys, np.int64)
    pin = np.full(n_keys, -1, np.int64)
    ready = np.zeros(n_keys, np.float64)
    pfpend = np.zeros(n_keys, np.uint8)
    stc = np.full(n_keys, -1, np.int64)  # in F(stc)
    stn = np.full(n_keys, -1, np.int64)  # in N(stn - 1), i.e. predicted for iteration stn
    hcap = 16 * n_keys
    hs = np.empty(hcap, np.int64)
    hk = np.empty(hcap, np.int64)
    hv = np.empty(hcap, np.int64)
    hn = 0
    hold = np.empty(n_keys, np.int64)
    qk = np.empty(n_keys * 2, np.int64)
    qt = np.empty(n_keys * 2, np.int64)
    qn = 0
    qi = 0
    q_arrival = 0.0
    step_ms = np.zeros(n_iters, np.float64)
    dec_hits = 0
    dec_miss = 0
    late_waits = 0
    late_ms = 0.0
    pf_issued = 0
    pf_useful = 0
    pf_wasted = 0
    fallback = 0
    tau = 0.0
    beta = 0.0
    for t in range(n_iters):
        is_dec = iter_kind[t] == KIND_DECODE
        t0 = tau
        avail = False
        if not is_dec:
            qn = 0
            qi = 0
        for l in range(L):
            s = t * L + l
            # forecast arrival
            if is_dec and l == lam and (use_cur or use_next):
                avail = True
                if replace and t > 0:
                    # the engine installs a block in place of the old one: the
                    # previous forecast's prediction for this iteration is gone
                    for i in range(nx_ptr[s - l - L], nx_ptr[s - l]):
                        if stn[nx_keys[i]] == t:
                            stn[nx_keys[i]] = -1
                if use_cur:
                    for i in range(fc_ptr[s - l], fc_ptr[s - l + L]):
                        stc[fc_keys[i]] = t
                if use_next and t + 1 < n_iters:
                    for i in range(nx_ptr[s - l], nx_ptr[s - l + L]):
                        stn[nx_keys[i]] = t + 1
                if prefetch:
                    qn = 0
                    qi = 0
                    q_arrival = tau
                    for i in range(fc_ptr[s], fc_ptr[s - l + L]):  # F(t), layers >= lam
                        qk[qn] = fc_keys[i]
                        qt[qn] = t
                        qn += 1
                    if use_next and t + 1 < n_iters:
                        for i in range(nx_ptr[s - l], nx_ptr[s - l + L]):
                            qk[qn] = nx_keys[i]
                            qt[qn] = t + 1
                            qn += 1
            # prefetches that start before this layer (bus free, forecast visible)
            if is_dec and prefetch:
                until = tau
                while qi < qn:
                    start = beta if beta > q_arrival else q_arrival
                    if start >= until:
                        break
                    k = qk[qi]
                    tg = qt[qi]
                    qi += 1
                    if resident[k] == 1:
                        continue
                    if tg < t or (tg == t and k // E < l):
                        continue
                    if tail_pf == 2 and tg > t:
                        qi -= 1  # keep it for the tail
                        break
                    if slot_used >= capacity:
                        # evict for the prefetch (same rule as demand)
                        nh = 0
                        victim = -1
                        while True:
                            if hn == 0:
                                break
                            sc = hs[0]
                            kk = hk[0]
                            vv = hv[0]
                            hn = _pop(hs, hk, hv, hn)
                            if resident[kk] == 0 or vv != ver[kk]:
                                continue
                            lay = kk // E
                            prot = (stn[kk] == t and lay >= l) or (avail and stc[kk] == t and lay >= l) \
                                or (avail and stn[kk] == t + 1)
                            if prot:
                                continue
                            if ready[kk] > start:
                                hold[nh] = kk
                                nh += 1
                                continue
                            victim = kk
                            break
                        for j in range(nh):
                            hn = _push(hs, hk, hv, hn, last_used[hold[j]], hold[j], ver[hold[j]])
                        if victim < 0:
                            break
                        resident[victim] = 0
                        ver[victim] += 1
                        if pfpend[victim] == 1:
                            pf_wasted += 1
                            pfpend[victim] = 0
                        slot_used -= 1
                    resident[k] = 1
                    slot_used += 1
                    ver[k] += 1
                    last_used[k] = s
                    hn = _push(hs, hk, hv, hn, s, k, ver[k])
                    ready[k] = start + c
                    beta = start + c
                    pfpend[k] = 1
                    pf_issued += 1
            # demand of this layer-step
            need_ready = tau
            a = step_ptr[s]
            b = step_ptr[s + 1]
            for i in range(a, b):
                k = step_keys[i]
                pin[k] = s
            for i in range(a, b):
                k = step_keys[i]
                if resident[k] == 1:
                    if is_dec:
                        dec_hits += 1
                        if ready[k] > tau:
                            late_waits += 1
                            late_ms += ready[k] - tau
                            if ready[k] > need_ready:
                                need_ready = ready[k]
                    if pfpend[k] == 1:
                        pf_useful += 1
                        pfpend[k] = 0
                else:
                    if is_dec:
                        dec_miss += 1
                    if slot_used >= capacity:
                        nh = 0
                        victim = -1
                        while True:
                            if hn == 0:
                                break
                            sc = hs[0]
                            kk = hk[0]
                            vv = hv[0]
                            hn = _pop(hs, hk, hv, hn)
                            if resident[kk] == 0 or vv != ver[kk]:
                                continue
                            lay = kk // E
                            prot = (stn[kk] == t and lay >= l) or (avail and stc[kk] == t and lay >= l) \
                                or (avail and stn[kk] == t + 1)
                            if prot:
                                continue
                            if pin[kk] == s or ready[kk] > tau:
                                hold[nh] = kk
                                nh += 1
                                continue
                            victim = kk
                            break
                        for j in range(nh):
                            hn = _push(hs, hk, hv, hn, last_used[hold[j]], hold[j], ver[hold[j]])
                        if victim < 0:
                            # everything protected: evict the LRU unpinned resident (scan)
                            fallback += 1
                            best = -1
                            for kk in range(n_keys):
                                if resident[kk] == 1 and pin[kk] != s and ready[kk] <= tau:
                                    if best < 0 or last_used[kk] < last_used[best]:
                                        best = kk
                            victim = best
                        resident[victim] = 0
                        ver[victim] += 1
                        if pfpend[victim] == 1:
                            pf_wasted += 1
                            pfpend[victim] = 0
                        slot_used -= 1
                    resident[k] = 1
                    slot_used += 1
                    if is_dec:
                        st = beta if beta > tau else tau
                        beta = st + c
                        ready[k] = beta
                        if beta > need_ready:
                            need_ready = beta
                    else:
                        ready[k] = 0.0
                last_used[k] = s
                ver[k] += 1
                hn = _push(hs, hk, hv, hn, s, k, ver[k])
            # the layer runs
            if is_dec:
                tau = need_ready + fixed_in / L + t_ref * (b - a)
            # forecast entries whose layer has now run lose that protection
            if use_cur:
                for i in range(fc_ptr[s], fc_ptr[s + 1]):
                    k = fc_keys[i]
                    if resident[k] == 1:
                        hn = _push(hs, hk, hv, hn, last_used[k], k, ver[k])
            if use_next and t > 0:
                for i in range(nx_ptr[s - L], nx_ptr[s - L + 1]):
                    k = nx_keys[i]
                    if resident[k] == 1:
                        hn = _push(hs, hk, hv, hn, last_used[k], k, ver[k])
            if hn > hcap - 4 * n_keys:
                hn = 0
                for k in range(n_keys):
                    if resident[k] == 1:
                        hn = _push(hs, hk, hv, hn, last_used[k], k, ver[k])
        if is_dec:
            # serial tail (sampling, drafter, host); the bus may keep prefetching
            end = tau + tail_ms
            if prefetch and tail_pf:
                while qi < qn:
                    start = beta if beta > q_arrival else q_arrival
                    if start >= end:
                        break
                    k = qk[qi]
                    tg = qt[qi]
                    qi += 1
                    if resident[k] == 1 or tg <= t:
                        continue
                    if slot_used >= capacity:
                        nh = 0
                        victim = -1
                        while True:
                            if hn == 0:
                                break
                            kk = hk[0]
                            vv = hv[0]
                            hn = _pop(hs, hk, hv, hn)
                            if resident[kk] == 0 or vv != ver[kk]:
                                continue
                            if stn[kk] == t + 1:
                                continue
                            if ready[kk] > start:
                                hold[nh] = kk
                                nh += 1
                                continue
                            victim = kk
                            break
                        for j in range(nh):
                            hn = _push(hs, hk, hv, hn, last_used[hold[j]], hold[j], ver[hold[j]])
                        if victim < 0:
                            break
                        resident[victim] = 0
                        ver[victim] += 1
                        if pfpend[victim] == 1:
                            pf_wasted += 1
                            pfpend[victim] = 0
                        slot_used -= 1
                    resident[k] = 1
                    slot_used += 1
                    ver[k] += 1
                    last_used[k] = t * L + L - 1
                    hn = _push(hs, hk, hv, hn, last_used[k], k, ver[k])
                    ready[k] = start + c
                    beta = start + c
                    pfpend[k] = 1
                    pf_issued += 1
            tau = end
            step_ms[t] = tau - t0
        else:
            if beta > tau:
                tau = beta
            beta = tau
    return step_ms, dec_hits, dec_miss, late_waits, late_ms, pf_issued, pf_useful, pf_wasted, fallback


def noisy_csr(ptr, keys, recall, rng, noise="mix", mix_recent=0.78, window=0, demand=None):
    """Swap each (step, expert) with probability 1 - recall for a wrong
    guess of the same layer; dedupe within a step (ascending keys).
    Wrong guesses (`p7f_calib.py`: the real predictor's are mostly recently
    used experts): uniform = a random expert; recent = an expert the demand
    used at that layer in one of the previous `window` iterations; mix =
    recent with probability `mix_recent`, else uniform."""
    if recall >= 1.0:
        return ptr, keys
    k = keys.astype(np.int64).copy()
    step = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    swap = np.flatnonzero(rng.random(len(k)) >= recall)
    lay = k[swap] // E
    new = lay * E + rng.integers(0, E, len(swap))
    if noise != "uniform":
        rec = np.ones(len(swap), bool) if noise == "recent" else rng.random(len(swap)) < mix_recent
        it = step[swap] // L
        src = np.maximum(it - rng.integers(1, window + 1, len(swap)), 0) * L + lay
        lo, n = demand.step_ptr[src], np.diff(demand.step_ptr)[src]
        ok = rec & (n > 0)
        pick = lo[ok] + (rng.random(int(ok.sum())) * n[ok]).astype(np.int64)
        new[ok] = demand.step_keys[pick]
    k[swap] = new
    o = np.lexsort((k, step))
    k, step = k[o], step[o]
    keep = np.ones(len(k), bool)
    keep[1:] = (k[1:] != k[:-1]) | (step[1:] != step[:-1])
    k, step = k[keep], step[keep]
    new_ptr = np.zeros(len(ptr), np.int64)
    np.cumsum(np.bincount(step, minlength=len(ptr) - 1), out=new_ptr[1:])
    return new_ptr, k.astype(np.int32)


def bits_csr(bits):
    """[n_iters, L, WORDS] -> per (iteration, layer) CSR of global keys."""
    n = bits.shape[0]
    ptr, keys = bits_to_keys_csr(bits.reshape(n * L, WORDS))
    lay = np.tile(np.arange(L), n)
    return ptr, (keys + np.repeat(lay, np.diff(ptr)) * E).astype(np.int32)


STATE = {}


def run_arm(job):
    arm, recall = job
    d, comm, fc, nx, fc_true, nx_true = (STATE[x] for x in ("demand", "comm", "fc", "nx", "fc_true", "nx_true"))
    m = STATE["machine"]
    use_cur, use_next, pf, lam, ideal, tail_pf = ARMS[arm]
    fptr, fkeys = fc_true if ideal else fc
    nptr, nkeys = nx_true if ideal else nx
    fixed_in = STATE["fixed_in_frac"] * m["fixed"]
    tail = m["fixed"] - fixed_in + m["t_k"] * STATE["k"]
    t0 = time.time()
    out = run(d.step_ptr, d.step_keys, d.iter_kind, d.iter_nreq, comm, d.n_iters, STATE["capacity"], d.n_keys,
              fptr, fkeys, nptr, nkeys, use_cur, use_next, pf, lam, fixed_in, m["t_ref"], tail, m["c"], tail_pf, STATE["replace"])
    step_ms, hits, miss, late_n, late_ms, pf_n, pf_use, pf_waste, fb = out
    dec = d.iter_kind == KIND_DECODE
    tpot = float((step_ms[dec] * d.iter_nreq[dec]).sum() / comm[dec].sum())
    n_dec = int(dec.sum())
    return {"arm": arm, "tpot_ms": tpot, "step_ms": float(step_ms[dec].mean()),
            "decode_hit": hits / (hits + miss), "misses_per_step": miss / n_dec,
            "late_waits_per_step": late_n / n_dec, "late_ms_per_step": late_ms / n_dec,
            "prefetch_per_step": pf_n / n_dec, "prefetch_useful_frac": pf_use / max(pf_n, 1),
            "prefetch_wasted_frac": pf_waste / max(pf_n, 1), "fallback_evictions": int(fb),
            "seconds": time.time() - t0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", nargs="+", default=["verify_codegen", "verify_sharegpt", "verify_wildchat"])
    ap.add_argument("--per-workload", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--machine", choices=sorted(MACHINES), required=True)
    ap.add_argument("--recall", type=float, default=0.7)
    ap.add_argument("--recall-next", type=float, default=0.6,
                    help="recall of the next-iteration forecast N(t) (deeper drafts; calib d2 .61)")
    ap.add_argument("--noise", choices=["uniform", "recent", "mix"], default="mix")
    ap.add_argument("--mix-recent", type=float, default=0.78, help="calibrated (p7f_calib.py)")
    ap.add_argument("--window-tokens", type=int, default=32, help="recent-noise window, in tokens")
    ap.add_argument("--fixed-in-frac", type=float, default=0.5,
                    help="share of the fixed step cost spent inside the 40 layers (rest = serial tail)")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--replace", action="store_true",
                    help="a new forecast replaces the old one (engine semantics); default: the old "
                         "next-iteration prediction stays in force beside the new one")
    ap.add_argument("--procs", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    p7b_sim.DRAFT_DEPTH = min(2 * a.k + 1, 8)  # V4 --verify-k K drafts min(2K+1, 8)
    traces = [CompactTrace.load(SIM / "data" / "compact" / "stage9" / f"{w}.npz") for w in a.workload]
    order = make_request_order(traces, None, a.seed, a.per_workload)
    units = [verify_units_ext(traces[ti], r, a.k) for ti, r in order]
    demand, comm, bits, ext = build(units, a.batch)
    rng = np.random.default_rng(a.seed)
    dec = demand.iter_kind == KIND_DECODE
    tok_per_iter = comm[dec].sum() / max(int((demand.iter_nreq[dec]).sum()), 1)  # per request
    win = max(1, int(round(a.window_tokens / tok_per_iter)))
    fc_true = (demand.step_ptr, demand.step_keys)
    nx_true = bits_csr(np.concatenate([bits[1:], np.zeros_like(bits[:1])]))
    STATE.update(replace=int(a.replace), demand=demand, comm=comm, k=a.k, machine=MACHINES[a.machine], fixed_in_frac=a.fixed_in_frac,
                 capacity=int(round(a.cap * L * E)), fc_true=fc_true, nx_true=nx_true,
                 fc=noisy_csr(*fc_true, a.recall, rng, a.noise, a.mix_recent, win, demand),
                 nx=noisy_csr(*bits_csr(ext), a.recall_next, rng, a.noise, a.mix_recent, win, demand))
    print(f"{len(order)} requests, K={a.k} bs={a.batch} cap={a.cap} built ({time.time() - t0:.0f}s)",
          file=sys.stderr, flush=True)
    # compile once before the fork (workers inherit it; a shared numba cache
    # index breaks with parallel writers)
    z = np.zeros(1, np.int64)
    run(np.zeros(L + 1, np.int64), np.zeros(0, np.int32), np.zeros(1, np.uint8), np.ones(1, np.int16),
        np.ones(1, np.int32), 1, 512, L * E, np.zeros(L + 1, np.int64), np.zeros(0, np.int32),
        np.zeros(L + 1, np.int64), np.zeros(0, np.int32), 1, 1, 1, 0, 1.0, 0.01, 1.0, 0.25)
    del z
    with mp.get_context("fork").Pool(min(a.procs, len(a.arms))) as pool:
        rows = pool.map(run_arm, [(arm, a.recall) for arm in a.arms])
    for r in rows:
        r["tokens_per_req_iter"] = float(tok_per_iter)
    for r in rows:
        print(json.dumps(r), file=sys.stderr, flush=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "machine": MACHINES[a.machine],
                                       "slots": STATE["capacity"], "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

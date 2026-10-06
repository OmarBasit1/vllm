#!/usr/bin/env python3
"""agents_horizon_opt_MTP 7D: rare experts, temporal locality and why
horizon-OPT ~ LRU at bs=1 (draft-only, offline).

Demand: Stage 9 draft-only traces, plain autoregressive decode (one token
per step, 8 experts x 40 layers), requests back to back (bs=1), held-out
requests only (verify twins in the predictor's val/test split).

Part 1 (routing statistics, per request's decode tokens):
- how many times each (layer, expert) is used in a request: share of
  distinct pairs and of references per use-count bin;
- reuse gaps (tokens between consecutive uses of one pair) vs a shuffled
  baseline (same tokens in random order: same counts, no time order);
- drift: share of a window's references whose pair was used in the window
  d windows earlier, vs the shuffled baseline.

Part 2 (per-reference cache outcomes at 30%): a scan replica of the
simulator's `run_kernel_blocks` records hit/miss per reference for LRU,
horizon-OPT with the trained predictor (K=8 joint transformer, top-8, 7
depths; its per-depth recall matches r13), horizon-OPT with the true next 7
tokens, and OPT. Totals are checked against the simulator. Every decode
reference is tagged with its pair's use count in the request, whether the
prompt used it, and whether the predictor forecast it at depth d.

    python p7d_rare_experts.py --out x.json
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

SIM = Path("/export2/obasit/ClusterMoE/simulator_for_caching")
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / "scripts"))
import sim_stage9_trained_heldout as held  # noqa: E402
import sim_stage9_draft_only_baselines as base  # noqa: E402
from expert_cache_sim import predictor as P  # noqa: E402
from expert_cache_sim.simulator import SimConfig, simulate  # noqa: E402
from expert_cache_sim.workload import KIND_DECODE, KIND_PREFILL, CompactTrace, build_sequential  # noqa: E402

L, E = 40, 256
INF = 1 << 60
OUT = -(1 << 62)
COUNT_BINS = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 50), (51, 1 << 30)]
GAP_BINS = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 50), (51, 1 << 30)]


@njit(cache=True)
def replay(step_ptr, step_keys, n_iters, capacity, n_keys, mode, blk_iter, blk_ptr, ent_step, ent_key, next_use):
    """mode 0 LRU, 1 rolling blocks (horizon-OPT), 2 OPT (next_use per ref).
    Eviction = min (score, key) over residents not used in this step, score as
    policies.score_horizon_opt_lru; returns a hit flag per reference."""
    n_steps = n_iters * L
    hit = np.zeros(step_keys.shape[0], np.uint8)
    slot_of = np.full(n_keys, -1, np.int64)
    slot_key = np.full(capacity, -1, np.int64)
    last_used = np.full(n_keys, -1, np.int64)
    pin = np.full(n_keys, -1, np.int64)
    pnext = np.full(n_keys, INF, np.int64)
    free = np.empty(capacity, np.int64)
    for i in range(capacity):
        free[i] = capacity - 1 - i
    n_free = capacity
    nnz = ent_key.shape[0]
    ent_next = np.full(nnz, -1, np.int64)
    first = np.full(n_keys, -1, np.int64)
    nb = 0
    cur_lo = 0
    cur_hi = 0
    cursor = 0
    n_blocks = blk_iter.shape[0]
    for s in range(n_steps):
        t = s // L
        l = s - t * L
        if mode == 1 and l == 0 and nb < n_blocks and blk_iter[nb] == t:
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
            if mode == 2:
                pnext[k] = next_use[i]
            if slot_of[k] >= 0:
                hit[i] = 1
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
                p = pnext[k]
                sc = -p if p < INF else OUT + last_used[k]
                if best < 0 or sc < bs or (sc == bs and k < best):
                    best = k
                    bs = sc
            if best < 0:
                break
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
        if mode == 1:
            while cursor < cur_hi and ent_step[cursor] <= s:
                if ent_step[cursor] == s:
                    k = ent_key[cursor]
                    nx = ent_next[cursor]
                    pnext[k] = ent_step[nx] if nx >= 0 else INF
                cursor += 1
    return hit


def next_use_of(step_ptr, step_keys):
    counts = np.diff(step_ptr)
    step = np.repeat(np.arange(len(counts)), counts)
    o = np.lexsort((step, step_keys))
    nxt = np.full(len(o), INF, np.int64)
    same = step_keys[o][1:] == step_keys[o][:-1]
    nxt[o[:-1][same]] = step[o[1:][same]]
    return nxt


def binned(values, weights, bins):
    return [float(weights[(values >= lo) & (values <= hi)].sum()) for lo, hi in bins]


# ----------------------------------------------------------------- part 1
def routing_stats(tokens, rng, window=32, dists=(1, 2, 4, 8, 16)):
    """tokens: per request int16 [n, 40, 8] experts of its decode tokens."""
    out = {}
    for tag, shuffle in (("real", False), ("shuffled", True)):
        cnt_pairs = np.zeros(len(COUNT_BINS))
        cnt_refs = np.zeros(len(COUNT_BINS))
        gaps = np.zeros(len(GAP_BINS))
        drift_hit = np.zeros(len(dists))
        drift_n = np.zeros(len(dists))
        distinct = []
        for R in tokens:
            n = len(R)
            if shuffle:
                R = R[rng.permutation(n)]
            key = (np.arange(L)[None, :, None] * E + R.astype(np.int64)).reshape(n, -1)  # [n, 320]
            c = np.bincount(key.ravel(), minlength=L * E)
            used = c[c > 0]
            distinct.append(len(used) / L)
            cnt_pairs += binned(used, np.ones_like(used), COUNT_BINS)
            cnt_refs += binned(used, used, COUNT_BINS)
            tok = np.repeat(np.arange(n), key.shape[1])
            o = np.lexsort((tok, key.ravel()))
            k2, t2 = key.ravel()[o], tok[o]
            same = k2[1:] == k2[:-1]
            g = (t2[1:] - t2[:-1])[same]
            gaps += binned(g, np.ones_like(g), GAP_BINS)
            nw = n // window
            if nw >= 2:
                sets = [np.zeros(L * E, bool) for _ in range(nw)]
                for w in range(nw):
                    sets[w][key[w * window:(w + 1) * window].ravel()] = True
                for j, d in enumerate(dists):
                    for w in range(d, nw):
                        ks = key[w * window:(w + 1) * window].ravel()
                        drift_hit[j] += sets[w - d][ks].sum()
                        drift_n[j] += len(ks)
        out[tag] = {
            "count_bins": [f"{lo}-{hi}" if hi < 1 << 29 else f"{lo}+" for lo, hi in COUNT_BINS],
            "share_of_distinct_pairs": (cnt_pairs / cnt_pairs.sum()).tolist(),
            "share_of_references": (cnt_refs / cnt_refs.sum()).tolist(),
            "gap_bins": [f"{lo}-{hi}" if hi < 1 << 29 else f"{lo}+" for lo, hi in GAP_BINS],
            "share_of_reuse_gaps": (gaps / gaps.sum()).tolist(),
            "window": window, "drift_windows_apart": list(dists),
            "drift_share_seen": (drift_hit / np.maximum(drift_n, 1)).tolist(),
            "distinct_experts_per_layer_median": float(np.median(distinct)),
        }
    return out


# ----------------------------------------------------------------- part 2
DEMAND = {}


def run_policy(name):
    d = DEMAND["demand"]
    z64 = np.zeros(0, np.int64)
    z32 = np.zeros(0, np.int32)
    if name == "lru":
        args = (0, z64, z64, z32, z32, z64)
    elif name == "opt":
        args = (2, z64, z64, z32, z32, DEMAND["next_use"])
    else:
        blk = DEMAND[name]
        args = (1, blk.blk_iter, blk.blk_ptr, blk.ent_step, blk.ent_key, z64)
    t0 = time.time()
    h = replay(d.step_ptr, d.step_keys, d.n_iters, DEMAND["capacity"], d.n_keys, *args)
    return name, h, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="heldout", choices=sorted(held.SUBSETS))
    ap.add_argument("--cap", type=float, default=0.30)
    ap.add_argument("--horizon", type=int, default=7)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N requests only (smoke test)")
    ap.add_argument("--check", action="store_true", help="compare totals with the simulator")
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
    assert sum(p + q for p, q in n_units) == demand.n_iters, "unit count mismatch"
    print(f"{len(order)} requests, {demand.n_iters} iterations ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)

    counts = np.diff(demand.step_ptr)
    assert np.all(counts[np.repeat(demand.iter_kind == KIND_DECODE, L)] == 8)
    keys = demand.step_keys.astype(np.int64)
    ref_step = np.repeat(np.arange(len(counts)), counts)
    ref_iter = ref_step // L
    ref_dec = demand.iter_kind[ref_iter] == KIND_DECODE

    # per-request decode tokens [n, 40, 8] and per-reference tags
    it_req = np.repeat(np.arange(len(order)), [p + q for p, q in n_units])
    ref_req = it_req[ref_iter]
    tokens, it0 = [], 0
    ref_count = np.zeros(len(keys), np.int64)
    ref_prompt = np.zeros(len(keys), bool)
    ref_first = np.zeros(len(keys), bool)
    for ri, (p, q) in enumerate(n_units):
        a0, a1 = demand.step_ptr[it0 * L], demand.step_ptr[(it0 + p) * L]
        d0, d1 = a1, demand.step_ptr[(it0 + p + q) * L]
        prompt = np.zeros(L * E, bool)
        prompt[keys[a0:a1]] = True
        dk = keys[d0:d1]
        tokens.append((dk.reshape(q, L, 8) - (np.arange(L) * E)[None, :, None]).astype(np.int16))
        c = np.bincount(dk, minlength=L * E)
        ref_count[d0:d1] = c[dk]
        ref_prompt[d0:d1] = prompt[dk]
        _, fi = np.unique(dk, return_index=True)
        f = np.zeros(len(dk), bool)
        f[fi] = True
        ref_first[d0:d1] = f
        it0 += p + q

    stats1 = routing_stats(tokens, np.random.default_rng(0))
    print(f"part 1 done ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)

    # predictor coverage per depth: token i at depth d comes from source decode i-d-1
    pred_dir = held.PRED
    preds = {wl: (np.load(pred_dir / f"{wl.removeprefix('draft_only_')}_pred_top16.npy", mmap_mode="r"),
                  np.load(pred_dir / f"{wl.removeprefix('draft_only_')}_src.npy")) for wl in workloads}
    ref_pred = np.zeros((len(keys), a.horizon), bool)
    it0 = 0
    for ri, ((ti, r), (p, q)) in enumerate(zip(order, n_units)):
        tr = traces[ti]
        lo, hi = map(int, tr.req_iter_ptr[r:r + 2])
        dec_idx = np.arange(lo, hi)[~tr.iter_is_prefill[lo:hi].astype(bool)][:q]
        pa, src = preds[workloads[ti]]
        pos = np.searchsorted(src, dec_idx[:-1])  # the last decode token is no source
        assert np.array_equal(src[pos], dec_idx[:-1])
        R = tokens[ri].astype(np.int64)
        d0 = demand.step_ptr[(it0 + p) * L]
        for d in range(a.horizon):
            ok = np.arange(q) - d - 1 >= 0
            i_t = np.flatnonzero(ok)
            if len(i_t) == 0:
                continue
            P_ = np.asarray(pa[pos[i_t - d - 1], d, :, :a.m], np.int64)  # [n, 40, m]
            m_ = (R[i_t][:, :, :, None] == P_[:, :, None, :]).any(-1)  # [n, 40, 8]
            flat = np.zeros((q, L, 8), bool)
            flat[i_t] = m_
            ref_pred[d0:d0 + q * L * 8, d] = flat.ravel()
        it0 += p + q
    print(f"predictor coverage done ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)

    DEMAND["demand"] = demand
    DEMAND["capacity"] = int(round(a.cap * L * E))
    DEMAND["next_use"] = next_use_of(demand.step_ptr, demand.step_keys)
    DEMAND["trained"] = held.build_blocks(traces, order, demand.n_iters, a.horizon, 1,
                                          held.Fetch("trained", traces, workloads, a.m))
    DEMAND["truth"] = held.build_blocks(traces, order, demand.n_iters, a.horizon, 1,
                                        held.Fetch("truth", traces, workloads, 8))
    print(f"blocks built ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    names = ["lru", "trained", "truth", "opt"]
    with mp.get_context("fork").Pool(4) as pool:
        hits = {}
        for name, h, sec in pool.imap_unordered(run_policy, names):
            hits[name] = h.astype(bool)
            print(f"{name}: decode hit {h[ref_dec].mean():.4f} ({sec:.0f}s)", file=sys.stderr, flush=True)
    check = {}
    if a.check:
        common = dict(capacity=a.cap, engine="heap")
        for name in names:
            if name == "lru":
                r = simulate(demand, SimConfig(policy="lru", **common))
            elif name == "opt":
                r = simulate(demand, SimConfig(policy="opt", **common), P.truth(demand))
            else:
                r = simulate(demand, SimConfig(policy="horizon_opt", horizon=None, horizon_unit="layer", **common),
                             DEMAND[name])
            check[name] = {"simulator_hit": r.hit_rate, "replica_hit": float(hits[name].mean())}
            print(f"check {name}: {check[name]}", file=sys.stderr, flush=True)

    # per-reference tables (decode references only)
    dm = ref_dec
    cnt, prm, fst = ref_count[dm], ref_prompt[dm], ref_first[dm]
    H = {k: v[dm] for k, v in hits.items()}
    pr = ref_pred[dm]
    lru_miss = ~H["lru"]

    def row(sel):
        n = int(sel.sum())
        nm = int((sel & lru_miss).sum())
        r = {"refs": n, "share_refs": n / len(cnt), "share_lru_misses": nm / int(lru_miss.sum())}
        for k in names:
            r[f"hit_{k}"] = float(H[k][sel].mean()) if n else float("nan")
        for k in ("trained", "truth", "opt"):
            saved = int((sel & lru_miss & H[k]).sum())
            lost = int((sel & ~lru_miss & ~H[k]).sum())
            r[f"{k}_saved_share_of_bin_lru_misses"] = saved / max(nm, 1)
            r[f"{k}_net_saved"] = saved - lost
        r["pred_recall_by_depth"] = [float(pr[sel, d].mean()) for d in range(pr.shape[1])]
        r["pred_recall_by_depth_on_lru_misses"] = [float(pr[sel & lru_miss, d].mean()) for d in range(pr.shape[1])]
        return r

    tables = {"all": row(np.ones(len(cnt), bool)),
              "by_count": {f"{lo}-{hi}" if hi < 1 << 29 else f"{lo}+": row((cnt >= lo) & (cnt <= hi))
                           for lo, hi in COUNT_BINS},
              "first_use_in_request": row(fst), "later_use": row(~fst),
              "first_use_not_in_prompt": row(fst & ~prm), "first_use_in_prompt": row(fst & prm),
              "rare_le2_not_in_prompt": row((cnt <= 2) & ~prm), "rare_le2_in_prompt": row((cnt <= 2) & prm)}
    Path(a.out).write_text(json.dumps({"args": vars(a), "n_requests": len(order),
                                       "decode_tokens": int(sum(q for _, q in n_units)),
                                       "routing": stats1, "check": check, "tables": tables}, indent=1))
    print(f"done ({time.time() - t0:.0f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()

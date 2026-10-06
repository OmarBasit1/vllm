#!/usr/bin/env python3
"""agents_horizon_opt_MTP 7F: what the real predictor's WRONG guesses look
like, to pick the forecast-noise model of `p7f_prefetch.py`.

Draft-only held-out requests (`p7d_rare_experts` data): the trained joint
transformer's top-m per layer for the token d+1 ahead (depth d). For every
predicted expert not in that token's true top-8: tokens since the request
last used it (at that layer), or never. Same statistic for two noise
models that keep the set size:
- uniform: a random expert of the layer not in the true set;
- recent : an expert of a random token among the previous W, same layer,
           not in the true set (the `p7f_prefetch.py --noise recent` model).
A wrong guess used within LRU's hold time is (about) resident: its
prefetch is free; otherwise it costs a transfer.

    python p7f_calib.py --out x.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from p7d_rare_experts import L, E, base, held  # noqa: F401
from expert_cache_sim.workload import CompactTrace  # noqa: E402

BINS = [(1, 1), (2, 4), (5, 10), (11, 30), (31, 100), (101, 1 << 30)]


def since_last(tok):
    """tok [q, L, 8] expert ids -> last[q+1, L, E]: index of the latest
    token < i that used the expert (-1 = never), as a rolling table."""
    q = tok.shape[0]
    last = np.full((L, E), -1, np.int64)
    out = np.empty((q, L, E), np.int32)
    lay = np.arange(L)[:, None]
    for i in range(q):
        out[i] = last
        last[lay, tok[i]] = i
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=int, nargs="+", default=[0, 2])
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    workloads = list(base.DEFAULT_WORKLOADS)
    traces = [CompactTrace.load(base.DEFAULT_DATA / f"{w}.npz") for w in workloads]
    order = held.select_order(traces, workloads, "heldout")
    if a.limit:
        order = order[:a.limit]
    preds = {wl: (np.load(held.PRED / f"{wl.removeprefix('draft_only_')}_pred_top16.npy", mmap_mode="r"),
                  np.load(held.PRED / f"{wl.removeprefix('draft_only_')}_src.npy")) for wl in workloads}
    ages = {(src, d): [] for d in a.depth for src in ("real", "uniform", "recent")}
    prec = {d: [0, 0] for d in a.depth}
    for ti, r in order:
        tr = traces[ti]
        lo, hi = map(int, tr.req_iter_ptr[r:r + 2])
        dec_idx = np.arange(lo, hi)[~tr.iter_is_prefill[lo:hi].astype(bool)][:tr.decode_limit(r)]
        q = len(dec_idx)
        if q < 40:
            continue
        a_, b_ = tr.iter_tok_ptr[dec_idx], tr.iter_tok_ptr[dec_idx] + 1
        tok = np.stack([tr.tok_topk[x] for x in a_]).astype(np.int64)[:, :L]  # [q, L, 8]
        last = since_last(tok)
        pa, src = preds[workloads[ti]]
        pos = np.searchsorted(src, dec_idx[:-1])
        for d in a.depth:
            i_t = np.arange(d + 1, q)  # target tokens with a source d+1 earlier
            P_ = np.asarray(pa[pos[i_t - d - 1], d, :, :a.m], np.int64)  # [n, L, m]
            R = tok[i_t]  # [n, L, 8]
            wrong = ~(P_[:, :, :, None] == R[:, :, None, :]).any(-1)  # [n, L, m]
            prec[d][0] += int((~wrong).sum())
            prec[d][1] += wrong.size
            n = len(i_t)
            lay = np.broadcast_to(np.arange(L)[None, :, None], P_.shape)
            ii = np.broadcast_to(np.arange(n)[:, None, None], P_.shape)
            # real: age of each wrong guess at the time of the target token
            lu = last[i_t[ii[wrong]], lay[wrong], P_[wrong]]
            ages[("real", d)].append(np.where(lu < 0, -1, i_t[ii[wrong]] - lu))
            nw = int(wrong.sum())
            wi, wl = ii[wrong], lay[wrong]
            tgt = i_t[wi]
            # uniform: a random expert not in the true set
            u = rng.integers(0, E, nw)
            bad = (R[wi, wl] == u[:, None]).any(-1)
            while bad.any():
                u[bad] = rng.integers(0, E, int(bad.sum()))
                bad = (R[wi, wl] == u[:, None]).any(-1)
            lu = last[tgt, wl, u]
            ages[("uniform", d)].append(np.where(lu < 0, -1, tgt - lu))
            # recent: expert of a random earlier token (<= window back), same layer
            back = np.minimum(rng.integers(1, a.window + 1, nw), tgt)
            v = tok[np.maximum(tgt - back, 0), wl, rng.integers(0, 8, nw)]
            lu = last[tgt, wl, v]
            ages[("recent", d)].append(np.where(lu < 0, -1, tgt - lu))
    res = {"precision": {d: prec[d][0] / prec[d][1] for d in a.depth}, "age_bins": {}}
    for (src_, d), parts in ages.items():
        x = np.concatenate(parts)
        row = {"never": float((x < 0).mean())}
        for lo, hi in BINS:
            row[f"{lo}-{hi}" if hi < 1 << 29 else f"{lo}+"] = float(((x >= lo) & (x <= hi)).mean())
        row["within_11"] = float(((x >= 1) & (x <= 11)).mean())
        row["within_30"] = float(((x >= 1) & (x <= 30)).mean())
        res["age_bins"][f"{src_} d{d}"] = row
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

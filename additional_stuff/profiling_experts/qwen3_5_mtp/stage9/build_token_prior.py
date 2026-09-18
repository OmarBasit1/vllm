"""PLAN Decision 7M / TODO 4a.1 -- empirical routing prior P(expert | token id, layer).

Hands the predictor the marginal routing distribution of a token id directly,
instead of asking a 64-d embedding plus a trunk to rediscover it. Zero model
parameters: the output has the same shape as last_accepted_topk + soft_w, so
it is drop-in as another routing block.

**Fit on the TRAIN split only.** The prior is built from the very labels the
model predicts; fitting it over the full corpus leaks test-split routing into
an input feature and posts a large fake gain. The split here is the project's
standard request-grouped 70/15/15 seed 0, taken over the SAME request ids the
trainer uses, so train/val/test membership matches exactly.

Rows used: every committed (tok_real==1) row of the verify traces, plus -- by
default -- the executed-but-rejected draft rows, which are genuine forward
passes of that token id and trace-verified (they roughly quadruple the
evidence). --committed-only drops them.

Output: /export3/obasit/ClusterMoE/mtp_pred/token_prior_s9/prior.npz
  ids      int32 [V]        the covered token ids, ascending
  topk     uint8 [V,40,8]   that id's 8 most frequent experts per layer
  freq   float16 [V,40,8]   their frequencies, normalised per (id, layer)
  count    int32 [V]        occurrences backing each id
  fallback float16 [40,8] + fallback_ids uint8 [40,8]  corpus-wide marginal,
                           used for ids below the coverage cut
A lookup returns (topk, freq) shaped exactly like (last_accepted_topk,
last_accepted_weights), so the model reuses its existing scatter path.

  python -m stage9.build_token_prior --top-ids 20000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.tune import request_grouped_split  # noqa: E402

COMPACT = Path("/export3/obasit/ClusterMoE/simulator_for_caching/compact/stage9")
OUT = Path("/export3/obasit/ClusterMoE/mtp_pred/token_prior_s9")
WORKLOADS = ("codegen", "sharegpt", "wildchat")
L, E, TOPK = 40, 256, 8


def train_request_ids(workload: str) -> set[str]:
    """The trainer splits on horizon_cache_s9 request ids; reproduce exactly."""
    d = Path("/export3/obasit/ClusterMoE/mtp_pred/horizon_cache_s9") / workload
    rid = np.load(d / "request_id.npy")
    tr, _, _ = request_grouped_split(rid, seed=0)
    return set(np.unique(rid[tr]).tolist())


def split_request_ids(workload: str) -> tuple[set, set, set]:
    d = Path("/export3/obasit/ClusterMoE/mtp_pred/horizon_cache_s9") / workload
    rid = np.load(d / "request_id.npy")
    tr, va, te = request_grouped_split(rid, seed=0)
    return tuple(set(np.unique(rid[s]).tolist()) for s in (tr, va, te))


def split_row_mask(z, workload: str, committed_only: bool, which: int) -> np.ndarray:
    """Rows of this compact file in split `which` (0=train,1=val,2=test)."""
    want = split_request_ids(workload)[which]    # hoisted: one split, not one per row
    keep_req = np.fromiter((r in want for r in z["req_ids"]), bool, len(z["req_ids"]))
    row_req = np.repeat(z["iter_req"], np.diff(z["iter_tok_ptr"]))
    sel = keep_req[row_req]
    real = z["tok_real"].astype(bool)
    return sel & (real if committed_only else (real | (z["tok_role"] >= 2)))


def train_row_mask(z, workload: str, committed_only: bool) -> np.ndarray:
    return split_row_mask(z, workload, committed_only, 0)


def gather_eval_rows(which: int, committed_only: bool, max_rows: int):
    """(token id, true top-8 per layer) for held-out rows of every workload."""
    tid, tk = [], []
    for wl in WORKLOADS:
        z = np.load(COMPACT / f"verify_{wl}.npz")
        m = split_row_mask(z, wl, committed_only, which)
        tid.append(z["tok_id"][m].astype(np.int64))
        tk.append(z["tok_topk"][m].astype(np.int64))
    tid, tk = np.concatenate(tid), np.concatenate(tk)
    if max_rows and len(tid) > max_rows:
        s = np.linspace(0, len(tid) - 1, max_rows).astype(np.int64)
        tid, tk = tid[s], tk[s]
    return tid, tk


def eval_hit8(top: np.ndarray, ids: np.ndarray, fallback_top: np.ndarray,
              eval_ids: np.ndarray, eval_topk: np.ndarray, chunk: int = 20_000) -> float:
    """Mean |prior_top8 ∩ true_top8| / 8 on HELD-OUT rows. This is the honest
    measurement: scoring a prior against the very rows it was counted from
    rewards ids whose empirical top-8 trivially matches itself, which is why
    the in-sample number rises as evidence FALLS."""
    lut = np.full(int(ids.max()) + 2, -1, np.int64)
    lut[ids] = np.arange(len(ids))
    pos = lut[np.clip(eval_ids, 0, len(lut) - 1)]
    tot, n = 0.0, 0
    for s in range(0, len(eval_ids), chunk):
        p, t = pos[s:s + chunk], eval_topk[s:s + chunk]
        pt = np.where((p >= 0)[:, None, None], top[np.maximum(p, 0)], fallback_top[None])
        tot += float((pt[:, :, :, None] == t[:, :, None, :]).any(-1).sum(-1).sum())
        n += t.shape[0] * t.shape[1]
    return tot / (n * TOPK)


def top8_from_counts(counts: np.ndarray, marg: np.ndarray, k: float, block: int = 4000):
    """Top-8 experts per (id, layer) of the shrunk estimate
    (c + k*m) / (n + k): the empirical count vector pulled toward the
    per-layer corpus marginal, with k acting as a pseudo-count budget."""
    n_ids = counts.shape[0]
    top = np.empty((n_ids, L, TOPK), np.uint8)
    freq = np.empty((n_ids, L, TOPK), np.float32)
    for s in range(0, n_ids, block):
        c = counts[s:s + block].astype(np.float32)
        p = (c + k * marg[None]) / (c.sum(2, keepdims=True) + k)
        t = np.argpartition(-p, TOPK, axis=2)[:, :, :TOPK]
        v = np.take_along_axis(p, t, axis=2)
        o = np.argsort(-v, axis=2)
        top[s:s + block] = np.take_along_axis(t, o, axis=2).astype(np.uint8)
        freq[s:s + block] = np.take_along_axis(v, o, axis=2)
    return top, freq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top-ids", type=int, default=20_000)
    ap.add_argument("--vocab", type=int, default=248_320)
    ap.add_argument("--committed-only", action="store_true")
    ap.add_argument("--shrinkage", type=float, nargs="+", default=[0, 1, 5, 20, 100, 500],
                    help="pseudo-count budget pulling each id toward the layer marginal; swept on VAL")
    ap.add_argument("--eval-rows", type=int, default=150_000)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    t0 = time.time()

    # occurrence count per token id, to pick the covered set first (a full
    # V*40*256 count matrix is 2.5e9 cells -- build it only for the kept ids)
    occ = np.zeros(a.vocab, np.int64)
    per_wl = {}
    masks = {}
    for wl in WORKLOADS:
        z = np.load(COMPACT / f"verify_{wl}.npz")
        keep = train_row_mask(z, wl, a.committed_only)
        masks[wl] = keep
        occ += np.bincount(z["tok_id"][keep].astype(np.int64), minlength=a.vocab)
        per_wl[wl] = int(keep.sum())
        print(f"[{wl}] {keep.sum()} training rows, {time.time()-t0:.0f}s", flush=True)

    order = np.argsort(-occ)
    ids = np.sort(order[:a.top_ids][occ[order[:a.top_ids]] > 0]).astype(np.int32)
    coverage = float(occ[ids].sum() / occ.sum())
    print(f"covered ids={len(ids)} occurrence coverage={coverage:.4f}", flush=True)

    remap = np.full(a.vocab, -1, np.int64)
    remap[ids] = np.arange(len(ids))
    counts = np.zeros((len(ids) * L, E), np.int32)
    rows_used = 0
    for wl in WORKLOADS:
        z = np.load(COMPACT / f"verify_{wl}.npz")
        keep = masks[wl]
        tid = remap[z["tok_id"][keep].astype(np.int64)]
        keep2 = tid >= 0
        tid, topk = tid[keep2], z["tok_topk"][keep][keep2].astype(np.int64)
        rows_used += len(tid)
        for s in range(0, len(tid), 200_000):
            t, k = tid[s:s + 200_000], topk[s:s + 200_000]
            base = (t[:, None] * L + np.arange(L)[None, :]).ravel()
            np.add.at(counts, (np.repeat(base, TOPK), k.reshape(-1)), 1)
        print(f"[{wl}] accumulated, {time.time()-t0:.0f}s", flush=True)

    counts = counts.reshape(len(ids), L, E)
    marg = counts.sum(0).astype(np.float32)                    # (L,E) corpus-wide
    marg_p = marg / np.maximum(marg.sum(1, keepdims=True), 1)
    ftop = np.argsort(-marg, axis=1)[:, :TOPK]
    ffreq = np.take_along_axis(marg, ftop, axis=1) / np.maximum(marg.sum(1, keepdims=True), 1)

    # Pick the shrinkage strength on VAL, never on the rows that built the
    # counts. k=0 is the raw empirical prior; large k collapses to the marginal.
    va_ids, va_topk = gather_eval_rows(1, a.committed_only, a.eval_rows)
    print(f"val rows for shrinkage sweep: {len(va_ids)}", flush=True)
    sweep = []
    best = (None, -1.0, None, None)
    for k in a.shrinkage:
        top_k, freq_k = top8_from_counts(counts, marg_p, k)
        h = eval_hit8(top_k, ids, ftop.astype(np.uint8), va_ids, va_topk)
        sweep.append({"k": k, "val_hit_at_8": round(h, 4)})
        print(f"  shrinkage k={k:<7g} val hit@8={h:.4f}", flush=True)
        if h > best[1]:
            best = (k, h, top_k, freq_k)
        else:
            del top_k, freq_k
    k_best, val_hit, top, freq = best
    te_ids, te_topk = gather_eval_rows(2, a.committed_only, a.eval_rows)
    test_hit = eval_hit8(top, ids, ftop.astype(np.uint8), te_ids, te_topk)
    # what the marginal alone gets, as the floor this has to beat
    marg_only = eval_hit8(np.broadcast_to(ftop.astype(np.uint8), (len(ids), L, TOPK)),
                          ids, ftop.astype(np.uint8), te_ids, te_topk)
    print(f"chosen k={k_best} val hit@8={val_hit:.4f} TEST hit@8={test_hit:.4f} "
          f"(marginal-only floor {marg_only:.4f})", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "prior.npz", ids=ids, topk=top.astype(np.uint8), freq=freq.astype(np.float16),
             count=occ[ids].astype(np.int32), fallback_ids=ftop.astype(np.uint8),
             fallback=ffreq.astype(np.float16))
    meta = {"top_ids": int(len(ids)), "occurrence_coverage": round(coverage, 6),
            "rows_used": rows_used, "rows_per_workload": per_wl,
            "committed_only": a.committed_only, "split": "request-grouped 70/15/15 seed 0, TRAIN only",
            "shrinkage_k": k_best, "shrinkage_sweep_val": sweep,
            "val_hit_at_8": round(val_hit, 4), "test_hit_at_8": round(test_hit, 4),
            "test_hit_at_8_marginal_only": round(marg_only, 4),
            "eval_note": "hit@8 measured on HELD-OUT rows; an in-sample number is "
                         "inflated by rare ids matching their own empirical top-8",
            "mean_top8_mass": round(float(freq.sum(2).mean()), 4),
            "median_count_per_id": int(np.median(occ[ids])), "built_s": round(time.time() - t0, 1)}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"saved -> {a.out}/prior.npz")


if __name__ == "__main__":
    main()

"""Empirical routing prior P(expert | token id, layer) for Gemma-4 -- the port
of Stage 9 `build_token_prior.py` (PLAN Decision 7M there), fit on the TRAIN
split only.

The split is the cache's (`split_by_line.json`: the Qwen forecaster's split of
the same prompts), keyed by (set, workload row), so the prior never sees a
validation or test prompt. Qwen's 2026-09 prior used a different split than its
trainer and leaked 305 of 450 test requests into an input; `train_requests`
below lets the trainer check that this cannot happen here.

Rows counted (as in Qwen's default): every executed target row of a train
request -- prompt rows, accepted chunk rows, and executed-but-rejected draft
rows (a real forward pass of that token id). Shrinkage toward the per-layer
marginal is chosen on VAL rows by held-out top-8 overlap.

Output <out>/prior.npz
  ids int32 [V]  topk uint8 [V,30,8]  freq float16 [V,30,8]  count int32 [V]
  fallback float16 [30,8]  fallback_ids uint8 [30,8]   corpus marginal
  train_requests <U..  "set:row" of every request counted
  shrinkage float      chosen pseudo-count

    python -m gemma4_traces.build_token_prior --trace-root DIR/verify \
        --split-file DIR/split_by_line.json --out DIR/token_prior_g4 [--procs 24]
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .build_horizon_cache import SETS, _row_of
from .tracefmt import NUM_EXPERTS, NUM_LAYERS, ROLE_PREFILL, TOPK, chunk_jobs, decode_chunk, unpack

VOCAB = 262_144
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


def _extract(args):
    """One shard of chunks -> npz of (token id, top-8) rows for train and val
    requests. Returns (path, n_train, n_val, train request keys)."""
    set_name, trace_dir, chunks, split, out_path = args
    ids = {0: [], 1: []}
    tk = {0: [], 1: []}
    reqs = set()
    for c in chunks:
        for it in decode_chunk(trace_dir, c)["iterations"]:
            rid = it["req_ids"][0]
            if "-flush" in rid:
                continue
            row = _row_of(rid)
            s = SPLIT_CODE[split[row]]
            if s == 2:
                continue
            tok = unpack(it["token_ids"]).astype(np.int32)
            topk = unpack(it["target"]["topk_ids"])
            roles = unpack(it["token_role"])
            n = len(tok)
            if not bool((roles == ROLE_PREFILL).all()):
                # every chunk row was executed; only padding past n would not be
                n = min(n, 1 + int(unpack(it["req_num_draft"])[0]))
            ids[s].append(tok[:n])
            tk[s].append(topk[:n].astype(np.uint8))
            if s == 0:
                reqs.add(f"{set_name}:{row}")
    cat = lambda v, sh, dt: np.concatenate(v) if v else np.zeros(sh, dt)  # noqa: E731
    np.savez(out_path, tr_ids=cat(ids[0], (0,), np.int32), tr_topk=cat(tk[0], (0, NUM_LAYERS, TOPK), np.uint8),
             va_ids=cat(ids[1], (0,), np.int32), va_topk=cat(tk[1], (0, NUM_LAYERS, TOPK), np.uint8))
    return out_path, sum(map(len, ids[0])), sum(map(len, ids[1])), reqs


def _count(args):
    """Shard -> dense counts (V_cov*L*E,) int32 over the covered ids."""
    path, remap_path, n_cov = args
    z = np.load(path)
    remap = np.load(remap_path)
    t = remap[z["tr_ids"].astype(np.int64)]
    keep = t >= 0
    t, k = t[keep], z["tr_topk"][keep].astype(np.int64)
    idx = ((t[:, None, None] * NUM_LAYERS + np.arange(NUM_LAYERS)[None, :, None]) * NUM_EXPERTS + k).ravel()
    return np.bincount(idx, minlength=n_cov * NUM_LAYERS * NUM_EXPERTS).astype(np.int32)


def top8_from_counts(counts, marg, k: float, block: int = 4000):
    """Top-8 per (id, layer) of (c + k*m) / (n + k) (Qwen's shrunk estimate)."""
    n_ids = counts.shape[0]
    top = np.empty((n_ids, NUM_LAYERS, TOPK), np.uint8)
    freq = np.empty((n_ids, NUM_LAYERS, TOPK), np.float32)
    for s in range(0, n_ids, block):
        c = counts[s:s + block].astype(np.float32)
        p = (c + k * marg[None]) / (c.sum(2, keepdims=True) + k)
        t = np.argpartition(-p, TOPK, axis=2)[:, :, :TOPK]
        v = np.take_along_axis(p, t, axis=2)
        o = np.argsort(-v, axis=2)
        top[s:s + block] = np.take_along_axis(t, o, axis=2).astype(np.uint8)
        freq[s:s + block] = np.take_along_axis(v, o, axis=2)
    return top, freq


def eval_hit8(top, ids, fallback_top, eval_ids, eval_topk, chunk: int = 20_000) -> float:
    """Mean |prior top-8 & true top-8| / 8 on held-out rows."""
    lut = np.full(int(ids.max()) + 2, -1, np.int64)
    lut[ids] = np.arange(len(ids))
    pos = lut[np.clip(eval_ids, 0, len(lut) - 1)]
    tot, n = 0.0, 0
    for s in range(0, len(eval_ids), chunk):
        p, t = pos[s:s + chunk], eval_topk[s:s + chunk].astype(np.int64)
        pt = np.where((p >= 0)[:, None, None], top[np.maximum(p, 0)], fallback_top[None])
        tot += float((pt[:, :, :, None] == t[:, :, None, :]).any(-1).sum())
        n += t.shape[0] * t.shape[1]
    return tot / (n * TOPK)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace-root", type=Path, required=True)
    ap.add_argument("--split-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--top-ids", type=int, default=20_000)
    ap.add_argument("--shrinkage", type=float, nargs="+", default=[0, 1, 5, 20, 100, 500])
    ap.add_argument("--eval-rows", type=int, default=150_000)
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--shard-chunks", type=int, default=200)
    ap.add_argument("--tmp", type=Path, default=None)
    a = ap.parse_args()
    if (a.out / "prior.npz").exists():
        raise SystemExit(f"{a.out / 'prior.npz'} exists -- refusing to overwrite")
    splits = json.loads(a.split_file.read_text())["split"]
    tmp = Path(tempfile.mkdtemp(prefix="g4prior_", dir=a.tmp))
    t0 = time.time()
    jobs = []
    for s in a.sets:
        cj = chunk_jobs(a.trace_root / s)
        for i in range(0, len(cj), a.shard_chunks):
            part = cj[i:i + a.shard_chunks]
            jobs.append((s, part[0][0], [c for _, c in part], splits[s], tmp / f"{s}_{i:06d}.npz"))
    print(f"{len(jobs)} shards over {len(a.sets)} sets", flush=True)
    shards, n_tr, n_va, reqs = [], 0, 0, set()
    with ProcessPoolExecutor(a.procs) as ex:
        for i, (p, ntr, nva, rq) in enumerate(ex.map(_extract, jobs), 1):
            shards.append(p)
            n_tr, n_va = n_tr + ntr, n_va + nva
            reqs |= rq
            if i % 20 == 0 or i == len(jobs):
                print(f"  extract {i}/{len(jobs)}: train rows {n_tr:,} val rows {n_va:,} "
                      f"({time.time()-t0:.0f}s)", flush=True)

    occ = np.zeros(VOCAB, np.int64)
    va_ids, va_topk = [], []
    for p in shards:
        z = np.load(p)
        occ += np.bincount(z["tr_ids"].astype(np.int64), minlength=VOCAB)[:VOCAB]
        va_ids.append(z["va_ids"])
        va_topk.append(z["va_topk"])
    va_ids, va_topk = np.concatenate(va_ids).astype(np.int64), np.concatenate(va_topk)
    if len(va_ids) > a.eval_rows:
        s = np.linspace(0, len(va_ids) - 1, a.eval_rows).astype(np.int64)
        va_ids, va_topk = va_ids[s], va_topk[s]
    order = np.argsort(-occ)
    ids = np.sort(order[:a.top_ids][occ[order[:a.top_ids]] > 0]).astype(np.int32)
    cov = float(occ[ids].sum() / occ.sum())
    print(f"covered ids={len(ids)} train-occurrence coverage={cov:.4f}", flush=True)
    remap = np.full(VOCAB, -1, np.int64)
    remap[ids] = np.arange(len(ids))
    np.save(tmp / "remap.npy", remap)

    counts = np.zeros(len(ids) * NUM_LAYERS * NUM_EXPERTS, np.int64)
    with ProcessPoolExecutor(min(a.procs, 12)) as ex:
        for c in ex.map(_count, [(p, tmp / "remap.npy", len(ids)) for p in shards]):
            counts += c
    counts = counts.reshape(len(ids), NUM_LAYERS, NUM_EXPERTS)
    print(f"counted ({time.time()-t0:.0f}s)", flush=True)

    marg = counts.sum(0).astype(np.float32)
    marg_p = marg / np.maximum(marg.sum(1, keepdims=True), 1)
    ftop = np.argsort(-marg, axis=1)[:, :TOPK]
    ffreq = np.take_along_axis(marg, ftop, axis=1) / np.maximum(marg.sum(1, keepdims=True), 1)
    sweep = {}
    for k in a.shrinkage:
        top, _ = top8_from_counts(counts, marg_p, k)
        sweep[k] = eval_hit8(top, ids, ftop.astype(np.uint8), va_ids, va_topk)
        print(f"  shrinkage k={k:g}: val hit@8 {sweep[k]:.4f}", flush=True)
    best = max(sweep, key=sweep.get)
    top, freq = top8_from_counts(counts, marg_p, best)
    # every id answered by the corpus marginal: what the prior adds over "popular experts"
    marg_hit = float((ftop[None, :, :, None] == va_topk[:, :, None, :].astype(np.int64)).any(-1).mean())

    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "prior.npz", ids=ids, topk=top, freq=freq.astype(np.float16),
             count=(counts.sum((1, 2)) // (NUM_LAYERS * TOPK)).astype(np.int32),
             fallback=ffreq.astype(np.float16), fallback_ids=ftop.astype(np.uint8),
             train_requests=np.array(sorted(reqs)), shrinkage=np.float32(best))
    meta = {"sets": a.sets, "split_file": str(a.split_file), "train_requests": len(reqs),
            "train_rows": n_tr, "val_rows_total": n_va, "val_rows_eval": int(len(va_ids)),
            "covered_ids": int(len(ids)), "train_occurrence_coverage": cov,
            "shrinkage_sweep_val_hit8": {str(k): round(v, 4) for k, v in sweep.items()},
            "shrinkage": best, "val_hit8_marginal_only": round(marg_hit, 4),
            "wall_time_s": round(time.time() - t0)}
    (a.out / "prior_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()

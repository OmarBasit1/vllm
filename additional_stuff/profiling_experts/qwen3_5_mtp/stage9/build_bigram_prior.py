"""PLAN Decision 7V -- context-conditioned routing prior P(expert | prev token, token, layer).

The token-only prior (build_token_prior.py) scores 0.36 held-out hit@8; the same
statistic conditioned on the PREVIOUS token scores 0.43 (offline screen,
2026-09-23), at every draft position. For draft d_j the previous token is
d_{j-1}; for d_1 it is the bonus token (cache field `bonus_token_id`).

Rows and split are exactly build_token_prior's: Stage 9 verify traces, TRAIN
requests only, committed rows plus executed draft rows. The previous token of a
row is the row before it in the same chunk -- what the target model actually
conditioned on -- or, for a chunk's first row, the real token at pos-1.

**Out-of-fold tables.** A bigram is a high-cardinality target encoding: many
pairs are seen only a few times, so a training sample's own label would sit
inside the very prior it is given, and the model would learn to over-trust it.
Stage 9 train requests are therefore split in two folds, and three tables are
written:
    table 0  from ALL train rows   -> val, test, Stage 10 samples, deployment
    table 1  from fold-A rows      -> used BY fold-B training samples
    table 2  from fold-B rows      -> used BY fold-A training samples
Each estimate is shrunk toward that same row set's token prior (and uncovered
tokens toward its global marginal) with pseudo-count k, and k is chosen on VAL.

Output: /export3/obasit/ClusterMoE/mtp_pred/token_prior_s9_trainsplit/bigram.npz
  keys{t}   int64 [N_t]        prev * KEY_MUL + tok, ascending
  topk{t}   uint8 [N_t,40,8]   top-8 experts of the shrunk estimate per layer
  freq{t}   float16 [N_t,40,8] their probabilities
  count{t}  int32 [N_t]        occurrences of the pair
  fold_a / fold_b  <U         Stage 9 train request ids of each fold

    python -m stage9.build_bigram_prior
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stage9.build_token_prior import COMPACT, WORKLOADS, split_request_ids  # noqa: E402

OUT = Path("/export3/obasit/ClusterMoE/mtp_pred/token_prior_s9_trainsplit/bigram.npz")
L, E, TOPK = 40, 256, 8
KEY_MUL = 1 << 18                     # > vocab (248,320)


def load_rows():
    """Every committed + executed-draft row of Stage 9 verify: token, prev, top-8,
    split (0 train / 1 val / 2 test), role, request id."""
    cols = {k: [] for k in ("tok", "prev", "topk", "split", "role", "req")}
    for wl in WORKLOADS:
        z = np.load(COMPACT / f"verify_{wl}.npz")
        tok, pos = z["tok_id"].astype(np.int64), z["tok_pos"].astype(np.int64)
        role, real = z["tok_role"], z["tok_real"].astype(bool)
        ptr = z["iter_tok_ptr"]
        n = len(tok)
        row_req = z["iter_req"][np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))]
        first = np.zeros(n, bool)
        first[ptr[:-1]] = True
        prev = np.full(n, -1, np.int64)
        prev[~first] = tok[np.nonzero(~first)[0] - 1]
        kr = row_req[real].astype(np.int64) * (1 << 24) + pos[real]
        o = np.argsort(kr)
        q = row_req[first].astype(np.int64) * (1 << 24) + pos[first] - 1
        p = np.clip(np.searchsorted(kr[o], q), 0, len(o) - 1)
        hit = kr[o][p] == q
        fi = np.nonzero(first)[0]
        prev[fi[hit]] = tok[real][o][p[hit]]
        tr, va, _ = split_request_ids(wl)
        rid = z["req_ids"]
        sp = np.array([0 if r in tr else 1 if r in va else 2 for r in rid], np.int8)[row_req]
        keep = real | (role >= 2)
        for k, v in (("tok", tok), ("prev", prev), ("topk", z["tok_topk"]), ("split", sp),
                     ("role", role), ("req", rid[row_req])):
            cols[k].append(v[keep])
    return {k: np.concatenate(v) for k, v in cols.items()}


def shrink(c: np.ndarray, parent: np.ndarray, k: float) -> np.ndarray:
    return (c + k * parent) / (c.sum(1, keepdims=True) + k)


class Table:
    """Counts for one row set; the uni/global parents come from the SAME rows."""

    def __init__(self, a: dict, rows: np.ndarray, top_bi: int, top_uni: int):
        tok, prev = a["tok"][rows], a["prev"][rows]
        occ = np.bincount(tok, minlength=int(a["tok"].max()) + 1)
        uni = np.sort(np.argsort(-occ)[:top_uni])
        self.uni = uni[occ[uni] > 0]
        self.ulut = np.full(len(occ) + 1, -1, np.int64)
        self.ulut[self.uni] = np.arange(len(self.uni))
        bkey = np.where(prev >= 0, prev * KEY_MUL + tok, -1)
        ub, cnt = np.unique(bkey[bkey >= 0], return_counts=True)
        top = np.argsort(-cnt)[:top_bi]
        order = np.argsort(ub[top])
        self.keys, self.count = ub[top][order], cnt[top][order].astype(np.int32)
        self.rows = rows
        self.u_idx = self.ulookup(tok)
        self.b_idx = self.blookup(bkey)
        self.b_tok = self.ulookup(self.keys % KEY_MUL)   # parent token of each kept pair

    def ulookup(self, t):
        return self.ulut[np.clip(t, 0, len(self.ulut) - 1)]

    def blookup(self, k):
        p = np.clip(np.searchsorted(self.keys, k), 0, len(self.keys) - 1)
        return np.where((self.keys[p] == k) & (k >= 0), p, -1)

    def layer_counts(self, a: dict, l: int):
        ex = a["topk"][self.rows, l, :].astype(np.int64)

        def acc(idx, n):
            m = idx >= 0
            kk = np.repeat(idx[m], TOPK) * E + ex[m].reshape(-1)
            return np.bincount(kk, minlength=n * E).reshape(n, E).astype(np.float32)
        cu, cb = acc(self.u_idx, len(self.uni)), acc(self.b_idx, len(self.keys))
        g = cu.sum(0)
        return cu, cb, g / g.sum()

    def pair_probs(self, cu, cb, g, k):
        """Shrunk bigram estimate per kept pair, backing off to its token prior."""
        pu = shrink(cu, g[None], k)
        par = np.where((self.b_tok >= 0)[:, None], pu[np.maximum(self.b_tok, 0)], g[None])
        return shrink(cb, par, k), pu


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top-bigrams", type=int, default=300_000)
    ap.add_argument("--top-ids", type=int, default=20_000)
    ap.add_argument("--shrinkage", type=float, nargs="+", default=[30, 100, 300])
    ap.add_argument("--eval-rows", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    a_ = ap.parse_args()
    if a_.out.exists():
        raise SystemExit(f"{a_.out} exists -- refusing to overwrite")
    t0 = time.time()
    a = load_rows()
    train = np.nonzero(a["split"] == 0)[0]
    reqs = sorted(set(a["req"][train].tolist()))
    random.Random(a_.seed).shuffle(reqs)
    fold_a = set(reqs[: len(reqs) // 2])
    in_a = np.fromiter((r in fold_a for r in a["req"][train]), bool, len(train))
    row_sets = {0: train, 1: train[in_a], 2: train[~in_a]}
    print(f"rows loaded {len(a['tok']):,}; train {len(train):,} (fold A {in_a.sum():,} / "
          f"B {(~in_a).sum():,}) {time.time()-t0:.0f}s", flush=True)

    # --- choose k on VAL draft rows with table 0 -----------------------------
    ev = np.nonzero((a["split"] == 1) & (a["role"] >= 2))[0]
    ev = ev[np.linspace(0, len(ev) - 1, min(a_.eval_rows, len(ev))).astype(np.int64)]
    t_all = Table(a, row_sets[0], a_.top_bigrams, a_.top_ids)
    eu = t_all.ulookup(a["tok"][ev])
    eb = t_all.blookup(np.where(a["prev"][ev] >= 0, a["prev"][ev] * KEY_MUL + a["tok"][ev], -1))
    hit = {k: 0.0 for k in a_.shrinkage}
    hit_uni = 0.0
    for l in range(L):
        cu, cb, g = t_all.layer_counts(a, l)
        truth = a["topk"][ev, l, :].astype(np.int64)
        for k in a_.shrinkage:
            pb, pu = t_all.pair_probs(cu, cb, g, k)
            pu_e = np.where((eu >= 0)[:, None], pu[np.maximum(eu, 0)], g[None])
            p = np.where((eb >= 0)[:, None], pb[np.maximum(eb, 0)], pu_e)
            t8 = np.argpartition(-p, TOPK, axis=1)[:, :TOPK]
            hit[k] += float((t8[:, :, None] == truth[:, None, :]).any(-1).mean() * 1.0)
            if k == a_.shrinkage[0]:
                u8 = np.argpartition(-pu_e, TOPK, axis=1)[:, :TOPK]
                hit_uni += float((u8[:, :, None] == truth[:, None, :]).any(-1).mean())
    # .any(-1).mean() over (rows, 8 true experts) == hit@8
    hit = {k: v / L for k, v in hit.items()}
    hit_uni /= L
    k_best = max(hit, key=hit.get)
    print("VAL hit@8 by k: " + ", ".join(f"k={k:g}: {v:.4f}" for k, v in hit.items())
          + f"  (token-only prior {hit_uni:.4f}) -> k={k_best:g}  {time.time()-t0:.0f}s", flush=True)

    # --- build the three tables at k_best -------------------------------------
    out = {"fold_a": np.array(sorted(fold_a)), "fold_b": np.array(sorted(set(reqs) - fold_a)),
           "key_mul": np.int64(KEY_MUL), "k_shrink": np.float32(k_best)}
    for t, rows in row_sets.items():
        tb = t_all if t == 0 else Table(a, rows, a_.top_bigrams, a_.top_ids)
        topk = np.empty((len(tb.keys), L, TOPK), np.uint8)
        freq = np.empty((len(tb.keys), L, TOPK), np.float16)
        for l in range(L):
            cu, cb, g = tb.layer_counts(a, l)
            pb, _ = tb.pair_probs(cu, cb, g, k_best)
            t8 = np.argpartition(-pb, TOPK, axis=1)[:, :TOPK]
            v = np.take_along_axis(pb, t8, 1)
            o = np.argsort(-v, 1)
            topk[:, l] = np.take_along_axis(t8, o, 1).astype(np.uint8)
            freq[:, l] = np.take_along_axis(v, o, 1).astype(np.float16)
        out.update({f"keys{t}": tb.keys, f"topk{t}": topk, f"freq{t}": freq, f"count{t}": tb.count})
        print(f"table {t}: {len(tb.keys):,} pairs from {len(rows):,} rows, "
              f"median count {int(np.median(tb.count))}  {time.time()-t0:.0f}s", flush=True)
    np.savez(a_.out, **out)
    meta = {"k_shrink": k_best, "val_hit_at_8_by_k": hit, "val_hit_at_8_token_only": hit_uni,
            "top_bigrams": a_.top_bigrams, "fold_seed": a_.seed,
            "split": "Stage 9 request-grouped 70/15/15 seed 0; TRAIN rows only; OOF folds A/B",
            "tables": {"0": "all train -> val/test/S10/deploy", "1": "fold A -> used by fold-B samples",
                       "2": "fold B -> used by fold-A samples"}}
    a_.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"saved -> {a_.out}  {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

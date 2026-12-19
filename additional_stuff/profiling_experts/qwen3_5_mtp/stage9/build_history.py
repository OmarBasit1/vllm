"""PLAN Decision 7W -- per-sample index of the N real tokens BEFORE the ctx token.

The ctx slot already holds the last real token before the bonus (absolute
position `position - 1`). History slot k (k = 0..N-1) is the real token at
position `position - 2 - k`: prompt tokens included, so early decode steps have
history too. Every real token of a request has exactly one compact row
(verify_traces' `cont` invariant; prompt rows are ROLE_PREFILL and real), so the
lookup is a plain (request, position) join. With a prompt_tail-N capture only
the last N prompt rows exist; older prompt positions read as padding (-1),
which no sample reaches while N >= --n + 2 (decode starts after the prompt).

Written next to each cache workload (all int, -1/0-padded where the request is
shorter than N+1 tokens -- `hist_row == -1` is the padding mask):
  hist_row     int32 [n, N]  row of that token in compact/<stage>/verify_<wl>.npz,
                             which also indexes verify_<wl>_top32/tok_prob{_ids,s}.npy
  hist_tok     int32 [n, N]  its token id
  hist_role    int8  [n, N]  0 prompt, 1 model-sampled (bonus / correction), 2 accepted draft
  hist_offset  int8  [n, N]  verify iterations between it and this sample's chunk:
                             0 = committed by the previous iteration (like the ctx token),
                             clipped at OFFSET_CAP; prompt tokens get OFFSET_CAP

and, so training can read history routing without touching the (mostly draft-row)
compact files, a table of just the rows history refers to:
  hist_trow            int32   [n, N]      index into the two tables below (-1 = padding)
  hist_table_prob_ids  uint8   [M, 40, 32] top-32 experts of each referenced real row
  hist_table_probs     float16 [M, 40, 32] their router probabilities
Both trainings memmap the tables, so they share one page-cache copy.

Checks before anything is written, on every sample:
  * the position-1 row (the ctx token) reproduces the cache's
    last_accepted_prob_ids / probs exactly -- pins the join
  * slots 0..1 reproduce prev_token_ids[1:3] and prev2_real_topk (where the
    cache marks them valid)

    python -m stage9.build_history --root /export3/.../horizon_cache_s9 --stage stage9
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

COMPACT = Path("/export3/obasit/ClusterMoE/simulator_for_caching/compact")
WORKLOADS = ("codegen", "sharegpt", "wildchat")
N_MAX = 10
OFFSET_CAP = 15
FIELDS = ("hist_row", "hist_tok", "hist_role", "hist_offset")


def build(z, rid, iter_no, position, n: int):
    req_index = {r: i for i, r in enumerate(z["req_ids"])}
    req = np.array([req_index[r] for r in rid], np.int64)
    ptr = z["iter_tok_ptr"]
    row_it = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    real = np.nonzero(z["tok_real"].astype(bool))[0]
    pos, role = z["tok_pos"].astype(np.int64), z["tok_role"]
    shift = 1 << 40
    rkey = z["iter_req"].astype(np.int64)[row_it[real]] * shift + pos[real]
    o = np.argsort(rkey)
    rkey, rrow = rkey[o], real[o]
    if len(np.unique(rkey)) != len(rkey):
        raise SystemExit("two real rows share a (request, position) -- `cont` does not hold")

    def lookup(p):
        q = req[:, None] * shift + p
        i = np.clip(np.searchsorted(rkey, q), 0, len(rkey) - 1)
        return np.where((rkey[i] == q) & (p >= 0), rrow[i], -1)

    # this sample's own verify iteration, to measure how far back each token is
    ikey = z["iter_req"].astype(np.int64) * shift + z["iter_no"].astype(np.int64)
    io = np.argsort(ikey)
    q = req * shift + iter_no.astype(np.int64)
    ip = np.searchsorted(ikey[io], q)
    if not (ikey[io][np.minimum(ip, len(io) - 1)] == q).all():
        raise SystemExit("some cache samples have no compact iteration")
    it_self = io[ip]

    ctx_row = lookup(position.astype(np.int64)[:, None] - 1)[:, 0]
    rows = lookup(position.astype(np.int64)[:, None] - 2 - np.arange(n)[None, :])
    ok = rows >= 0
    r0 = np.maximum(rows, 0)
    tok = np.where(ok, z["tok_id"][r0], 0).astype(np.int32)
    rl = role[r0]
    hrole = np.where(rl == 0, 0, np.where(rl == 1, 1, 2)).astype(np.int8)
    off = it_self[:, None] - 1 - row_it[r0]
    off = np.where(rl == 0, OFFSET_CAP, np.clip(off, 0, OFFSET_CAP))
    return {"hist_row": rows.astype(np.int32), "hist_tok": tok,
            "hist_role": np.where(ok, hrole, 0).astype(np.int8),
            "hist_offset": np.where(ok, off, 0).astype(np.int8)}, ctx_row, it_self, row_it


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--stage", required=True,
                    help="compact subdir holding verify_<workload>.npz (stage9, stage10, ...)")
    ap.add_argument("--compact-root", type=Path, default=COMPACT)
    ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS))
    ap.add_argument("--n", type=int, default=N_MAX)
    a = ap.parse_args()
    for wl in a.workloads:
        d = a.root / wl
        if any((d / f"{k}.npy").exists() for k in FIELDS):
            print(f"[{wl}] history fields exist -- leaving them untouched")
            continue
        z = np.load(a.compact_root / a.stage / f"verify_{wl}.npz")
        top = a.compact_root / a.stage / f"verify_{wl}_top32"
        pid = np.load(top / "tok_prob_ids.npy", mmap_mode="r")
        ppr = np.load(top / "tok_probs.npy", mmap_mode="r")
        rid = np.load(d / "request_id.npy")
        out, ctx_row, it_self, row_it = build(z, rid, np.load(d / "iter_no.npy"),
                                              np.load(d / "position.npy"), a.n)
        # --- checks ---------------------------------------------------------
        if (ctx_row < 0).any():
            raise SystemExit(f"[{wl}] {int((ctx_row < 0).sum())} samples have no position-1 row")
        la_id = np.load(d / "last_accepted_prob_ids.npy", mmap_mode="r")
        la_p = np.load(d / "last_accepted_probs.npy", mmap_mode="r")
        bad = 0
        for s in range(0, len(rid), 20_000):
            e = min(s + 20_000, len(rid))
            r = ctx_row[s:e]
            o = np.argsort(r)                    # memmap reads in file order
            bad += int((pid[r[o]] != la_id[s:e][o]).any((1, 2)).sum()
                       + (ppr[r[o]] != la_p[s:e][o]).any((1, 2)).sum())
        ctx_off = it_self - 1 - row_it[ctx_row]
        role_ctx = z["tok_role"][ctx_row]
        checks = {"ctx top32 == last_accepted": 1.0 - bad / len(rid),
                  "ctx offset == 0 (decode samples)": float((ctx_off[role_ctx != 0] == 0).mean())}
        pti, npt = np.load(d / "prev_token_ids.npy"), np.load(d / "n_prev_token_ids.npy")
        for k in (1, 2):
            m = npt > k
            checks[f"slot{k-1} id == prev_token_ids[{k}]"] = float((out["hist_tok"][m, k - 1] == pti[m, k]).mean())
        p2, npr = np.load(d / "prev2_real_topk.npy", mmap_mode="r"), np.load(d / "n_prev_real.npy")
        for k in (0, 1):
            m = np.nonzero(npr > k + 1)[0]
            m = m[:: max(1, len(m) // 50_000)]
            got = z["tok_topk"][out["hist_row"][m, k]]
            checks[f"slot{k} top8 == prev2_real_topk[{k}]"] = float((got == p2[m, k]).all((1, 2)).mean())
        valid = out["hist_row"] >= 0
        print(f"[{wl}] n={len(rid):,} valid slots {valid.mean():.4f} (all {a.n}: "
              f"{valid.all(1).mean():.4f}); roles prompt/sampled/accepted "
              f"{[round(float(((out['hist_role'] == r) & valid).sum() / valid.sum()), 3) for r in (0, 1, 2)]}; "
              + "  ".join(f"{k}={v:.6f}" for k, v in checks.items()), flush=True)
        if min(checks.values()) < 1.0:
            raise SystemExit(f"[{wl}] a check failed -- NOT writing history fields")
        for k, v in out.items():
            np.save(d / f"{k}.npy", v)
        print(f"[{wl}] wrote {', '.join(FIELDS)}", flush=True)
    for wl in a.workloads:
        write_table(a.root / wl, a.compact_root / a.stage / f"verify_{wl}_top32")


def write_table(d: Path, top: Path) -> None:
    if (d / "hist_trow.npy").exists():
        print(f"[{d.name}] history table exists -- leaving it untouched")
        return
    rows = np.load(d / "hist_row.npy")
    uniq, inv = np.unique(rows[rows >= 0], return_inverse=True)
    trow = np.full(rows.shape, -1, np.int32)
    trow[rows >= 0] = inv
    for name in ("tok_prob_ids", "tok_probs"):
        src = np.load(top / f"{name}.npy", mmap_mode="r")
        dst = np.lib.format.open_memmap(d / f"hist_table_{name[4:]}.npy", "w+", src.dtype,
                                        (len(uniq),) + src.shape[1:])
        for s in range(0, len(uniq), 200_000):
            dst[s:s + 200_000] = src[uniq[s:s + 200_000]]
        dst.flush()
        del dst
    # round trip: table[trow] must be exactly the compact row it came from
    tp = np.load(d / "hist_table_probs.npy", mmap_mode="r")
    src = np.load(top / "tok_probs.npy", mmap_mode="r")
    samp = np.linspace(0, len(uniq) - 1, 20_000).astype(np.int64)
    if not (tp[samp] == src[uniq[samp]]).all():
        raise SystemExit(f"[{d.name}] history table round trip failed")
    np.save(d / "hist_trow.npy", trow)
    print(f"[{d.name}] history table: {len(uniq):,} rows "
          f"({len(uniq) * 40 * 32 * 3 / 1e9:.1f} GB)", flush=True)


if __name__ == "__main__":
    main()

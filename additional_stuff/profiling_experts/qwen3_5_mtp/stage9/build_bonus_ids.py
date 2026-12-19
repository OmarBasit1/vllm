"""Add `bonus_token_id` to a horizon cache: the id of chunk t's bonus token.

The bonus token is the token sampled at the end of iteration t-1 -- known before
drafting, so before the predictor runs -- and it is the PREVIOUS token of draft
d_1. The context-conditioned (bigram) routing prior needs it (PLAN Decision 7V);
build_horizon_cache.py never stored it.

Two independent derivations from the compact verify traces, which must agree on
every sample before anything is written:
  (a) by iteration: the ROLE_DECODE (1) row of compact iteration
      (request, iter_no); its tok_pos must also equal the cache's `position`
  (b) by position:  the real token at absolute position `position` of the request
And a join check: that compact iteration's draft rows (roles 2..1+K) must equal
the cache's own `draft_token_ids`, which pins the join to the right iteration.

    python -m stage9.build_bonus_ids --root /export3/.../horizon_cache_s9 --stage stage9
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

COMPACT = Path("/export3/obasit/ClusterMoE/simulator_for_caching/compact")
WORKLOADS = ("codegen", "sharegpt", "wildchat")


def derive(z, rid: np.ndarray, iter_no: np.ndarray, position: np.ndarray, dids: np.ndarray):
    req_index = {r: i for i, r in enumerate(z["req_ids"])}
    req = np.array([req_index[r] for r in rid], np.int64)
    tok, pos, role = z["tok_id"].astype(np.int64), z["tok_pos"].astype(np.int64), z["tok_role"]
    real = z["tok_real"].astype(bool)
    ptr = z["iter_tok_ptr"]
    shift = 1 << 40
    # (a) iteration join
    ikey = z["iter_req"].astype(np.int64) * shift + z["iter_no"].astype(np.int64)
    o = np.argsort(ikey)
    q = req * shift + iter_no.astype(np.int64)
    p = np.searchsorted(ikey[o], q)
    if not (p < len(o)).all() or not (ikey[o][np.minimum(p, len(o) - 1)] == q).all():
        raise SystemExit("some cache samples have no compact iteration")
    it = o[p]
    start = ptr[it]
    if not (role[start] == 1).all():
        raise SystemExit("first row of a joined iteration is not ROLE_DECODE")
    bid_a, pos_a = tok[start], pos[start]
    k = dids.shape[1]
    drow = start[:, None] + 1 + np.arange(k)[None, :]
    join_ok = (tok[drow] == dids.astype(np.int64)).all(1)
    # (b) position join over real tokens
    rkey = z["iter_req"].astype(np.int64)[np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))]
    rkey = rkey[real] * shift + pos[real]
    o2 = np.argsort(rkey)
    q2 = req * shift + position.astype(np.int64)
    p2 = np.clip(np.searchsorted(rkey[o2], q2), 0, len(o2) - 1)
    found_b = rkey[o2][p2] == q2
    bid_b = np.where(found_b, tok[real][o2][p2], -1)
    return bid_a, pos_a, bid_b, found_b, join_ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--stage", required=True,
                    help="compact subdir holding verify_<workload>.npz (stage9, stage10, ...)")
    ap.add_argument("--compact-root", type=Path, default=COMPACT)
    ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS))
    a = ap.parse_args()
    for wl in a.workloads:
        d = a.root / wl
        out = d / "bonus_token_id.npy"
        if out.exists():
            print(f"[{wl}] {out} exists -- leaving it untouched")
            continue
        z = np.load(a.compact_root / a.stage / f"verify_{wl}.npz")
        rid = np.load(d / "request_id.npy")
        iter_no, position = np.load(d / "iter_no.npy"), np.load(d / "position.npy")
        dids = np.load(d / "draft_token_ids.npy")
        bid_a, pos_a, bid_b, found_b, join_ok = derive(z, rid, iter_no, position, dids)
        checks = {"pos(a)==position": float((pos_a == position).mean()),
                  "found by position": float(found_b.mean()),
                  "(a)==(b)": float((bid_a == bid_b).mean()),
                  "drafts match cache": float(join_ok.mean())}
        print(f"[{wl}] n={len(rid):,} " + "  ".join(f"{k}={v:.6f}" for k, v in checks.items()), flush=True)
        if min(checks.values()) < 1.0:
            raise SystemExit(f"[{wl}] derivations disagree -- NOT writing {out}")
        np.save(out, bid_a.astype(np.int32))
        print(f"[{wl}] wrote {out}")


if __name__ == "__main__":
    main()

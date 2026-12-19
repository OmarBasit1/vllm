"""Read-back validation of a compact_routing.py output file -- checks the
parsed arrays against their own documented invariants, independently of the
raw traces. Also a minimal example of how to consume the format.

    python -m stage9.check_compact /export3/.../compact/stage9/verify_codegen.npz
        [--expect-delivered 580051]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def check(path: Path, expect_delivered: int | None) -> dict:
    z = np.load(path)
    meta = json.loads(str(z["meta_json"]))
    K, mode = meta["K"], meta["mode"]
    fails: dict[str, int] = {}

    def need(name, ok):
        if not ok:
            fails[name] = fails.get(name, 0) + 1

    role, real, pos = z["tok_role"], z["tok_real"], z["tok_pos"].astype(np.int64)
    ptr, pre = z["iter_tok_ptr"], z["iter_is_prefill"].astype(bool)
    acc, nd = z["iter_num_accepted"].astype(np.int64), z["iter_num_draft"].astype(np.int64)
    rptr, req = z["req_iter_ptr"], z["iter_req"]
    n_it = len(pre)
    ntok = np.diff(ptr)
    first = ptr[:-1]

    need("topk_shape", z["tok_topk"].shape[1:] == (40, 8))
    need("row_count", ptr[-1] == len(role) == len(real) == len(pos) == len(z["tok_topk"]))
    need("iter_no_increasing", bool(np.all(np.diff(z["iter_no"]) > 0)))
    dec = ~pre
    # decode iterations: 1+K rows, roles [1, 2..1+K], exactly 1+acc real rows
    need("decode_rows_eq_1_plus_num_draft", bool(np.all(ntok[dec] == 1 + nd[dec])))
    need("decode_row0_is_bonus", bool(np.all(role[first[dec]] == 1)))
    real_per_iter = np.add.reduceat(real.astype(np.int64), first) if n_it else np.zeros(0, np.int64)
    need("decode_real_rows_eq_1_plus_acc", bool(np.all(real_per_iter[dec] == 1 + acc[dec])))
    need("prefill_all_real", bool(np.all(real_per_iter[pre] == ntok[pre])))
    need("prefill_roles_zero", bool(np.all(role[np.repeat(pre, ntok)] == 0)))
    # rows within an iteration are contiguous positions
    d = np.diff(pos)
    within = np.ones(len(pos) - 1, bool)
    within[ptr[1:-1] - 1] = False
    need("positions_contiguous_within_iter", bool(np.all(d[within] == 1)))
    # cross-iteration continuity within a request
    same_req = req[1:] == req[:-1]
    prev_pre = pre[:-1]
    exp = np.where(prev_pre, pos[ptr[1:-1] - 1] + 1, pos[first[:-1]] + 1 + acc[:-1])
    got = pos[first[1:]]
    need("bonus_position_continuity", bool(np.all(got[same_req] == exp[same_req])))
    # requests contiguous, pointers consistent
    need("req_ptr_consistent", bool(np.all(req[rptr[:-1]] == np.arange(len(rptr) - 1))))
    need("req_contiguous", bool(np.all(np.diff(req) >= 0)))
    # drafter bitsets: 8 experts per populated row
    pb = z["iter_mtp_pos_bits"]
    need("pos_bits_shape", pb.shape[1:] == (K + 1, 32))
    pc = POPCOUNT[pb].sum(-1)
    need("pos_bits_decode_rows_popcount_8", bool(np.all(pc[dec] == 8)))
    need("pos_bits_prefill_only_row_K", bool(np.all(pc[pre][:, :K] == 0) and np.all(pc[pre][:, K] == 8)))
    sb = z["iter_mtp_step_bits"]
    need("step_bits_shape", sb.shape[1:] == (K - 1, 32))
    need("step_bits_popcount_8", bool(np.all(POPCOUNT[sb[dec]].sum(-1) == 8)))
    # request accounting
    em, dl, fin = z["req_emitted_tokens"], z["req_delivered_tokens"], z["req_finish"]
    # A long prompt is split across several prefill iterations; only the last
    # chunk of the prompt samples a token, the earlier ones emit nothing.
    pre_emits = pre & ~np.append(pre[1:] & (req[1:] == req[:-1]), False)
    emitted_from_iters = np.add.reduceat(np.where(pre, pre_emits, 1 + acc), rptr[:-1])
    need("req_emitted_eq_sum_of_iter_emissions", bool(np.all(emitted_from_iters == em)))
    need("delivered_le_emitted", bool(np.all(dl <= em)))
    if expect_delivered is not None:
        need("delivered_total_eq_expected", int(dl.sum()) == expect_delivered)
    # prompt rows per request: P without prompt_tail, min(P, N) with it. More
    # is a logger bug; fewer happens legitimately with prefix-cache hits.
    tail = int(meta.get("prompt_tail") or 0)
    short = 0
    if "req_prompt_tokens" in z.files:
        plen = z["req_prompt_tokens"].astype(np.int64)
        pre_rows = np.add.reduceat(np.where(pre, ntok, 0), rptr[:-1]) if n_it else np.zeros(0, np.int64)
        known = plen >= 0
        expect = np.minimum(plen, tail) if tail else plen
        need("prefill_rows_le_expected", bool(np.all(pre_rows[known] <= expect[known])))
        short = int((pre_rows[known] < expect[known]).sum())
    if mode == "draft_only":
        need("draft_only_acc_zero", bool(np.all(acc[dec] == 0)))
        need("draft_only_num_draft_K", bool(np.all(nd[dec] == K)))
    out = {"file": str(path), "meta": meta, "requests": len(rptr) - 1, "iterations": n_it,
           "rows": int(len(role)), "real_rows": int(real.sum()), "rejected_rows": int((real == 0).sum()),
           "emitted": int(em.sum()), "delivered": int(dl.sum()),
           "finish_eos_len_unfinished": np.bincount(fin, minlength=3).tolist(),
           "prompt_tail": tail, "requests_with_fewer_prompt_rows_than_expected": short}
    sd = path.with_name(path.stem + "_top32")
    if sd.is_dir():
        pid = np.load(sd / "tok_prob_ids.npy", mmap_mode="r")
        pv = np.load(sd / "tok_probs.npy", mmap_mode="r")
        need("top32_row_aligned", pid.shape == (len(role), 40, 32) == pv.shape)
        n = min(len(role), 200_000)  # sample for speed
        idx = np.linspace(0, len(role) - 1, n).astype(np.int64)
        eq = np.asarray(pid[idx, :, :8]) == z["tok_topk"][idx]
        out["top32_prob_ids8_eq_topk_frac_sampled"] = round(float(eq.mean()), 6)
        need("top32_prob_ids8_eq_topk", bool(eq.all()))
        p = np.asarray(pv[idx]).astype(np.float32)
        out["top32_mean_mass_top8_rank9to32"] = [round(float(p[..., :8].sum(-1).mean()), 4),
                                                 round(float(p[..., 8:].sum(-1).mean()), 4)]
    out["fail_counts"] = fails
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", type=Path, nargs="+")
    ap.add_argument("--expect-delivered", type=int, default=None)
    a = ap.parse_args()
    bad = 0
    for p in a.npz:
        r = check(p, a.expect_delivered)
        print(json.dumps(r, indent=2))
        bad += sum(r["fail_counts"].values())
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

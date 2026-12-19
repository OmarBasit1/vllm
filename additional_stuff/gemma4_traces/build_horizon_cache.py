"""Predictor training dataset from Gemma-4 **verify** traces at K=8 -- the
Gemma port of Stage 9 `build_horizon_cache.py` (verified-chunk labels only).

    python -m gemma4_traces.build_horizon_cache --trace-root DIR/verify \
        --out-root DIR/horizon_cache_g4 --split-file DIR/horizon_cache_g4/split_by_line.json \
        [--sets s9-codegen ...] [--procs 16]

Input : <trace-root>/<set>/   (mtp_trace_*.msgpack.zst + index + router_meta)
Output: <out-root>/<set>/<field>.npy, meta.json

One sample per spec-decode chunk, joining two consecutive iterations of one
request (identical to Stage 9):
  REGISTER at iteration t-1: after t-1's verify pass the drafter chain runs and
      proposes the drafts d_1..d_K that iteration t verifies. Features come from
      here.
  COMPLETE at iteration t: chunk t = [bonus, d_1..d_K]; labels are the target's
      real routing of those 1+K rows, and t's num_accepted says which are real.

Differences from the Qwen cache (shapes: 30 layers, 128 experts, K=8):
  drafter_hidden  float16 [K, 1024]  row i = output_hidden of draft step i at the
                                     carried row (step 0: row acc_{t-1}, or the
                                     last prompt row after a prefill; steps >= 1:
                                     row 0) -- the draft-dim state whose lm_head
                                     logits picked d_{i+1}. (Qwen used the next
                                     step's input; Gemma's next input is a linear
                                     projection of this state.)
  target_hidden   float16 [2816]     the target's final hidden state at the carried
                                     row = draft step 0's input_hidden there (what
                                     the drafter chain starts from). Not in Qwen's
                                     cache.
  drafter_topk    absent: Gemma's drafter is dense.
  *_weights       the router's top-8 weights divided by Gemma's learned
                  per-expert scale, i.e. renormalised top-8 probabilities that sum
                  to 1, as in the Qwen cache (raw = these x scale; scales are in
                  meta.json's source router_meta).
  request_row     int32  workload line of the sample's request (from its id)
  split           uint8  0 train / 1 val / 2 test: the Qwen forecaster's split
                         of the same prompt (qwen_split.py), so Stage 9's 450
                         test prompts stay held out.

Consolidated capture (uid request ids, `--sets codegen ... lmsys`): request_row
is the uid's row; a split file has no entry for these sets, so no split.npy is
written unless one is supplied. prompt_tail traces: same effect as in the
Qwen cache -- unchanged except decay_ids/decay_vals near the prompt, which
lose prompt rows older than N (weight <= 0.5 ** (N / 64) at the first decode
sample).

All other fields, their dtypes and the join are the Stage 9 ones (see that
file's docstring): last_accepted_* (incl. top-32 prob ids/probs), current_topk,
prev_token_ids, prev_real_topk, prev2_real_*, decay_ids/vals, draft_token_ids,
labels bonus_*/draft_* with top-32 teachers, label_num_accepted, position.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .tracefmt import (
    BACKBONE_HIDDEN, HIDDEN, NUM_EXPERTS, NUM_LAYERS, ROLE_PREFILL, TOPK, chunk_jobs, decode_chunk,
    load_expert_scale, unpack, TOPM_IDS_MODES, is_flush_uid, row_from_uid, trace_k, uid_from_req_id,
)

SETS = ("s9-codegen", "s9-sharegpt", "s9-wildchat", "s10-codegen", "s10-sharegpt", "s10-wildchat")
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}
DECAY_HALFLIFE = 64      # real tokens; gamma = 0.5 ** (1/64)
DECAY_TAIL = 256         # rows kept per iteration for the decay window
DECAY_TOPM = 32          # experts stored per layer


def _process(args):
    """Per iteration, emit (register, complete) halves; the join happens in
    the parent so it can cross chunk boundaries."""
    trace_dir, chunk_name, K, scale = args
    ch = decode_chunk(trace_dir, chunk_name)
    if ch.get("prob_mode") not in TOPM_IDS_MODES:
        raise ValueError(f"{chunk_name}: needs prob_mode in {TOPM_IDS_MODES}, got {ch.get('prob_mode')}")
    layer_idx = np.arange(NUM_LAYERS)[None, :, None]
    out, skipped = [], {}
    for it in ch["iterations"]:
        if len(it["req_ids"]) != 1:
            raise ValueError(f"{chunk_name}: iteration {it['iter_no']} is not bs=1")
        rid = it["req_ids"][0]
        ino = int(it["iter_no"])
        tgt = it["target"]
        roles = unpack(it["token_role"])
        topk = unpack(tgt["topk_ids"])
        tw = unpack(tgt["topk_weights"]).astype(np.float32)
        if scale is not None:
            tw = tw / scale[layer_idx, topk]
        pid = unpack(tgt["prob_ids"])
        pv = unpack(tgt["probs"])
        pre = bool((roles == ROLE_PREFILL).all())
        n = len(roles)
        acc = int(unpack(it["req_num_accepted"])[0])
        nd = int(unpack(it["req_num_draft"])[0])
        tok_ids = unpack(it["token_ids"])
        real_slice = slice(None) if pre else slice(0, acc + 1)
        real_ids = tok_ids[real_slice][-3:].astype(np.int32)
        real_topk = topk[real_slice][-DECAY_TAIL:].astype(np.uint8)
        real_tw = tw[real_slice][-3:].astype(np.float16)

        complete = None
        if not pre and nd == K and n == K + 1:
            complete = {
                "bonus_topk": topk[0].astype(np.uint8), "draft_topk": topk[1:].astype(np.uint8),
                "bonus_weights": tw[0].astype(np.float16), "draft_weights": tw[1:].astype(np.float16),
                "bonus_prob_ids": pid[0].astype(np.uint8), "bonus_probs": pv[0].astype(np.float16),
                "draft_prob_ids": pid[1:].astype(np.uint8), "draft_probs": pv[1:].astype(np.float16),
                "label_num_accepted": acc,
                "draft_token_ids": np.asarray(it["req_draft_token_ids"][0], np.int32),
                "position": int(unpack(it["token_positions"])[0]),
            }
        elif not pre:
            skipped["complete_num_draft_ne_K"] = skipped.get("complete_num_draft_ne_K", 0) + 1

        register = None
        steps = it.get("draft") or []
        if len(steps) == K:
            last = n - 1 if pre else acc  # verified: carried step-0 row
            h = np.zeros((K, HIDDEN), np.float16)
            ok = True
            for i in range(K):
                x = unpack(steps[i].get("output_hidden"))
                row = last if i == 0 else 0
                if x is None or x.shape[0] <= row or x.shape[1] != HIDDEN or (i > 0 and x.shape[0] != 1):
                    ok = False
                    break
                h[i] = x[row]
            th = unpack(steps[0].get("input_hidden")) if ok else None
            if th is None or th.shape[0] <= last or th.shape[1] != BACKBONE_HIDDEN:
                ok = False
            if ok:
                register = {
                    "drafter_hidden": h,
                    "target_hidden": th[last].astype(np.float16),
                    "last_accepted_topk": topk[last].astype(np.uint8),
                    "last_accepted_weights": tw[last].astype(np.float16),
                    "last_accepted_prob_ids": pid[last].astype(np.uint8),
                    "last_accepted_probs": pv[last].astype(np.float16),
                    "current_topk": topk[0].astype(np.uint8),
                    "num_accepted_prev": -1 if pre else acc,
                    "from_prefill": int(pre),
                }
            else:
                skipped["register_bad_step_shapes"] = skipped.get("register_bad_step_shapes", 0) + 1
        elif steps:
            skipped["register_num_steps_ne_K"] = skipped.get("register_num_steps_ne_K", 0) + 1
        out.append((rid, ino, register, complete, real_ids, real_topk, real_tw))
    return out, skipped


FIELDS = {
    "drafter_hidden": np.float16, "target_hidden": np.float16, "last_accepted_topk": np.uint8,
    "last_accepted_weights": np.float16, "last_accepted_prob_ids": np.uint8, "last_accepted_probs": np.float16,
    "current_topk": np.uint8, "num_accepted_prev": np.int8, "from_prefill": np.uint8,
    "prev_token_ids": np.int32, "n_prev_token_ids": np.int8,
    "prev_real_topk": np.uint8, "decay_ids": np.uint8, "decay_vals": np.float16,
    "prev2_real_topk": np.uint8, "prev2_real_weights": np.float16, "n_prev_real": np.int8,
    "bonus_topk": np.uint8, "draft_topk": np.uint8, "bonus_weights": np.float16, "draft_weights": np.float16,
    "bonus_prob_ids": np.uint8, "bonus_probs": np.float16, "draft_prob_ids": np.uint8, "draft_probs": np.float16,
    "label_num_accepted": np.int8, "draft_token_ids": np.int32, "position": np.int32,
}


def _row_of(rid: str) -> int:
    # "chatcmpl-<uid>-<8 hex>"; uid = "<benchmark>-<5-digit row>" (consolidated
    # capture) or "<set>-<row>" (older collect.py) -- the workload line either way
    row = row_from_uid(uid_from_req_id(rid))
    if row is None:
        raise ValueError(f"request id {rid!r} does not name a workload row")
    return row


def build(set_name: str, trace_root: Path, out_root: Path, split: list[str] | None,
          procs: int, K: int, limit: int | None) -> Path:
    trace_dir = trace_root / set_name
    scale = load_expert_scale(trace_dir)
    if scale is None:
        raise SystemExit(f"{trace_dir}: no router_meta_pid*.npz (per-expert scales)")
    jobs = [(d, c, K, scale) for d, c in chunk_jobs(trace_dir, limit)]
    if not jobs:
        raise SystemExit(f"no indexed chunks under {trace_dir}")
    t0 = time.time()
    cols: dict[str, list] = {k: [] for k in FIELDS}
    rids, inos = [], []
    skipped: dict[str, int] = {}
    pending = None  # (rid, iter_no, register) of the previous iteration
    cur_rid, hist = None, []  # rolling real-token ids within the current request
    gamma = 0.5 ** (1.0 / DECAY_HALFLIFE)
    decay = np.zeros((NUM_LAYERS, NUM_EXPERTS), np.float32)   # rolling decayed counts
    prev_routing = None   # routing of the most recent real token
    rhist: list = []      # (topk, weights) of this request's last 3 real tokens, newest last
    n_iters = n_unjoined = n_flush = 0
    with ProcessPoolExecutor(procs) as ex:
        for ci, (recs, sk) in enumerate(ex.map(_process, jobs, chunksize=2), 1):
            for k, v in sk.items():
                skipped[k] = skipped.get(k, 0) + v
            for rid, ino, register, complete, real_ids, real_topk, real_tw in recs:
                if is_flush_uid(uid_from_req_id(rid)):     # collect.py's end-of-run 1-token request
                    n_flush += 1
                    pending = None
                    continue
                n_iters += 1
                if complete is not None:
                    if pending is not None and pending[0] == rid and pending[1] == ino - 1 and pending[2] is not None:
                        for k, v in pending[2].items():
                            cols[k].append(v)
                        for k, v in complete.items():
                            cols[k].append(v)
                        rids.append(rid)
                        inos.append(ino)
                    else:
                        n_unjoined += 1
                # register of t is "state after iteration t": its histories
                # include t's own real tokens (Stage 9 convention).
                if rid != cur_rid:
                    cur_rid, hist = rid, []
                    decay[:] = 0.0
                    prev_routing = None
                    rhist = []
                rhist.extend(zip(real_topk[-len(real_tw):], real_tw))
                del rhist[:-3]
                hist.extend(int(x) for x in real_ids)
                del hist[:-8]
                m = len(real_topk)
                if m:
                    decay *= gamma ** m
                    w = gamma ** np.arange(m - 1, -1, -1, dtype=np.float32)
                    rows = np.arange(NUM_LAYERS)[None, :, None]
                    np.add.at(decay, (np.broadcast_to(rows, real_topk.shape),
                                      real_topk.astype(np.int64)),
                              np.broadcast_to(w[:, None, None], real_topk.shape))
                if register is not None:
                    p = hist[::-1][:3]
                    register["prev_token_ids"] = np.array(p + [0] * (3 - len(p)), np.int32)
                    register["n_prev_token_ids"] = np.int8(len(p))
                    register["prev_real_topk"] = (real_topk[-2] if m >= 2 else
                                                  (prev_routing if prev_routing is not None
                                                   else real_topk[-1])).astype(np.uint8)
                    older = [rhist[max(len(rhist) - 1 - j, 0)] for j in (1, 2)]
                    register["prev2_real_topk"] = np.stack([t for t, _ in older]).astype(np.uint8)
                    register["prev2_real_weights"] = np.stack([w for _, w in older]).astype(np.float16)
                    register["n_prev_real"] = np.int8(len(rhist))
                    top = np.argpartition(-decay, DECAY_TOPM, axis=1)[:, :DECAY_TOPM]
                    val = np.take_along_axis(decay, top, axis=1)
                    o2 = np.argsort(-val, axis=1)
                    top, val = np.take_along_axis(top, o2, 1), np.take_along_axis(val, o2, 1)
                    register["decay_ids"] = top.astype(np.uint8)
                    register["decay_vals"] = (val / np.maximum(decay.sum(1, keepdims=True), 1e-6)
                                              ).astype(np.float16)
                if m:
                    prev_routing = real_topk[-1]
                pending = (rid, ino, register)
            if ci % 500 == 0 or ci == len(jobs):
                print(f"[{set_name}] {ci}/{len(jobs)} chunks, {len(rids)} samples, {time.time()-t0:.0f}s",
                      flush=True)

    d = out_root / set_name
    d.mkdir(parents=True, exist_ok=True)
    for k, dt in FIELDS.items():
        np.save(d / f"{k}.npy", np.asarray(np.stack(cols[k]) if np.ndim(cols[k][0]) else np.array(cols[k]), dt))
        cols[k] = None
    rows = np.array([_row_of(r) for r in rids], np.int32)
    np.save(d / "request_id.npy", np.array(rids))
    np.save(d / "iter_no.npy", np.array(inos, np.int64))
    np.save(d / "request_row.npy", rows)
    if split is not None:
        np.save(d / "split.npy", np.array([SPLIT_CODE[split[r]] for r in rows], np.uint8))
    meta = {"set": set_name, "K": K, "source": str(trace_dir), "n_chunks": len(jobs),
            "n_iterations": n_iters, "n_samples": len(rids), "n_requests": len(set(rids)),
            "unjoined_completions": n_unjoined, "flush_iterations_skipped": n_flush, "skipped": skipped,
            "weights": "topk_weights / per_expert_scale (sum to 1)",
            "drafter_hidden": "output_hidden (1024) of draft step i at the carried row",
            "target_hidden": "step-0 input_hidden (2816) at the carried row: target final hidden state",
            "split_codes": SPLIT_CODE if split is not None else None,
            "partial": bool(limit), "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{set_name}] wrote {len(rids)} samples -> {d} ({time.time()-t0:.0f}s); unjoined={n_unjoined} "
          f"skipped={skipped}", flush=True)
    return d


def check_cache(d: Path) -> dict:
    """Cross-sample invariants the join must satisfy (Stage 9 checks, minus
    the drafter-routing and draft-only ones, plus split consistency)."""
    L = lambda k: np.load(d / f"{k}.npy", mmap_mode="r")  # noqa: E731
    rid, ino = L("request_id"), L("iter_no")
    lab, prev = L("label_num_accepted").astype(np.int64), L("num_accepted_prev").astype(np.int64)
    pos, frm = L("position").astype(np.int64), L("from_prefill").astype(bool)
    same = (rid[1:] == rid[:-1]) & (ino[1:] == ino[:-1] + 1)
    res = {
        "samples": len(rid), "requests": len(np.unique(rid)),
        "from_prefill_samples": int(frm.sum()),
        "acc_handoff_ok_frac": float((lab[:-1][same] == prev[1:][same]).mean()) if same.any() else None,
        "position_advance_ok_frac": float((pos[1:][same] == pos[:-1][same] + 1 + lab[:-1][same]).mean())
        if same.any() else None,
        "prefill_samples_have_prev_minus1": bool(np.all(prev[frm] == -1)),
        "one_prefill_sample_per_request_max": bool(np.bincount(np.unique(rid[frm], return_inverse=True)[1]).max() <= 1)
        if frm.any() else True,
        "consecutive_pairs": int(same.sum()),
    }
    pti, npti = L("prev_token_ids"), L("n_prev_token_ids").astype(np.int64)
    dti = L("draft_token_ids")
    pair = np.nonzero(same & (lab[:-1] >= 1))[0]
    if len(pair):
        expect = np.asarray(dti)[pair, lab[pair] - 1]
        res["prev_token_id_matches_accepted_draft_frac"] = float((np.asarray(pti)[pair + 1, 0] == expect).mean())
        res["prev_token_id_pairs_checked"] = int(len(pair))
    res["n_prev_token_ids_min"] = int(npti.min())
    la, pid = L("last_accepted_topk"), L("last_accepted_prob_ids")
    n = min(len(rid), 100_000)
    idx = np.linspace(0, len(rid) - 1, n).astype(np.int64)
    res["prob_ids8_eq_last_accepted_topk_frac"] = float((np.asarray(pid[idx, :, :8]) == np.asarray(la[idx])).mean())
    w = np.asarray(L("last_accepted_weights")[idx]).astype(np.float64)
    res["last_accepted_weights_sum_maxdev"] = float(np.abs(w.sum(-1) - 1).max())
    res["bonus_prob_ids8_eq_bonus_topk_frac"] = float(
        (np.asarray(L("bonus_prob_ids")[idx, :, :8]) == np.asarray(L("bonus_topk")[idx])).mean())
    res["draft_prob_ids8_eq_draft_topk_frac"] = float(
        (np.asarray(L("draft_prob_ids")[idx, :, :, :8]) == np.asarray(L("draft_topk")[idx])).mean())
    dw = np.asarray(L("draft_weights")[idx]).astype(np.float64)
    res["draft_weights_sum_maxdev"] = float(np.abs(dw.sum(-1) - 1).max())
    p2 = L("prev2_real_topk")
    res["prev2_row0_eq_prev_real_topk_frac"] = float((np.asarray(p2[:, 0]) == np.asarray(L("prev_real_topk"))).mean())
    w2 = np.asarray(L("prev2_real_weights")[idx]).astype(np.float64)
    res["prev2_real_weights_sum_maxdev"] = float(np.abs(w2.sum(-1) - 1).max())
    dh = np.asarray(L("drafter_hidden")[idx]).astype(np.float32)
    res["drafter_hidden_finite"] = bool(np.isfinite(dh).all())
    res["drafter_hidden_rows_nonzero_frac"] = float((np.abs(dh).sum(-1) > 0).mean())
    th = np.asarray(L("target_hidden")[idx]).astype(np.float32)
    res["target_hidden_finite"] = bool(np.isfinite(th).all())
    res["target_hidden_rows_nonzero_frac"] = float((np.abs(th).sum(-1) > 0).mean())
    if (d / "split.npy").exists():
        sp, rows = L("split"), L("request_row")
        per_row = {}
        for r, s in zip(np.asarray(rows), np.asarray(sp)):
            per_row.setdefault(int(r), set()).add(int(s))
        res["split_consistent_per_request"] = all(len(v) == 1 for v in per_row.values())
        res["split_sample_counts"] = {k: int((np.asarray(sp) == c).sum()) for k, c in SPLIT_CODE.items()}
        res["split_request_counts"] = {k: sum(1 for v in per_row.values() if c in v) for k, c in SPLIT_CODE.items()}
    res["ok"] = (res["acc_handoff_ok_frac"] in (None, 1.0) and res["position_advance_ok_frac"] in (None, 1.0)
                 and res["prefill_samples_have_prev_minus1"] and res["one_prefill_sample_per_request_max"]
                 and res["prob_ids8_eq_last_accepted_topk_frac"] == 1.0 and res["drafter_hidden_finite"]
                 and res["drafter_hidden_rows_nonzero_frac"] == 1.0
                 and res["target_hidden_finite"] and res["target_hidden_rows_nonzero_frac"] == 1.0
                 and res["last_accepted_weights_sum_maxdev"] < 5e-3
                 and res["draft_weights_sum_maxdev"] < 5e-3
                 and res.get("prev_token_id_matches_accepted_draft_frac", 1.0) == 1.0
                 and res["n_prev_token_ids_min"] >= 1
                 and res["prev2_row0_eq_prev_real_topk_frac"] == 1.0
                 and res["bonus_prob_ids8_eq_bonus_topk_frac"] == 1.0
                 and res["draft_prob_ids8_eq_draft_topk_frac"] == 1.0
                 and res["prev2_real_weights_sum_maxdev"] < 5e-3
                 and res.get("split_consistent_per_request", True))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace-root", type=Path, required=True, help="dir holding one subdir per set")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--split-file", type=Path, default=None, help="qwen_split.py output")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--k", type=int, default=None,
                    help="drafts per step (default: the trace header's num_speculative_tokens, else 8)")
    ap.add_argument("--limit-chunks", type=int, default=None)
    ap.add_argument("--check-only", action="store_true", help="validate existing output, do not rebuild")
    a = ap.parse_args()
    splits = json.loads(a.split_file.read_text())["split"] if a.split_file else {}
    for s in a.sets:
        d = (a.out_root / s if a.check_only else
             build(s, a.trace_root, a.out_root, splits.get(s), a.procs,
                   a.k if a.k is not None else trace_k(a.trace_root / s), a.limit_chunks))
        r = check_cache(d)
        print(json.dumps({"set": s, **r}, indent=2), flush=True)
        (d / "check.json").write_text(json.dumps(r, indent=2))
        if not r["ok"]:
            raise SystemExit(f"[{s}] cache check FAILED")


if __name__ == "__main__":
    main()

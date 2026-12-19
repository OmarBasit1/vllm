"""Predictor training dataset from Stage 9 **verify** traces, at K=8 -- the K=8
successor of stage7/horizon_cache.py, carrying the features adopted in Session
14 plus the new top-32 soft routing input.

    python -m stage9.build_horizon_cache --workload codegen [--procs 12]

Input : /export3/obasit/ClusterMoE/mtp_pred/traces/stage9/verify/<workload>/
Output: /export3/obasit/ClusterMoE/mtp_pred/horizon_cache_s9/<workload>/<field>.npy

One sample per spec-decode chunk, joining two consecutive iterations of one
request:
  REGISTER at iteration t-1: after t-1's verify pass the drafter chain runs and
      proposes the drafts d_1..d_K that iteration t verifies. Features come from
      here.
  COMPLETE at iteration t: chunk t = [bonus, d_1..d_K]; labels are the target's
      real routing of those 1+K rows, and t's num_accepted says which are real.

The row conventions below are all checked on every iteration by
stage9/verify_traces.py (`carry`, `chain`, `draftids`, `cont`).

INPUT features (from t-1 unless noted)
  drafter_hidden        float16 [K, 2048]  row i = drafter state that produced d_{i+1}:
                                           i < K-1: step_{i+1}.input_hidden[0]
                                           i = K-1: step_{K-1}.output_hidden[0]
                                           (row 0 == step0.output_hidden[acc_{t-1}])
  last_accepted_topk    uint8   [40, 8]    target routing of t-1's LAST real token
                                           (row acc_{t-1} of chunk t-1; after a prefill,
                                           the last prompt row)            [adopted, S14 r1]
  last_accepted_weights float16 [40, 8]    its router weights              [adopted, S14 r3]
  last_accepted_prob_ids uint8  [40, 32]   its top-32 experts (ranks 0-7 == topk)   [NEW]
  last_accepted_probs   float16 [40, 32]   their probabilities                        [NEW]
  draft_token_ids       int32   [K]        d_1..d_K, read from COMPLETING iteration t's
                                           req_draft_token_ids             [adopted, S14 r2]
  drafter_topk          uint8   [K, 8]     drafter's own router top-8 for d_1..d_K
                                           (step 0 row acc_{t-1}; steps 1..K-1 row 0)
  current_topk          uint8   [40, 8]    t-1's bonus-row routing -- the STALE feature,
                                           kept only for A/B against last_accepted_topk
  prev_token_ids        int32   [3]        ids of the last 3 REAL tokens as of the end of
                                           t-1, most recent first. [0] is the identity of
                                           the very token whose routing last_accepted_topk
                                           holds. Padded with 0 -- use n_prev_token_ids,
                                           since 0 is itself a valid token id.  [TODO 4a.3]
  n_prev_token_ids      int8               how many of prev_token_ids are valid (1..3)
  prev_real_topk        uint8   [40, 8]    routing of the real token BEFORE the last one.
                                           Enables the "stickiness" scalar (top-8 overlap
                                           between the last two real tokens) without
                                           re-reading the traces.                 [TODO 4c]
  prev2_real_topk       uint8   [2, 40, 8] routing of the 2nd- and 3rd-most-recent real
                                           tokens (row 0 == prev_real_topk). Padded by
                                           repeating the oldest one available.  [R5 #2e]
  prev2_real_weights    float16 [2, 40, 8] their router weights -- the joint model's
                                           per-token context slots need weights, and
                                           prev_real_topk alone has only ids
  n_prev_real           int8               real tokens this request has so far,
                                           including the last one, capped at 3
  decay_ids             uint8   [40, 32]   the 32 most-used experts per layer over a
                                           DECAYED window of this request's recent real
                                           tokens (half-life 64 tokens)         [TODO 4b.3]
  decay_vals          float16   [40, 32]   their decayed shares, normalised per layer.
                                           Distinct from the rejected `history`, which was
                                           a 3-iteration BINARY multi-hot; this is a
                                           long-window weighted frequency.
  num_accepted_prev     int8               acc_{t-1} (-1 if t-1 was a prefill)
  from_prefill          uint8              1 if t-1 was a prefill iteration

LABELS (from t)
  bonus_topk            uint8   [40, 8]    chunk t row 0
  draft_topk            uint8   [K, 40, 8] chunk t rows 1..K (rejected rows included --
                                           mask with label_num_accepted)
  bonus_weights         float16 [40, 8]
  draft_weights         float16 [K, 40, 8]
  label_num_accepted    int8               acc_t: draft_i is a real token iff i <= this
  bonus_prob_ids        uint8   [40, 32]   the label tokens' top-32 router probs with their
  bonus_probs           float16 [40, 32]   expert ids (ranks 0..7 == *_topk). Teacher for
  draft_prob_ids        uint8   [K, 40, 32] truncated distillation, TODO 6.2 -- the
  draft_probs           float16 [K, 40, 32] near-miss experts ranked 9..32

ID / bookkeeping
  request_id            str
  position              int32              absolute position of chunk t's bonus token
  iter_no               int64              t

prompt_tail traces (logger kept only the last N prompt rows per request): the
join, labels and every feature taken from the last real token(s) are
unchanged as long as N >= 3 (last_accepted_*, prev_token_ids, prev_real_topk,
prev2_real_*). decay_ids / decay_vals DO change for samples near the prompt:
prompt rows older than N no longer enter the decayed window. Their weight at
the first decode sample is <= 0.5 ** (N / 64) of the total (6.25% at N=256,
negligible at N >= 1024). Note the window was already cut at DECAY_TAIL = 256
rows per iteration, so a chunked prefill never contributed its full prompt.

Deliberately NOT included (each was screened and rejected on the K=4 corpus,
Session 14): target_hidden (+0.0001), history_topk (-0.0050), all accepted rows
of t-1 (-0.0079), listwise soft labels. Add them back here if you want to
re-screen at K=8.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .tracefmt import (
    HIDDEN, NUM_EXPERTS, NUM_LAYERS, ROLE_PREFILL, TOP_M, TOPK, TOPM_IDS_MODES, TRACE_ROOT, WORKLOADS,
    chunk_jobs, decode_chunk, trace_k, unpack,
)

OUT_ROOT = Path("/export3/obasit/ClusterMoE/mtp_pred/horizon_cache_s9")
DECAY_HALFLIFE = 64      # real tokens; gamma = 0.5 ** (1/64)
DECAY_TAIL = 256         # rows kept per iteration for the decay window
DECAY_TOPM = 32          # experts stored per layer



def _process(args):
    """Per iteration, emit (register, complete) halves; the join happens in
    the parent so it can cross chunk boundaries."""
    trace_dir, chunk_name, K = args
    ch = decode_chunk(trace_dir, chunk_name)
    if ch.get("prob_mode") not in TOPM_IDS_MODES:
        raise ValueError(f"{chunk_name}: needs prob_mode in {TOPM_IDS_MODES}, got {ch.get('prob_mode')}")
    out, skipped = [], {}
    for it in ch["iterations"]:
        if len(it["req_ids"]) != 1:
            raise ValueError(f"{chunk_name}: iteration {it['iter_no']} is not bs=1")
        rid = it["req_ids"][0]
        ino = int(it["iter_no"])
        tgt = it["target"]
        roles = unpack(it["token_role"])
        topk = unpack(tgt["topk_ids"])
        tw = unpack(tgt["topk_weights"])
        pid = unpack(tgt["prob_ids"])
        pv = unpack(tgt["probs"])
        pre = bool((roles == ROLE_PREFILL).all())
        n = len(roles)
        acc = int(unpack(it["req_num_accepted"])[0])
        nd = int(unpack(it["req_num_draft"])[0])
        # ids of this iteration's REAL tokens (prefill: every row; decode: bonus
        # + the accepted drafts, rows 0..acc). Only the last 3 are ever needed,
        # and the parent stitches them across iterations.
        tok_ids = unpack(it["token_ids"])
        real_slice = slice(None) if pre else slice(0, acc + 1)
        real_ids = tok_ids[real_slice][-3:].astype(np.int32)
        # routing of this iteration's real tokens, newest last. The decay window
        # only needs the tail: at half-life 64 a prefill's early rows contribute
        # ~0, so 256 rows is far past the point of mattering.
        real_topk = topk[real_slice][-DECAY_TAIL:].astype(np.uint8)
        real_tw = tw[real_slice][-3:].astype(np.float16)       # weights of the last 3 only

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
            dt = np.zeros((K, TOPK), np.uint8)
            ok = True
            for i in range(K):
                if i < K - 1:
                    x = unpack(steps[i + 1].get("input_hidden"))
                    if x is None or x.shape[0] != 1:
                        ok = False
                        break
                    h[i] = x[0]
                else:
                    x = unpack(steps[K - 1].get("output_hidden"))
                    if x is None or x.shape[0] != 1:
                        ok = False
                        break
                    h[i] = x[0]
                s = unpack(steps[i].get("topk_ids"))
                if s is None:
                    ok = False
                    break
                dt[i] = s[last] if i == 0 else s[0]
            if ok:
                register = {
                    "drafter_hidden": h, "drafter_topk": dt,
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
    "drafter_hidden": np.float16, "drafter_topk": np.uint8, "last_accepted_topk": np.uint8,
    "last_accepted_weights": np.float16, "last_accepted_prob_ids": np.uint8, "last_accepted_probs": np.float16,
    "current_topk": np.uint8, "num_accepted_prev": np.int8, "from_prefill": np.uint8,
    "prev_token_ids": np.int32, "n_prev_token_ids": np.int8,
    "prev_real_topk": np.uint8, "decay_ids": np.uint8, "decay_vals": np.float16,
    "prev2_real_topk": np.uint8, "prev2_real_weights": np.float16, "n_prev_real": np.int8,
    "bonus_topk": np.uint8, "draft_topk": np.uint8, "bonus_weights": np.float16, "draft_weights": np.float16,
    "bonus_prob_ids": np.uint8, "bonus_probs": np.float16, "draft_prob_ids": np.uint8, "draft_probs": np.float16,
    "label_num_accepted": np.int8, "draft_token_ids": np.int32, "position": np.int32,
}


def build(workload: str, procs: int, K: int, out_root: Path, limit: int | None,
          trace_mode: str = "verify", label_mode: str = "verified_chunk",
          trace_root: Path = TRACE_ROOT) -> Path:
    trace_dir = trace_root / trace_mode / workload
    jobs = [(d, c, K) for d, c in chunk_jobs(trace_dir, limit)]
    if not jobs:
        raise SystemExit(f"no indexed chunks under {trace_dir}")
    t0 = time.time()
    cols: dict[str, list] = {k: [] for k in FIELDS}
    rids, inos = [], []
    original_accs = []
    skipped: dict[str, int] = {}
    pending = None  # (rid, iter_no, register) of the previous iteration
    cur_rid, hist = None, []  # rolling real-token ids within the current request
    gamma = 0.5 ** (1.0 / DECAY_HALFLIFE)
    decay = np.zeros((NUM_LAYERS, NUM_EXPERTS), np.float32)   # rolling decayed counts
    prev_routing = None   # routing of the most recent real token, for stickiness
    rhist: list = []      # (topk, weights) of this request's last 3 real tokens, newest last
    actual_candidates, actual_labels = deque(), deque()
    actual_tail_dropped = 0
    n_iters = n_unjoined = 0
    with ProcessPoolExecutor(procs) as ex:
        for ci, (recs, sk) in enumerate(ex.map(_process, jobs, chunksize=2), 1):
            for k, v in sk.items():
                skipped[k] = skipped.get(k, 0) + v
            for rid, ino, register, complete, real_ids, real_topk, real_tw in recs:
                n_iters += 1
                if label_mode == "actual_continuation" and cur_rid is not None and rid != cur_rid:
                    actual_tail_dropped += len(actual_candidates)
                    actual_candidates.clear()
                    actual_labels.clear()
                if complete is not None:
                    if pending is not None and pending[0] == rid and pending[1] == ino - 1 and pending[2] is not None:
                        if label_mode == "verified_chunk":
                            for k, v in pending[2].items():
                                cols[k].append(v)
                            for k, v in complete.items():
                                cols[k].append(v)
                            rids.append(rid)
                            inos.append(ino)
                        else:
                            actual_candidates.append((rid, ino, pending[2], complete["draft_token_ids"],
                                                      complete["position"], complete["label_num_accepted"]))
                            actual_labels.append({k: complete[k] for k in
                                                  ("bonus_topk", "bonus_weights", "bonus_prob_ids", "bonus_probs")})
                            if len(actual_labels) == K + 1:
                                crid, cino, creg, cdids, cpos, corig_acc = actual_candidates.popleft()
                                window = list(actual_labels)
                                ccomplete = {
                                    "bonus_topk": window[0]["bonus_topk"],
                                    "draft_topk": np.stack([x["bonus_topk"] for x in window[1:]]),
                                    "bonus_weights": window[0]["bonus_weights"],
                                    "draft_weights": np.stack([x["bonus_weights"] for x in window[1:]]),
                                    "bonus_prob_ids": window[0]["bonus_prob_ids"],
                                    "draft_prob_ids": np.stack([x["bonus_prob_ids"] for x in window[1:]]),
                                    "bonus_probs": window[0]["bonus_probs"],
                                    "draft_probs": np.stack([x["bonus_probs"] for x in window[1:]]),
                                    "label_num_accepted": np.int8(K),
                                    "draft_token_ids": cdids,
                                    "position": cpos,
                                }
                                for k, v in creg.items():
                                    cols[k].append(v)
                                for k, v in ccomplete.items():
                                    cols[k].append(v)
                                rids.append(crid)
                                inos.append(cino)
                                original_accs.append(corig_acc)
                                actual_labels.popleft()
                    else:
                        n_unjoined += 1
                        if label_mode == "actual_continuation":
                            actual_tail_dropped += len(actual_candidates)
                            actual_candidates.clear()
                            actual_labels.clear()
                # register of t is "state after iteration t", so its token-id
                # history includes t's own real tokens -- same convention as
                # last_accepted_topk, which is t's LAST real token's routing.
                if rid != cur_rid:
                    cur_rid, hist = rid, []
                    decay[:] = 0.0
                    prev_routing = None
                    rhist = []
                rhist.extend(zip(real_topk[-len(real_tw):], real_tw))
                del rhist[:-3]
                hist.extend(int(x) for x in real_ids)
                del hist[:-8]
                # decay the window by one step per real token, then add that
                # token, without looping in Python: after m tokens the state is
                # state*g^m + sum_i g^(m-i) * onehot(row_i).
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
                    # second-most-recent real token: the one before this
                    # iteration's last, else the previous iteration's last
                    register["prev_real_topk"] = (real_topk[-2] if m >= 2 else
                                                  (prev_routing if prev_routing is not None
                                                   else real_topk[-1])).astype(np.uint8)
                    # same fallback as prev_real_topk: with fewer real tokens
                    # than asked for, repeat the oldest one available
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
                print(f"[{workload}] {ci}/{len(jobs)} chunks, {len(rids)} samples, {time.time()-t0:.0f}s", flush=True)

    if label_mode == "actual_continuation":
        actual_tail_dropped += len(actual_candidates)

    d = out_root / workload
    d.mkdir(parents=True, exist_ok=True)
    for k, dt in FIELDS.items():
        np.save(d / f"{k}.npy", np.asarray(np.stack(cols[k]) if np.ndim(cols[k][0]) else np.array(cols[k]), dt))
        cols[k] = None
    np.save(d / "request_id.npy", np.array(rids))
    np.save(d / "iter_no.npy", np.array(inos, np.int64))
    if label_mode == "actual_continuation":
        np.save(d / "original_label_num_accepted.npy", np.asarray(original_accs, np.int8))
    meta = {"workload": workload, "K": K, "source": str(trace_dir), "n_chunks": len(jobs), "n_iterations": n_iters,
            "n_samples": len(rids), "unjoined_completions": n_unjoined, "skipped": skipped,
            "trace_mode": trace_mode, "label_mode": label_mode,
            "actual_tail_samples_dropped": actual_tail_dropped,
            "partial": bool(limit), "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{workload}] wrote {len(rids)} samples -> {d} ({time.time()-t0:.0f}s); unjoined={n_unjoined} "
          f"skipped={skipped}", flush=True)
    return d


def check_cache(d: Path) -> dict:
    """Cross-sample invariants that the join must satisfy. Independent of the
    raw traces: a wrong join (e.g. pairing t's labels with t-2's features, or
    reading acc from the wrong iteration) breaks these."""
    meta = json.loads((d / "meta.json").read_text())
    actual = meta.get("label_mode") == "actual_continuation"
    L = lambda k: np.load(d / f"{k}.npy", mmap_mode="r")  # noqa: E731
    rid, ino = L("request_id"), L("iter_no")
    lab, prev = L("label_num_accepted").astype(np.int64), L("num_accepted_prev").astype(np.int64)
    pos, frm = L("position").astype(np.int64), L("from_prefill").astype(bool)
    same = (rid[1:] == rid[:-1]) & (ino[1:] == ino[:-1] + 1)
    if actual:
        acc_handoff = None
        position_advance = float((pos[1:][same] == pos[:-1][same] + 1).mean()) if same.any() else None
    else:
        acc_handoff = float((lab[:-1][same] == prev[1:][same]).mean()) if same.any() else None
        position_advance = float((pos[1:][same] == pos[:-1][same] + 1 + lab[:-1][same]).mean()) \
            if same.any() else None
    res = {
        "samples": len(rid), "requests": len(np.unique(rid)),
        "from_prefill_samples": int(frm.sum()),
        # t's label acc must be what t+1 sees as its previous acc
        "acc_handoff_ok_frac": acc_handoff,
        # bonus position advances by 1 + accepted drafts
        "position_advance_ok_frac": position_advance,
        "prefill_samples_have_prev_minus1": bool(np.all(prev[frm] == -1)),
        "one_prefill_sample_per_request_max": bool(np.bincount(np.unique(rid[frm], return_inverse=True)[1]).max() <= 1)
        if frm.any() else True,
        "consecutive_pairs": int(same.sum()),
    }
    # prev_token_ids[0] is the id of t's last real token. When t accepted at
    # least one draft that token IS d_acc, so it must equal the next sample's
    # view of it -- ties the new field to the independently-verified
    # draft_token_ids rather than just restating the join.
    pti, npti = L("prev_token_ids"), L("n_prev_token_ids").astype(np.int64)
    dti = L("draft_token_ids")
    pair = np.array([], dtype=np.int64) if actual else np.nonzero(same & (lab[:-1] >= 1))[0]
    if len(pair):
        expect = np.asarray(dti)[pair, lab[pair] - 1]
        res["prev_token_id_matches_accepted_draft_frac"] = float((np.asarray(pti)[pair + 1, 0] == expect).mean())
        res["prev_token_id_pairs_checked"] = int(len(pair))
    res["n_prev_token_ids_min"] = int(npti.min())
    res["n_prev_token_ids_eq3_frac"] = float((npti == 3).mean())
    if actual:
        original_acc = L("original_label_num_accepted")
        res["source_acceptance_all_zero"] = bool(np.all(original_acc == 0))
        res["all_nine_actual_labels_valid"] = bool(np.all(lab == meta["K"]))
        pair = np.nonzero(same)[0]
        good = total = 0
        bt, dt = L("bonus_topk"), L("draft_topk")
        for s in range(0, len(pair), 32768):
            p = pair[s:s + 32768]
            if not len(p):
                continue
            first = np.all(np.asarray(dt[p, 0]) == np.asarray(bt[p + 1]), axis=(1, 2))
            rest = np.all(np.asarray(dt[p, 1:]) == np.asarray(dt[p + 1, :-1]), axis=(1, 2, 3))
            good += int((first & rest).sum())
            total += len(p)
        res["actual_label_window_overlap_ok_frac"] = float(good / total) if total else None
        res["actual_label_overlap_pairs_checked"] = int(total)
    la, pid = L("last_accepted_topk"), L("last_accepted_prob_ids")
    n = min(len(rid), 100_000)
    idx = np.linspace(0, len(rid) - 1, n).astype(np.int64)
    res["prob_ids8_eq_last_accepted_topk_frac"] = float((np.asarray(pid[idx, :, :8]) == np.asarray(la[idx])).mean())
    w = np.asarray(L("last_accepted_weights")[idx]).astype(np.float64)
    res["last_accepted_weights_sum_maxdev"] = float(np.abs(w.sum(-1) - 1).max())
    if (d / "bonus_prob_ids.npy").exists():
        # label-side teacher: its ranks 0..7 must BE the label set, or the
        # distillation target would disagree with the hard target
        res["bonus_prob_ids8_eq_bonus_topk_frac"] = float(
            (np.asarray(L("bonus_prob_ids")[idx, :, :8]) == np.asarray(L("bonus_topk")[idx])).mean())
        res["draft_prob_ids8_eq_draft_topk_frac"] = float(
            (np.asarray(L("draft_prob_ids")[idx, :, :, :8]) == np.asarray(L("draft_topk")[idx])).mean())
        dp = np.asarray(L("draft_probs")[idx]).astype(np.float32)
        res["draft_probs_sorted_desc_frac"] = float((np.diff(dp, axis=-1) <= 1e-3).mean())
    if (d / "prev2_real_topk.npy").exists():
        # row 0 is built from a different rolling buffer than prev_real_topk,
        # so equality is a real cross-check of the new field, not a restatement
        p2 = L("prev2_real_topk")
        res["prev2_row0_eq_prev_real_topk_frac"] = float((np.asarray(p2[:, 0]) == np.asarray(L("prev_real_topk"))).mean())
        w2 = np.asarray(L("prev2_real_weights")[idx]).astype(np.float64)
        res["prev2_real_weights_sum_maxdev"] = float(np.abs(w2.sum(-1) - 1).max())
        res["n_prev_real_eq3_frac"] = float((np.asarray(L("n_prev_real")) == 3).mean())
    dh = np.asarray(L("drafter_hidden")[idx]).astype(np.float32)
    res["drafter_hidden_finite"] = bool(np.isfinite(dh).all())
    res["drafter_hidden_rows_nonzero_frac"] = float((np.abs(dh).sum(-1) > 0).mean())
    mode_ok = ((res["source_acceptance_all_zero"] and res["all_nine_actual_labels_valid"]
                and res["actual_label_window_overlap_ok_frac"] in (None, 1.0)) if actual
               else res["acc_handoff_ok_frac"] in (None, 1.0))
    res["ok"] = (mode_ok and res["position_advance_ok_frac"] in (None, 1.0)
                 and res["prefill_samples_have_prev_minus1"] and res["one_prefill_sample_per_request_max"]
                 and res["prob_ids8_eq_last_accepted_topk_frac"] == 1.0 and res["drafter_hidden_finite"]
                 and res["drafter_hidden_rows_nonzero_frac"] == 1.0 and res["last_accepted_weights_sum_maxdev"] < 5e-3
                 and res.get("prev_token_id_matches_accepted_draft_frac", 1.0) == 1.0
                 and res["n_prev_token_ids_min"] >= 1
                 and res.get("prev2_row0_eq_prev_real_topk_frac", 1.0) == 1.0
                 and res.get("bonus_prob_ids8_eq_bonus_topk_frac", 1.0) == 1.0
                 and res.get("draft_prob_ids8_eq_draft_topk_frac", 1.0) == 1.0
                 and res.get("prev2_real_weights_sum_maxdev", 0.0) < 5e-3)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", nargs="+", default=list(WORKLOADS),
                    help="directory names under <trace-root>/<trace-mode>/ (default: the Stage 9 three)")
    ap.add_argument("--trace-root", type=Path, default=TRACE_ROOT)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--k", type=int, default=None,
                    help="drafts per step (default: the trace header's num_speculative_tokens, else 8)")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--trace-mode", choices=["verify", "draft_only"], default="verify")
    ap.add_argument("--label-mode", choices=["verified_chunk", "actual_continuation"],
                    default="verified_chunk")
    ap.add_argument("--limit-chunks", type=int, default=None)
    ap.add_argument("--check-only", action="store_true", help="validate existing output, do not rebuild")
    a = ap.parse_args()
    if a.trace_root != TRACE_ROOT and a.out_root == OUT_ROOT and not a.check_only:
        raise SystemExit("--trace-root other than Stage 9's needs an explicit --out-root "
                         "(protects horizon_cache_s9)")
    if a.label_mode == "actual_continuation" and a.trace_mode != "draft_only":
        raise SystemExit("--label-mode actual_continuation requires --trace-mode draft_only")
    if not a.check_only and a.label_mode == "actual_continuation" and a.out_root == OUT_ROOT:
        raise SystemExit("actual-continuation labels require explicit --out-root to protect horizon_cache_s9")
    for w in a.workload:
        d = (a.out_root / w if a.check_only else
             build(w, a.procs, a.k if a.k is not None else trace_k(a.trace_root / a.trace_mode / w),
                   a.out_root, a.limit_chunks, a.trace_mode, a.label_mode,
                   trace_root=a.trace_root))
        r = check_cache(d)
        print(json.dumps({"workload": w, **r}, indent=2), flush=True)
        if not r["ok"]:
            raise SystemExit(f"[{w}] cache check FAILED")


if __name__ == "__main__":
    main()

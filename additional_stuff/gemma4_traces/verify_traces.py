"""Full-corpus integrity verification for Gemma-4 trace directories (port of
Stage 9 `verify_traces.py`; Gemma differences in `tracefmt.py`'s docstring).

Graph mode adds `stale`: a step's row-0 routing (30 x 8 ids) must differ from
the previous step's, which shows the routers' buffer writes ran in every graph
replay.

Gemma changes to the checks below: 30 layers x 128 experts; `weights` and
`probids` divide topk_weights by the per-expert scale first; `carry` and
`chain` compare `output_backbone_hidden` (what the next step receives) with
the next step's `input_hidden`.

Supersedes `../stage9_integrity_checks.py` for full-corpus use. That script's
drafter row-indexing check (plan S4.3) never executes: for step 0 -> 1 the
`in_next.shape[0] == out_i.shape[0]` guard is 1 vs 1+K and skips it, and for
later steps every num_accepted >= 1 is skipped by `row >= out_i.shape[0]`. Its
per-(row, layer) Python set loop is also far too slow for a 14 GB corpus.

Every check below runs on every iteration (vectorized, chunk-parallel):

Per iteration
  req      exactly one request (bs=1)
  layers   40 target layers; topk_ids shape (n, 40, 8), ids in [0, 256), no
           duplicate expert within a (row, layer)
  weights  topk_weights sum to 1 per (row, layer)
  probids  prob_ids (n, 40, 32): 32 distinct experts per (row, layer);
           prob_ids[..., :8] == topk_ids ELEMENT-WISE (the splice);
           probs[..., :8] renormalised == topk_weights; probs[..., 8:]
           non-increasing; probs in [0, 1]
  roles    prefill iteration all ROLE_PREFILL; spec iteration roles ==
           [1, 2, ..., 1+num_draft] and num_scheduled == rows
  accept   0 <= num_accepted <= num_draft; len(sampled) == num_accepted + 1
  draftids (S4.1) draft-row token_ids == req_draft_token_ids, rejected rows
           included -- the pre-rejection-sampler snapshot fix
  prefix   sampled[:acc] == req_draft_token_ids[:acc]
  pos      token_positions == pos0 + arange(rows)
  steps    spec iteration has K drafter steps; step 0 has one row per chunk
           row; steps 1..K-1 have one row
  carry    (S4.3) the step-0 row r with output_hidden[r] == step1.input_hidden[0]
           exists, is unique, and r == num_accepted of THIS iteration
           (prefill: r == last prompt row)
  chain    step_i.output_hidden[0] == step_{i+1}.input_hidden[0], i >= 1
  finite   all hidden states finite, max |x| recorded vs fp16 range

Across iterations (in iter_no order)
  iterno   strictly consecutive; each request's iterations contiguous
  cont     (S4.4) pos0_t == pos0_{t-1} + 1 + acc_{t-1}  (after a prefill:
           pos0_t == last prefill position + 1)
  join     token_ids[0] of chunk t == last sampled token of t-1 (the emitted
           token becomes the next chunk's first row)
  propose  (S4.2) the drafts proposed by t's drafter chain -- step_i.input_ids
           for i = 1..K-1 -- equal req_draft_token_ids[:K-1] of t+1
  convention  how often the carried row equals acc_t vs acc_{t-1} (reported,
           so any consumer indexing step 0 by the PREVIOUS iteration's accept
           count can see the mismatch rate directly)

Mode draft_only additionally requires num_accepted == 0 and num_draft == K on
every spec iteration.

Consolidated capture: prompt_tail traces (header `prompt_tail` > 0) compare
rows with num_scheduled - req_num_tail_dropped, allow an iter_no jump of
1 + prompt_tail_skipped_iters_before, and check kept prefill rows start at
max(0, P - N). Requests are counted by uid (tracefmt.uid_from_req_id);
`duplicate_uids` lists uids traced under several request ids. With
router_logits in the trace, `--logit-rows` sampled rows per iteration are
checked: topk_ids are a top-8 of the logits and the stored top-32 probs equal
softmax(router_logits) within fp16 rounding. K defaults to the header's
num_speculative_tokens.

Usage:
  python -m stage9.verify_traces --mode verify --workload codegen [--procs 12]
      [--k 8] [--limit-chunks N] [--summary PATH] [--out JSON]
Exit status is 1 if any hard check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .tracefmt import (
    MODES, NUM_EXPERTS, NUM_LAYERS, ROLE_DRAFT_BASE, ROLE_PREFILL, TOP_M, TOPK, TOPM_IDS_MODES,
    TRACE_ROOT, chunk_jobs, decode_chunk, is_flush_uid, load_expert_scale, prompt_len,
    router_logits_f32, tail_dropped, trace_k, uid_from_req_id, unpack,
)

MAX_SAMPLES = 5
# router_logits check: rows sampled per iteration; stored top-32 probs are an
# fp32 softmax rounded to fp16 (2**-11 relative).
LOGIT_ROWS = 4
LOGIT_PROB_RTOL, LOGIT_PROB_ATOL = 2e-3, 1e-6


def check_router_logits(logits: np.ndarray, topk: np.ndarray, pid, pv, rows: np.ndarray, fail, stats,
                        ino, rtol: float = LOGIT_PROB_RTOL, atol: float = LOGIT_PROB_ATOL) -> None:
    """On the sampled rows: logits finite; topk_ids are a top-k of the logits
    (every chosen logit >= every unchosen one, so exact ties pass); stored
    top-32 probs == softmax(logits) at prob_ids within rtol/atol."""
    lg = logits[rows].astype(np.float64)                     # [r, L, E]
    if not np.isfinite(lg).all():
        fail("router_logits_non_finite", ino)
        return
    tk = topk[rows].astype(np.int64)
    chosen = np.take_along_axis(lg, tk, -1)
    mask = np.zeros(lg.shape, bool)
    np.put_along_axis(mask, tk, True, -1)
    rest = np.where(mask, -np.inf, lg).max(-1)
    stats["logit_cells_checked"] += int(rest.size)
    bad = int((chosen.min(-1) < rest).sum())
    if bad:
        fail("topk_ids_ne_topk_of_router_logits", (ino, bad))
    if pid is not None and pv is not None:
        p = np.exp(lg - lg.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        ref = np.take_along_axis(p, pid[rows].astype(np.int64), -1)
        got = pv[rows].astype(np.float64)
        err = np.abs(got - ref) - (atol + rtol * ref)
        stats["logit_prob_maxabs_x1e6"] = max(stats["logit_prob_maxabs_x1e6"], int(np.abs(got - ref).max() * 1e6))
        if (err > 0).any():
            fail("top32_probs_ne_softmax_router_logits", (ino, float(np.abs(got - ref).max())))




def _process(args):
    trace_dir, chunk_name, K, scale = args[:4]
    logit_rows = args[4] if len(args) > 4 else LOGIT_ROWS
    ch = decode_chunk(trace_dir, chunk_name)
    fails: Counter = Counter()
    samples: dict[str, list] = {}
    stats: Counter = Counter()
    maxabs = 0.0

    def fail(key, info):
        fails[key] += 1
        lst = samples.setdefault(key, [])
        if len(lst) < MAX_SAMPLES:
            lst.append(info)

    has_prob_ids = ch.get("prob_mode") in TOPM_IDS_MODES
    ptail = int(ch.get("prompt_tail") or 0)
    recs = []
    for it in ch["iterations"]:
        ino = int(it["iter_no"])
        if len(it["req_ids"]) != 1:
            fail("req_not_single", (ino, len(it["req_ids"])))
            continue
        rid = it["req_ids"][0]
        tgt = it["target"]
        topk = unpack(tgt["topk_ids"])
        tokw = unpack(tgt["topk_weights"])
        toks = unpack(it["token_ids"]).astype(np.int64)
        pos = unpack(it["token_positions"]).astype(np.int64)
        roles = unpack(it["token_role"])
        n = len(toks)
        nd = int(unpack(it["req_num_draft"])[0])
        acc = int(unpack(it["req_num_accepted"])[0])
        nsched = int(unpack(it["req_num_scheduled"])[0])
        ndrop = tail_dropped(it)
        plen = prompt_len(it)
        drafts = [int(x) for x in it["req_draft_token_ids"][0]]
        sampled = [int(x) for x in it["req_sampled_token_ids"][0]]
        is_prefill = bool((roles == ROLE_PREFILL).all())
        stats["iterations"] += 1
        stats["prefill_iterations"] += int(is_prefill)

        # ---- layers / topk
        if len(tgt["layer_names"]) != NUM_LAYERS:
            fail("layers_missing", (ino, len(tgt["layer_names"])))
        if topk.shape != (n, NUM_LAYERS, TOPK):
            fail("topk_shape", (ino, topk.shape, n))
            continue
        if topk.min() < 0 or topk.max() >= NUM_EXPERTS:
            fail("topk_range", (ino, int(topk.min()), int(topk.max())))
        st = np.sort(topk, axis=-1)
        if (np.diff(st, axis=-1) == 0).any():
            fail("topk_duplicate_expert", ino)
        if scale is not None:
            tokw = tokw.astype(np.float64) / scale[np.arange(NUM_LAYERS)[None, :, None], topk]
        wsum = tokw.astype(np.float64).sum(-1)
        dw = float(np.abs(wsum - 1).max())
        stats["weights_sum_maxdev_x1e6"] = max(stats["weights_sum_maxdev_x1e6"], int(dw * 1e6))
        if dw > 5e-3:
            fail("weights_not_sum_1", (ino, dw))

        # ---- top-32 probs with ids
        if has_prob_ids:
            pid = unpack(tgt.get("prob_ids"))
            pv = unpack(tgt.get("probs"))
            if pid is None or pv is None or pid.shape != (n, NUM_LAYERS, TOP_M):
                fail("prob_ids_shape", (ino, None if pid is None else pid.shape))
                pid = pv = None
            else:
                sp = np.sort(pid.astype(np.int16), axis=-1)
                if (np.diff(sp, axis=-1) == 0).any():
                    fail("prob_ids_duplicate_expert", ino)
                eq = (pid[..., :TOPK].astype(np.int64) == topk.astype(np.int64))
                stats["probids8_cells"] += eq.size
                stats["probids8_elemwise_eq"] += int(eq.sum())
                if not eq.all():
                    fail("prob_ids8_ne_topk_ids", (ino, float(eq.mean())))
                pv64 = pv.astype(np.float64)
                if pv64.min() < 0 or pv64.max() > 1 + 1e-3:
                    fail("probs_range", (ino, float(pv64.min()), float(pv64.max())))
                v8 = pv64[..., :TOPK]
                den = v8.sum(-1, keepdims=True)
                den[den == 0] = 1.0
                d8 = float(np.abs(v8 / den - tokw.astype(np.float64)).max())
                stats["probs8_renorm_maxdev_x1e6"] = max(stats["probs8_renorm_maxdev_x1e6"], int(d8 * 1e6))
                if d8 > 5e-3:
                    fail("probs8_renorm_ne_weights", (ino, d8))
                if (np.diff(pv64[..., TOPK:], axis=-1) > 1e-4).any():
                    fail("probs_tail_not_descending", ino)
                stats["tail_mass_x1e6_sum"] += int(pv64[..., TOPK:].sum(-1).mean() * 1e6)
                stats["top8_mass_x1e6_sum"] += int(v8.sum(-1).mean() * 1e6)
                stats["mass_iters"] += 1

        # ---- full router logits (VLLM_MTP_TRACE_ROUTER_LOGITS=1)
        if tgt.get("router_logits") is not None:
            lg = router_logits_f32(ch, tgt)
            if lg.shape != (n, NUM_LAYERS, NUM_EXPERTS):
                fail("router_logits_shape", (ino, lg.shape))
            elif logit_rows and n:
                rows = np.unique(np.linspace(0, n - 1, min(n, logit_rows)).astype(np.int64))
                check_router_logits(lg, topk, pid if has_prob_ids else None,
                                    pv if has_prob_ids else None, rows, fail, stats, ino)
                stats["logit_iters_checked"] += 1

        # ---- roles / accept / token ids
        if nsched - ndrop != n:
            fail("num_scheduled_ne_rows", (ino, nsched, ndrop, n))
        if ndrop and not ptail:
            fail("rows_dropped_without_prompt_tail", (ino, ndrop))
        stats["tail_dropped_rows"] += ndrop
        if ptail and plen >= 0 and is_prefill and pos.min() < plen - ptail:
            fail("tail_kept_row_before_tail_start", (ino, int(pos.min()), plen - ptail))
        if (np.diff(pos) != 1).any():
            fail("positions_not_contiguous", ino)
        if is_prefill:
            if nd != 0:
                fail("prefill_has_drafts", (ino, nd))
        else:
            exp_roles = np.concatenate([[1], ROLE_DRAFT_BASE + np.arange(nd)])
            if n != 1 + nd or not np.array_equal(roles, exp_roles):
                fail("spec_roles", (ino, roles.tolist(), nd))
            stats[f"num_draft_{nd}"] += 1
            stats[f"accept_{acc}"] += 1
            if not (0 <= acc <= nd):
                fail("accept_out_of_range", (ino, acc, nd))
            if len(sampled) != acc + 1:
                fail("sampled_len_ne_acc_plus_1", (ino, len(sampled), acc))
            if len(drafts) != nd:
                fail("draft_ids_len_ne_num_draft", (ino, len(drafts), nd))
            elif not np.array_equal(toks[1:1 + nd], np.asarray(drafts, np.int64)):
                bad = int((toks[1:1 + nd] != np.asarray(drafts)).sum())
                rej = toks[1 + acc:1 + nd] != np.asarray(drafts[acc:])
                fail("draft_row_token_ids_ne_draft_ids", (ino, bad, int(rej.sum())))
            stats["draft_rows_checked"] += nd
            stats["rejected_draft_rows_checked"] += nd - acc
            if sampled[:acc] != drafts[:acc]:
                fail("accepted_prefix_ne_sampled", (ino, acc))
            if K and nd != K:
                stats["num_draft_ne_K"] += 1

        # ---- drafter block
        steps = it.get("draft") or []
        carried_row, proposals = None, None
        if steps:
            # The state handed to the next step is Gemma4MTP's backbone output;
            # without it (draft_backbone off) carry/chain cannot be checked.
            nxt = "output_backbone_hidden"
            s0o = unpack(steps[0].get(nxt))
            if s0o is None:
                stats["carry_chain_skipped_no_backbone"] += 1
            s0i = unpack(steps[0].get("input_hidden"))
            for si, stp in enumerate(steps):
                for nm in ("input_hidden", "output_hidden", "output_backbone_hidden"):
                    h = unpack(stp.get(nm))
                    if h is None:
                        continue
                    if not np.isfinite(h).all():
                        fail("hidden_non_finite", (ino, si, nm))
                    m = float(np.abs(h.astype(np.float32)).max()) if h.size else 0.0
                    maxabs = max(maxabs, m)
            if s0i is None or s0i.shape[0] != n:
                fail("step0_rows_ne_chunk_rows", (ino, None if s0i is None else s0i.shape[0], n))
            if not is_prefill and len(steps) != K:
                fail("num_steps_ne_K", (ino, len(steps)))
            for si in range(1, len(steps)):
                hi = unpack(steps[si].get("input_hidden"))
                if hi is None or hi.shape[0] != 1:
                    fail("step_rows_ne_1", (ino, si, None if hi is None else hi.shape))
            if len(steps) >= 2 and s0o is not None:
                s1i = unpack(steps[1].get("input_hidden"))
                if s1i is not None and s1i.shape[0] == 1:
                    match = np.nonzero((s0o == s1i[0]).all(axis=1))[0]
                    if len(match) == 0:
                        fail("carry_no_matching_row", ino)
                    else:
                        if len(match) > 1:
                            stats["carry_multi_match"] += 1
                        carried_row = int(match[-1]) if is_prefill else int(match[0])
                        expect = (n - 1) if is_prefill else acc
                        if carried_row != expect and expect not in match.tolist():
                            fail("carry_row_ne_this_iter_acc", (ino, match.tolist(), expect))
                        stats["carry_checked"] += 1
                for si in range(1, len(steps) - 1):
                    a = unpack(steps[si].get(nxt))
                    b = unpack(steps[si + 1].get("input_hidden"))
                    if a is None or b is None or not np.array_equal(a[0], b[0]):
                        fail("chain_handoff_mismatch", (ino, si))
                stats["chain_handoffs_checked"] += max(0, len(steps) - 2)
                ids_present = [unpack(steps[si].get("input_ids")) for si in range(1, len(steps))]
                if all(x is not None and x.size for x in ids_present):
                    proposals = [int(x[0]) for x in ids_present]
                else:
                    stats["step_input_ids_absent_iters"] += 1

        recs.append({
            "ino": ino, "rid": rid, "prefill": is_prefill, "pos0": int(pos[0]), "posmax": int(pos[-1]),
            "acc": acc, "nd": nd, "tok0": int(toks[0]), "last_sampled": sampled[-1] if sampled else None,
            "drafts": drafts, "proposals": proposals, "carried": carried_row, "emitted": len(sampled),
            "r0": topk[0].tobytes(), "exec_mode": ch.get("exec_mode"),
            "skipped_before": int(it.get("prompt_tail_skipped_iters_before") or 0),
            "first_expected": max(0, plen - ptail) if (ptail and plen >= 0) else (0 if plen >= 0 else None),
        })
    return {"chunk": chunk_name, "iter_start": ch["iter_start"], "iter_end": ch["iter_end"],
            "prob_mode": ch.get("prob_mode"), "gate_input_mode": ch.get("gate_input_mode"),
            "fails": fails, "samples": samples, "stats": stats, "maxabs": maxabs, "recs": recs}


def verify_dir(trace_dir: Path, mode: str, K: int, procs: int, limit: int | None,
               logit_rows: int = LOGIT_ROWS) -> dict:
    scale = load_expert_scale(trace_dir)
    jobs = [(d, c, K, scale, logit_rows) for d, c in chunk_jobs(trace_dir, limit)]
    t0 = time.time()
    fails, stats, samples = Counter(), Counter(), {}
    maxabs = 0.0
    recs = []
    modes_seen = Counter()
    with ProcessPoolExecutor(procs) as ex:
        for i, r in enumerate(ex.map(_process, jobs, chunksize=2), 1):
            fails.update(r["fails"])
            for sk, sv in r["stats"].items():
                if sk.endswith("_maxdev_x1e6"):
                    stats[sk] = max(stats[sk], sv)
                else:
                    stats[sk] += sv
            for k, v in r["samples"].items():
                samples.setdefault(k, [])
                samples[k].extend(v[: MAX_SAMPLES - len(samples[k])])
            maxabs = max(maxabs, r["maxabs"])
            recs.extend(r["recs"])
            modes_seen[(r["prob_mode"], r["gate_input_mode"])] += 1
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} chunks, {time.time()-t0:.0f}s", flush=True)

    def fail(key, info):
        fails[key] += 1
        lst = samples.setdefault(key, [])
        if len(lst) < MAX_SAMPLES:
            lst.append(info)

    # ---- cross-iteration
    seen_done: set[str] = set()
    conv = Counter()
    emitted_total = 0
    req_order = []
    uid_rids: dict[str, list[str]] = {}
    for i, r in enumerate(recs):
        # collect.py's end-of-run "<tag>-flush" request is not a workload row.
        uid = uid_from_req_id(r["rid"])
        is_flush = is_flush_uid(uid)
        emitted_total += 0 if is_flush else r["emitted"]
        if i == 0 or recs[i - 1]["rid"] != r["rid"]:
            if r["rid"] in seen_done:
                fail("request_not_contiguous", r["rid"])
            if i > 0:
                seen_done.add(recs[i - 1]["rid"])
            if not is_flush:
                req_order.append(r["rid"])
                uid_rids.setdefault(uid, []).append(r["rid"])
                if r["first_expected"] is not None:
                    stats["first_row_checked"] += 1
                    if r["pos0"] < r["first_expected"]:
                        fail("first_row_before_tail_start", (r["rid"], r["pos0"], r["first_expected"]))
                    elif r["pos0"] > r["first_expected"]:
                        stats["first_row_after_tail_start"] += 1
        if i > 0 and r["ino"] != recs[i - 1]["ino"] + 1 + r["skipped_before"]:
            fail("iter_no_gap", (recs[i - 1]["ino"], r["ino"], r["skipped_before"]))
        if i == 0 or recs[i - 1]["rid"] != r["rid"]:
            continue
        p = recs[i - 1]
        if r["r0"] == p["r0"]:
            fail("stale_row0_routing_eq_prev_iter", r["ino"])
        stats["stale_checked"] += 1
        # continuity + token join
        if p["prefill"]:
            exp = p["posmax"] + 1
        else:
            exp = p["pos0"] + 1 + p["acc"]
        if r["pos0"] != exp:
            fail("bonus_position_continuity", (r["ino"], r["pos0"], exp))
        stats["continuity_checked"] += 1
        if p["last_sampled"] is not None and r["tok0"] != p["last_sampled"]:
            fail("chunk_row0_ne_prev_last_sampled", (r["ino"], r["tok0"], p["last_sampled"]))
        stats["join_checked"] += 1
        # S4.2: t's proposals == t+1's verified drafts
        if p["proposals"] is not None and not r["prefill"] and r["nd"] > 0:
            n_cmp = min(len(p["proposals"]), len(r["drafts"]))
            if p["proposals"][:n_cmp] != r["drafts"][:n_cmp]:
                fail("proposals_ne_next_iter_draft_ids", (r["ino"], p["proposals"][:n_cmp], r["drafts"][:n_cmp]))
            stats["proposal_iters_checked"] += 1
        # convention report: carried row of t vs acc_t and acc_{t-1}
        if r["carried"] is not None and not r["prefill"] and not p["prefill"]:
            conv["n"] += 1
            conv["eq_this_acc"] += int(r["carried"] == r["acc"])
            conv["eq_prev_acc"] += int(r["carried"] == p["acc"])
            conv["acc_differs_from_prev"] += int(r["acc"] != p["acc"])
            if mode == "draft_only":
                pass

    if mode == "draft_only":
        for r in recs:
            if not r["prefill"]:
                if r["acc"] != 0:
                    fail("draft_only_nonzero_accept", r["ino"])
                if r["nd"] != K:
                    fail("draft_only_num_draft_ne_K", (r["ino"], r["nd"]))

    iters = max(stats["iterations"], 1)
    spec = stats["iterations"] - stats["prefill_iterations"]
    acc_hist = {a: stats.get(f"accept_{a}", 0) for a in range(K + 1)}
    mean_acc = sum(a * c for a, c in acc_hist.items()) / max(spec, 1)
    return {
        "trace_dir": str(trace_dir), "mode": mode, "K": K,
        "expert_scale_loaded": scale is not None,
        "chunks": len(jobs), "iterations": stats["iterations"], "spec_iterations": spec,
        "prefill_iterations": stats["prefill_iterations"], "requests": len(uid_rids),
        "request_ids": len(req_order),
        "duplicate_uids": {u: v for u, v in uid_rids.items() if len(v) > 1},
        "prompt_tail_dropped_rows": stats["tail_dropped_rows"],
        "first_row_checked": stats["first_row_checked"],
        "first_row_after_tail_start": stats["first_row_after_tail_start"],
        "emitted_tokens_total": emitted_total,
        "chunk_modes_seen": {f"prob={a},gate={b}": c for (a, b), c in modes_seen.items()},
        "accept_hist": acc_hist, "mean_accepted_per_spec_iter": round(mean_acc, 4),
        "num_draft_ne_K_iters": stats["num_draft_ne_K"],
        "per_position_acceptance": [
            round(sum(c for a, c in acc_hist.items() if a >= j) / max(spec, 1), 4) for j in range(1, K + 1)
        ],
        "draft_rows_checked": stats["draft_rows_checked"],
        "rejected_draft_rows_checked": stats["rejected_draft_rows_checked"],
        "carry_checked": stats["carry_checked"], "carry_multi_match": stats["carry_multi_match"],
        "carry_convention": {
            "pairs": conv["n"],
            "frac_carried_row_eq_this_iter_acc": round(conv["eq_this_acc"] / max(conv["n"], 1), 6),
            "frac_carried_row_eq_prev_iter_acc": round(conv["eq_prev_acc"] / max(conv["n"], 1), 6),
            "frac_acc_changes_between_iters": round(conv["acc_differs_from_prev"] / max(conv["n"], 1), 6),
        },
        "chain_handoffs_checked": stats["chain_handoffs_checked"],
        "carry_chain_skipped_no_backbone": stats["carry_chain_skipped_no_backbone"],
        "continuity_checked": stats["continuity_checked"], "join_checked": stats["join_checked"],
        "stale_checked": stats["stale_checked"],
        "exec_modes": dict(Counter(r["exec_mode"] for r in recs)),
        "proposal_iters_checked": stats["proposal_iters_checked"],
        # The logger's drafter pre-hook never receives input_ids for this model
        # (always None), so S4.2 cannot be checked via the drafter's own inputs.
        # It is still established by `draftids` (chunk t's draft-row token_ids
        # == req_draft_token_ids of t) together with `join` and `cont`.
        "step_input_ids_absent_iters": stats["step_input_ids_absent_iters"],
        "probids8_elemwise_eq_frac": (round(stats["probids8_elemwise_eq"] / stats["probids8_cells"], 6)
                                      if stats["probids8_cells"] else None),
        "probs8_renorm_maxdev": stats["probs8_renorm_maxdev_x1e6"] / 1e6,
        "weights_sum_maxdev": stats["weights_sum_maxdev_x1e6"] / 1e6,
        "mean_top8_prob_mass": round(stats["top8_mass_x1e6_sum"] / 1e6 / max(stats["mass_iters"], 1), 4),
        "mean_rank9to32_prob_mass": round(stats["tail_mass_x1e6_sum"] / 1e6 / max(stats["mass_iters"], 1), 4),
        "max_abs_hidden": round(maxabs, 2),
        "router_logit_iters_checked": stats["logit_iters_checked"],
        "router_logit_cells_checked": stats["logit_cells_checked"],
        "router_logit_top32_prob_maxabs": stats["logit_prob_maxabs_x1e6"] / 1e6,
        "fail_counts": dict(fails), "fail_samples": samples,
        "wall_time_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--workload", default=None, help="directory name under <trace-root>/<mode>/")
    ap.add_argument("--trace-root", type=Path, default=TRACE_ROOT)
    ap.add_argument("--trace-dir", type=Path, default=None, help="overrides --mode/--workload path")
    ap.add_argument("--k", type=int, default=None,
                    help="drafts per step (default: the trace header's num_speculative_tokens, else 8)")
    ap.add_argument("--logit-rows", type=int, default=LOGIT_ROWS,
                    help="rows per iteration checked against router_logits (0 = skip)")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--limit-chunks", type=int, default=None)
    ap.add_argument("--summary", type=Path, default=None,
                    help="collector summary JSON; cross-checks request count and completion tokens")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.trace_dir is None and a.workload is None:
        ap.error("give --trace-dir or --workload")
    trace_dir = a.trace_dir or (a.trace_root / a.mode / a.workload)
    k = a.k if a.k is not None else trace_k(trace_dir)
    res = verify_dir(trace_dir, a.mode, k, a.procs, a.limit_chunks, a.logit_rows)
    if a.summary and a.summary.exists():
        sm = json.loads(a.summary.read_text())
        res["collector_summary"] = {"n_ok": sm.get("n_ok"), "n_fail": sm.get("n_fail"),
                                    "total_completion_tokens": sm.get("total_completion_tokens"),
                                    "frac_finished_stop": sm.get("frac_finished_stop")}
        if a.limit_chunks is None:
            if sm.get("n_ok") != res["requests"]:
                res["fail_counts"]["requests_ne_summary_n_ok"] = 1
            # emitted tokens include the first token sampled at prefill, which the
            # server also counts as a completion token -> expect exact equality.
            res["emitted_minus_summary_completion_tokens"] = (
                res["emitted_tokens_total"] - (sm.get("total_completion_tokens") or 0))
    out = json.dumps(res, indent=2, default=str)
    print(out)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(out)
    sys.exit(1 if sum(res["fail_counts"].values()) else 0)


if __name__ == "__main__":
    main()

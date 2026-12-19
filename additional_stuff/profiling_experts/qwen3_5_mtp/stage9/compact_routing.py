"""Compact Stage 9 traces into the expert-cache simulator's format, for either
decode mode, at any K.

    python -m stage9.compact_routing --mode verify --workload codegen [--procs 12] [--top32]

Input : /export3/obasit/ClusterMoE/mtp_pred/traces/stage9/<mode>/<workload>/
Output: <out-dir>/<mode>_<workload>.npz            (routing; always)
        <out-dir>/<mode>_<workload>_top32/*.npy    (--top32; row-aligned with tok_*)

Schema is a SUPERSET of simulator_for_caching's `compact_stage5.py` /
`CompactTrace`, generalised from K=4 to the trace's K. Fields shared with
Stage 5 keep Stage 5's meaning; the two bitset fields change SHAPE with K
(see the note at the bottom).

  tok_topk        uint8 [N_tok, 40, 8]    target model's top-8 experts, every executed row
  tok_role        uint8 [N_tok]           0=prefill 1=bonus 2..1+K=draft_1..K
  tok_id          int32 [N_tok]           token id (correct on rejected drafts -- S4.1 fix)
  tok_pos         int32 [N_tok]           absolute position
  tok_real        uint8 [N_tok]           1 = row is a committed token (prefill rows,
                                          bonus rows, draft_i with i <= num_accepted);
                                          0 = executed but rejected draft. In mode
                                          draft_only every draft row is 0.
  iter_tok_ptr    int64 [n_iter+1]
  iter_req        int32 [n_iter]
  iter_no         int64 [n_iter]
  iter_is_prefill uint8 [n_iter]
  iter_num_accepted int16 [n_iter]
  iter_num_draft    int16 [n_iter]
  iter_mtp_pos_bits  uint8 [n_iter, 1+K, 32]  drafter step 0's own top-8 per chunk row
                     (decode: all 1+K rows; prefill: only index K, = last prompt row)
  iter_mtp_step_bits uint8 [n_iter, K-1, 32]  drafter steps 1..K-1's single-row top-8
  req_ids         str   [n_req]
  req_iter_ptr    int64 [n_req+1]
  req_emitted_tokens   int32 [n_req]  tokens the rejection sampler emitted (trace)
  req_delivered_tokens int32 [n_req]  tokens the server returned: through the first
                                      EOS inclusive, capped at max_tokens. Reconciles
                                      exactly with the collector's completion_tokens
                                      (verified on verify/codegen: 580,051 both).
                                      emitted > delivered by the tokens sampled after
                                      EOS inside a request's final chunk.
  req_finish      uint8 [n_req]       0=eos 1=length(cap) 2=unfinished (partial dir)
  req_uid         str   [n_req]       workload uid (tracefmt.uid_from_req_id); several
                                      requests can share one uid if it was re-sent --
                                      keep the finished one
  req_prompt_tokens int32 [n_req]     prompt length P (-1: trace predates the field)
  iter_tail_dropped int32 [n_iter]    prompt rows dropped by the logger's prompt_tail
                                      in this iteration (0 without prompt_tail)
  meta_json       str   0-d           K, mode, workload, eos ids, max_tokens, source dir,
                                      prompt_tail (0 = all prompt rows kept)

prompt_tail: with N > 0 only the last N prompt rows of each request exist, at
their absolute positions (>= P - N); earlier prefill iterations are absent.
Everything else (decode rows, bitsets, request accounting) is unchanged.

--top32 sidecar (np.load(..., mmap_mode="r")-able .npy files):
  tok_prob_ids    uint8   [N_tok, 40, 32]  ranks 0..7 == tok_topk (spliced from the
  tok_probs       float16 [N_tok, 40, 32]  real router); ranks 8..31 from an
                                           independent softmax, real top-8 masked out

Row selection for the drafter's step-0 bitsets (verified on every iteration of
verify/codegen by verify_traces.py, `carry`): the state carried out of
iteration t's step 0 -- the one that proposes the drafts verified at t+1 --
is row `iter_num_accepted[t]` of iteration t's OWN `iter_mtp_pos_bits`. It is
NOT row `num_accepted[t-1]`: that matches only ~16% of the time. Note that
simulator_for_caching's `workload._mtp_row_select` uses the previous
iteration's count.

Shape note for existing simulator code: `realwalk.py` hardcodes
`reshape(.., 5, WORDS)` / `(.., 3, WORDS)` and `workload.mtp_chain_bits`
hardcodes depth <= 4 -- they assume K=4 and need generalising before they can
consume K=8 files. `CompactTrace.load` itself works (it only picks the fields it
knows), so tok_topk/iteration/request fields are directly usable.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .tracefmt import (
    MODES, NUM_EXPERTS, NUM_LAYERS, ROLE_PREFILL, TOP_M, TOPK, TRACE_ROOT, WORKLOADS,
    chunk_jobs, decode_chunk, prompt_len, tail_dropped, trace_k, uid_from_req_id, unpack,
)

DEFAULT_OUT = Path("/export3/obasit/ClusterMoE/simulator_for_caching/compact/stage9")
EOS_IDS = (248046, 248044)  # Qwen3.5-35B-A3B generation_config.json eos_token_id
MAX_TOKENS = 2048
WORDS8 = NUM_EXPERTS // 8


def _bits(topk_rows: np.ndarray) -> np.ndarray:
    """[r, 8] expert ids -> [r, 32] little-endian packed 256-bit sets."""
    oh = np.zeros((topk_rows.shape[0], NUM_EXPERTS), np.uint8)
    oh[np.arange(topk_rows.shape[0])[:, None], topk_rows.astype(np.int64)] = 1
    return np.packbits(oh, axis=1, bitorder="little")


def _process(args):
    trace_dir, chunk_name, K, top32 = args
    ch = decode_chunk(trace_dir, chunk_name)
    its = ch["iterations"]
    n_it = len(its)
    topk_p, role_p, id_p, pos_p, real_p, pid_p, pv_p = [], [], [], [], [], [], []
    n_tok = np.zeros(n_it, np.int64)
    iter_no = np.zeros(n_it, np.int64)
    is_pre = np.zeros(n_it, np.uint8)
    n_acc = np.zeros(n_it, np.int16)
    n_draft = np.zeros(n_it, np.int16)
    pos_bits = np.zeros((n_it, K + 1, WORDS8), np.uint8)
    step_bits = np.zeros((n_it, max(K - 1, 0), WORDS8), np.uint8)
    req_id, sampled = [], []
    t_drop = np.zeros(n_it, np.int32)
    p_len = np.zeros(n_it, np.int32)
    for i, it in enumerate(its):
        if len(it["req_ids"]) != 1:
            raise ValueError(f"{chunk_name}: iteration {it['iter_no']} carries {len(it['req_ids'])} requests")
        roles = unpack(it["token_role"]).astype(np.uint8)
        topk = unpack(it["target"]["topk_ids"])
        if topk.shape[1:] != (NUM_LAYERS, TOPK) or topk.min() < 0 or topk.max() >= NUM_EXPERTS:
            raise ValueError(f"{chunk_name}: bad topk_ids {topk.shape}")
        n = len(roles)
        pre = bool((roles == ROLE_PREFILL).all())
        acc = int(unpack(it["req_num_accepted"])[0])
        nd = int(unpack(it["req_num_draft"])[0])
        real = np.ones(n, np.uint8)
        if not pre:
            real[1 + acc:] = 0  # rows 0..acc are committed; the rest were rejected
        topk_p.append(topk.astype(np.uint8))
        role_p.append(roles)
        id_p.append(unpack(it["token_ids"]).astype(np.int32))
        pos_p.append(unpack(it["token_positions"]).astype(np.int32))
        real_p.append(real)
        if top32:
            pid = unpack(it["target"].get("prob_ids"))
            pv = unpack(it["target"].get("probs"))
            if pid is None or pv is None or pid.shape != (n, NUM_LAYERS, TOP_M):
                raise ValueError(f"{chunk_name}: --top32 needs prob_mode topm_ids[_full] (got {ch.get('prob_mode')})")
            pid_p.append(pid.astype(np.uint8))
            pv_p.append(pv.astype(np.float16))
        n_tok[i] = n
        iter_no[i] = it["iter_no"]
        is_pre[i] = pre
        n_acc[i] = acc
        n_draft[i] = nd
        t_drop[i] = tail_dropped(it)
        p_len[i] = prompt_len(it)
        req_id.append(it["req_ids"][0])
        sampled.append([int(x) for x in it["req_sampled_token_ids"][0]])
        steps = it.get("draft") or []
        if steps:
            s0 = unpack(steps[0].get("topk_ids"))
            if s0 is not None and s0.size:
                if pre:
                    pos_bits[i, K] = _bits(s0[-1:])[0]
                else:
                    if s0.shape[0] != K + 1:
                        raise ValueError(f"{chunk_name}: decode step-0 rows {s0.shape[0]} != K+1={K+1}")
                    pos_bits[i] = _bits(s0)
            for j, stp in enumerate(steps[1:K]):
                d = unpack(stp.get("topk_ids"))
                if d is not None and d.size:
                    step_bits[i, j] = _bits(d[:1])[0]
    cat = lambda xs, shape, dt: np.concatenate(xs) if xs else np.zeros(shape, dt)  # noqa: E731
    return {
        "topk": cat(topk_p, (0, NUM_LAYERS, TOPK), np.uint8), "role": cat(role_p, (0,), np.uint8),
        "tok_id": cat(id_p, (0,), np.int32), "tok_pos": cat(pos_p, (0,), np.int32),
        "real": cat(real_p, (0,), np.uint8),
        "pid": cat(pid_p, (0, NUM_LAYERS, TOP_M), np.uint8) if top32 else None,
        "pv": cat(pv_p, (0, NUM_LAYERS, TOP_M), np.float16) if top32 else None,
        "n_tok": n_tok, "iter_no": iter_no, "is_pre": is_pre, "n_acc": n_acc, "n_draft": n_draft,
        "pos_bits": pos_bits, "step_bits": step_bits, "req_id": req_id, "sampled": sampled,
        "prob_mode": ch.get("prob_mode"), "prompt_tail": int(ch.get("prompt_tail") or 0),
        "t_drop": t_drop, "p_len": p_len,
    }


def _delivered(tokens: list[int], eos: set[int], max_tokens: int) -> tuple[int, int]:
    cut = next((i for i, t in enumerate(tokens) if t in eos), None)
    if cut is not None and cut < max_tokens:
        return cut + 1, 0
    if len(tokens) >= max_tokens:
        return max_tokens, 1
    return len(tokens), 2


def compact(mode: str, workload: str, out_dir: Path, procs: int, K: int, top32: bool,
            limit: int | None = None, trace_dir: Path | None = None,
            eos_ids=EOS_IDS, max_tokens: int = MAX_TOKENS, trace_root: Path = TRACE_ROOT) -> Path:
    trace_dir = trace_dir or (trace_root / mode / workload)
    jobs = [(d, c, K, top32) for d, c in chunk_jobs(trace_dir, limit)]
    if not jobs:
        raise SystemExit(f"no indexed chunks under {trace_dir} (expected index_pid*.jsonl + chunk files)")
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(procs) as ex:
        for n, r in enumerate(ex.map(_process, jobs, chunksize=2), 1):
            res.append(r)
            if n % 500 == 0 or n == len(jobs):
                print(f"[{mode}/{workload}] {n}/{len(jobs)} chunks, {time.time()-t0:.0f}s", flush=True)

    iter_no = np.concatenate([r["iter_no"] for r in res])
    if not np.all(np.diff(iter_no) > 0):
        raise ValueError("iterations not strictly increasing across chunks")
    n_tok = np.concatenate([r["n_tok"] for r in res])
    iter_tok_ptr = np.zeros(len(n_tok) + 1, np.int64)
    np.cumsum(n_tok, out=iter_tok_ptr[1:])
    tok_topk = np.concatenate([r["topk"] for r in res])
    if iter_tok_ptr[-1] != len(tok_topk):
        raise ValueError("token pointer / row count mismatch")

    req_seq = [x for r in res for x in r["req_id"]]
    samp_seq = [x for r in res for x in r["sampled"]]
    req_ids, req_start, seen = [], [], set()
    iter_req = np.zeros(len(req_seq), np.int32)
    for i, rid in enumerate(req_seq):
        if not req_ids or rid != req_ids[-1]:
            if rid in seen:
                raise ValueError(f"request {rid} appears in two non-contiguous runs")
            seen.add(rid)
            req_ids.append(rid)
            req_start.append(i)
        iter_req[i] = len(req_ids) - 1
    req_iter_ptr = np.array(req_start + [len(req_seq)], np.int64)
    eos = set(eos_ids)
    emitted = np.zeros(len(req_ids), np.int32)
    delivered = np.zeros(len(req_ids), np.int32)
    finish = np.zeros(len(req_ids), np.uint8)
    for q in range(len(req_ids)):
        toks = [t for s in samp_seq[req_iter_ptr[q]:req_iter_ptr[q + 1]] for t in s]
        emitted[q] = len(toks)
        delivered[q], finish[q] = _delivered(toks, eos, max_tokens)

    p_len_it = np.concatenate([r["p_len"] for r in res])
    req_prompt = p_len_it[req_iter_ptr[:-1]].astype(np.int32)
    prob_modes = sorted({r["prob_mode"] for r in res if r["prob_mode"]})
    tails = sorted({r["prompt_tail"] for r in res})
    if len(tails) > 1:
        raise ValueError(f"{trace_dir}: chunks written with different prompt_tail values {tails}")
    meta = {"K": K, "mode": mode, "workload": workload, "eos_token_ids": list(eos_ids),
            "max_tokens": max_tokens, "source": str(trace_dir), "prob_modes": prob_modes,
            "prompt_tail": tails[0], "n_chunks": len(jobs), "partial": bool(limit)}
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{mode}_{workload}.npz"
    np.savez(
        out, tok_topk=tok_topk, tok_role=np.concatenate([r["role"] for r in res]),
        tok_id=np.concatenate([r["tok_id"] for r in res]), tok_pos=np.concatenate([r["tok_pos"] for r in res]),
        tok_real=np.concatenate([r["real"] for r in res]),
        iter_tok_ptr=iter_tok_ptr, iter_req=iter_req, iter_no=iter_no,
        iter_is_prefill=np.concatenate([r["is_pre"] for r in res]),
        iter_num_accepted=np.concatenate([r["n_acc"] for r in res]),
        iter_num_draft=np.concatenate([r["n_draft"] for r in res]),
        iter_mtp_pos_bits=np.concatenate([r["pos_bits"] for r in res]),
        iter_mtp_step_bits=np.concatenate([r["step_bits"] for r in res]),
        req_ids=np.array(req_ids), req_iter_ptr=req_iter_ptr,
        req_emitted_tokens=emitted, req_delivered_tokens=delivered, req_finish=finish,
        req_uid=np.array([uid_from_req_id(r) for r in req_ids]), req_prompt_tokens=req_prompt,
        iter_tail_dropped=np.concatenate([r["t_drop"] for r in res]),
        meta_json=np.array(json.dumps(meta)),
    )
    if top32:
        sd = out_dir / f"{mode}_{workload}_top32"
        sd.mkdir(parents=True, exist_ok=True)
        np.save(sd / "tok_prob_ids.npy", np.concatenate([r["pid"] for r in res]))
        np.save(sd / "tok_probs.npy", np.concatenate([r["pv"] for r in res]))
    del res
    role = np.load(out)["tok_role"]
    print(f"[{mode}/{workload}] wrote {out} ({out.stat().st_size/1e9:.2f} GB): {len(req_ids)} requests, "
          f"{len(n_tok)} iterations, {len(tok_topk)} rows ({(role == 0).sum()} prefill, {(role == 1).sum()} bonus, "
          f"{(role >= 2).sum()} draft); emitted={int(emitted.sum())} delivered={int(delivered.sum())} "
          f"finish eos/len/unfinished={np.bincount(finish, minlength=3).tolist()}; {time.time()-t0:.0f}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--workload", nargs="+", default=list(WORKLOADS),
                    help="directory names under <trace-root>/<mode>/ (default: the Stage 9 three)")
    ap.add_argument("--trace-root", type=Path, default=TRACE_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--k", type=int, default=None,
                    help="drafts per step (default: the trace header's num_speculative_tokens, else 8)")
    ap.add_argument("--top32", action="store_true", help="also write the top-32 prob/id sidecar")
    ap.add_argument("--limit-chunks", type=int, default=None)
    ap.add_argument("--trace-dir", type=Path, default=None, help="override input dir (single workload)")
    a = ap.parse_args()
    if (a.trace_root != TRACE_ROOT or a.trace_dir is not None) and a.out_dir == DEFAULT_OUT:
        ap.error("--trace-root/--trace-dir need an explicit --out-dir (protects compact/stage9)")
    if a.trace_dir is not None and len(a.workload) != 1:
        ap.error("--trace-dir needs exactly one --workload (it names the output file)")
    for w in a.workload:
        k = a.k if a.k is not None else trace_k(a.trace_dir or (a.trace_root / a.mode / w))
        compact(a.mode, w, a.out_dir, a.procs, k, a.top32, a.limit_chunks, a.trace_dir,
                trace_root=a.trace_root)


if __name__ == "__main__":
    main()

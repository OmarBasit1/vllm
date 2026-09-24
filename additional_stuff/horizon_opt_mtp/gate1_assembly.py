#!/usr/bin/env python3
"""agents_horizon_opt_MTP PLAN Gates 1a / 1b-cpu / 1c (CPU only).

The live path's pure assembly functions (`mtp_forecast.HistoryRing.push`,
`assemble_inputs`) are driven with raw Stage 9 traces, one request at a time,
exactly as the runtime would drive them: after each iteration the request's
real rows are pushed into its ring and, if the drafter ran, a forecast input
is assembled for the next iteration (`it_self = iter_no + 1`).

  1a  verify traces -> must reproduce `horizon_cache_s9` bit for bit (drafter
      hidden, ctx, draft ids, all history fields), and the predictor on the
      assembled inputs must equal it on the cache inputs (max |d| = 0).
  1b  predictor fp32 CPU vs the checkpoint's `example_io.pt` (< 1e-3).
  1c  draft-only twins of the validation split (manifest) -> DO assembly
      (one real token per iteration, sampled role, engine-iteration offsets)
      -> per-depth recall of the real demand at iteration s+1+d; the
      reference for live Gate 3c.

Run with the `vllm-moe` env (it has zstandard/msgspec):

    python gate1_assembly.py 1a --n-per-workload 20
    python gate1_assembly.py 1b --model <dir>
    python gate1_assembly.py 1c --model <dir> --manifest manifests/do_twins_validation.jsonl
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

QWEN_MTP = Path(
    "/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/"
    "profiling_experts/qwen3_5_mtp"
)
S9 = Path("/export3/obasit/ClusterMoE/mtp_pred/horizon_cache_s9")
MF_PATH = Path(__file__).resolve().parents[2] / "vllm/model_executor/offloader/mtp_forecast.py"
sys.path.insert(0, str(QWEN_MTP))
from stage9.tracefmt import TRACE_ROOT, chunk_jobs, decode_chunk, load_index, unpack  # noqa: E402

_spec = importlib.util.spec_from_file_location("mtp_forecast", MF_PATH)
mf = importlib.util.module_from_spec(_spec)
sys.modules["mtp_forecast"] = mf
_spec.loader.exec_module(mf)

WORKLOADS = ("codegen", "sharegpt", "wildchat")


def iter_requests(trace_dir: Path, chunks: list[tuple[str, str]] | None = None):
    """Yield (request_id, [iterations]) in trace order (bs=1: contiguous)."""
    cur, its = None, []
    for d, c in chunks if chunks is not None else chunk_jobs(trace_dir):
        for it in decode_chunk(d, c)["iterations"]:
            rid = it["req_ids"][0]
            if rid != cur and its:
                yield cur, its
                its = []
            cur = rid
            its.append(it)
    if its:
        yield cur, its


def chunks_for_iters(trace_dir: Path, lo: int, hi: int) -> list[tuple[str, str]]:
    return [(str(trace_dir), r["chunk"]) for r in load_index(trace_dir)
            if r["iter_end"] >= lo and r["iter_start"] <= hi]


def replay(its: list[dict], R: int, n_hist: int, K: int, draft_only: bool):
    """Feed one request's iterations through the live ring/assembly functions.
    Returns ({iter_no: register}, {iter_no: real routing (rows, 40, 8)})."""
    ring = mf.HistoryRing(1, R, "cpu")
    slot = torch.zeros(1, dtype=torch.int64)
    regs, routing = {}, {}
    for it in its:
        ino = int(it["iter_no"])
        roles = unpack(it["token_role"])
        pre = bool((roles == 0).all())
        acc = int(unpack(it["req_num_accepted"])[0])
        if draft_only and not pre and acc != 0:
            raise SystemExit(f"draft-only iteration {ino} accepted {acc} drafts")
        real = slice(None) if pre else slice(0, acc + 1)
        tgt = it["target"]
        pid = unpack(tgt["prob_ids"])[real]
        pv = unpack(tgt["probs"])[real]
        tok = unpack(it["token_ids"])[real].astype(np.int64)
        rl = roles[real]
        code = np.where(rl == 0, mf.ROLE_PROMPT, np.where(rl == 1, mf.ROLE_SAMPLED, mf.ROLE_ACCEPTED))
        routing[ino] = unpack(tgt["topk_ids"])[real].astype(np.int64)
        m = min(len(tok), R)
        pad = R - m

        def padded(x, dtype):
            t = torch.from_numpy(np.ascontiguousarray(x[-m:])).to(dtype)
            return torch.cat([t, torch.zeros((pad,) + t.shape[1:], dtype=dtype)])[None]

        ring.push(slot, padded(pid, torch.uint8), padded(pv, torch.float16),
                  padded(tok, torch.int64), padded(code, torch.int8),
                  torch.full((1, R), ino, dtype=torch.int64), torch.tensor([m]))
        steps = it.get("draft") or []
        if len(steps) < K or (draft_only and pre):
            continue
        h = np.zeros((K, 2048), np.float16)
        for i in range(K):
            src = steps[i + 1]["input_hidden"] if i < K - 1 else steps[K - 1]["output_hidden"]
            h[i] = unpack(src)[0]
        inp = mf.assemble_inputs(ring, slot, ino + 1, n_hist, None)
        regs[ino] = {"drafter_hidden": h, **{k: v[0].clone() for k, v in inp.items()}}
    return regs, routing


# -- 1a ------------------------------------------------------------------------
def gate_1a(a) -> dict:
    n_hist, R, K = 10, 11, 8
    res = {"gate": "1a", "n_hist_checked": n_hist, "workloads": {}}
    fields_ok: dict[str, list[int]] = {}
    pred_pairs = []
    for wl in WORKLOADS:
        d = S9 / wl
        rid = np.load(d / "request_id.npy")
        ino = np.load(d / "iter_no.npy")
        order = list(dict.fromkeys(rid.tolist()))
        pick = order[:: max(1, len(order) // a.n_per_workload)][: a.n_per_workload]
        cache = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in (
            "drafter_hidden", "last_accepted_prob_ids", "last_accepted_probs", "draft_token_ids",
            "hist_trow", "hist_tok", "hist_role", "hist_offset")}
        tab_ids = np.load(d / "hist_table_prob_ids.npy", mmap_mode="r")
        tab_p = np.load(d / "hist_table_probs.npy", mmap_mode="r")
        n_samples = 0
        tdir = TRACE_ROOT / "verify" / wl
        for r in pick:
            rows = np.nonzero(rid == r)[0]
            lo, hi = int(ino[rows].min()) - 1, int(ino[rows].max())
            its = [x for rr, xs in iter_requests(tdir, chunks_for_iters(tdir, lo, hi)) if rr == r for x in xs]
            regs, _ = replay(its, R, n_hist, K, draft_only=False)
            drafts = {int(x["iter_no"]): np.asarray(x["req_draft_token_ids"][0], np.int32) for x in its}
            for s in rows:
                t = int(ino[s])
                g = regs.get(t - 1)
                if g is None:
                    fields_ok.setdefault("missing_register", []).append(1)
                    continue
                trow = np.asarray(cache["hist_trow"][s])
                valid = trow >= 0
                want_ids = np.where(valid[:, None, None], tab_ids[np.maximum(trow, 0)], 0)
                want_p = np.where(valid[:, None, None], tab_p[np.maximum(trow, 0)], 0)
                checks = {
                    "drafter_hidden": np.array_equal(g["drafter_hidden"], cache["drafter_hidden"][s]),
                    "ctx_prob_ids": np.array_equal(g["ctx_prob_ids"].numpy(), cache["last_accepted_prob_ids"][s]),
                    "ctx_probs": np.array_equal(g["ctx_probs"].numpy(), cache["last_accepted_probs"][s]),
                    "draft_token_ids": np.array_equal(drafts[t], cache["draft_token_ids"][s]),
                    "hist_valid": np.array_equal(g["hist_valid"].numpy(), valid),
                    "hist_tok": np.array_equal(g["hist_tok"].numpy(), cache["hist_tok"][s]),
                    "hist_role": np.array_equal(g["hist_role"].numpy(), cache["hist_role"][s]),
                    "hist_offset": np.array_equal(g["hist_offset"].numpy(), cache["hist_offset"][s]),
                    "hist_prob_ids": np.array_equal(g["hist_prob_ids"].numpy(), want_ids),
                    "hist_probs": np.array_equal(g["hist_probs"].numpy(), want_p),
                }
                for k, v in checks.items():
                    fields_ok.setdefault(k, []).append(int(v))
                if len(pred_pairs) < a.n_predict and np.random.RandomState(s).rand() < 0.2:
                    pred_pairs.append((g, drafts[t], {
                        "hist_prob_ids": want_ids, "hist_probs": want_p,
                        "hist_tok": np.asarray(cache["hist_tok"][s]),
                        "hist_role": np.asarray(cache["hist_role"][s]),
                        "hist_offset": np.asarray(cache["hist_offset"][s]),
                        "hist_valid": valid,
                        "ctx_prob_ids": np.asarray(cache["last_accepted_prob_ids"][s]),
                        "ctx_probs": np.asarray(cache["last_accepted_probs"][s]),
                        "drafter_hidden": np.asarray(cache["drafter_hidden"][s]),
                    }))
                n_samples += 1
        res["workloads"][wl] = {"requests": len(pick), "samples": n_samples}
        print(f"[1a] {wl}: {len(pick)} requests, {n_samples} samples", flush=True)
    res["field_match_frac"] = {k: float(np.mean(v)) for k, v in fields_ok.items()}
    res["exact"] = all(v == 1.0 for k, v in res["field_match_frac"].items() if k != "missing_register") \
        and "missing_register" not in fields_ok
    if a.model and pred_pairs:
        res["predictor"] = predictor_delta(a.model, pred_pairs)
        res["exact"] = res["exact"] and res["predictor"]["max_abs_delta"] == 0.0
    return res


def load_embed_bf16() -> torch.Tensor:
    from stage9.embed_init import load_embed

    return torch.from_numpy(load_embed()).to(torch.bfloat16)


def _stack_inputs(items, n_hist, embed, K):
    def st(key, dtype=None):
        x = torch.stack([torch.as_tensor(np.asarray(it[key])) for it in items])
        return x if dtype is None else x.to(dtype)
    out = {
        "drafter_hidden": st("drafter_hidden").float()[:, :K],
        "ctx_prob_ids": st("ctx_prob_ids").long(),
        "ctx_probs": st("ctx_probs").float(),
    }
    if n_hist:
        tok = st("hist_tok").long()[:, :n_hist]
        out.update(
            hist_prob_ids=st("hist_prob_ids").long()[:, :n_hist],
            hist_probs=st("hist_probs").float()[:, :n_hist],
            hist_token_emb=embed[tok],
            hist_role=st("hist_role").long()[:, :n_hist],
            hist_offset=st("hist_offset").long()[:, :n_hist],
            hist_valid=st("hist_valid").bool()[:, :n_hist],
        )
    return out


@torch.no_grad()
def _run(model, inp, dids):
    kw = {k: v for k, v in inp.items() if k.startswith("hist_")}
    return model(inp["drafter_hidden"], inp["ctx_prob_ids"], inp["ctx_probs"], dids, **kw)


def predictor_delta(model_dir: str, pairs) -> dict:
    card = mf.ForecastCard.load(model_dir)
    model = mf.load_predictor_for(card, "cpu")
    embed = load_embed_bf16() if card.n_hist else None
    live = [p[0] | {"hist_tok": p[0]["hist_tok"].numpy()} for p in pairs]
    cache = [p[2] for p in pairs]
    dids = torch.stack([torch.as_tensor(p[1][: card.k_draft]) for p in pairs]).long()
    a = _run(model, _stack_inputs(live, card.n_hist, embed, card.k_draft), dids)
    b = _run(model, _stack_inputs(cache, card.n_hist, embed, card.k_draft), dids)
    return {"samples": len(pairs), "model": model_dir, "max_abs_delta": float((a - b).abs().max())}


# -- 1b ------------------------------------------------------------------------
def gate_1b(a) -> dict:
    card = mf.ForecastCard.load(a.model)
    model = mf.load_predictor_for(card, "cpu")
    ex = torch.load(Path(a.model) / "example_io.pt", weights_only=True)
    i = ex["inputs"]
    kw = {k: v for k, v in i.items() if k.startswith("hist_")}
    for k in ("hist_probs", "hist_token_emb"):
        if k in kw:
            kw[k] = kw[k].float()
    with torch.no_grad():
        out = model(i["drafter_hidden"].float(), i["ctx_prob_ids"], i["ctx_probs"].float(),
                    i["draft_token_ids"], i.get("bonus_token_id"), **kw)
    d = float((out - ex["expected_logits"]).abs().max())
    return {"gate": "1b-cpu", "model": a.model, "inputs": sorted(i), "max_abs_delta": d, "pass": d < 1e-3}


# -- 1c ------------------------------------------------------------------------
def gate_1c(a) -> dict:
    card = mf.ForecastCard.load(a.model)
    model = mf.load_predictor_for(card, "cpu")
    embed = load_embed_bf16() if card.n_hist else None
    torch.set_num_threads(a.threads)
    want = {}
    for line in open(a.manifest):
        r = json.loads(line)
        want.setdefault(r["workload"], set()).add(r["do_twin_line"])
    Ms = (8, 16)
    cov = {M: np.zeros(card.T) for M in Ms}
    dem = np.zeros(card.T)
    n_samples = n_req = 0
    t0 = time.time()
    for wl in WORKLOADS:
        lines = want.get(wl, set())
        for n, (rid, its) in enumerate(iter_requests(TRACE_ROOT / "draft_only" / wl)):
            if n > max(lines, default=-1):
                break
            if n not in lines:
                continue
            regs, routing = replay(its, card.ring_len, card.n_hist, card.k_draft, draft_only=True)
            drafts = {int(x["iter_no"]): np.asarray(x["req_draft_token_ids"][0], np.int64) for x in its}
            keys = sorted(t for t in regs if t + 1 in drafts)
            for s in range(0, len(keys), a.batch):
                ks = keys[s: s + a.batch]
                items = [regs[t] | {"hist_tok": regs[t]["hist_tok"].numpy()} for t in ks] if card.n_hist \
                    else [regs[t] for t in ks]
                dids = torch.stack([torch.as_tensor(drafts[t + 1][: card.k_draft]) for t in ks])
                logits = _run(model, _stack_inputs(items, card.n_hist, embed, card.k_draft), dids)
                for M in Ms:
                    top = logits.topk(M, -1).indices.numpy()  # (b, T, 40, M)
                    for b, t in enumerate(ks):
                        for dpt in range(card.T):
                            real = routing.get(t + 1 + dpt)
                            if real is None:
                                continue  # clipped at request end
                            tr = real[0]  # DO: one real token per iteration
                            hit = sum(len(np.intersect1d(top[b, dpt, l], tr[l])) for l in range(40))
                            cov[M][dpt] += hit
                            if M == Ms[0]:
                                dem[dpt] += tr.size
            n_samples += len(keys)
            n_req += 1
            print(f"[1c] {wl} twin {n}: {len(keys)} samples ({n_req} requests, {time.time()-t0:.0f}s)", flush=True)
    return {
        "gate": "1c", "model": a.model, "manifest": a.manifest, "requests": n_req, "samples": n_samples,
        "recall_per_depth": {f"top{M}": (cov[M] / np.maximum(dem, 1)).round(4).tolist() for M in Ms},
        "demand_per_depth": dem.astype(int).tolist(),
        "definition": "sum over samples of |top-M predicted(depth d) & real top-8 of the token processed "
                      "at s+1+d| / sum of real demand (40*8 per token), draft-only twins",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gate", choices=["1a", "1b", "1c"])
    ap.add_argument("--model", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--n-per-workload", type=int, default=20)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = {"1a": gate_1a, "1b": gate_1b, "1c": gate_1c}[a.gate](a)
    txt = json.dumps(res, indent=2)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()

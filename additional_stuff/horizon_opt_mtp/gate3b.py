#!/usr/bin/env python3
"""agents_horizon_opt_MTP PLAN Gates 3-pre, 3b and 3c from a live dump.

The server runs with `VLLM_MTP_FORECAST_DUMP=<prefix>` (debug; host sync per
iteration), which writes per iteration: the schedule, raw captures (router
logits + real top-8 of the capture rows), drafter hiddens, draft ids, the
live predictor inputs (read from the GPU ring after the graph's
`hist_update`), the graph's logits/bits and an eager rerun of the same
program.

  3b    an independent reference built from the raw captures only -- each
        request's token stream with the Stage 9 history rules
        (`stage9/build_history.py`: most recent first, offset = it_self-1-it
        capped at 15, prompt tokens 15), not the runtime's ring metadata --
        must equal the live inputs exactly; ctx ranks 0-7 = the real top-8;
        everything finite.
  3-pre graph replay vs eager (max |d| < 1e-6); bits == depth_masks(live
        logits); CPU fp32 predictor on the live inputs vs live bf16 logits:
        mean per-(token, layer) top-8 overlap >= 0.98.
  3c    live per-depth recall of the real demand at s+1+d (Gate 1c's
        definition) from the dump's own later captures.

Run with the `vllm-moe` env:

    python gate3b.py --dump <prefix> --model <predictor dir> --out results/gate3b_....json
"""

import argparse
import glob
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# by path, so this also runs in the `vllm-moe` env (whose vllm is another build)
MF_PATH = Path(__file__).resolve().parents[2] / "vllm/model_executor/offloader/mtp_forecast.py"
if "mtp_forecast" in sys.modules:
    mf = sys.modules["mtp_forecast"]
else:
    _spec = importlib.util.spec_from_file_location("mtp_forecast", MF_PATH)
    mf = importlib.util.module_from_spec(_spec)
    sys.modules["mtp_forecast"] = mf
    _spec.loader.exec_module(mf)


def load_dump(prefix: str) -> list[dict]:
    recs = []
    for p in sorted(glob.glob(f"{prefix}.part*.pt")):
        recs += torch.load(p, weights_only=False)
    recs.sort(key=lambda r: r["it"])
    return recs


def compare_topm(live_ids, live_probs, ref_ids, ref_probs) -> dict:
    """Top-32 (id, prob) rows (..., 32) compared as the predictor sees them:
    it scatters the pairs into a 40x256 block, so rank order is irrelevant.
    Rows are `exact`, `order` (same pairs, tied probs in another order),
    `boundary` (the chosen ids differ only among probs tied with the last
    kept one -- a topk tie at rank 32) or `mismatch`."""
    li, lp = live_ids.reshape(-1, live_ids.shape[-1]).long(), live_probs.reshape(-1, live_ids.shape[-1]).float()
    ri, rp = ref_ids.reshape(-1, ref_ids.shape[-1]).long(), ref_probs.reshape(-1, ref_ids.shape[-1]).float()
    exact = (li == ri).all(1) & (lp == rp).all(1)
    ls, lo = li.sort(1)
    rs, ro = ri.sort(1)
    same_ids = (ls == rs).all(1)
    order = ~exact & same_ids & (lp.gather(1, lo) == rp.gather(1, ro)).all(1)
    out = {"rows": li.shape[0], "exact": int(exact.sum()), "order": int(order.sum()),
           "boundary": 0, "mismatch": 0, "max_prob_delta_same_id": 0.0}
    for r in torch.nonzero(~exact & ~order).flatten().tolist():
        lmap = dict(zip(li[r].tolist(), lp[r].tolist()))
        rmap = dict(zip(ri[r].tolist(), rp[r].tolist()))
        common = lmap.keys() & rmap.keys()
        d = max((abs(lmap[k] - rmap[k]) for k in common), default=0.0)
        out["max_prob_delta_same_id"] = max(out["max_prob_delta_same_id"], d)
        lmin, rmin = min(lp[r, 8:].tolist()), min(rp[r, 8:].tolist())
        only = [lmap[k] for k in lmap.keys() - common] + [rmap[k] for k in rmap.keys() - common]
        if d == 0.0 and lmin == rmin and all(v == lmin for v in only):
            out["boundary"] += 1
        else:
            out["mismatch"] += 1
    return out


def reference_inputs(recs: list[dict], card, device: str = "cpu") -> tuple[dict, dict]:
    """Per (it, batch index) of every forecast: the Stage 9 inputs rebuilt
    from each request's own captured rows; plus per (req, it) the real top-8
    of the token it processed (for 3c)."""
    R, H = card.ring_len, card.n_hist
    streams: dict[str, list[tuple]] = {}
    ref: dict[tuple[int, int], dict] = {}
    real: dict[tuple[str, int], np.ndarray] = {}
    for rec in recs:
        it = rec["it"]
        for r in rec["finished"] + rec["preempted"]:
            streams.pop(r, None)
        first = 0
        rows_of: list[tuple[int, int]] = []
        for req_id, nt, is_dec, toks, roles, capped in rec["reqs"]:
            n = min(nt, R, len(toks))
            rows_of.append((first, n))
            first += n
        n_rows = first
        if n_rows:
            ids, probs = mf.reduce_router_rows(rec["cap_logits"].to(device), rec["cap_topk"].to(device).long())
            ids, probs = ids.transpose(0, 1).cpu(), probs.transpose(0, 1).cpu()  # (rows, L, 32)
        for (req_id, nt, is_dec, toks, roles, capped), (f, n) in zip(rec["reqs"], rows_of):
            st = streams.setdefault(req_id, [])
            capped = capped or [False] * len(toks)
            for j in range(n):
                q = len(toks) - n + j
                st.append((toks[q], roles[q], mf.CAPPED_ITER if capped[q] else it,
                           ids[f + j], probs[f + j]))
            del st[:-R]
            if is_dec and n:
                real[(req_id, it)] = rec["cap_topk"][:, f + n - 1].numpy()
        for j, b in enumerate(rec.get("dec", [])):
            req_id = rec["reqs"][b][0]
            e = streams[req_id][::-1]  # most recent first
            ctx, hist = e[0], e[1: 1 + H]
            nv = len(hist)
            z_ids = torch.zeros(mf.NUM_LAYERS, mf.TOP_M, dtype=torch.uint8)
            z_pr = torch.zeros(mf.NUM_LAYERS, mf.TOP_M, dtype=torch.float16)
            pad = H - nv
            it_self = it + 1
            off = [15 if h[1] == mf.ROLE_PROMPT else min(max(it_self - 1 - h[2], 0), mf.OFFSET_CAP)
                   for h in hist]
            ref[(it, j)] = {
                "ctx_prob_ids": ctx[3], "ctx_probs": ctx[4],
                "hist_prob_ids": torch.stack([h[3] for h in hist] + [z_ids] * pad) if H else None,
                "hist_probs": torch.stack([h[4] for h in hist] + [z_pr] * pad) if H else None,
                "hist_tok": torch.tensor([h[0] for h in hist] + [0] * pad),
                "hist_role": torch.tensor([h[1] for h in hist] + [0] * pad, dtype=torch.int8),
                "hist_offset": torch.tensor(off + [0] * pad, dtype=torch.int8),
                "hist_valid": torch.tensor([True] * nv + [False] * pad),
            }
    return ref, real


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--h-use", type=int, default=None)
    ap.add_argument("--top-m", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-cpu-forecasts", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="for the reference's router reduction (the live one ran on the GPU)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import gate1_assembly as g1  # needs stage9 (vllm-moe env): embeddings, predictor call

    torch.set_num_threads(a.threads)
    t0 = time.time()
    card = mf.ForecastCard.load(a.model, h_use=a.h_use, top_m=a.top_m)
    recs = load_dump(a.dump)
    its = [r["it"] for r in recs]
    assert its == list(range(its[0], its[0] + len(its))), "dump iterations are not contiguous"
    ref, real = reference_inputs(recs, card, a.device)
    fc = [(r, j) for r in recs for j in range(len(r.get("dec", [])))]
    print(f"[3b] {len(recs)} iterations, {len(fc)} forecasts, {len(real)} decode captures", flush=True)

    # -- 3b: live inputs == reference ------------------------------------------------
    topm = {"ctx": ("ctx_prob_ids", "ctx_probs"), "hist": ("hist_prob_ids", "hist_probs")}
    fields = [k for k in ref[(fc[0][0]["it"], 0)] if ref[(fc[0][0]["it"], 0)][k] is not None
              and not any(k in pair for pair in topm.values())]
    mism = {k: 0 for k in fields}
    splice_bad = nonfinite = 0
    stacked: dict[str, list] = {name: [[], [], [], []] for name in topm}
    for rec, j in fc:
        live, want = rec["inputs"], ref[(rec["it"], j)]
        for k in fields:
            if not torch.equal(live[k][j].to(want[k].dtype), want[k]):
                mism[k] += 1
        for name, (ki, kp) in topm.items():
            if want.get(ki) is None:
                continue
            for acc, x in zip(stacked[name], (live[ki][j], live[kp][j], want[ki], want[kp])):
                acc.append(x)
    topm_res = {name: compare_topm(*(torch.stack(x) for x in acc))
                for name, acc in stacked.items() if acc[0]}
    for rec, j in fc:
        live = rec["inputs"]
        b = rec["dec"][j]
        req_id = rec["reqs"][b][0]
        if not np.array_equal(live["ctx_prob_ids"][j][:, :8].numpy(), real[(req_id, rec["it"])]):
            splice_bad += 1
        nonfinite += int(not torch.isfinite(rec["logits_live"][j]).all())
        nonfinite += int(not torch.isfinite(live["ctx_probs"][j].float()).all())

    # -- 3-pre: graph vs eager, bits, CPU fp32 top-8 overlap ------------------------------
    ge = max(
        r["graph_vs_eager_max_abs"] if "graph_vs_eager_max_abs" in r
        else float((r["logits_live"] - r["logits_eager"]).abs().max())
        for r in recs if "dec" in r
    )
    bits_bad = 0
    for r in recs:
        if "dec" not in r:
            continue
        # on the live device: bf16-valued logits tie often at rank top_m
        want_bits = mf.depth_masks(r["logits_live"].to(a.device), card.top_m, card.h_use)
        bits_bad += int((want_bits.to(torch.int16).cpu() != r["bits_live"]).any(dim=1).sum())
    model = mf.load_predictor_for(card, "cpu")
    embed = g1.load_embed_bf16() if card.n_hist else None
    overlap_sum = overlap_n = 0.0
    max_logit_d = 0.0
    sel = fc[: a.max_cpu_forecasts]
    for s in range(0, len(sel), 64):
        chunk = sel[s: s + 64]
        inp = {
            "drafter_hidden": torch.stack([r["drafter_hidden"][r["dec"][j]] for r, j in chunk]).float(),
            "ctx_prob_ids": torch.stack([r["inputs"]["ctx_prob_ids"][j] for r, j in chunk]).long(),
            "ctx_probs": torch.stack([r["inputs"]["ctx_probs"][j] for r, j in chunk]).float(),
        }
        if card.n_hist:
            tok = torch.stack([r["inputs"]["hist_tok"][j] for r, j in chunk]).long()
            inp.update(
                hist_prob_ids=torch.stack([r["inputs"]["hist_prob_ids"][j] for r, j in chunk]).long(),
                hist_probs=torch.stack([r["inputs"]["hist_probs"][j] for r, j in chunk]).float(),
                hist_token_emb=embed[tok],
                hist_role=torch.stack([r["inputs"]["hist_role"][j] for r, j in chunk]).long(),
                hist_offset=torch.stack([r["inputs"]["hist_offset"][j] for r, j in chunk]).long(),
                hist_valid=torch.stack([r["inputs"]["hist_valid"][j] for r, j in chunk]).bool(),
            )
        dids = torch.stack([r["draft_ids"][r["dec"][j]] for r, j in chunk]).long()
        cpu = g1._run(model, inp, dids)  # (b, T, 40, 256) fp32
        live = torch.stack([r["logits_live"][j] for r, j in chunk])
        max_logit_d = max(max_logit_d, float((cpu - live).abs().max()))
        a8 = cpu.topk(8, -1).indices
        b8 = live.topk(8, -1).indices
        ov = (a8[..., :, None] == b8[..., None, :]).any(-1).sum(-1).float() / 8  # (b, T, 40)
        overlap_sum += float(ov.sum())
        overlap_n += ov.numel()
    overlap = overlap_sum / max(overlap_n, 1)

    # -- 3c: live per-depth recall ------------------------------------------------------
    Ms = (8, 16)
    cov = {M: np.zeros(card.T) for M in Ms}
    dem = np.zeros(card.T)
    for rec, j in fc:
        req_id = rec["reqs"][rec["dec"][j]][0]
        lg = rec["logits_live"][j]
        tops = {M: lg.topk(M, -1).indices.numpy() for M in Ms}  # (T, 40, M)
        for d in range(card.T):
            tr = real.get((req_id, rec["it"] + 1 + d))
            if tr is None:
                continue
            dem[d] += tr.size
            for M in Ms:
                cov[M][d] += sum(len(np.intersect1d(tops[M][d, l], tr[l])) for l in range(mf.NUM_LAYERS))

    res = {
        "dump": a.dump, "model": a.model, "iterations": len(recs), "forecasts": len(fc),
        "gate3b": {
            "field_mismatches": mism, "top32_rows": topm_res,
            "ctx_top8_splice_mismatches": splice_bad, "nonfinite": nonfinite,
            "pass": not any(mism.values()) and splice_bad == 0 and nonfinite == 0
            and all(v["mismatch"] == 0 for v in topm_res.values()),
        },
        "gate3pre": {
            "graph_vs_eager_max_abs": ge, "bits_mismatch_requests": bits_bad,
            "cpu_fp32_vs_live_bf16_top8_overlap": round(overlap, 5),
            "cpu_fp32_vs_live_max_abs_logit": max_logit_d, "cpu_forecasts": len(sel),
            "pass": ge < 1e-6 and bits_bad == 0 and overlap >= 0.98,
        },
        "gate3c": {
            "recall_per_depth": {f"top{M}": (cov[M] / np.maximum(dem, 1)).round(4).tolist() for M in Ms},
            "demand_per_depth": dem.astype(int).tolist(),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    sys.exit(main())

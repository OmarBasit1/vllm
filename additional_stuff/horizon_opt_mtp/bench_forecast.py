#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 5d O0: GPU time of each forecast-path stage on
real inputs (a Gate 3b dump: live predictor inputs, drafter hiddens, draft ids,
raw captures).

Each stage runs as its own CUDA graph (GPU time without launch gaps, as the
live path replays graphs) and is timed over many replays with CUDA events;
eager wall time per stage (launch-bound) is reported next to it. The staged
predictor reproduces `JointTokenExpertPredictor.forward` for r13's
configuration and is checked bit-identical to it first.

    python bench_forecast.py --dump /export3/.../r13_a3/dump --batch 1 2 4 --max-seqs 1 4
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vllm.model_executor.offloader import mtp_forecast as mf  # noqa: E402

HERE = Path(__file__).resolve().parent
EMBED = ("/export3/obasit/hf_home/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/*/"
         "model.safetensors-00009-of-00014.safetensors")


def load_embed(device) -> torch.Tensor:
    from safetensors import safe_open
    with safe_open(glob.glob(EMBED)[0], "pt", device=str(device)) as f:
        return f.get_tensor("model.language_model.embed_tokens.weight")


def load_records(prefix: str, n: int) -> list[dict]:
    out = []
    for p in sorted(glob.glob(f"{prefix}.part*.pt")):
        for r in torch.load(p, weights_only=False):
            if r.get("dec") and r["inputs"]["hist_valid"].all():
                out.append(r)
            if len(out) >= n:
                return out
    return out


def stages(model, h_use: int):
    """r13 forward split into stages (static prior, drop_draft_embed, ctx bonus
    slot, history, grouped decoder). Each takes/returns a dict of tensors."""
    T, nh = model.T, model.n_hist

    def s_ctx(x):
        b = x["hid"].shape[0]
        h = ((x["hid"].reshape(b, -1).float() - model.hid_mean) / model.hid_std).view(b, model.H, -1)
        cb = model._block(x["ctx_ids"], x["ctx_probs"])
        return {"h": h, "ctx_block": cb, "ctx": model.ctx_in(cb)}

    def s_prior(x):
        p_ids, p_freq = model.prior(x["dids"])
        return {"drafts": model.draft_in(torch.cat([x["h"], model._block(p_ids, p_freq)], -1))}

    def s_hist(x):
        return {"hv": model.hist(x["hist_prob_ids"], x["hist_probs"], x["hist_token_emb"],
                                 x["hist_role"], x["hist_offset"], x["hist_valid"])}

    def s_enc(x):
        seq = torch.cat([x["ctx"][:, None], x["drafts"]], 1) + model.pos
        seq = torch.cat([seq[:, :1], x["hv"], seq[:, 1:]], 1)
        pad = mf_hpm(x["hist_valid"], 1, seq.shape[1] - 1 - nh)
        y = model.norm(model.enc(seq, mask=model.mask, src_key_padding_mask=pad, is_causal=False))
        y = torch.cat([y[:, :1], y[:, 1 + nh:]], 1)
        return {"y": y.reshape(-1, y.shape[-1])}

    def s_head(x):
        b = x["y"].shape[0] // T
        return {"lin": model.head(x["y"]).view(b, T, mf.NUM_LAYERS, mf.NUM_EXPERTS)}

    def s_dec(x):
        return {"logits": x["lin"] + model.dec(x["y"], x["ctx_block"], T)}

    def s_mask(x):
        return {"bits": mf.depth_masks(x["logits"].float(), 8, h_use)}

    # O4 candidate: heads on the first h_use output states only
    def s_head_trunc(x):
        b = x["y"].shape[0] // T
        y = x["y"].view(b, T, -1)[:, :h_use].reshape(b * h_use, -1)
        lin = model.head(y).view(b, h_use, mf.NUM_LAYERS, mf.NUM_EXPERTS)
        return {"logits_t": lin + model.dec(y, x["ctx_block"], h_use)}

    return [("ctx", s_ctx), ("prior+draft_in", s_prior), ("hist_encoder", s_hist),
            ("transformer", s_enc), ("head", s_head), ("decoder", s_dec), ("depth_masks", s_mask)], s_head_trunc


def mf_hpm(valid, n_before, n_after):
    b = valid.shape[0]
    z = torch.zeros(b, n_before, dtype=torch.bool, device=valid.device)
    z2 = torch.zeros(b, n_after, dtype=torch.bool, device=valid.device)
    return torch.cat([z, ~valid.bool(), z2], 1)


def time_graph(fn, reps: int = 200) -> tuple[float, float, float]:
    """(graph replay GPU ms, eager wall ms, graph launch host ms) per call;
    fn has static I/O."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    eager = e0.elapsed_time(e1) / reps
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    launch = 0.0
    for _ in range(50):
        t = time.perf_counter()
        g.replay()
        launch += time.perf_counter() - t
        torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps, eager, 1e3 * launch / 50


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True, help="dump prefix (VLLM_MTP_FORECAST_DUMP)")
    ap.add_argument("--predictor", default="")
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--max-seqs", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--h-use", type=int, nargs="+", default=[7, 4, 2, 1])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    from run_cell import PREDICTOR
    dev = torch.device("cuda")
    card = mf.ForecastCard.load(a.predictor or PREDICTOR)
    model = mf.load_predictor_for(card, dev).to(torch.bfloat16)
    embed = load_embed(dev)
    recs = load_records(a.dump, max(a.batch))
    assert len(recs) >= max(a.batch), "not enough full-history decode records"
    res: dict = {"card": {"h_model": card.h_model, "n_hist": card.n_hist}, "batch": {}}
    ac = dict(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False)
    for b in a.batch:
        rs = recs[:b]
        cat = lambda k: torch.cat([r["inputs"][k] for r in rs]).to(dev)  # noqa: E731
        x0 = {
            "hid": torch.cat([r["drafter_hidden"][:1] for r in rs]).to(dev),
            "dids": torch.cat([r["draft_ids"][:1] for r in rs]).to(dev),
            "ctx_ids": cat("ctx_prob_ids"), "ctx_probs": cat("ctx_probs"),
            "hist_prob_ids": cat("hist_prob_ids"), "hist_probs": cat("hist_probs"),
            "hist_role": cat("hist_role"), "hist_offset": cat("hist_offset"),
            "hist_valid": cat("hist_valid"), "hist_token_emb": embed[cat("hist_tok")],
        }
        with torch.no_grad(), torch.autocast(**ac):
            ref = model(x0["hid"], x0["ctx_ids"], x0["ctx_probs"], x0["dids"],
                        hist_prob_ids=x0["hist_prob_ids"], hist_probs=x0["hist_probs"],
                        hist_token_emb=x0["hist_token_emb"], hist_role=x0["hist_role"],
                        hist_offset=x0["hist_offset"], hist_valid=x0["hist_valid"])
            st, trunc = stages(model, 7)
            x = dict(x0)
            for _, f in st[:-1]:
                x.update(f(x))
        assert torch.equal(x["logits"], ref), "staged forward != model forward"
        row: dict = {"stages_ms": {}}
        with torch.no_grad():
            state = dict(x)
            for name, f in st:
                def call(f=f):
                    with torch.autocast(**ac):
                        state.update(f(state))
                row["stages_ms"][name] = time_graph(call)

            def whole():
                with torch.autocast(**ac):
                    lg = model(x0["hid"], x0["ctx_ids"], x0["ctx_probs"], x0["dids"],
                               hist_prob_ids=x0["hist_prob_ids"], hist_probs=x0["hist_probs"],
                               hist_token_emb=x0["hist_token_emb"], hist_role=x0["hist_role"],
                               hist_offset=x0["hist_offset"], hist_valid=x0["hist_valid"])
                state["bits_whole"] = mf.depth_masks(lg.float(), 8, 7)
            row["predictor+masks_ms"] = time_graph(whole)
            row["head_trunc_ms"] = {}
            for h in a.h_use:
                _, tr = stages(model, h)
                def call_t(tr=tr, h=h):
                    with torch.autocast(**ac):
                        state.update(tr(state))
                        state["bits_t"] = mf.depth_masks(state["logits_t"].float(), 8, h)
                row["head_trunc_ms"][h] = time_graph(call_t)
                # exactness of the truncated heads vs slicing the full logits
                with torch.autocast(**ac):
                    call_t()
                full = state["logits"][:, :h]
                row.setdefault("head_trunc_max_abs", {})[h] = float((state["logits_t"] - full).abs().max())
                row.setdefault("head_trunc_bits_equal", {})[h] = bool(torch.equal(
                    state["bits_t"], mf.depth_masks(state["logits"].float(), 8, h)))
            # history reduction: full capture buffer vs active rows
            cap_l = torch.cat([r["cap_logits"] for r in rs], 1).to(dev)
            cap_t = torch.cat([r["cap_topk"] for r in rs], 1).to(dev).long()
            row["reduce_ms"] = {}
            for ms in a.max_seqs:
                rows = ms * card.ring_len
                if rows < b:
                    continue
                L_full = torch.zeros(40, rows, 256, dtype=torch.bfloat16, device=dev)
                K_full = torch.zeros(40, rows, 8, dtype=torch.int64, device=dev)
                K_full[:] = torch.arange(8, device=dev)
                L_full[:, :b] = cap_l
                K_full[:, :b] = cap_t
                row["reduce_ms"][f"full_rows={rows}"] = time_graph(lambda: mf.reduce_router_rows(L_full, K_full))
            row["reduce_ms"][f"active_rows={b}"] = time_graph(lambda: mf.reduce_router_rows(cap_l, cap_t))
        res["batch"][b] = row
        print(json.dumps({b: row}, indent=1), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

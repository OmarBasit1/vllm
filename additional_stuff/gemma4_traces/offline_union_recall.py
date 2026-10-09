"""Offline next-step union recall of the exported Gemma forecaster, set up as a
live verify arm runs it (counterpart of `horizon_opt_mtp/live_union_recall.py`).

A verify step with K drafts executes rows bonus, d_1..d_K. The live drafter
runs K steps, so the forecaster's drafter rows / draft ids K..H-1 are zero
(`ForecastRuntime.end_step`). Per held-out sample: predicted = union over
depths 0..K of the top-8 per layer; truth = union of the true top-8 of rows
0..K (all executed, accepted or not). Micro recall over (sample, layer), and
mean set sizes. The model runs as live: bf16 weights under bf16 autocast.

    python -m gemma4_traces.offline_union_recall --model DIR --cache-root DIR \
        --k 2 [--max-rows 20000]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


def load_model(d: Path, device: str):
    spec = importlib.util.spec_from_file_location("_tp", d / "token_predictor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_predictor(str(d / "model.pt")).to(device).to(torch.bfloat16).eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["s9-codegen", "s9-sharegpt", "s9-wildchat"])
    ap.add_argument("--k", type=int, nargs="+", default=[2])
    ap.add_argument("--max-rows", type=int, default=20_000, help="evenly spaced test samples")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    model = load_model(a.model, a.device)
    H = model.H
    cols = {k: [] for k in ("drafter_hidden", "last_accepted_prob_ids", "last_accepted_probs",
                            "draft_token_ids", "bonus_topk", "draft_topk")}
    for s in a.sets:
        d = a.cache_root / s
        te = np.nonzero(np.load(d / "split.npy") == 2)[0]
        for k in cols:
            cols[k].append(np.asarray(np.load(d / f"{k}.npy", mmap_mode="r")[te]))
    c = {k: np.concatenate(v) for k, v in cols.items()}
    n = len(c["bonus_topk"])
    sel = np.linspace(0, n - 1, min(a.max_rows, n)).astype(np.int64)
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x[sel])).to(a.device)  # noqa: E731
    hid, cid, cp, dids = t(c["drafter_hidden"]), t(c["last_accepted_prob_ids"]), t(c["last_accepted_probs"]), \
        t(c["draft_token_ids"]).long()
    lab = torch.cat([t(c["bonus_topk"])[:, None], t(c["draft_topk"])], 1).long()       # (N,T,L,8)
    L, E = model.L, model.E
    out = {"model": str(a.model), "n_samples": int(len(sel)), "by_k": {}}
    for K in a.k:
        h, di = hid.clone(), dids.clone()
        h[:, K:] = 0
        di[:, K:] = 0
        hit = need = pred = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for i in range(0, len(sel), 2048):
                lg = model(h[i:i + 2048], cid[i:i + 2048], cp[i:i + 2048], di[i:i + 2048]).float()
                top = lg[:, :K + 1].topk(8, -1).indices                                  # (b,K+1,L,8)
                b = top.shape[0]
                p = torch.zeros(b, L, E, dtype=torch.bool, device=a.device)
                p.scatter_(-1, top.permute(0, 2, 1, 3).reshape(b, L, -1), True)
                y = torch.zeros(b, L, E, dtype=torch.bool, device=a.device)
                y.scatter_(-1, lab[i:i + 2048, :K + 1].permute(0, 2, 1, 3).reshape(b, L, -1), True)
                hit += int((p & y).sum())
                need += int(y.sum())
                pred += int(p.sum())
        nl = len(sel) * L
        out["by_k"][K] = {"union_recall": hit / need, "mean_needed": need / nl, "mean_predicted": pred / nl}
        print(f"K={K}: union recall {hit / need:.4f}, needed {need / nl:.2f}, predicted {pred / nl:.2f} per layer",
              flush=True)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

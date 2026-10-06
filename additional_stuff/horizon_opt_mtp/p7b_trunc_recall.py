#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 7B-0: can the verify-trained H8 predictor
forecast a K-draft verify step when the drafter runs only K steps?

Per-layer UNION recall (as `stage9/union_recall.py`) of the rows a K-draft
verify step executes (bonus + drafts 1..K), from the H8 predictor's depths
0..K, under three inputs:

- `full`  : all 8 drafter hiddens / draft ids (drafter runs 8 deep; V2-like
            input, only depths 0..K used),
- `zero`  : hiddens / ids of drafts K+1..8 zeroed (drafter runs K deep),
- `repeat`: drafts K+1..8 copy draft K's hidden / id.

Frozen Stage 9 test split, CPU.

    python p7b_trunc_recall.py --k 1 2 3 4 6 --max-rows 4000 --out x.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

S9 = Path("/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp")
sys.path.insert(0, str(S9))
from stage6.tune import request_grouped_split  # noqa: E402
from stage9.train_k8 import CACHE_ROOT, E, L, load_cache  # noqa: E402

MODEL = ("/export2/obasit/ClusterMoE/agents/agents_MTP_pred/models/"
         "H8_per-token-routing_9-tokens-bonus+draft1-8__in-drafterhidden-8steps-plus-top32ctx"
         "-plus-prior__joint-transformer-d1024x4-nomask-ctxbonus-fulllabels-dec-grouped8x256")
MS = (8, 12, 16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4, 6])
    ap.add_argument("--max-rows", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sys.path.insert(0, a.model)
    from token_predictor import load_predictor  # noqa: E402

    model = load_predictor(str(Path(a.model) / "model.pt")).eval()
    H = model.H
    arr = load_cache(H, None, False, roots=(Path(CACHE_ROOT),), hid_host=True)
    _, _, te = request_grouped_split(arr["request_id"], seed=0)
    rows = te[: a.max_rows]
    hid = arr["_hid_parts"]
    off = np.cumsum([0] + [len(p) for p in hid])
    lab = np.concatenate([arr["bonus_topk"][:, None], arr["draft_topk"]], 1)
    t32_i, t32_p, dids = arr["last_accepted_prob_ids"], arr["last_accepted_probs"], arr["draft_token_ids"]
    variants = ("full", "zero", "repeat")
    acc = {(k, v, m): [0.0, 0.0] for k in a.k for v in variants for m in MS}
    need = {k: 0.0 for k in a.k}
    n = 0
    with torch.inference_mode():
        for i in range(0, len(rows), a.batch):
            idx = rows[i:i + a.batch]
            part = np.searchsorted(off, idx, side="right") - 1
            h = np.empty((len(idx), H, hid[0].shape[2]), hid[0].dtype)
            for p in range(len(hid)):
                sel = np.nonzero(part == p)[0]
                if len(sel):
                    h[sel] = hid[p][idx[sel] - off[p], :H]
            ht = torch.from_numpy(h).float()
            ci, cp = torch.from_numpy(t32_i[idx]), torch.from_numpy(t32_p[idx]).float()
            dt = torch.from_numpy(np.ascontiguousarray(dids[idx]))
            lb = torch.from_numpy(np.ascontiguousarray(lab[idx])).long()  # (b, 9, L, 8)
            b = len(idx)
            n += b * L
            for k in a.k:
                true = torch.zeros(b, L, E, dtype=torch.bool)
                true.scatter_(2, lb[:, :1 + k].permute(0, 2, 1, 3).reshape(b, L, -1), True)
                req = true.sum(-1).float()
                need[k] += float(req.sum())
                for v in variants:
                    hv, dv = ht.clone(), dt.clone()
                    if v == "zero":
                        hv[:, k:] = 0
                        dv[:, k:] = 0
                    elif v == "repeat":
                        hv[:, k:] = hv[:, k - 1:k]
                        dv[:, k:] = dv[:, k - 1:k]
                    logits = model(hv, ci, cp, dv)[:, :1 + k]  # depths 0..k
                    for m in MS:
                        top = logits.topk(m, -1).indices
                        pred = torch.zeros(b, L, E, dtype=torch.bool)
                        pred.scatter_(2, top.permute(0, 2, 1, 3).reshape(b, L, -1), True)
                        acc[(k, v, m)][0] += float(((pred & true).sum(-1).float() / req.clamp(min=1)).sum())
                        acc[(k, v, m)][1] += float(pred.sum(-1).float().sum())
            print(f"{i + b}/{len(rows)}", file=sys.stderr, flush=True)
    res = {"model": a.model, "rows": int(len(rows)), "by_k": {}}
    for k in a.k:
        res["by_k"][k] = {"required_union_mean": round(need[k] / n, 2), **{
            v: {m: {"union_recall": round(acc[(k, v, m)][0] / n, 4),
                    "predicted_union_mean": round(acc[(k, v, m)][1] / n, 2)} for m in MS}
            for v in variants}}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

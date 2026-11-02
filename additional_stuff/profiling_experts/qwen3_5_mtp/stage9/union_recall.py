"""What a prefetcher actually gets: per-layer UNION recall of an exported model.

Training metrics (AP, hit@M) are per token and over ACCEPTED rows only. A cache
sees neither: layer l runs one GEMM for all 1+K rows of the chunk -- rejected
drafts included, since they are executed before they are rejected -- so what
matters is

    predicted union   = U_over_9_tokens  top-M(logits)[token, layer]
    required union    = U_over_9_tokens  true_top8[token, layer]      (all rows)
    recall            = |predicted n required| / |required|
    cost              = |predicted|            (experts to have resident)

This reports both against M, on a frozen test split, so a simulator run can pick
M from measured numbers instead of from hit@M.

  python -m stage9.union_recall --model DIR --device cuda:0 [--split test]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stage6.tune import request_grouped_split  # noqa: E402
from stage9.train_k8 import CACHE_ROOT, L, E, load_cache, load_prior  # noqa: E402

MS = (8, 12, 16, 24, 32, 48)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="exported model folder")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache", default=str(CACHE_ROOT))
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    sys.path.insert(0, a.model)
    from token_predictor import load_predictor  # noqa: E402  (ships next to the weights)
    model = load_predictor(str(Path(a.model) / "model.pt")).to(a.device).eval()
    H = model.H

    arr = load_cache(H, None, False, roots=(Path(a.cache),), hid_host=True)
    tr, va, te = request_grouped_split(arr["request_id"], seed=0)
    rows = (te if a.split == "test" else va)[: a.max_rows]
    hid = arr["_hid_parts"]
    off = np.cumsum([0] + [len(p) for p in hid])
    # every executed row's routing: the bonus token plus ALL K drafts, accepted or not
    lab = np.concatenate([arr["bonus_topk"][:, None], arr["draft_topk"]], 1)
    t32_i, t32_p, dids = arr["last_accepted_prob_ids"], arr["last_accepted_probs"], arr["draft_token_ids"]

    hit = {m: 0.0 for m in MS}
    size = {m: 0.0 for m in MS}
    need = n = 0.0
    with torch.inference_mode():
        for i in range(0, len(rows), a.batch):
            idx = rows[i:i + a.batch]
            part = np.searchsorted(off, idx, side="right") - 1
            h = np.empty((len(idx), H, hid[0].shape[2]), hid[0].dtype)
            for k in range(len(hid)):
                sel = np.nonzero(part == k)[0]
                if len(sel):
                    loc = np.sort(idx[sel] - off[k])
                    h[sel[np.argsort(idx[sel] - off[k], kind="stable")]] = hid[k][loc, :H]
            t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(a.device)  # noqa: E731
            logits = model(t(h), t(t32_i[idx]), t(t32_p[idx]), t(dids[idx]))
            b = logits.shape[0]
            true = torch.zeros(b, L, E, dtype=torch.bool, device=a.device)
            true.scatter_(2, t(lab[idx][:, :1 + H]).long().permute(0, 2, 1, 3).reshape(b, L, -1), True)
            req = true.sum(-1).float()
            for m in MS:
                top = logits.topk(m, -1).indices                      # (b, T, L, m)
                pred = torch.zeros(b, L, E, dtype=torch.bool, device=a.device)
                pred.scatter_(2, top.permute(0, 2, 1, 3).reshape(b, L, -1), True)
                hit[m] += float(((pred & true).sum(-1).float() / req.clamp(min=1)).sum())
                size[m] += float(pred.sum(-1).float().sum())
            need += float(req.sum())
            n += b * L
    res = {"model": a.model, "cache": a.cache, "split": a.split, "rows": int(len(rows)),
           "required_union_mean": round(need / n, 2),
           "by_M": {m: {"union_recall": round(hit[m] / n, 4), "predicted_union_mean": round(size[m] / n, 2)}
                    for m in MS}}
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

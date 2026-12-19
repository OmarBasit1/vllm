#!/usr/bin/env python3
"""Why FineMoE's predictions are weak on this model: compare its search with
the temporal locality LRU exploits, and test what its cosine similarity says.

On captured decode steps (one request's tokens in order), per MoE layer:
- recency: share of the token's routed experts that the previous k tokens of
  the same request routed to at that layer (k = 1..16), and the union's size;
- cosine of two tokens' full gate distributions vs. the overlap of their
  routed top-8 (consecutive tokens, and tokens of different requests).

    python diag_locality.py --capture <dir> --out <json>
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from build_store import MEASURED  # noqa: E402

from vllm.model_executor.offloader.finemoe_runtime import load_capture  # noqa: E402

KS = (1, 2, 4, 8, 16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cap = load_capture(a.capture)
    L, J = cap.probs.shape[1], cap.probs.shape[2]
    by_req: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(cap.req_id):
        if MEASURED.match(str(r)) and cap.kind[i] == 0:
            by_req[str(r)].append(i)
    for v in by_req.values():
        v.sort(key=lambda i: cap.position[i])
    topk = np.asarray(cap.topk).astype(np.int64)  # (n, L, 8)

    # recency: routed[t] in union(routed[t-k .. t-1]), per layer
    hit = {k: np.zeros(L) for k in KS}
    size = {k: np.zeros(L) for k in KS}
    n_tok = 0
    for rows in by_req.values():
        oh = np.zeros((len(rows), L, J), bool)  # one-hot routed sets
        np.put_along_axis(oh, topk[rows], True, axis=2)
        cs = np.concatenate([np.zeros((1, L, J), np.int32), np.cumsum(oh, 0)], 0)
        for t in range(max(KS), len(rows)):
            n_tok += 1
            for k in KS:
                recent = (cs[t] - cs[t - k]) > 0  # (L, J)
                hit[k] += np.take_along_axis(recent, topk[rows[t]], 1).mean(1)
                size[k] += recent.sum(1)
    recency = {k: {"recall": float(hit[k].mean() / n_tok),
                   "set_size": float(size[k].mean() / n_tok),
                   "recall_per_layer": (hit[k] / n_tok).round(3).tolist()} for k in KS}

    # cosine of full distributions vs routed top-8 overlap
    rng = np.random.default_rng(a.seed)
    reqs = list(by_req)

    def cos_ovl(i: int, j: int, layer: int) -> tuple[float, float]:
        p, q = np.asarray(cap.probs[i, layer], np.float64), np.asarray(cap.probs[j, layer], np.float64)
        c = p @ q / (np.linalg.norm(p) * np.linalg.norm(q))
        return c, np.isin(topk[i, layer], topk[j, layer]).mean()

    out_pairs = {}
    for name in ("consecutive", "different_requests"):
        cs_, ov_ = [], []
        for _ in range(a.pairs):
            layer = int(rng.integers(L))
            r1 = by_req[reqs[rng.integers(len(reqs))]]
            if name == "consecutive":
                t = int(rng.integers(1, len(r1)))
                i, j = r1[t], r1[t - 1]
            else:
                r2 = by_req[reqs[rng.integers(len(reqs))]]
                while r2 is r1:
                    r2 = by_req[reqs[rng.integers(len(reqs))]]
                i, j = r1[rng.integers(len(r1))], r2[rng.integers(len(r2))]
            c, o = cos_ovl(i, j, layer)
            cs_.append(c)
            ov_.append(o)
        cs_, ov_ = np.array(cs_), np.array(ov_)
        bins = np.digitize(cs_, [0.2, 0.4, 0.6, 0.8])
        out_pairs[name] = {
            "cosine_mean": float(cs_.mean()),
            "cosine_p10_p50_p90": np.percentile(cs_, [10, 50, 90]).round(3).tolist(),
            "top8_overlap_mean": float(ov_.mean()),
            "overlap_by_cosine_bin": {
                lab: (float(ov_[bins == b].mean()) if (bins == b).any() else None,
                      int((bins == b).sum()))
                for b, lab in enumerate(["<0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", ">=0.8"])},
        }
    top8_mass = float(np.take_along_axis(
        np.asarray(cap.probs[by_req[reqs[0]][:200]]), topk[by_req[reqs[0]][:200]], 2
    ).sum(2).mean())
    res = {"capture": str(a.capture), "requests": len(by_req), "tokens_scored": n_tok,
           "recency": recency, "pairs": out_pairs, "top8_prob_mass_sample": top8_mass}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({**res, "recency": {k: {kk: vv for kk, vv in v.items()
                                              if kk != "recall_per_layer"}
                                          for k, v in recency.items()}}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""DIAGNOSTIC ONLY - measures the unchanged MoE-Infinity predictor, alters nothing.

How accurate is the pEAM (PLAN Phase 2) at guessing the experts a token will
use? Same trace as Gate 2: first N validation requests, decode only, bs=1, the
EAMC starts from the training build and takes each finished request (as in
the engine). After layer l of token t has been observed, every guesser ranks
the 256 experts of layer l+1 (the prefetch target) and of every later layer
of the same token (what eviction protects); we score against the experts
the token actually used there.

Guessers (only `mi` is the baseline; the rest are reference points):
  mi        : the pEAM row of the matched EAMC entry (proximity does not
              change the order within a layer)
  prev_tok  : the experts this request used at that layer on its previous token
  own_hist  : this request's own decode counts so far at that layer
  popular   : sum of all row-normalized EAMC entries (start of replay)
  best_entry: the EAMC entry most similar to the request's WHOLE decode EAM
              (hindsight; best possible match)
  own_final : the request's own final decode counts (hindsight; ceiling for
              any whole-request frequency table)

Metrics: recall@8 (share of the token's 8 experts in the guesser's top 8)
and recall@77 (top 77 = 30% of a layer). Tokens t >= 1 only, so prev_tok
is defined for every scored token.

    python predictor_accuracy.py --requests 24 --out results/predictor_acc_val24.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gate2_replay as g2  # noqa: E402
from gate2_replay import EAMC_DIR, L, E, mi  # noqa: E402

KS = (8, 77)
NAMES = ("mi", "prev_tok", "own_hist", "popular", "best_entry", "own_final")


def topk_hits(score: np.ndarray, actual: np.ndarray, k: int) -> np.ndarray:
    """score [M, E], actual [M, 8] -> hits per row of actual in the top k
    (descending score, ties to the lower id)."""
    order = np.argsort(-score, axis=1, kind="stable")[:, :k]
    return (order[:, :, None] == actual[:, None, :]).any(axis=1).sum(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    reqs = [json.loads(x) for x in open(g2.MANIFEST)][: a.requests]
    rids = [r["s9_request_id"] for r in reqs]
    routes = g2.decode_routing(reqs)
    counts0 = np.load(EAMC_DIR / "eamc_counts.npy")
    pr = mi.MoEInfinityPredictor(mi.EAMC.from_counts(counts0))
    popular = mi.row_normalize(counts0.astype(np.float64)).sum(axis=0)       # [L, E]
    # next layer (l+1) and all later layers of the same token
    nxt = {n: np.zeros((L, len(KS)), np.int64) for n in NAMES}               # by source layer l
    nxt_n = np.zeros(L, np.int64)
    far: dict[str, np.ndarray] = {n: np.zeros(len(KS), np.int64) for n in NAMES}
    far_n = 0
    cos_by_layer = np.zeros(L)
    # how much of the matched entry's predicted top 8 at l+1 the match changes
    switches = np.zeros(L, np.int64)
    finished: list[str] = []
    t0 = time.time()
    for rid, tok in zip(rids, routes):
        final = np.zeros((L, E), np.float64)
        for t in range(tok.shape[0]):
            np.add.at(final, (np.repeat(np.arange(L), 8), tok[t].reshape(-1)), 1.0)
        best = pr.eamc.norm[int(np.argmax(pr.eamc.whole_cosine(final)))].astype(np.float64)
        own = np.zeros((L, E), np.float64)
        prev_match = np.full(L, -1, np.int64)
        for t in range(tok.shape[0]):
            pr.begin_step([(rid, 1, True)], finished)
            finished = []
            for layer in range(L):
                pr.observe_layer(layer, tok[t, layer][None])
                if t == 0 or layer + 1 >= L or not pr.has_prediction:
                    continue
                tr = pr.reqs[rid]
                m = int(tr.match[0])
                cos_by_layer[layer] += float(tr.cos[m])
                switches[layer] += int(m != prev_match[layer])
                prev_match[layer] = m
                lo = layer + 1
                act = tok[t, lo:]                                            # [M, 8]
                prev = np.zeros((L - lo, E))
                prev[np.arange(L - lo)[:, None], tok[t - 1, lo:]] = 1.0
                src = {"mi": tr.peam_rows[lo:], "prev_tok": prev, "own_hist": own[lo:],
                       "popular": popular[lo:], "best_entry": best[lo:], "own_final": final[lo:]}
                for name, sc in src.items():
                    for j, k in enumerate(KS):
                        h = topk_hits(np.asarray(sc, np.float64), act, k)
                        nxt[name][layer, j] += h[0]
                        far[name][j] += h.sum()
                nxt_n[layer] += 1
                far_n += act.shape[0]
            np.add.at(own, (np.repeat(np.arange(L), 8), tok[t].reshape(-1)), 1.0)
        finished.append(rid)
        print(f"{rid} done, {time.time() - t0:.0f}s", flush=True)
    tot = nxt_n.sum()
    res: dict = {"diagnostic_only": True, "requests": rids, "scored_layer_steps": int(tot),
                 "random": {f"recall@{k}": k / E for k in KS}, "next_layer": {}, "later_layers": {},
                 "next_layer_by_source_layer": {}}
    for name in NAMES:
        for j, k in enumerate(KS):
            res["next_layer"].setdefault(name, {})[f"recall@{k}"] = float(nxt[name][:, j].sum() / (8 * tot))
            res["later_layers"].setdefault(name, {})[f"recall@{k}"] = float(far[name][j] / (8 * far_n))
            res["next_layer_by_source_layer"].setdefault(name, {})[f"recall@{k}"] = (
                nxt[name][:, j] / np.maximum(8 * nxt_n, 1)).round(4).tolist()
    res["mi_match_cosine_by_layer"] = (cos_by_layer / np.maximum(nxt_n, 1)).round(4).tolist()
    res["mi_match_switch_rate_by_layer"] = (switches / np.maximum(nxt_n, 1)).round(4).tolist()
    res["predictor_stats"] = pr.stats
    print(json.dumps({"next_layer": res["next_layer"], "later_layers": res["later_layers"]}, indent=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

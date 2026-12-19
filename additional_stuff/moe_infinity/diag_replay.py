#!/usr/bin/env python3
"""DIAGNOSTIC ONLY - not MoE-Infinity, not used by any arm.

Why does Algorithm 1 eviction lose to LRU (PLAN Gate 2 / Phase 4)? CPU replay
of the Gate 2 setup (first N validation requests, decode only, bs=1, 30%,
eviction only, no prefetch, cache persists across requests) with two
keep-score variants that deliberately differ from the paper, next to the
unmodified baseline and LRU as controls:

  nolayerweight : Algorithm 1 without the `(1 - l/L)` factor:
                  p = (pEAM[l][e] + eps) / sum_j pEAM[l][j]
  ownuse        : Algorithm 1 (with the factor) on a pEAM that also sums this
                  request's own row-normalized decode EAM so far, as one more
                  member next to the matched EAMC entries (Figure 5 steps 1-3).

The baseline modules are imported unchanged; the variants only override
`score` in subclasses defined here.

    python diag_replay.py --requests 24 --out results/diag_val24.json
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
from gate2_replay import EAMC_DIR, EngineReplay, L, E, mi  # noqa: E402
from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
    MoEInfinityEviction, create_eviction)


class NoLayerWeight(MoEInfinityEviction):
    def score(self, keys, f, ctx):
        kid = f.key_ids_or_derive(keys, self._num_experts or 0)
        self.calls += 1
        pr = self.predictor
        if pr is None or not pr.has_prediction:
            self.unpredicted_calls += 1
            return np.zeros(kid.shape, np.float64)
        layer = kid // pr.E
        rs = pr.row_sum[layer]
        return np.divide(pr.peam[kid] + pr.eps, rs, out=np.zeros(kid.shape), where=rs > 0)


class OwnUse(MoEInfinityEviction):
    rid: str | None = None

    def score(self, keys, f, ctx):
        kid = f.key_ids_or_derive(keys, self._num_experts or 0)
        self.calls += 1
        pr = self.predictor
        if pr is None or not pr.has_prediction or pr._sum is None:
            self.unpredicted_calls += 1
            return np.zeros(kid.shape, np.float64)
        own = mi.row_normalize(pr.reqs[self.rid].decode).astype(np.float64)
        x = pr._sum.reshape(pr.L, pr.E) + own
        tot = x.sum(axis=1)  # each member row sums to 1 or 0
        fx = pr._f
        rs = fx * tot
        layer = kid // pr.E
        num = (x.reshape(-1)[kid] * fx[layer] + pr.eps) * pr._g[layer]
        return np.divide(num, rs[layer], out=np.zeros(kid.shape), where=rs[layer] > 0)


def run(name: str, routes: list[np.ndarray], rids: list[str], capacity: int) -> dict:
    pol = {"lru": lambda: create_eviction("lru"),
           "moe_infinity": lambda: create_eviction("moe_infinity"),
           "nolayerweight": NoLayerWeight, "ownuse": OwnUse}[name]()
    rep = EngineReplay(capacity, L, E, pol)
    pr = None
    if name != "lru":
        pr = mi.MoEInfinityPredictor(mi.EAMC.from_counts(np.load(EAMC_DIR / "eamc_counts.npy")))
        pol.attach(pr)  # type: ignore[attr-defined]
    c = rep.cache
    hits = np.zeros(L, np.int64)
    refs = np.zeros(L, np.int64)
    finished: list[str] = []
    t0 = time.time()
    for rid, tok in zip(rids, routes):
        if isinstance(pol, OwnUse):
            pol.rid = rid
        for t in range(tok.shape[0]):
            if pr is not None:
                pr.begin_step([(rid, 1, True)], finished)
                finished = []
            for layer in range(L):
                gids = tok[t, layer].tolist()
                name_l = rep.names[layer]
                if pr is not None:
                    pr.observe_layer(layer, tok[t, layer][None])
                misses = [x for x in gids if (name_l, x) not in c.key_to_slot]
                rep.hits["decode"] += len(gids) - len(misses)
                rep.misses["decode"] += len(misses)
                hits[layer] += len(gids) - len(misses)
                refs[layer] += len(gids)
                c.bump(name_l, gids)
                c.pin_step({(name_l, x) for x in gids})
                c.load([(name_l, x) for x in misses], set(), layer, "decode")
                c.unpin_step()
        finished.append(rid)
    out = rep.summary()
    lh = hits / np.maximum(refs, 1)
    out.update(variant=name, wall_s=round(time.time() - t0, 1),
               layer_hit_rate=lh.round(4).tolist(),
               hit_layers_0_9=float(hits[:10].sum() / refs[:10].sum()),
               hit_layers_30_39=float(hits[30:].sum() / refs[30:].sum()))
    if pr is not None:
        out["unpredicted_calls"] = pol.unpredicted_calls  # type: ignore[attr-defined]
        out["policy_calls"] = pol.calls  # type: ignore[attr-defined]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--capacity", type=int, default=3072)
    ap.add_argument("--variants", nargs="+",
                    default=["lru", "moe_infinity", "nolayerweight", "ownuse"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    reqs = [json.loads(x) for x in open(g2.MANIFEST)][: a.requests]
    rids = [r["s9_request_id"] for r in reqs]
    routes = g2.decode_routing(reqs)
    print(f"DIAGNOSTIC; {len(reqs)} validation requests, "
          f"{sum(r.shape[0] for r in routes)} decode tokens, capacity {a.capacity}", flush=True)
    res = []
    for v in a.variants:
        r = run(v, routes, rids, a.capacity)
        print(json.dumps({k: r[k] for k in ("variant", "hit_rate", "hit_layers_0_9",
                                            "hit_layers_30_39", "wall_s")}), flush=True)
        res.append(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"diagnostic_only": True, "requests": rids,
                                 "capacity": a.capacity, "runs": res}, indent=1))


if __name__ == "__main__":
    main()

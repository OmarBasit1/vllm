#!/usr/bin/env python3
"""MoE-Infinity PLAN Phase 2, Gate 2: offline replay, bs=1, decode only.

The engine's own `_GlobalExpertCache` (CPU, one-float "weights", the
`replay_forecast.EngineReplay` harness) is driven layer by layer with the
decode routing of validation requests, one request after another (the cache
persists across requests, as in a live run). Per layer: routing known ->
`MoEInfinityPredictor.observe_layer` -> bump / pin / demand load / unpin.
A finished request's decode rEAM enters the EAMC (pre-filled from Phase 1).

Policies: `lru` and `moe_infinity` (Algorithm 1). `--prefetch` (extra, not
part of Gate 2) also loads each layer's next-layer top-8 after the demand
load, evicting like a demand load (PLAN O4).

Routing source: Stage 9 verify cache, decode tokens = bonus row + accepted
draft rows (see build_eamc.py). Prompt routing is not in that cache, so
prefill steps are not replayed. Purpose: catch implementation errors before
the GPU; no pass/fail threshold on the method.

    python gate2_replay.py --requests 24 --out results/gate2.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parent / "horizon_opt_mtp"))

from replay_forecast import EngineReplay  # noqa: E402

from vllm.model_executor.offloader import moe_infinity as mi  # noqa: E402
from vllm.model_executor.offloader.expert_cache import create_eviction  # noqa: E402

S9 = Path("/export3/obasit/ClusterMoE/mtp_pred/horizon_cache_s9")
EAMC_DIR = Path("/export3/obasit/ClusterMoE/moe_infinity/eamc_train_c1000")
MANIFEST = REPO / "additional_stuff/horizon_opt_mtp/manifests/validation.jsonl"
L, E = mi.NUM_LAYERS, mi.NUM_EXPERTS


def decode_routing(reqs: list[dict]) -> list[np.ndarray]:
    """[T, L, 8] decode routing per request, in manifest order."""
    out = []
    by_wl: dict[str, list[dict]] = {}
    for r in reqs:
        by_wl.setdefault(r["workload"], []).append(r)
    got: dict[str, np.ndarray] = {}
    for wl, rs in by_wl.items():
        d = S9 / wl
        rid = np.load(d / "request_id.npy")
        acc = np.load(d / "label_num_accepted.npy").astype(np.int64)
        bonus = np.load(d / "bonus_topk.npy", mmap_mode="r")
        draft = np.load(d / "draft_topk.npy", mmap_mode="r")
        k = draft.shape[1]
        for r in rs:
            idx = np.flatnonzero(rid == r["s9_request_id"])
            s, e = int(idx[0]), int(idx[-1]) + 1
            b = np.asarray(bonus[s:e])
            dr = np.asarray(draft[s:e])
            mask = np.arange(k)[None, :] < acc[s:e, None]
            # token order: per sample, bonus then its accepted drafts
            toks = np.concatenate([b[:, None], dr], axis=1)                 # [n, 1+k, L, 8]
            keep = np.concatenate([np.ones((e - s, 1), bool), mask], axis=1)
            got[r["s9_request_id"]] = toks[keep].astype(np.int64)
    for r in reqs:
        out.append(got[r["s9_request_id"]])
    return out


def run(policy: str, routes: list[np.ndarray], rids: list[str], capacity: int,
        prefetch: bool) -> dict:
    pol = create_eviction(policy)
    rep = EngineReplay(capacity, L, E, pol)
    pr = None
    if policy == "moe_infinity":
        pr = mi.MoEInfinityPredictor(mi.EAMC.from_counts(np.load(EAMC_DIR / "eamc_counts.npy")))
        pol.attach(pr)  # type: ignore[attr-defined]
    c = rep.cache
    t_pred = 0.0
    n_layer_steps = 0
    pf = {"issued": 0, "used": 0, "victims": 0, "victim_higher": 0}
    pending: set[tuple[str, int]] = set()
    layer_hits = np.zeros(L, np.int64)
    layer_refs = np.zeros(L, np.int64)
    finished: list[str] = []
    t0 = time.time()
    for rid, tok in zip(rids, routes):
        for t in range(tok.shape[0]):
            if pr is not None:
                pr.begin_step([(rid, 1, True)], finished)
                finished = []
            for layer in range(L):
                gids = tok[t, layer].tolist()
                name = rep.names[layer]
                if pr is not None:
                    ts = time.perf_counter()
                    pr.observe_layer(layer, tok[t, layer][None])
                    t_pred += time.perf_counter() - ts
                for g in gids:
                    if (name, g) in pending:
                        pf["used"] += 1
                pending -= {(name, g) for g in gids}
                # EngineReplay.step, with the prefetch inside the pin window
                # (the live engine never evicts the executing layer's experts)
                misses = [g for g in gids if (name, g) not in c.key_to_slot]
                rep.hits["decode"] += len(gids) - len(misses)
                rep.misses["decode"] += len(misses)
                layer_hits[layer] += len(gids) - len(misses)
                layer_refs[layer] += len(gids)
                c.bump(name, gids)
                c.pin_step({(name, g) for g in gids})
                c.load([(name, g) for g in misses], set(), layer, "decode")
                n_layer_steps += 1
                if prefetch and pr is not None and layer + 1 < L:
                    nxt = rep.names[layer + 1]
                    ids = [int(g) for g in pr.prefetch_candidates()
                           if (nxt, int(g)) not in c.key_to_slot]
                    if ids:
                        before = set(c.key_to_slot)
                        c.load([(nxt, g) for g in ids], set(), layer, "decode", source="prefetch")
                        gone = before - set(c.key_to_slot)
                        if gone:
                            vk = np.array([rep.names.index(k[0]) * E + k[1] for k in gone])
                            pk = (layer + 1) * E + np.array(ids)
                            pf["victims"] += len(gone)
                            pf["victim_higher"] += int((pr.keep_score(vk) > pr.keep_score(pk).min()).sum())
                        pf["issued"] += len(ids)
                        pending |= {(nxt, g) for g in ids}
                c.unpin_step()
        finished.append(rid)
    out = rep.summary()
    out["policy"] = policy
    out["prefetch"] = prefetch
    out["wall_s"] = round(time.time() - t0, 1)
    out["layer_hit_rate"] = (layer_hits / np.maximum(layer_refs, 1)).round(4).tolist()
    if pr is not None:
        out["predictor_us_per_layer"] = round(1e6 * t_pred / max(1, n_layer_steps), 1)
        out["predictor_stats"] = pr.stats
        out["eamc_size_end"] = pr.eamc.size
        out["unpredicted_calls"] = pol.unpredicted_calls  # type: ignore[attr-defined]
        out["policy_calls"] = pol.calls  # type: ignore[attr-defined]
    if prefetch:
        out["prefetch_stats"] = pf
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", type=int, default=24, help="first N validation requests")
    ap.add_argument("--capacity", type=int, default=3072)
    ap.add_argument("--policies", nargs="+", default=["lru", "moe_infinity"])
    ap.add_argument("--prefetch", action="store_true", help="extra: also run moe_infinity with prefetch")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    reqs = [json.loads(x) for x in open(MANIFEST)][: a.requests]
    rids = [r["s9_request_id"] for r in reqs]
    routes = decode_routing(reqs)
    ntok = sum(r.shape[0] for r in routes)
    print(f"{len(reqs)} validation requests, {ntok} decode tokens, capacity {a.capacity}")
    results = []
    runs = [(p, False) for p in a.policies]
    if a.prefetch:
        runs.append(("moe_infinity", True))
    for p, pf in runs:
        res = run(p, routes, rids, a.capacity, pf)
        print(json.dumps({k: res[k] for k in ("policy", "prefetch", "hit_rate", "wall_s")}
                         | ({"prefetch_stats": res["prefetch_stats"]} if pf else {})
                         | ({"predictor_us_per_layer": res["predictor_us_per_layer"]}
                            if "predictor_us_per_layer" in res else {})), flush=True)
        results.append(res)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"requests": rids, "decode_tokens": ntok,
                                 "capacity": a.capacity, "runs": results}, indent=1))


if __name__ == "__main__":
    main()

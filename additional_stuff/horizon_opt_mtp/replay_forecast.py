#!/usr/bin/env python3
"""agents_horizon_opt_MTP PLAN D11: engine-exact offline replay of a live
T-run trace with forecast events, and the D9 counterfactuals.

`EngineReplay` is the live `_GlobalExpertCache` itself, on CPU with one-float
"weights", driven by the same call sequence as `iter_expert_waves` (bump,
pin, demand load, unpin). Victim selection -- including tie order, which is
slot order in the engine -- is therefore the engine's own code, not a
reimplementation.

`replay_log` walks a routing trace (`VLLM_EXPERT_CACHE_TRACE` with
`VLLM_EXPERT_CACHE_TRACE_ROUTING`) in file order. Each `fc_install` /
`fc_rebuild` is applied exactly before the layer-step record it preceded
live (the engine writes it at `iter_expert_waves` entry, before `bump`), and
its logged tick must equal the replay's. Counterfactual modes swap only the
mask contents, keeping every install/rebuild position:

  predicted  the masks the live engine installed (sidecar `m<mask_id>`)
  truth      for the same (source iteration, kept contributors): each
             contributor's real routing at s+1+d from `fc_route` records,
             clipped at request end
  empty      all-zero masks (`horizon_opt` then orders as LRU)

`install_delay` (Phase 5e X1) applies every install/rebuild N layer-steps
after its live position (order kept; T0 unchanged; the previous block stays
in force meanwhile): the hit cost of a forecast that lands mid-iteration,
as with a drafter running beside the next step (PLAN 5e S3).

    python replay_forecast.py TRACE.jsonl --masks TRACE.jsonl.fc_masks \\
        --capacity 3072 --modes predicted truth empty --h-use 7
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vllm.model_executor.offloader import mtp_forecast as mf  # noqa: E402
from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
    EvictionPolicy,
    HorizonOPTEviction,
    _GlobalExpertCache,
    create_eviction,
)


class _Stub(nn.Module):
    def __init__(self, name: str, num_experts: int):
        super().__init__()
        self.layer_name = name
        self.global_num_experts = num_experts
        self.local_num_experts = num_experts
        self.w = nn.Parameter(torch.zeros(1, 1), requires_grad=False)


class EngineReplay:
    def __init__(
        self,
        capacity: int,
        num_layers: int,
        num_experts: int,
        decode_policy: EvictionPolicy,
        prefill_policy: EvictionPolicy | None = None,
        track_victims: bool = False,
    ):
        self.track_victims = track_victims
        self.victims: list[list[tuple[int, int]]] = []
        cache = _GlobalExpertCache(
            param_names=["w"],
            pool_experts=capacity,
            global_num_experts=num_experts,
            device=torch.device("cpu"),
            eviction=decode_policy,
            per_expert_bytes=4,
            eviction_prefill=prefill_policy,
        )
        self.names = [f"layer.{i}" for i in range(num_layers)]
        for i, name in enumerate(self.names):
            cache.register_layer(name, _Stub(name, num_experts), {"w": torch.zeros(num_experts, 1)}, i)
        cache.build_pool()
        self.cache = cache
        self.num_keys = num_layers * num_experts
        self.hits = {"prefill": 0, "decode": 0}
        self.misses = {"prefill": 0, "decode": 0}

    @property
    def tick(self) -> int:
        return self.cache._tick

    def step(self, layer: int, gids: list[int], bucket: str) -> None:
        c = self.cache
        name = self.names[layer]
        misses = [g for g in gids if (name, g) not in c.key_to_slot]
        self.hits[bucket] += len(gids) - len(misses)
        self.misses[bucket] += len(misses)
        c.bump(name, gids)
        c.pin_step({(name, g) for g in gids})
        before = set(c.key_to_slot) if self.track_victims else None
        c.load([(name, g) for g in misses], set(), layer, bucket)
        c.unpin_step()
        if before is not None:
            self.victims.append(sorted(
                (self.names.index(k[0]), k[1]) for k in before - set(c.key_to_slot)))

    def install(self, mask: np.ndarray, t0: int) -> None:
        self.cache.eviction.on_forecast(mask, t0, self.cache._tick)

    def summary(self) -> dict:
        h, m = self.hits, self.misses
        out = {}
        for b in ("decode", "prefill"):
            n = h[b] + m[b]
            out[b] = {"hits": h[b], "misses": m[b], "hit_rate": h[b] / n if n else None}
        tot_h, tot = sum(h.values()), sum(h.values()) + sum(m.values())
        out["hit_rate"] = tot_h / tot if tot else None
        out["evictions_of_forecast"] = self.cache.evictions_of_forecast
        out["ticks"] = self.tick
        return out


def read_trace(path: str) -> Iterable[dict]:
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") in ("step", "fc_publish", "fc_install", "fc_rebuild", "fc_drop",
                                   "fc_supersede", "fc_route"):
                yield rec


def truth_routes(records: Iterable[dict]) -> dict[tuple[str, int], np.ndarray]:
    return {(r["req"], int(r["iter"])): np.asarray(r["top8"], np.int64)
            for r in records if r["type"] == "fc_route"}


def replay_log(
    records: list[dict],
    masks: dict[str, np.ndarray] | None,
    capacity: int,
    num_layers: int | None = None,
    num_experts: int | None = None,
    decode_policy: str = "horizon_opt",
    prefill_policy: str | None = "mru",
    mode: str = "predicted",
    h_use: int | None = None,
    routes: dict[tuple[str, int], np.ndarray] | None = None,
    check_ticks: bool = True,
    replay: EngineReplay | None = None,
    install_delay: int = 0,
) -> dict:
    """Replay `records`; pass `replay` to inspect it afterwards (tests)."""
    num_layers = mf.NUM_LAYERS if num_layers is None else num_layers
    num_experts = mf.NUM_EXPERTS if num_experts is None else num_experts
    er = replay or EngineReplay(capacity, num_layers, num_experts, create_eviction(decode_policy),
                                create_eviction(prefill_policy) if prefill_policy else None)
    publish: dict[int, dict] = {}
    kept: list[list] = []
    t0 = 0
    src = 0
    tick_mismatch = 0
    per_req: dict[str, np.ndarray] = {}

    def block_mask(contribs: list[list], rec: dict) -> np.ndarray:
        if mode == "predicted":
            assert masks is not None
            return masks[f"m{rec['mask_id']}"]
        if mode == "empty":
            return np.zeros(er.num_keys, np.uint16)
        assert routes is not None and h_use is not None
        m = np.zeros(er.num_keys, np.uint16)
        for c in contribs:
            req = c[0]
            key = (req, src)
            if key not in per_req:
                per_req[key] = mf.truth_mask(
                    [routes.get((req, src + 1 + d)) for d in range(h_use)], h_use)
            m |= per_req[key]
        return m

    delayed: deque[dict] = deque()

    def apply(rec: dict) -> None:
        nonlocal kept, t0, src
        typ = rec["type"]
        if typ == "fc_install":
                kept = [list(c) for c in rec["kept"]]
                t0 = rec["t0"]
                src = publish[rec["seq"]]["src_iter"] if rec["seq"] in publish else rec.get("src_iter", 0)
        else:
            gone = {tuple(c) for c in rec["removed"]}
            kept = [c for c in kept if tuple(c) not in gone]
        er.install(block_mask(kept, rec), t0)

    for rec in records:
        typ = rec["type"]
        if typ == "step":
            while delayed and delayed[0]["tick"] + install_delay <= er.tick:
                apply(delayed.popleft())
            er.step(rec["layer_idx"], rec["needed"], rec["bucket"])
        elif typ == "fc_publish":
            publish[rec["seq"]] = rec
        elif typ in ("fc_install", "fc_rebuild"):
            if rec["tick"] != er.tick:
                tick_mismatch += 1
                if check_ticks:
                    raise AssertionError(f"{typ} seq {rec['seq']} at live tick {rec['tick']}, replay {er.tick}")
            if install_delay:
                delayed.append(rec)
            else:
                apply(rec)
    out = er.summary()
    out.update(mode=mode, tick_mismatch=tick_mismatch, decode_policy=decode_policy,
               prefill_policy=prefill_policy, capacity=capacity, install_delay=install_delay)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--masks", default="", help="MaskSidecar path (default: <trace>.fc_masks)")
    ap.add_argument("--capacity", type=int, required=True)
    ap.add_argument("--decode-policy", default="horizon_opt")
    ap.add_argument("--prefill-policy", default="mru")
    ap.add_argument("--modes", nargs="+", default=["predicted", "truth", "empty"])
    ap.add_argument("--h-use", type=int, default=None)
    ap.add_argument("--install-delay-layers", type=int, nargs="+", default=[0],
                    help="Phase 5e X1: apply installs N layer-steps late (one replay per N)")
    ap.add_argument("--out", default="")
    ap.add_argument("--num-layers", type=int, default=40, help="MoE layers (Gemma-4-26B-A4B: 30)")
    ap.add_argument("--num-experts", type=int, default=256, help="experts per layer (Gemma: 128)")
    a = ap.parse_args()
    mf.configure_shapes(a.num_layers, a.num_experts)
    records = list(read_trace(a.trace))
    masks = mf.load_mask_sidecar(a.masks or f"{a.trace}.fc_masks")
    routes = truth_routes(records)
    res = [replay_log(records, masks, a.capacity, decode_policy=a.decode_policy,
                      prefill_policy=a.prefill_policy, mode=m, h_use=a.h_use, routes=routes,
                      install_delay=n)
           for m in a.modes for n in (a.install_delay_layers if m != "empty" else [0])]
    txt = json.dumps(res, indent=2)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()

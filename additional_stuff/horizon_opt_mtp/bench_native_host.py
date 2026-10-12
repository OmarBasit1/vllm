"""Host cost per decode layer-step, Python vs native expert-cache core
(VLLM_EC_NATIVE), on a T run's real demand and forecast sequence (`step`
records with `needed`, `fc_install` masks from the sidecar). Tiny experts, so
copies are ~free and the time is the cache's host bookkeeping. A fixed
prefetch budget per decode layer-step stands in for the timed budget.
`--check` runs the native core in VLLM_EC_NATIVE_CHECK mode (any
`native_check_*` key besides `native_check_calls` is a difference).

    python bench_native_host.py CELL/trace.jsonl --cap 1152 --policy lru|hopt \
        [--num-layers 30 --num-experts 128] [--budget 4] [--check]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

from pathlib import Path

W = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, W)
sys.path.insert(0, f"{W}/tests/model_executor/offloader")

import json  # noqa: E402

import test_expert_cache as T  # noqa: E402
from vllm.model_executor.offloader import mtp_forecast as mf  # noqa: E402
from vllm.model_executor.offloader.expert_cache import HorizonOPTEviction, LRUEviction  # noqa: E402

L, E = 30, 128  # set from --num-layers / --num-experts


def read(trace):
    ev = []
    with open(trace) as f:
        for line in f:
            r = json.loads(line)
            t = r.get("type")
            if t == "step" and "needed" in r:
                ev.append(("s", r["layer_idx"], r["needed"], r["bucket"]))
            elif t in ("fc_install", "fc_rebuild"):
                ev.append(("f", r.get("layer_idx"), r["mask_id"], None))
    return ev


def run(ev, masks, cap, policy, native, check, budget):
    knobs = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1",
             "VLLM_EC_FOREACH_COPY": "0", "VLLM_EC_FC_PREFETCH": "1" if policy == "hopt" else "0",
             "VLLM_EC_NATIVE": "1" if native else "0", "VLLM_EC_NATIVE_CHECK": "1" if check else "0"}
    os.environ.update(knobs)
    off, cache, mods = T._wire(num_layers=L, E=E, pool_experts=cap, waves=1,
                               eviction=LRUEviction() if policy == "lru" else HorizonOPTEviction())
    off._detailed_stats = False
    cache.eviction_prefill = LRUEviction()
    off._resolve_fast_paths()
    assert (off._native is not None) == native
    if policy == "hopt":
        fcp = off._fcp
        fcp.budget = lambda idx: budget
        fcp.on_inflight = lambda inflight, has_misses: True
        fcp.allow_next = lambda capacity: True
    dev = T.DEVICE
    t_dec = 0.0
    n_dec = 0
    t0 = cache._tick
    for kind, layer, x, bucket in ev:
        if kind == "f":
            if policy == "hopt":
                cache.eviction.on_forecast(masks[f"m{x}"], t0, cache._tick)
            continue
        if layer == 0:
            t0 = cache._tick
        off._runner_has_prefill = bucket == "prefill"
        topk = torch.tensor([x], dtype=torch.int64, device=dev)
        if bucket == "decode":
            torch.cuda.synchronize()
            a = time.perf_counter()
        for _ in off.iter_expert_waves(mods[layer], topk):
            pass
        if bucket == "decode":
            torch.cuda.synchronize()
            t_dec += time.perf_counter() - a
            n_dec += 1
    d = dict(off.bucket_stats).get("decode", {})
    out = {"policy": policy, "cap": cap, "native": native, "decode_layer_steps": n_dec,
           "us_per_layer_step": 1e6 * t_dec / n_dec, "decode": d}
    if off._fcp is not None:
        out["fc"] = {k: v for k, v in off._fcp.stats.items()
                     if k in ("issued", "used", "candidates") or k.startswith("native_check")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--cap", type=int, default=1152)
    ap.add_argument("--policy", default="lru")
    ap.add_argument("--budget", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--max-events", type=int, default=0)
    ap.add_argument("--num-layers", type=int, default=30)
    ap.add_argument("--num-experts", type=int, default=128)
    a = ap.parse_args()
    global L, E
    L, E = a.num_layers, a.num_experts
    mf.configure_shapes(L, E)
    ev = read(a.trace)
    if a.max_events:
        ev = ev[: a.max_events]
    masks = mf.load_mask_sidecar(f"{a.trace}.fc_masks") if a.policy == "hopt" else None
    if a.check:
        print(json.dumps(run(ev, masks, a.cap, a.policy, True, True, a.budget)), flush=True)
        return
    for native in (False, True):
        print(json.dumps(run(ev, masks, a.cap, a.policy, native, False, a.budget)), flush=True)


if __name__ == "__main__":
    main()

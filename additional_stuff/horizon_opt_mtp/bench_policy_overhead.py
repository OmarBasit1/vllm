#!/usr/bin/env python3
"""Host overhead of the forecast policies per engine iteration (PLAN Gate 3e
diagnosis): the engine cache on CPU, 3072 slots over 40x256 experts, top-8
routing at a ~0.8 hit rate, one 7-depth block installed per iteration."""
import sys, time, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import replay_forecast as rf
from vllm.model_executor.offloader.expert_cache import create_eviction
L, E, CAP = 40, 256, 3072
rng = np.random.default_rng(0)
# skewed routing so the hit rate is realistic (~0.8)
pop = np.stack([rng.dirichlet(np.full(E, 0.25)) for _ in range(L)])
def top8(l): return sorted(rng.choice(E, 8, replace=False, p=pop[l]).tolist())
iters = 400
trace = [[top8(l) for l in range(L)] for _ in range(iters)]
def mask():
    m = np.zeros(L * E, np.uint16)
    for d in range(7):
        for l in range(L):
            m[l * E + rng.choice(E, 8, replace=False, p=pop[l])] |= 1 << d
    return m
masks = [mask() for _ in range(iters)]
for name in ("lru", "horizon_opt", "shadow(lru,horizon_opt)"):
    er = rf.EngineReplay(CAP, L, E, create_eviction(name))
    fc = hasattr(er.cache.eviction, "on_forecast")
    for t in range(100):  # warm the pool
        for l in range(L): er.step(l, trace[t][l], "decode")
    t0 = time.perf_counter(); t_inst = 0.0
    for t in range(100, iters):
        if fc:
            a = time.perf_counter(); er.install(masks[t], er.tick); t_inst += time.perf_counter() - a
        for l in range(L): er.step(l, trace[t][l], "decode")
    dt = time.perf_counter() - t0
    n = iters - 100
    h = er.hits["decode"]; m_ = er.misses["decode"]
    print(f"{name:26s} {1e3*dt/n:7.3f} ms/iteration (install {1e3*t_inst/n:.3f} ms)  hit_rate={h/(h+m_):.3f}")

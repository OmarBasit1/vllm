# SPDX-License-Identifier: Apache-2.0
"""Paper FineMoE (`FineMoEEviction` + a FineMoERuntime-shaped runtime) on the
native cache core (agents/paper_sigmetrics/agents_fair_finemoe_moe-infinty
PLAN 4.4): p * freq victims with key-id ties, freq upkeep, the prefetch with
its shield tier, at step start and at layer boundaries without a miss.

    python -m pytest additional_stuff/fair_baselines/test_fm_native.py -q
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "tests" / "model_executor" / "offloader"))

import test_expert_cache as tec  # noqa: E402

from vllm.model_executor.offloader import finemoe as fm  # noqa: E402
from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
    FineMoEEviction,
)

L, E, POOL, D = 4, 16, 20, 2
_FM_STAT_KEYS = ("prefetch_issued", "prefetch_used", "prefetch_layer_steps",
                 "prefetch_truncated", "begin0_budget_sum")
_CSTAT_KEYS = ("evictions", "loads_with_eviction", "free_slots_at_load_sum",
               "free_slots_at_load_count")


class _Runtime:
    """The parts of `FineMoERuntime` the offloader uses, fed fixed predictions:
    `predict(layer, row, kids)` = a search result for `layer` (eviction `p` row,
    prefetch set in priority order)."""

    def __init__(self) -> None:
        self.stats: dict[str, float] = defaultdict(float)
        self.shield: set = set()
        self.policy = None
        self.clear_native_shield = None
        self.searching = False
        self.queue = self
        self._pending: list[int] = []

    def begin_step(self, prompt: bool) -> None:
        self.shield.clear()
        if self.clear_native_shield is not None:
            self.clear_native_shield()
        self._pending = []
        if prompt:
            self.policy.reset_p(1.0 / E)
        self.searching = not prompt

    def predict(self, layer: int, row: np.ndarray, gids: np.ndarray) -> None:
        self.policy.set_layer_p(layer, row)
        self._pending += [layer * E + int(g) for g in gids]

    def top(self, cur_idx: int, resident: np.ndarray, budget: int) -> np.ndarray:
        out = [k for k in self._pending if k // E > cur_idx and not resident[k]]
        return np.asarray(out[:budget], np.int64)

    def discard(self, kid: np.ndarray) -> None:
        gone = set(kid.tolist())
        self._pending = [k for k in self._pending if k not in gone]

    def summary(self) -> dict:
        return dict(self.stats)


class _QueueRuntime(_Runtime):
    """`_Runtime` with FineMoE's real `PrefetchQueue` (priority `p / (l -
    l_now)`, ties to the lower key): what Phase 4e's core-side queue reads."""

    def __init__(self) -> None:
        super().__init__()
        self.queue = fm.PrefetchQueue(L, E)

    def begin_step(self, prompt: bool) -> None:
        super().begin_step(prompt)
        self.queue.reset()

    def predict(self, layer: int, row: np.ndarray, gids: np.ndarray) -> None:
        self.policy.set_layer_p(layer, row)
        mask = np.zeros(E, bool)
        mask[gids] = True
        self.queue.add_row(layer, row, mask)


def _steps(n: int, seed: int):
    """Top-4 routing, a 5-token prompt step every 10th (Python path); decode
    tokens mostly reuse a drifting per-layer hot set, so some layer-steps have
    no miss and the prefetch runs. Per decode step and layer a prediction."""
    g = np.random.default_rng(seed)
    hot = [list(g.choice(E, 5, replace=False)) for _ in range(L)]
    steps, preds = [], []
    for i in range(n):
        step, pred = [], []
        for layer in range(L):
            if i % 10 == 0:
                step.append(torch.as_tensor(g.integers(0, E, (5, 4))))
            else:
                if g.random() < 0.15:
                    hot[layer][int(g.integers(5))] = int(g.integers(E))
                pool = hot[layer] if g.random() < 0.8 else list(range(E))
                step.append(torch.as_tensor(
                    g.choice(pool, (1, 4), replace=len(set(pool)) < 4)))
            row = g.dirichlet(np.ones(E))
            pred.append((row, np.argsort(-row)[: int(g.integers(3, 7))]))
        steps.append(step)
        preds.append(pred)
    return steps, preds


def _run(monkeypatch, native: bool, steps, preds, budget: int = 3, check: bool = False,
         queue: str = ""):
    for k in ("VLLM_EC_FOREACH_COPY", "VLLM_EC_FC_PREFETCH"):
        monkeypatch.setenv(k, "")
    for k, v in (("VLLM_EC_LEAN", "1"), ("VLLM_EC_ROUTE_PINNED", "1"),
                 ("VLLM_EC_STATIC_MAP", "1"), ("VLLM_FINEMOE_STORE", "unused"),
                 ("VLLM_EC_NATIVE", "1" if native else "0"),
                 ("VLLM_EC_NATIVE_CHECK", "1" if check else "0"),
                 ("VLLM_FINEMOE_QUEUE_NATIVE", "1" if queue == "native" else "0")):
        monkeypatch.setenv(k, v)
    off, cache, mods = tec._wire(num_layers=L, E=E, pool_experts=POOL, waves=1,
                                 eviction=FineMoEEviction(tiebreak_key_id=True))
    off._detailed_stats = False
    cache.eviction_prefill = None  # the baseline's own policy on prompt steps
    off._resolve_fast_paths()
    rt = _QueueRuntime() if queue else _Runtime()
    off.attach_finemoe(rt)
    assert off._fm_queue_native == (queue == "native" and native)
    fcp = off._fcp
    fcp.budget = lambda idx: budget
    fcp.on_inflight = lambda inflight, has_misses: not has_misses
    fcp.ms_per_expert = 1.0
    maps, residency = [], []
    for step, pred in zip(steps, preds):
        prompt = step[0].shape[0] > 1
        rt.begin_step(prompt)
        if not prompt:
            for layer in range(D):  # the semantic search: layers 0..d-1
                rt.predict(layer, *pred[layer])
            torch.cuda.synchronize()  # no batch in flight: both paths issue
            off._fm_w0 = budget + 0.5  # step-start window = `budget` copies (untimed)
            off.finemoe_begin_prefetch()
        for layer_idx, (m, topk) in enumerate(zip(mods, step)):
            if not prompt and layer_idx + D < L:  # the trajectory search: layer l + d
                rt.predict(layer_idx + D, *pred[layer_idx + D])
            for _ in off.iter_expert_waves(m, topk.to(tec.DEVICE)):
                emap = m._expert_map.cpu()
                maps.append(emap.tolist())
                tec._assert_resident_and_correct(
                    m, cache, layer_idx, [g for g in range(E) if emap[g] >= 0])
            residency.append(list(cache.slot_to_key))
    torch.cuda.synchronize()
    cst = cache.btype_cache_stats["unclassified"]
    return {
        "maps": maps, "residency": residency,
        "counters": (off.hot_hits, off.cold_streamed, dict(off.bucket_stats),
                     dict(cache.evictions_by_bucket), cache._tick, cache.fc_prefetch_wasted),
        "last_used": dict(cache.last_used.items()),
        "freq": (dict(cache.freq.items()), cache._max_freq),
        "fm": {k: rt.stats[k] for k in _FM_STAT_KEYS},
        "cstats": {k: getattr(cst, k) for k in _CSTAT_KEYS},
        "native": off._native is not None,
        "check": {k: v for k, v in fcp.stats.items() if k.startswith("native_check")},
        "cache": cache,
    }


@tec.requires_cuda
def test_native_core_matches_python_path_paper_finemoe(monkeypatch):
    """Decode layer-steps and the step-start prefetch through the native core
    give the same hits, victims, prefetches, slots, maps, weights, freq and
    counters as the Python path, ties included; check mode finds no difference."""
    steps, preds = _steps(60, seed=21)
    base = _run(monkeypatch, False, steps, preds)
    nat = _run(monkeypatch, True, steps, preds, check=True)
    assert nat["native"] and not base["native"]
    assert base["fm"]["prefetch_issued"] > 0 and base["fm"]["prefetch_used"] > 0
    assert base["fm"]["begin0_budget_sum"] > 0
    assert sum(base["counters"][3].values()) > 0 and base["cstats"]["loads_with_eviction"] > 0
    chk = nat["check"]
    assert chk["native_check_calls"] > 0
    assert not any(v for k, v in chk.items() if not k.endswith("calls")), chk
    # the step-start budget comes from measured copy times: issued counts must agree
    for run in (base, nat):
        run["fm"].pop("begin0_budget_sum")
    for key in ("maps", "residency", "counters", "last_used", "freq", "fm", "cstats"):
        assert nat[key] == base[key], key


@tec.requires_cuda
def test_native_core_paper_finemoe_state_consistent(monkeypatch):
    """After a native run the containers the core writes through are
    consistent, no slot stays pinned, the shield empties at a step start."""
    steps, preds = _steps(40, seed=31)
    run = _run(monkeypatch, True, steps, preds, budget=5)
    c = run["cache"]
    assert run["fm"]["prefetch_issued"] > 0
    assert all(c.key_to_slot[k] == s for s, k in enumerate(c.slot_to_key) if k is not None)
    c._assert_masks_consistent()
    assert c._free_slots_set == set(range(c.pool_experts)) - c._occupied_slots
    for s in c._occupied_slots:
        key = c.slot_to_key[s]
        assert c._slot_freq[s] == c.freq.get(key, 0)
        assert c._slot_last_used[s] == c.last_used.get(key, 0)
    assert not c._pinned_mask.any()
    assert c._max_freq == max(c.freq.values())
    c._native.clear_shield()
    assert not len(c._native.shield_kids())


@tec.requires_cuda
@pytest.mark.parametrize("seed", [21, 22])
def test_native_queue_matches_python_queue(monkeypatch, seed):
    """Phase 4e: the core's `fm_queue_prefetch` (queue.top + discard +
    prefetch in one call) gives the same decisions as `queue.top` in Python,
    on the native path and against the Python path; check mode compares the
    picked keys every call."""
    steps, preds = _steps(60, seed=seed)
    base = _run(monkeypatch, False, steps, preds, queue="python")
    natq = _run(monkeypatch, True, steps, preds, queue="python")
    nat = _run(monkeypatch, True, steps, preds, check=True, queue="native")
    assert base["fm"]["prefetch_issued"] > 0 and base["fm"]["prefetch_used"] > 0
    chk = nat["check"]
    assert chk["native_check_queue_calls"] > 0, chk
    assert not any(v for k, v in chk.items() if not k.endswith("calls")), chk
    for run in (base, natq, nat):
        run["fm"].pop("begin0_budget_sum")
    for key in ("maps", "residency", "counters", "last_used", "freq", "fm", "cstats"):
        assert nat[key] == base[key], key
        assert natq[key] == base[key], key


def test_fast_apply_matches_numpy_apply():
    """Phase 4e (`VLLM_FINEMOE_FAST=1`): `FineMoERuntime._apply` through
    `_nb_apply` writes the same policy p, queue p / pending and mask, and the
    same stats, as the numpy version."""
    from vllm.model_executor.offloader.finemoe_runtime import FineMoERuntime

    Lr, J = 6, 32
    outs = []
    for fast in (False, True):
        rt = FineMoERuntime.__new__(FineMoERuntime)
        rt.J, rt._fast, rt._nop = J, fast, np.zeros(0)
        rt._mask = np.zeros(J, bool)
        rt.queue = fm.PrefetchQueue(Lr, J)
        rt.policy = FineMoEEviction()
        rt.policy.bind_num_experts(J)
        rt.policy.bind_num_layers(Lr)
        rt.stats = defaultdict(float)
        g = np.random.default_rng(4)
        rt._hp = np.zeros((Lr, 2 * J + 1), np.float32)
        for it in range(60):
            t = it % Lr
            rt._hp[t, :J] = g.random(J)
            rt._hp[t, J:2 * J] = g.random(J) < 0.2
            rt._hp[t, 2 * J] = g.random()
            if t == 0:
                rt.queue.reset()
            rt._apply(t)
        outs.append((rt.policy.p.tobytes(), rt.queue._p.tobytes(),
                     rt.queue._pending.tobytes(), rt._mask.tobytes(), dict(rt.stats)))
    assert outs[0] == outs[1]

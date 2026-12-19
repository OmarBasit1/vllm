# SPDX-License-Identifier: Apache-2.0
"""Paper MoE-Infinity (`MoEInfinityEviction`) on the native cache core
(agents/paper_sigmetrics/agents_fair_finemoe_moe-infinty PLAN 4.4).

    python -m pytest additional_stuff/fair_baselines/test_mi_native.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "tests" / "model_executor" / "offloader"))

import test_expert_cache as tec  # noqa: E402

from vllm.model_executor.offloader import moe_infinity as mi  # noqa: E402
from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
    LRUEviction,
    MoEInfinityEviction,
    MRUEviction,
)

L, E, POOL = 4, 16, 20
KNOBS = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1"}


def _run(monkeypatch, knobs, steps, entries, prefetch=True, eager=False):
    for k in ("VLLM_EC_LEAN", "VLLM_EC_ROUTE_PINNED", "VLLM_EC_STATIC_MAP",
              "VLLM_EC_FOREACH_COPY", "VLLM_EC_FC_PREFETCH", "VLLM_EC_NATIVE",
              "VLLM_EC_NATIVE_CHECK"):
        monkeypatch.setenv(k, knobs.get(k, "0"))
    off, cache, mods = tec._wire(num_layers=L, E=E, pool_experts=POOL, waves=1,
                                 eviction=MoEInfinityEviction())
    pred = mi.MoEInfinityPredictor(mi.EAMC.from_counts(entries))
    cache.eviction.attach(pred)
    off._mi = pred
    off._mi_prefetch = prefetch
    off._mi_eager = eager
    off._detailed_stats = False
    cache.eviction_prefill = MRUEviction()
    off._resolve_fast_paths()
    maps, residency = [], []
    for i, step in enumerate(steps):
        n = step[0].shape[0]
        off.mi_begin_step([(f"r{i // 7}", n, n == 1)], [f"r{i // 7 - 1}"] if i % 7 == 0 else [])
        for layer_idx, (m, topk) in enumerate(zip(mods, step)):
            for _ in off.iter_expert_waves(m, topk.to(tec.DEVICE)):
                emap = m._expert_map.cpu()
                maps.append(emap.tolist())
                tec._assert_resident_and_correct(
                    m, cache, layer_idx, [g for g in range(E) if emap[g] >= 0])
            residency.append(list(cache.slot_to_key))
    pol = cache.eviction
    return {
        "maps": maps, "residency": residency,
        "counters": (off.hot_hits, off.cold_streamed, dict(off.bucket_stats),
                     dict(cache.evictions_by_bucket), off._pass_count, cache._tick,
                     off.prefetch_loaded),
        "last_used": dict(cache.last_used.items()),
        "mi": {k: off._mi_stats[k] for k in ("pf_issued", "pf_used", "layer_steps", "desync")},
        "policy": (pol.calls, pol.unpredicted_calls),
        "unused": (sorted(cache.fc_prefetch_unused), cache.fc_prefetch_wasted),
        "native": off._native is not None,
        "check": dict(cache.alg1_check_stats),
        "eamc": pred.eamc.counts.copy(),
        "cache": cache,
    }


def _entries(seed, n=6):
    """Dense random count tables: continuous values, so no Algorithm 1 ties."""
    return np.random.default_rng(seed).uniform(0.5, 4.0, size=(n, L, E)).astype(np.float32)


@tec.requires_cuda
@pytest.mark.parametrize("prefetch", [True, False])
@pytest.mark.parametrize("eager", [False, True])
def test_native_core_matches_python_path_paper_mi(monkeypatch, prefetch, eager):
    """Decode layer-steps through the native core give the same hits, victims,
    next-layer prefetches, maps, weights, counters and policy calls as the
    Python path when no scores tie; check mode finds no difference. With
    `eager` the native side runs Phase 4e's fused layer step and on-the-fly
    scores (`set_peam`) against the lazy Python path."""
    steps = tec._tie_free_steps(L, E, 70, seed=3)
    ent = _entries(5)
    base = _run(monkeypatch, KNOBS, steps, ent, prefetch)
    nat = _run(monkeypatch, {**KNOBS, "VLLM_EC_NATIVE": "1", "VLLM_EC_NATIVE_CHECK": "1"},
               steps, ent, prefetch, eager)
    assert nat["native"] and not base["native"]
    assert sum(base["counters"][3].values()) > 0  # evicts
    assert base["policy"][0] > base["policy"][1]  # Algorithm 1 decided evictions
    if prefetch:
        assert base["mi"]["pf_issued"] > 0 and base["mi"]["pf_used"] > 0
    else:
        assert base["mi"]["pf_issued"] == 0
    for key in ("maps", "residency", "counters", "last_used", "mi", "policy", "unused"):
        assert nat[key] == base[key], key
    np.testing.assert_array_equal(nat["eamc"], base["eamc"])
    chk = nat["check"]
    assert chk["mi_native_check_calls"] > 0
    assert not chk.get("mi_native_score_diff") and not chk.get("mi_native_cand_diff"), chk


@tec.requires_cuda
@pytest.mark.parametrize("eager", [False, True])
def test_native_core_state_consistent_under_ties_paper_mi(monkeypatch, eager):
    """Top-4 routing with prompt-sized steps (ties broken by slot natively):
    weights behind every published map and mutually consistent containers."""
    g = torch.Generator().manual_seed(9)
    steps = [[torch.randint(0, E, (5 if i % 7 == 0 else 1, 4), generator=g)
              for _ in range(L)] for i in range(42)]
    run = _run(monkeypatch, {**KNOBS, "VLLM_EC_NATIVE": "1", "VLLM_EC_NATIVE_CHECK": "1"},
               steps, _entries(7), eager=eager)
    c = run["cache"]
    assert run["native"] and run["counters"][1] > 0 and run["mi"]["pf_issued"] > 0
    assert all(c.key_to_slot[k] == s for s, k in enumerate(c.slot_to_key) if k is not None)
    assert len(c.key_to_slot) == sum(k is not None for k in c.slot_to_key)
    c._assert_masks_consistent()
    assert c._free_slots_set == set(range(c.pool_experts)) - c._occupied_slots
    for s in c._occupied_slots:
        layer, gid = c.slot_to_key[s]
        assert c._slot_key_id[s] == c._layer_idx_of[layer] * E + gid
        assert c._slot_last_used[s] == c.last_used.get((layer, gid), 0)
    assert not c._pinned_mask.any()
    assert set(run["unused"][0]) <= set(c.key_to_slot)
    assert not run["check"].get("mi_native_score_diff"), run["check"]
    assert not run["check"].get("mi_native_cand_diff"), run["check"]


def test_predicts_on_prompt_steps_only_when_asked():
    """PLAN 4.3: with `predict_prefill` a prompt step is matched and yields
    Algorithm 1 scores and next-layer candidates; without it, it only traces."""
    topk = np.array([[0, 1], [2, 3], [0, 3]])
    for flag in (False, True):
        pred = mi.MoEInfinityPredictor(mi.EAMC.from_counts(_entries(3)))
        pred.predict_prefill = flag
        pred.begin_step([("p", 3, False)])
        pred.observe_layer(0, topk)
        assert pred.has_prediction == flag
        assert (len(pred.prefetch_candidates()) > 0) == flag
        assert (pred.ptable() is not None) == flag
        assert pred.reqs["p"].prefill[0].sum() == 6


def _run_no_predictor(monkeypatch, knobs, steps, eviction):
    for k in ("VLLM_EC_LEAN", "VLLM_EC_ROUTE_PINNED", "VLLM_EC_STATIC_MAP",
              "VLLM_EC_FOREACH_COPY", "VLLM_EC_FC_PREFETCH", "VLLM_EC_NATIVE",
              "VLLM_EC_NATIVE_CHECK"):
        monkeypatch.setenv(k, knobs.get(k, "0"))
    off, cache, mods = tec._wire(num_layers=L, E=E, pool_experts=POOL, waves=1,
                                 eviction=eviction)
    off._detailed_stats = False
    cache.eviction_prefill = MRUEviction()
    off._resolve_fast_paths()
    maps, residency = [], []
    for step in steps:
        for m, topk in zip(mods, step):
            for _ in off.iter_expert_waves(m, topk.to(tec.DEVICE)):
                maps.append(m._expert_map.cpu().tolist())
            residency.append(list(cache.slot_to_key))
    return {"maps": maps, "residency": residency,
            "counters": (off.hot_hits, off.cold_streamed, dict(cache.evictions_by_bucket),
                         off.prefetch_loaded),
            "native": off._native is not None}


@tec.requires_cuda
@pytest.mark.parametrize("native", [False, True])
def test_predictor_off_is_lru(monkeypatch, native):
    """Gate 4c (`VLLM_MOE_INFINITY_OFF=1`: no predictor attached): the
    MoE-Infinity policy makes exactly least-recently-used decisions and
    prefetches nothing, on the Python path and on the native core."""
    steps = tec._tie_free_steps(L, E, 60, seed=11)
    knobs = {**KNOBS, "VLLM_EC_NATIVE": "1" if native else "0"}
    lru = _run_no_predictor(monkeypatch, knobs, steps, LRUEviction())
    off = _run_no_predictor(monkeypatch, knobs, steps, MoEInfinityEviction())
    assert off["native"] == native and lru["native"] == native
    assert sum(off["counters"][2].values()) > 0  # evicts
    assert off["counters"][3] == 0
    for key in ("maps", "residency", "counters"):
        assert off[key] == lru[key], key


@pytest.mark.parametrize("R", [1, 3])
def test_eager_layer_step_matches_lazy(R):
    """Phase 4e: `observe_layer_eager` leaves the state `observe_layer` +
    lazy finalize builds -- prediction flag, row sums, Algorithm 1 table and
    keep-scores bit for bit, prefetch ids in order -- also with tied entries
    (two identical tables) and with EAMC inserts between steps."""
    ent = _entries(11, n=8)
    ent[3] = ent[1]
    outs = []
    for eager in (False, True):
        pred = mi.MoEInfinityPredictor(mi.EAMC.from_counts(ent, capacity=9))
        g = np.random.default_rng(R)
        out = []
        for s in range(12):
            fin = [f"q{s - 1}-{j}" for j in range(R)] if s else []
            pred.begin_step([(f"q{s}-{j}", 1, True) for j in range(R)], fin)
            for layer in range(L):
                if s % 4 == 1:  # route like entry 1 (= 3): tied best matches
                    top = np.argsort(-ent[1, layer], kind="stable")[:3]
                    topk = np.stack([top] * R)
                else:
                    topk = np.stack([g.choice(E, 3, replace=False) for _ in range(R)])
                (pred.observe_layer_eager if eager else pred.observe_layer)(layer, topk)
                p = pred.ptable()
                out.append((pred.has_prediction, pred.prefetch_candidates().tolist(),
                            None if p is None else p.tobytes(), pred.row_sum.tobytes(),
                            pred.keep_score(np.arange(L * E)).tobytes()))
        outs.append((out, pred.stats["tied_matches"], pred.eamc.counts.copy()))
    assert outs[0][0] == outs[1][0]
    assert outs[0][1] == outs[1][1] > 0
    np.testing.assert_array_equal(outs[0][2], outs[1][2])

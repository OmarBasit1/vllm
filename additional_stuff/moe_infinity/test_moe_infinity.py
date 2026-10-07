# SPDX-License-Identifier: Apache-2.0
"""MoE-Infinity PLAN Phase 2 unit tests (paper arXiv:2401.14361 v3).

  Figure 5   PredictEAM: match on layers 0..l, sum + row-normalize, proximity
  Figure 6c  Algorithm 1 + next-layer prefetch on the engine's own cache
  Figure 10  EAMC replacement: distances 0.8 / 0.5 / 0.1, P3 replaced
  incremental cosine == brute force; Algorithm 1 by hand; LRU tie-break

    python -m pytest additional_stuff/moe_infinity/test_moe_infinity.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "horizon_opt_mtp"))

from vllm.model_executor.offloader import moe_infinity as mi  # noqa: E402
from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
    MoEInfinityEviction,
    _GlobalExpertCache,
    create_eviction,
)


def _eamc(entries, capacity=None):
    entries = np.asarray(entries, np.float32)
    e = mi.EAMC(capacity or len(entries), entries.shape[1], entries.shape[2])
    for x in entries:
        e.insert(x)
    return e


def test_fig10_replacement():
    p1 = [[2, 0], [2, 0], [2, 0]]
    p2 = [[0, 1], [1, 0], [0, 1]]
    p3 = [[1, 1], [0, 2], [1, 1]]
    p4 = [[1, 1], [0, 2], [0, 2]]
    e = _eamc([p1, p2, p3])
    dist = 1 - e.whole_cosine(np.asarray(p4, np.float32))
    assert np.round(dist, 1).tolist() == [0.8, 0.5, 0.1]
    assert e.insert(np.asarray(p4, np.float32)) == 2
    assert e.counts[2].tolist() == p4 and e.replacements == 1


def test_fig5_peam():
    m1 = [[0, 2], [2, 0], [2, 0], [0, 2]]
    m2 = [[0, 3], [3, 0], [0, 3], [1, 2]]
    decoy = [[1, 1], [1, 0], [0, 2], [2, 0]]
    pr = mi.MoEInfinityPredictor(_eamc([m1, decoy, m2]))
    pr.begin_step([("r", 1, True)])
    pr.observe_layer(0, np.array([[1]]))     # E[1,2]
    pr.observe_layer(1, np.array([[0]]))     # E[2,1]
    assert pr.has_prediction  # finalizes the lazy match
    assert pr.reqs["r"].match.tolist() == [0, 2]
    want = [[0, 1], [1, 0], [0.3, 0.45], [0.1, 0.4]]
    np.testing.assert_allclose(pr.peam.reshape(4, 2), want, atol=1e-7)


@pytest.mark.parametrize("rows", [(1, 1), (2, 1)])  # vectorized / general path
def test_incremental_cosine_matches_brute_force(rows):
    rng = np.random.default_rng(0)
    L, E, C, k = 6, 16, 60, 3
    counts = rng.poisson(0.6, (C, L, E)).astype(np.float32)
    counts[:, :, 0] += 1  # no all-zero rows
    counts[7] = counts[3] * 2  # same direction as entry 3: an exact tie candidate
    pr = mi.MoEInfinityPredictor(_eamc(counts))
    layout = [("a", rows[0], True), ("b", rows[1], True)]
    pr.begin_step(layout)
    routes = {r: [] for r, _, _ in layout}
    for layer in range(L):
        per_req = [np.stack([rng.choice(E, k, replace=False) for _ in range(n)])
                   for _, n, _ in layout]
        pr.observe_layer(layer, np.concatenate(per_req))
        assert pr.has_prediction
        want_peam = np.zeros((L, E))
        f = mi.layer_proximity(layer, L)
        for (rid, _, _), row in zip(layout, per_req):
            routes[rid].append(row)
            q = np.zeros((L, E))
            for i, r in enumerate(routes[rid]):
                np.add.at(q[i], r.reshape(-1), 1)
            qn = mi.row_normalize(q).astype(np.float64)
            en = mi.row_normalize(counts).astype(np.float64)
            en[:, layer + 1:] = 0
            cos = (en.reshape(C, -1) @ qn.ravel()) / (
                np.linalg.norm(en.reshape(C, -1), axis=1) * np.linalg.norm(qn))
            np.testing.assert_allclose(pr.reqs[rid].cos, cos, rtol=1e-6, atol=1e-9)
            best = np.flatnonzero(np.isclose(cos, cos.max(), rtol=1e-9, atol=0))
            assert pr.reqs[rid].match.tolist() == best.tolist()
            want_peam += mi.row_normalize(counts[best].sum(0)) * f[:, None]
        np.testing.assert_allclose(pr.peam.reshape(L, E), want_peam, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(pr.row_sum, want_peam.sum(1), rtol=1e-9)
        keys = np.arange(L * E)
        np.testing.assert_allclose(
            pr.keep_score(keys),
            mi.alg1_keep_score(want_peam.ravel(), want_peam.sum(1), keys, E), rtol=1e-9)


def test_exact_tie_aggregates():
    base = np.array([[1, 3], [2, 2], [4, 0]], np.float32)
    other = np.array([[1, 3], [2, 2], [0, 4]], np.float32)
    pr = mi.MoEInfinityPredictor(_eamc([base, base * 2, other, [[3, 1], [1, 1], [1, 1]]]))
    pr.begin_step([("r", 1, True)])
    pr.observe_layer(0, np.array([[1]]))
    pr.observe_layer(1, np.array([[0]]))
    assert pr.has_prediction
    assert pr.reqs["r"].match.tolist() == [0, 1, 2]
    agg = mi.row_normalize(base * 3 + other)  # rows <= 1 unscaled; row 2 x (1 - 1/3)
    np.testing.assert_allclose(pr.peam.reshape(3, 2), agg * [[1], [1], [2 / 3]], atol=1e-7)


def test_alg1_by_hand():
    E, L = 2, 4
    peam = np.array([[0.2, 0.8], [0.0, 1.0], [0.3, 0.45], [0.1, 0.4]]).reshape(-1)
    row_sum = np.array([1.0, 1.0, 0.75, 0.5])
    key = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    eps = 1e-8
    want = [
        (0.2 + eps) * 1 / 1, (0.8 + eps) * 1 / 1,
        (0.0 + eps) * 0.75 / 1, (1.0 + eps) * 0.75 / 1,
        (0.3 + eps) * 0.5 / 0.75, (0.45 + eps) * 0.5 / 0.75,
        (0.1 + eps) * 0.25 / 0.5, (0.4 + eps) * 0.25 / 0.5,
    ]
    np.testing.assert_allclose(mi.alg1_keep_score(peam, row_sum, key, E, eps), want, rtol=1e-12)
    # proximity cancels apart from eps (PLAN S4)
    np.testing.assert_allclose(want[4], (0.4 + eps / 0.75) * 0.5, rtol=1e-12)


def test_prefetch_candidates():
    L, E = 3, 12
    a = np.zeros((L, E), np.float32)
    a[:, 0] = 1
    a[1, 1:10] = np.arange(1, 10)  # layer 1: experts 1..9 (+0) -> top-8 = 9..2
    b = np.zeros((L, E), np.float32)
    b[:, 11] = 1
    b[1, 10] = 5
    pr = mi.MoEInfinityPredictor(_eamc([a, b]))
    pr.begin_step([("x", 1, True), ("y", 1, True)])
    pr.observe_layer(0, np.array([[0], [11]]))
    got = pr.prefetch_candidates()
    assert sorted(got.tolist()) == sorted([9, 8, 7, 6, 5, 4, 3, 2] + [10, 11])
    s = pr.peam[1 * E + got]
    assert np.all(np.diff(s) <= 0)
    pr.observe_layer(1, np.array([[9], [10]]))
    pr.observe_layer(2, np.array([[0], [11]]))
    assert pr.prefetch_candidates().size == 0  # nothing after the last layer (O6)


def test_prefill_steps_trace_only_and_finish_inserts():
    L, E = 2, 4
    pr = mi.MoEInfinityPredictor(_eamc([[[1, 0, 0, 0], [0, 1, 0, 0]]], capacity=4))
    pr.begin_step([("p", 3, False), ("d", 1, True)])
    for layer in range(L):
        pr.observe_layer(layer, np.array([[0, 1], [1, 2], [2, 3], [3, 0]]))
    assert not pr.has_prediction and pr.prefetch_candidates().size == 0
    assert pr.reqs["p"].prefill.sum() == 12 and pr.reqs["p"].decode.sum() == 0
    assert pr.reqs["d"].decode.sum() == 4
    pr.begin_step([("d", 1, True)], finished=["p"])  # "p" has no decode rows
    assert pr.stats["empty_finished"] == 1 and pr.eamc.size == 1
    pr.begin_step([], finished=["d"])
    assert pr.eamc.size == 2 and pr.eamc.counts[1].sum() == 4


def _cache(capacity, L, E, policy):
    import torch
    import torch.nn as nn

    class Stub(nn.Module):
        def __init__(self, name):
            super().__init__()
            self.layer_name = name
            self.global_num_experts = E
            self.local_num_experts = E
            self.w = nn.Parameter(torch.zeros(1, 1), requires_grad=False)

    c = _GlobalExpertCache(param_names=["w"], pool_experts=capacity, global_num_experts=E,
                           device=torch.device("cpu"), eviction=policy, per_expert_bytes=4)
    names = [f"layer.{i}" for i in range(L)]
    for i, n in enumerate(names):
        c.register_layer(n, Stub(n), {"w": torch.zeros(E, 1)}, i)
    c.build_pool()
    return c, names


def _step(c, names, layer, gids):
    name = names[layer]
    hit = all((name, g) in c.key_to_slot for g in gids)
    c.bump(name, gids)
    c.pin_step({(name, g) for g in gids})
    c.load([(name, g) for g in gids if (name, g) not in c.key_to_slot], set(), layer, "decode")
    c.unpin_step()
    return hit


def _prefetch(c, names, pr, layer):
    nxt = names[layer + 1]
    keys = [(nxt, int(g)) for g in pr.prefetch_candidates() if (nxt, int(g)) not in c.key_to_slot]
    before = set(c.key_to_slot)
    c.load(keys, set(), layer, "decode", source="prefetch")
    return sorted((names.index(k[0]), k[1]) for k in before - set(c.key_to_slot))


def test_fig6c_engine():
    """Figure 6c: 3 layers x 2 experts, buffer 2, rEAM [[1,2],[0,3],[0,3]].
    Buffer {E[1,1], E[3,1]}: prefetching E[2,2] evicts E[3,1]; R2 hits E[2,2];
    prefetching E[3,2] evicts E[1,1]; R3 hits E[3,2]. (0-based ids below.)"""
    L, E = 3, 2
    pol = create_eviction("moe_infinity")
    assert isinstance(pol, MoEInfinityEviction)
    c, names = _cache(2, L, E, pol)
    pr = mi.MoEInfinityPredictor(_eamc([[[1, 2], [0, 3], [0, 3]]]))
    pol.attach(pr)
    _step(c, names, 2, [0])                       # previous iteration: E[3,1]
    pr.begin_step([("r", 1, True)])
    _step(c, names, 0, [0])                       # E[1,1]
    pr.observe_layer(0, np.array([[0]]))
    assert _prefetch(c, names, pr, 0) == [(2, 0)]  # E[3,1] out, E[2,2] in
    assert _step(c, names, 1, [1])                 # hit E[2,2]
    pr.observe_layer(1, np.array([[1]]))
    assert _prefetch(c, names, pr, 1) == [(0, 0)]  # E[1,1] out, E[3,2] in
    assert _step(c, names, 2, [1])                 # hit E[3,2]


def test_lru_breaks_exact_ties_in_engine():
    L, E = 2, 4
    pol = create_eviction("moe_infinity")
    c, names = _cache(3, L, E, pol)
    pr = mi.MoEInfinityPredictor(_eamc([[[1, 0, 0, 0], [1, 0, 0, 0]]]))
    pol.attach(pr)
    _step(c, names, 1, [2])   # oldest
    _step(c, names, 1, [3])
    _step(c, names, 1, [1])
    pr.begin_step([("r", 1, True)])
    pr.observe_layer(0, np.array([[0]]))
    # layer-1 experts 1, 2, 3 all have pEAM 0 -> equal p; least recently used (2) goes
    _step(c, names, 0, [0])
    assert ("layer.1", 2) not in c.key_to_slot
    assert {("layer.1", 1), ("layer.1", 3), ("layer.0", 0)} == set(c.key_to_slot)


@pytest.mark.parametrize("seed", range(20))
def test_smallest_lex_matches_lexsort(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 60))
    keep = rng.integers(0, 5, n).astype(np.float64)
    tie = rng.permutation(n).astype(np.float64)
    idx = None if seed % 2 else np.sort(rng.choice(n, int(rng.integers(1, n + 1)), replace=False))
    cand = np.arange(n) if idx is None else idx
    ref = cand[np.lexsort((tie[cand], keep[cand]))]
    for count in range(0, cand.size + 2):
        assert _GlobalExpertCache._smallest_lex(idx, keep, tie, count) == ref[:count].tolist()


def _wire_offloader(tmp_path, monkeypatch, entries, L, E, pool):
    """ExpertCacheOffloader with the moe_infinity decode policy over fake
    layers (same wiring as tests/model_executor/offloader/test_expert_cache.py)."""
    import torch
    import torch.nn as nn

    from vllm.model_executor.offloader.expert_cache import ExpertCacheOffloader

    path = tmp_path / "eamc.npy"
    np.save(path, np.asarray(entries, np.float32))
    monkeypatch.setenv("VLLM_MOE_INFINITY_EAMC", str(path))
    off = ExpertCacheOffloader(pool_experts=pool, waves=1, eviction_policy="moe_infinity",
                               eviction_policy_prefill="lru")
    assert off.moe_infinity_active

    class Fake(nn.Module):
        def __init__(self, name):
            super().__init__()
            self.layer_name = name
            self.global_num_experts = E
            self.local_num_experts = E
            self.register_parameter(
                "w13_weight", nn.Parameter(torch.zeros(1, 2, 2), requires_grad=False))

    cache = _GlobalExpertCache(param_names=["w13_weight"], pool_experts=pool,
                               global_num_experts=E, device=torch.device("cpu"),
                               eviction=off.eviction, per_expert_bytes=16,
                               eviction_prefill=off.eviction_prefill)
    mods = []
    for i in range(L):
        name = f"layer.{i}"
        m = Fake(name)
        cache.register_layer(name, m, {"w13_weight": torch.zeros(E, 2, 2)}, i)
        off._layer_order.append(name)
        off._layer_index[name] = i
        off._routed_experts[name] = m
        mods.append(m)
    cache.build_pool()
    off._cache = cache
    return off, cache, mods


def test_offloader_decode_step_uses_algorithm1(tmp_path, monkeypatch):
    """Resident (0,1) [p = 2/3] older than (2,0) [p ~ eps]: LRU would evict
    (0,1); Algorithm 1 evicts (2,0) for layer 0's miss (0,0)."""
    import torch

    off, cache, mods = _wire_offloader(tmp_path, monkeypatch, [[[1, 2], [0, 3], [0, 3]]],
                                       L=3, E=2, pool=2)
    cache.load([("layer.0", 1)], set())
    cache.bump("layer.0", [1])
    cache.load([("layer.2", 0)], set())
    cache.bump("layer.2", [0])
    off.mi_begin_step([("r", 1, True)], [])
    list(off.iter_expert_waves(mods[0], torch.tensor([[0]])))
    assert set(cache.key_to_slot) == {("layer.0", 0), ("layer.0", 1)}
    for i in (1, 2):
        list(off.iter_expert_waves(mods[i], torch.tensor([[1]])))
    st = off.basic_stats()["moe_infinity"]
    assert st["layer_steps"] == 3 and st.get("desync", 0) == 0
    assert st["policy_unpredicted_calls"] == 0 and st["policy_calls"] > 0
    assert off._mi.reqs["r"].decode.sum() == 3


def test_offloader_unannounced_forward_clears_prediction(tmp_path, monkeypatch):
    """A forward without `mi_begin_step` (warm-up, profiling) must not use a
    stale pEAM: eviction falls back to LRU (all scores 0)."""
    import torch

    off, cache, mods = _wire_offloader(tmp_path, monkeypatch, [[[1, 2], [0, 3], [0, 3]]],
                                       L=3, E=2, pool=2)
    off.mi_begin_step([("r", 1, True)], [])
    for i in range(3):
        list(off.iter_expert_waves(mods[i], torch.tensor([[1]])))
    assert off._mi.has_prediction
    assert set(cache.key_to_slot) == {("layer.0", 1), ("layer.2", 1)}
    # next forward not announced: the stale pEAM (l = 2) would score (0,1) 2/3 and
    # (2,1) 1/3 and evict (2,1); LRU evicts the older (0,1)
    list(off.iter_expert_waves(mods[0], torch.tensor([[0]])))
    assert not off._mi.has_prediction
    assert set(cache.key_to_slot) == {("layer.0", 0), ("layer.2", 1)}


def test_offloader_finished_and_prefill_steps(tmp_path, monkeypatch):
    import torch

    off, cache, mods = _wire_offloader(tmp_path, monkeypatch, [[[1, 2], [0, 3], [0, 3]]],
                                       L=3, E=2, pool=6)
    off.mi_begin_step([("p", 2, False)], [])
    assert off._runner_has_prefill is True
    for i in range(3):
        list(off.iter_expert_waves(mods[i], torch.tensor([[0, 1], [1, 0]])))
    assert off._mi.reqs["p"].prefill.sum() == 12 and not off._mi.has_prediction
    off.mi_begin_step([("p", 1, True)], [])
    assert off._runner_has_prefill is False
    for i in range(3):
        list(off.iter_expert_waves(mods[i], torch.tensor([[1, 0]])))
    off.mi_begin_step([], ["p"])
    assert off._mi.eamc.size == 2
    np.testing.assert_array_equal(off._mi.eamc.counts[1], [[1, 1], [1, 1], [1, 1]])

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the global cross-layer expert-cache offloader.

Two tiers:

* Tier A (CPU-ok) exercises the residency bookkeeping directly: hit/miss split,
  the 1- and 2-wave publish behavior, graded eviction, and the load-bearing
  safety invariant that a load (miss or prefetch) can never evict an expert the
  current step needs.
* Tier B (CUDA-only) proves the numerical claim against the real Triton kernel:
  publishing experts by pool-slot indirection and summing per-wave outputs (each
  a pass with non-wave experts masked to -1) reproduces the full-residency result
  exactly, for both waves=1 and waves=2.
"""

import sys
import types
from collections import deque

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.model_executor.offloader.expert_cache import (
    _ORACLE_NEVER,
    BeladyEviction,
    DummyFirstKPredictor,
    EvictionContext,
    EvictionPolicy,
    ExpertCacheOffloader,
    ExpertPredictor,
    HybridExpertPredictor,
    LFUEviction,
    LRUEviction,
    MoEInfinityPEAMEviction,
    MRUEviction,
    VectorizedEvictionPolicy,
    VictimFeatures,
    _GlobalExpertCache,
    _NO_HORIZON,
    _SlotKeysView,
    create_eviction,
    create_predictor,
    split_hits_misses,
)
from vllm.model_executor.offloader.expert_predictor_mlp import ExpertPredictorMLP

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


class _FakeRoutedExperts(nn.Module):
    """Minimal stand-in exposing what the cache touches: `layer_name`,
    `global_num_experts`, `local_num_experts`, one target param, and buffer
    registration for `_expert_map`."""

    def __init__(self, layer_name: str, global_num_experts: int):
        super().__init__()
        self.layer_name = layer_name
        self.global_num_experts = global_num_experts
        self.local_num_experts = global_num_experts
        self.register_parameter(
            "w13_weight",
            nn.Parameter(torch.zeros(1, 2, 2, device=DEVICE), requires_grad=False),
        )


def _expert_value(layer_idx: int, gid: int) -> float:
    # Distinct, checkable per-(layer, expert) fill so we can verify a pool slot
    # holds the weights it claims to.
    return float(layer_idx * 100 + gid)


def _layer_cpu(layer_idx: int, E: int) -> torch.Tensor:
    t = torch.zeros(E, 2, 2, device=DEVICE)
    for gid in range(E):
        t[gid] = _expert_value(layer_idx, gid)
    return t


def _wire(
    num_layers: int = 2,
    E: int = 8,
    pool_experts: int = 8,
    waves: int = 2,
    predict_k: int = 0,
    prefetch_horizon: int = 0,
    predictor: str = "first_k",
    eviction: EvictionPolicy | None = None,
) -> tuple[ExpertCacheOffloader, _GlobalExpertCache, list[_FakeRoutedExperts]]:
    """Build an offloader + populated global cache over `num_layers` fake layers,
    bypassing model discovery so `iter_expert_waves` can be driven directly.
    `eviction` replaces the offloader's default decode policy."""
    off = ExpertCacheOffloader(
        pool_experts=pool_experts,
        waves=waves,
        predict_k=predict_k,
        prefetch_horizon=prefetch_horizon,
        predictor=predictor,
    )
    if eviction is not None:
        off.eviction = eviction
    cache = _GlobalExpertCache(
        param_names=["w13_weight"],
        pool_experts=pool_experts,
        global_num_experts=E,
        device=DEVICE,
        eviction=off.eviction,
        per_expert_bytes=4 * 2 * 2,
    )
    modules = []
    for layer_idx in range(num_layers):
        name = f"layer.{layer_idx}"
        module = _FakeRoutedExperts(name, E)
        cache.register_layer(
            name, module, {"w13_weight": _layer_cpu(layer_idx, E)}, layer_idx
        )
        off._layer_order.append(name)
        off._layer_index[name] = layer_idx
        off._routed_experts[name] = module
        modules.append(module)
    cache.build_pool()
    off._cache = cache
    # Phase 8 detailed stats (btype classification, hit provenance, predictor
    # quality, satisfaction accounting) are opt-in in production (see the
    # `_detailed_stats` field docstring -- computing them unconditionally
    # measurably regressed decode ITL/TPOT). Tests exercise the full,
    # opted-in behavior by default; `test_detailed_stats_gate_*` covers the
    # off-by-default fast path explicitly.
    off._detailed_stats = True
    return off, cache, modules


def _assert_resident_and_correct(module, cache, layer_idx: int, gids) -> None:
    for gid in gids:
        slot = module._expert_map[gid].item()
        assert slot != -1, f"expert {gid} not resident (silent-zeroing risk)"
        assert (module.w13_weight.data[slot] == _expert_value(layer_idx, gid)).all(), (
            f"expert {gid} resident at slot {slot} holds wrong weights"
        )


def _resident_gids(module, E: int) -> list[int]:
    return [g for g in range(E) if module._expert_map[g].item() != -1]


# ---------------------------------------------------------------------------
# Tier A: hit/miss split
# ---------------------------------------------------------------------------


def test_split_hits_misses_partitions_each_expert_once():
    hits, misses = split_hits_misses({0, 1, 2}, [0, 2, 4, 5])
    assert hits == [0, 2]
    assert misses == [4, 5]
    assert sorted(hits + misses) == [0, 2, 4, 5]


def test_split_all_hits_and_all_misses():
    assert split_hits_misses({0, 1, 2}, [0, 1]) == ([0, 1], [])
    assert split_hits_misses(set(), [4, 5]) == ([], [4, 5])


# ---------------------------------------------------------------------------
# Tier A: predictor / eviction registries
# ---------------------------------------------------------------------------


def test_dummy_predictor_ignores_layer_idx_and_request():
    predictor = DummyFirstKPredictor()
    assert predictor.predict(layer_idx=0, k=4) == [0, 1, 2, 3]
    assert predictor.predict(layer_idx=17, k=4) == [0, 1, 2, 3]
    assert predictor.predict(layer_idx=0, k=0) == []


def test_predictor_registry_pluggability():
    assert isinstance(create_predictor("first_k"), DummyFirstKPredictor)

    class _IdentityPredictor(ExpertPredictor):
        def predict(self, layer_idx: int, k: int) -> list[int]:
            return [layer_idx]

    from vllm.model_executor.offloader import expert_cache

    expert_cache._PREDICTOR_REGISTRY["identity"] = _IdentityPredictor
    try:
        assert create_predictor("identity").predict(5, 1) == [5]
    finally:
        del expert_cache._PREDICTOR_REGISTRY["identity"]
    with pytest.raises(ValueError, match="Unknown expert-cache predictor"):
        create_predictor("nonexistent")


def test_eviction_registry_and_rejects_unknown_policy():
    assert isinstance(create_eviction("lfu"), LFUEviction)
    assert isinstance(create_eviction("lru"), LRUEviction)
    assert isinstance(create_eviction("mru"), MRUEviction)
    with pytest.raises(ValueError, match="Unknown expert-cache eviction policy"):
        create_eviction("arc")
    with pytest.raises(ValueError, match=r"waves must be 0 \(adaptive\), 1 or 2"):
        ExpertCacheOffloader(pool_experts=8, waves=3)


def test_eviction_by_btype_config_string_parsing():
    """`--expert-cache-eviction-by-btype "mixed=lfu,decode_only=lru"` --
    parsed once in `ExpertCacheOffloader.__init__`, not per-step."""
    off = ExpertCacheOffloader(
        pool_experts=8, eviction_by_btype="mixed=lfu,decode_only=lru"
    )
    assert isinstance(off.eviction_by_btype["mixed"], LFUEviction)
    assert isinstance(off.eviction_by_btype["decode_only"], LRUEviction)

    off_empty = ExpertCacheOffloader(pool_experts=8)
    assert off_empty.eviction_by_btype == {}

    with pytest.raises(ValueError, match="must be 'btype=policy'"):
        ExpertCacheOffloader(pool_experts=8, eviction_by_btype="mixed")


def test_create_eviction_rejects_out_of_range_distance_weight():
    with pytest.raises(ValueError, match="distance_weight"):
        create_eviction("lfu", distance_weight=1.5)
    with pytest.raises(ValueError, match="distance_weight"):
        create_eviction("lru", distance_weight=-0.1)


# ---------------------------------------------------------------------------
# Tier A: hybrid predictor (Markov marginal cold-start + per-layer MLP)
# ---------------------------------------------------------------------------


def _write_hybrid_artifacts(
    tmp_path, num_layers: int = 3, num_experts: int = 8, hidden_dim: int = 4
) -> str:
    """Write a tiny markov_table.npz + one MLP checkpoint (layer 1 only),
    matching the on-disk contract `HybridExpertPredictor` expects: `<dir>/
    markov_table.npz` and `<dir>/mlp_ckpts/raw_hidden/layer_{L:02d}/
    best_model.pt`. Each layer's marginal is a distinct ascending ramp so its
    top-k is deterministic without relying on argsort tie-breaking: layer L's
    top-k is always [num_experts-1, num_experts-2, ...]."""
    marginal = np.stack(
        [np.arange(num_experts) for _ in range(num_layers)]
    ).astype(np.int64)
    np.savez_compressed(
        tmp_path / "markov_table.npz",
        counts=np.zeros((num_layers, num_experts, num_experts), dtype=np.int64),
        marginal=marginal,
        num_layers=num_layers,
        num_experts=num_experts,
        topk=8,
    )
    ckpt_dir = tmp_path / "mlp_ckpts" / "raw_hidden" / "layer_01"
    ckpt_dir.mkdir(parents=True)
    mlp = ExpertPredictorMLP(hidden_dim, h1=16, h2=8, num_experts=num_experts)
    torch.save(
        {
            "input_dim": hidden_dim,
            "h1": 16,
            "h2": 8,
            "num_experts": num_experts,
            "dropout": 0.0,
            "state_dict": mlp.state_dict(),
        },
        ckpt_dir / "best_model.pt",
    )
    return str(tmp_path)


def test_hybrid_predictor_requires_artifacts_dir():
    with pytest.raises(ValueError, match="expert-cache-predictor-artifacts"):
        create_predictor("hybrid")


def test_hybrid_predictor_missing_markov_table_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="markov_table.npz"):
        create_predictor("hybrid", artifacts_dir=str(tmp_path))


def test_hybrid_predictor_missing_checkpoints_raises(tmp_path):
    np.savez_compressed(
        tmp_path / "markov_table.npz",
        counts=np.zeros((1, 8, 8), dtype=np.int64),
        marginal=np.zeros((1, 8), dtype=np.int64),
        num_layers=1,
        num_experts=8,
        topk=8,
    )
    with pytest.raises(FileNotFoundError, match="no checkpoints found"):
        create_predictor("hybrid", artifacts_dir=str(tmp_path))


def test_hybrid_predictor_layer0_is_marginal(tmp_path):
    artifacts_dir = _write_hybrid_artifacts(tmp_path, num_experts=8)
    predictor = create_predictor("hybrid", artifacts_dir=artifacts_dir)
    assert predictor.predict(0, k=3) == [7, 6, 5]


def test_hybrid_predictor_falls_back_to_marginal_without_observe(tmp_path):
    artifacts_dir = _write_hybrid_artifacts(tmp_path, num_experts=8)
    predictor = create_predictor("hybrid", artifacts_dir=artifacts_dir)
    # layer 1 has an MLP, but predict(1) before any observe() has no cached
    # hidden for layer 0 -> falls back to layer 1's own marginal.
    assert predictor.predict(1, k=2) == [7, 6]


def test_hybrid_predictor_unchecked_layer_falls_back_to_marginal(tmp_path):
    # layer 2 has no MLP checkpoint at all -> always the marginal fallback.
    artifacts_dir = _write_hybrid_artifacts(tmp_path, num_layers=3, num_experts=8)
    predictor = create_predictor("hybrid", artifacts_dir=artifacts_dir)
    assert predictor.predict(2, k=2) == [7, 6]


def test_hybrid_predictor_observe_then_predict_runs_mlp(tmp_path):
    artifacts_dir = _write_hybrid_artifacts(tmp_path, num_experts=8, hidden_dim=4)
    predictor = create_predictor("hybrid", artifacts_dir=artifacts_dir)
    hidden = torch.randn(5, 4, device=DEVICE)  # 5-token step
    predictor.observe(
        layer_idx=0,
        topk_ids=torch.zeros(5, 1, dtype=torch.long, device=DEVICE),
        hidden_states=hidden,
    )
    top2 = predictor.predict(1, k=2)
    assert len(top2) == 2
    assert all(0 <= g < 8 for g in top2)
    # MLP was moved to the observed hidden's device (lazy placement).
    assert next(predictor._mlps[1].parameters()).device == hidden.device


def test_hybrid_predictor_aggregates_across_step_tokens(tmp_path, monkeypatch):
    artifacts_dir = _write_hybrid_artifacts(tmp_path, num_layers=2, num_experts=4, hidden_dim=2)
    predictor = create_predictor("hybrid", artifacts_dir=artifacts_dir)

    # Force per-token distributions to disagree, so a correct aggregation
    # (summed across tokens) is required to recover both preferred experts --
    # this would fail if predict() only looked at one token's row.
    def fake_forward(x):
        n = x.shape[0]
        out = torch.zeros(n, 4)
        out[0, 0] = 10.0  # token 0 strongly prefers expert 0
        out[1:, 1] = 10.0  # every other token strongly prefers expert 1
        return out

    monkeypatch.setattr(predictor._mlps[1], "forward", fake_forward)
    hidden = torch.zeros(5, 2)
    predictor.observe(
        layer_idx=0, topk_ids=torch.zeros(5, 1, dtype=torch.long), hidden_states=hidden
    )
    assert set(predictor.predict(1, k=2)) == {0, 1}


def test_hybrid_predictor_only_caches_latest_layer_observation(tmp_path):
    artifacts_dir = _write_hybrid_artifacts(tmp_path)
    predictor = create_predictor("hybrid", artifacts_dir=artifacts_dir)
    predictor.observe(
        layer_idx=0,
        topk_ids=torch.zeros(3, 1, dtype=torch.long),
        hidden_states=torch.randn(3, 4),
    )
    predictor.observe(
        layer_idx=5,
        topk_ids=torch.zeros(3, 1, dtype=torch.long),
        hidden_states=torch.randn(3, 4),
    )
    # Bounded memory: only the most recent observation is retained regardless
    # of prefetch_horizon.
    assert set(predictor._hidden.keys()) == {5}


class _FixedLogitsMLP:
    """Deterministic stand-in for a per-layer MLP: returns pre-set logits
    per row instead of running a real trained network, so `_mlp_topk`'s
    batched-token aggregation can be tested in isolation from the model."""

    def __init__(self, logits: torch.Tensor):
        self._logits = logits

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        return self._logits


def test_mlp_topk_merges_batch_and_ranks_overlap_first():
    """Two tokens' predicted distributions must be SUMMED (not concatenated)
    before top-k: an expert both tokens agree on ("overlap") ranks ahead of
    one only a single token favors, and the result never exceeds k ids even
    though every token votes -- so a batch of N tokens yields <=k unique
    predicted experts, not N*k."""
    E, k = 8, 3
    logits = torch.zeros(2, E)
    logits[:, 5] = 10.0  # both tokens strongly favor expert 5 (the overlap)
    logits[0, 2] = 8.0  # token 0 alone also favors expert 2
    logits[1, 7] = 3.0  # token 1 alone weakly favors expert 7
    mlp = _FixedLogitsMLP(logits)
    top = HybridExpertPredictor._mlp_topk(mlp, torch.zeros(2, 4), k)
    ids = top.tolist()
    assert len(ids) <= k
    assert ids[0] == 5, "the overlapping expert must rank first"


@requires_cuda
def test_hybrid_predictor_cuda_graph_matches_eager(tmp_path):
    """The CUDA-graph fast path must be numerically identical to the eager
    forward -- graph replay recomputes the same MLP+topk, so the predicted
    expert set must match exactly."""
    artifacts_dir = _write_hybrid_artifacts(tmp_path, num_experts=8, hidden_dim=4)
    predictor = create_predictor("hybrid", artifacts_dir=artifacts_dir)
    hidden = torch.randn(5, 4, device=DEVICE)
    predictor.observe(
        0, torch.zeros(5, 1, dtype=torch.long, device=DEVICE), hidden
    )

    predictor._cuda_graphs_ok = False  # force eager
    eager = predictor.predict(1, k=4)
    predictor._cuda_graphs_ok = True  # re-enable -> captures + replays a graph
    graphed = predictor.predict(1, k=4)

    assert predictor._graphs, "graph was not captured on the CUDA path"
    assert graphed == eager


@requires_cuda
def test_hybrid_predictor_graph_reused_and_tracks_new_input(tmp_path):
    """A second call at the same shape replays the cached graph (no new
    capture), and still reflects a *new* observed hidden -- i.e. the graph
    reads the refreshed static input, not a stale capture-time snapshot."""
    artifacts_dir = _write_hybrid_artifacts(tmp_path, num_experts=8, hidden_dim=4)
    predictor = create_predictor("hybrid", artifacts_dir=artifacts_dir)

    predictor.observe(0, torch.zeros(3, 1, dtype=torch.long, device=DEVICE),
                      torch.randn(3, 4, device=DEVICE))
    first = predictor.predict(1, k=4)
    assert len(predictor._graphs) == 1

    predictor.observe(0, torch.zeros(3, 1, dtype=torch.long, device=DEVICE),
                      torch.randn(3, 4, device=DEVICE))
    second = predictor.predict(1, k=4)
    assert len(predictor._graphs) == 1  # reused, not re-captured
    # Cross-check the replay tracked the new input by comparing to eager.
    predictor._cuda_graphs_ok = False
    assert predictor.predict(1, k=4) == second
    assert isinstance(first, list) and isinstance(second, list)


@requires_cuda
def test_hybrid_predictor_large_batch_skips_graph(tmp_path):
    """Token counts above `_MAX_GRAPH_BATCH` (large prefill chunks) take the
    eager path and never capture a graph, bounding graph memory."""
    artifacts_dir = _write_hybrid_artifacts(tmp_path, num_experts=8, hidden_dim=4)
    predictor = create_predictor("hybrid", artifacts_dir=artifacts_dir)
    big = predictor._MAX_GRAPH_BATCH + 1
    predictor.observe(0, torch.zeros(big, 1, dtype=torch.long, device=DEVICE),
                      torch.randn(big, 4, device=DEVICE))
    out = predictor.predict(1, k=4)
    assert predictor._graphs == {}  # no graph for an oversized batch
    assert len(out) == 4


def test_hybrid_predictor_mlp_not_among_routed_experts(tmp_path):
    """Structural guard for "keep the predictor MLP resident, never
    offloaded": the MLP module must never be one of the modules the cache
    wraps for CPU-pinned offload/eviction (`_routed_experts`), since only
    those are touched by `_wrap_routed_experts`/`_CpuParamOffloader`."""
    artifacts_dir = _write_hybrid_artifacts(tmp_path)
    off, cache, mods = _wire(num_layers=2, E=8, pool_experts=8, waves=1)
    off.predictor = create_predictor("hybrid", artifacts_dir=artifacts_dir)
    hidden = torch.randn(2, 4, device=DEVICE)
    list(off.iter_expert_waves(mods[0], torch.tensor([[0, 1]], device=DEVICE), hidden))
    assert isinstance(off.predictor, HybridExpertPredictor)
    mlp = off.predictor._mlps[1]
    assert mlp not in off._routed_experts.values()
    assert next(mlp.parameters()).device.type == DEVICE.type  # moved via observe()


def test_iter_expert_waves_calls_observe_before_horizon(tmp_path):
    """`observe` must run before `_horizon_keys` reads the cached hidden for
    the very same step, otherwise predict(cur_idx+1) sees stale/no data."""
    artifacts_dir = _write_hybrid_artifacts(
        tmp_path, num_layers=2, num_experts=8, hidden_dim=4
    )
    off, cache, mods = _wire(
        num_layers=2, E=8, pool_experts=8, waves=1, prefetch_horizon=1
    )
    off.predictor = create_predictor("hybrid", artifacts_dir=artifacts_dir)
    hidden = torch.randn(2, 4, device=DEVICE)
    list(off.iter_expert_waves(mods[0], torch.tensor([[0, 1]], device=DEVICE), hidden))
    # observe(0, ..., hidden) ran, so predict(1) used the MLP, not the
    # layer-1 marginal fallback -> _hidden actually got populated for layer 0.
    assert 0 in off.predictor._hidden


def test_lfu_rank_orders_nonhorizon_low_freq_first():
    policy = LFUEviction()
    ctx = EvictionContext(cur_layer_idx=0, num_layers=4, tick=10, max_freq=9)
    # non-horizon before horizon; within a tier, lower freq first.
    assert policy.rank(("l", 0), 5, 0, False, 0, ctx) < policy.rank(
        ("l", 1), 1, 0, True, 0, ctx
    )
    assert policy.rank(("l", 0), 1, 0, False, 0, ctx) < policy.rank(
        ("l", 1), 9, 0, False, 0, ctx
    )


def test_lru_rank_orders_nonhorizon_stale_first():
    policy = LRUEviction()
    ctx = EvictionContext(cur_layer_idx=0, num_layers=4, tick=10, max_freq=1)
    # non-horizon before horizon; within a tier, the older (smaller last_used,
    # i.e. staler) entry goes first.
    assert policy.rank(("l", 0), 0, 2, False, 0, ctx) < policy.rank(
        ("l", 1), 0, 8, False, 0, ctx
    )
    assert policy.rank(("l", 0), 0, 9, False, 0, ctx) < policy.rank(
        ("l", 1), 0, 1, True, 0, ctx
    )


def test_mru_rank_orders_nonhorizon_fresh_first():
    """MRU is the mirror of LRU: the MOST recently used goes first."""
    policy = MRUEviction()
    ctx = EvictionContext(cur_layer_idx=0, num_layers=4, tick=10, max_freq=1)
    assert policy.rank(("l", 0), 0, 8, False, 0, ctx) < policy.rank(
        ("l", 1), 0, 2, False, 0, ctx
    )


def test_mru_rank_evicts_unconfirmed_prefetch_over_a_stale_real_hit():
    """P7.14 regression guard: a key never routed-to since its current
    residency began (`last_used < episode_start_tick`) must rank as MRU's
    most evictable, even against a real (if old) hit whose raw `last_used`
    is numerically smaller. Without this, a mispredicted prefetch's default
    `last_used=0` reads as "safely ancient" under MRU's inverted scale and
    squats indefinitely."""
    policy = MRUEviction()
    ctx = EvictionContext(cur_layer_idx=0, num_layers=4, tick=100, max_freq=1)
    # Genuinely used once, long ago (last_used=1), untouched since -- stale,
    # but confirmed used during its own episode (episode_start_tick=0).
    real_stale_hit = policy.rank(("l", 0), 0, 1, False, 0, ctx, episode_start_tick=0)
    # Never routed-to since this residency began (last_used defaults to 0,
    # episode started at tick 50) -- a pure speculative miss.
    unconfirmed_prefetch = policy.rank(
        ("l", 1), 0, 0, False, 0, ctx, episode_start_tick=50
    )
    assert unconfirmed_prefetch < real_stale_hit


def test_mru_rank_episode_start_tick_defaults_to_prior_behavior():
    """Omitting `episode_start_tick` (as every pre-P7.14 caller does) must
    reproduce the exact pre-fix ranking -- a regression guard for callers
    that don't know about the new parameter."""
    policy = MRUEviction()
    ctx = EvictionContext(cur_layer_idx=0, num_layers=4, tick=10, max_freq=1)
    assert policy.rank(("l", 0), 0, 0, False, 0, ctx) == (False, 1.0)


def _write_oracle_table(
    tmp_path, occurrences: dict[int, list[int]], num_keys: int
) -> str:
    """Build a build_oracle_table.py-format .npz directly (CSR occ_start/
    occ_flat over `num_keys = num_layers * num_experts`), bypassing the JSONL
    trace pipeline for unit-testing `BeladyEviction`/`_OracleTable` in
    isolation."""
    occ_start = np.zeros(num_keys + 1, dtype=np.int64)
    for kid, occs in occurrences.items():
        occ_start[kid + 1] = len(occs)
    occ_start = np.cumsum(occ_start)
    occ_flat = np.zeros(int(occ_start[-1]), dtype=np.int64)
    for kid, occs in occurrences.items():
        s = occ_start[kid]
        occ_flat[s : s + len(occs)] = occs
    path = str(tmp_path / "table.npz")
    np.savez(path, occ_flat=occ_flat, occ_start=occ_start)
    return path


def test_belady_rank_prefers_farthest_next_use(tmp_path):
    """Bélády evicts whichever resident key's next use is farthest away --
    the opposite direction from LRU/LFU/MRU, which all rank on the past."""
    table_path = _write_oracle_table(tmp_path, {0: [5], 1: [100]}, num_keys=8)
    policy = BeladyEviction(table_path)
    policy.bind_num_experts(4)
    ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=1, max_freq=1)
    far = policy.rank(("l", 1), 0, 0, False, 0, ctx)  # key_id=1, next use t=100
    near = policy.rank(("l", 0), 0, 0, False, 0, ctx)  # key_id=0, next use t=5
    assert far < near


def test_belady_rank_never_recurring_key_ranks_most_evictable(tmp_path):
    """A key with no recorded future occurrence must outrank (be more
    evictable than) any key that does recur, no matter how far away."""
    table_path = _write_oracle_table(tmp_path, {0: [5]}, num_keys=8)  # key_id 1: none
    policy = BeladyEviction(table_path)
    policy.bind_num_experts(4)
    ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=1, max_freq=1)
    never_recurs = policy.rank(("l", 1), 0, 0, False, 0, ctx)
    recurs_later = policy.rank(("l", 0), 0, 0, False, 0, ctx)
    assert never_recurs < recurs_later


def test_oracle_table_advance_is_monotonic_and_drift_tolerant(tmp_path):
    """`advance()` moves a key's pointer past every recorded occurrence
    `<= tick` in one call -- this is what makes replay drift (the live tick
    running ahead of the recorded step index) self-correcting with no
    separate resync path: jumping straight to tick=7 must skip the missed
    occurrence at t=5 exactly as if it had been observed."""
    table_path = _write_oracle_table(tmp_path, {0: [2, 5, 9]}, num_keys=4)
    policy = BeladyEviction(table_path)
    policy.bind_num_experts(4)
    table = policy._table
    assert table.next_use[0] == 2
    table.advance(2, [0])
    assert table.next_use[0] == 5
    table.advance(7, [0])  # drift: t=5 never separately observed
    assert table.next_use[0] == 9
    table.advance(9, [0])
    assert table.next_use[0] == _ORACLE_NEVER


def test_oracle_table_advance_skips_stale_tick(tmp_path):
    """Guards `_GlobalExpertCache.bump`'s call site: `eviction` and
    `eviction_prefill` can both be `BeladyEviction` bound to the SAME table
    (same `VLLM_EXPERT_CACHE_ORACLE_TABLE`), so `advance()` gets called
    twice per layer-step with an identical tick. The second call must be a
    no-op, not a double-advance."""
    table_path = _write_oracle_table(tmp_path, {0: [3]}, num_keys=1)
    policy = BeladyEviction(table_path)
    policy.bind_num_experts(1)
    table = policy._table
    table.advance(5, [0])  # tick=5 >= occurrence at t=3 -> advances past it
    assert table.next_use[0] == _ORACLE_NEVER
    table.advance(5, [0])  # same tick again -- must be a no-op
    assert table.next_use[0] == _ORACLE_NEVER


def test_create_eviction_opt_requires_table_path(monkeypatch):
    monkeypatch.delenv("VLLM_EXPERT_CACHE_ORACLE_TABLE", raising=False)
    with pytest.raises(ValueError, match="VLLM_EXPERT_CACHE_ORACLE_TABLE"):
        create_eviction("opt")


def test_belady_fast_and_slow_paths_agree(tmp_path):
    """The vectorized `_pick_victims_fast` gather for `is_opt` must select
    the identical victim set as the `rank()`-per-candidate reference path --
    a divergence here would silently corrupt every OPT latency measurement
    (PLAN.md Phase 4) without changing correctness anywhere visible."""
    num_layers, E = 2, 2
    occurrences = {
        0 * E + 0: [10],  # (layer.0, gid0): farthest -- evict first
        0 * E + 1: [2],  # (layer.0, gid1): nearest -- evict last
        1 * E + 0: [3],
        1 * E + 1: [4],  # (layer.1, gid1): 2nd-farthest -- evict 2nd
    }
    table_path = _write_oracle_table(tmp_path, occurrences, num_keys=num_layers * E)
    policy = BeladyEviction(table_path)
    policy.bind_num_experts(E)

    cache = _GlobalExpertCache(
        param_names=["w13_weight"],
        pool_experts=4,
        global_num_experts=E,
        device=torch.device("cpu"),
        eviction=policy,
        per_expert_bytes=4,
    )
    cache._layer_idx_of = {"layer.0": 0, "layer.1": 1}
    keys = [("layer.0", 0), ("layer.0", 1), ("layer.1", 0), ("layer.1", 1)]
    for slot, key in enumerate(keys):
        cache.slot_to_key[slot] = key
        cache.key_to_slot[key] = slot
        cache._occupied_slots.add(slot)
        cache._free_slots_set.discard(slot)
    cache._tick = 5
    # Round 4b: slots occupied by hand rather than via `_copy_into`, so the
    # slot-indexed mirrors must be resynced before the fast path reads them.
    cache._rebuild_slot_arrays()

    ctx = EvictionContext(cur_layer_idx=0, num_layers=num_layers, tick=5, max_freq=1)
    fast = cache._pick_victims_fast(2, set(), ctx, policy)
    slow = cache._pick_victims_slow(2, set(), ctx, policy)
    assert fast is not None
    assert set(fast) == set(slow) == {("layer.0", 0), ("layer.1", 1)}


def _wire_flat_cache(
    eviction: EvictionPolicy, num_layers: int = 2, E: int = 2, pool: int = 4
) -> tuple[_GlobalExpertCache, list[tuple[str, int]]]:
    """Minimal `_GlobalExpertCache` with `num_layers * E` keys all resident
    (one per slot), bypassing `ExpertCacheOffloader`/model discovery --
    Study 2's Stage 0 custom-policy dispatch tests only need `_pick_victims_
    fast`/`_pick_victims_slow`, not a full forward pass. Mirrors the fixture
    `test_belady_fast_and_slow_paths_agree` already builds inline."""
    cache = _GlobalExpertCache(
        param_names=["w13_weight"],
        pool_experts=pool,
        global_num_experts=E,
        device=torch.device("cpu"),
        eviction=eviction,
        per_expert_bytes=4,
    )
    cache._layer_idx_of = {f"layer.{i}": i for i in range(num_layers)}
    keys = [(f"layer.{i}", g) for i in range(num_layers) for g in range(E)]
    for slot, key in enumerate(keys):
        cache.slot_to_key[slot] = key
        cache.key_to_slot[key] = slot
        cache._occupied_slots.add(slot)
        cache._free_slots_set.discard(slot)
    # Round 4b: this fixture occupies slots by hand rather than via
    # `_copy_into`, so the slot-indexed mirrors `_pick_victims_fast` reads
    # must be resynced explicitly (see `_GlobalExpertCache._rebuild_slot_arrays`).
    cache._rebuild_slot_arrays()
    return cache, keys


def test_custom_vectorized_policy_gets_fast_path_with_zero_engine_edits():
    """The whole point of `VectorizedEvictionPolicy`: a policy defined
    OUTSIDE expert_cache.py, with no `isinstance` branch added anywhere in
    the engine, still gets `_pick_victims_fast` -- proving a custom policy
    costs one subclass, not an engine edit."""

    class _EvictHighestGid(VectorizedEvictionPolicy):
        """Toy policy unknown to the engine: evict the highest gid first."""

        features = frozenset()

        def score(self, keys, f, ctx):
            return -np.array([k[1] for k in keys], dtype=np.float64)

    policy = _EvictHighestGid()
    cache, keys = _wire_flat_cache(policy, num_layers=2, E=2, pool=4)
    ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=1, max_freq=1)

    fast = cache._pick_victims_fast(2, set(), ctx, policy)
    assert fast is not None, "custom policy must not fall to the slow path"
    assert set(fast) == {("layer.0", 1), ("layer.1", 1)}  # both gid=1 keys


def test_non_vectorized_custom_policy_falls_to_slow_path():
    """A plain `EvictionPolicy` subclass (not `VectorizedEvictionPolicy`) --
    e.g. a policy whose logic doesn't vectorize -- must still work via
    `_pick_victims_slow`, and `_pick_victims_fast` must recognize it doesn't
    qualify rather than silently mis-handling it."""

    class _EvictLowestGidScalar(EvictionPolicy):
        def rank(self, key, freq, last_used, in_horizon, layer_idx, ctx,
                  episode_start_tick=0):
            return (in_horizon, key[1])

    policy = _EvictLowestGidScalar()
    cache, keys = _wire_flat_cache(policy, num_layers=2, E=2, pool=4)
    ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=1, max_freq=1)

    assert cache._pick_victims_fast(2, set(), ctx, policy) is None
    slow = cache._pick_victims_slow(2, set(), ctx, policy)
    assert set(slow) == {("layer.0", 0), ("layer.1", 0)}  # both gid=0 keys


def test_bump_and_load_wire_stateful_hooks():
    """`on_reference`/`on_admit`/`on_evict` are declared on
    `VectorizedEvictionPolicy` but, before this test existed, were never
    called from anywhere -- dead code. This is the load-bearing wiring
    stateful candidate policies (ARC/2Q/SLRU/LIRS/W-TinyLFU-style; see
    ClusterMoE's `agents_isolation/PLAN_STUDY2_BTYPE.md`,
    `custom_eviction_policies.py`) need to function at all in the live
    engine, not just an offline simulator. Also exercises that `bump()`'s
    hot path for the 4 BUILT-IN policies (none of which override any hook)
    is unaffected: `_GlobalExpertCache._stateful_policies` must be empty for
    them, computed once at construction, not per-step."""

    calls: list[tuple[str, list[int], list[bool] | None]] = []

    class _RecordingPolicy(VectorizedEvictionPolicy):
        features = frozenset()

        def score(self, keys, f, ctx):
            return np.array([k[1] for k in keys], dtype=np.float64)

        def on_reference(self, key_ids, hit_mask, ctx):
            calls.append(("reference", key_ids.tolist(), hit_mask.tolist()))

        def on_admit(self, key_ids, ctx):
            calls.append(("admit", key_ids.tolist(), None))

        def on_evict(self, key_ids, ctx):
            calls.append(("evict", key_ids.tolist(), None))

    policy = _RecordingPolicy()
    E = 2
    cache = _GlobalExpertCache(
        param_names=["w13_weight"],
        pool_experts=2,
        global_num_experts=E,
        device=DEVICE,
        eviction=policy,
        per_expert_bytes=4 * 2 * 2,
    )
    for layer_idx, name in enumerate(["layer.0", "layer.1"]):
        cache.register_layer(
            name,
            _FakeRoutedExperts(name, E),
            {"w13_weight": _layer_cpu(layer_idx, E)},
            layer_idx,
        )
    cache.build_pool()
    assert cache._stateful_policies == [policy]

    cache.bump("layer.0", [0])
    assert calls[-1] == ("reference", [0], [False])  # compulsory miss
    cache.load([("layer.0", 0)], horizon=set(), cur_layer_idx=0)
    assert calls[-1] == ("admit", [0], None)

    cache.bump("layer.0", [1])
    assert calls[-1] == ("reference", [1], [False])
    cache.load([("layer.0", 1)], horizon=set(), cur_layer_idx=0)
    assert calls[-1] == ("admit", [1], None)  # pool now full: key_ids {0, 1}

    cache.bump("layer.0", [0])
    assert calls[-1] == ("reference", [0], [True])  # now resident: a hit

    # A third, different key forces an eviction. `score() = gid`, ascending
    # = evicted first, so key_id=0 (gid=0) is the most evictable of the two
    # resident candidates -- deterministic, not incidental to test order.
    cache.pin_step({("layer.1", 0)})
    cache.bump("layer.1", [0])
    assert calls[-1] == ("reference", [2], [False])  # 1*E(2) + gid(0)
    cache.load([("layer.1", 0)], horizon=set(), cur_layer_idx=1)
    evict_calls = [c for c in calls if c[0] == "evict"]
    admit_calls = [c for c in calls if c[0] == "admit"]
    assert evict_calls[-1] == ("evict", [0], None)
    assert admit_calls[-1] == ("admit", [2], None)


def test_builtin_policies_have_no_stateful_hooks():
    """LRU/LFU/MRU/Bélády don't override any of `on_reference`/`on_admit`/
    `on_evict` -- `_stateful_policies` must be empty for them, so the new
    hook-notification code in `bump()`/`load()` costs nothing beyond an
    `if` on an empty list for every existing user of this cache (P7-style
    hot-path discipline -- see `_detailed_stats`'s own gating precedent for
    why this matters)."""
    cache, _ = _wire_flat_cache(LRUEviction(), num_layers=1, E=2, pool=2)
    assert cache._stateful_policies == []


# ---------------------------------------------------------------------------
# Round 4 (agents_road_to_OPT): live Fate-probe signal / `on_live_prediction`
# ---------------------------------------------------------------------------


def test_live_prediction_policies_dispatch_list():
    """`_live_pred_policies` (mirrors `_stateful_policies`'s existing
    hasattr/override filtering) must contain exactly the policies that
    override `on_live_prediction`, computed once at `_GlobalExpertCache`
    construction -- and must be EMPTY for the 4 built-ins, so `iter_expert_
    waves`'s new dispatch loop costs nothing beyond an empty-list `for` for
    every existing deployment that doesn't use it."""

    class _RecordingLivePredPolicy(VectorizedEvictionPolicy):
        features = frozenset()

        def score(self, keys, f, ctx):
            return np.zeros(len(keys))

        def on_live_prediction(self, ahead_top_k, behind_top_k, pass_idx):
            pass

    policy = _RecordingLivePredPolicy()
    cache, _ = _wire_flat_cache(policy, num_layers=1, E=2, pool=2)
    assert cache._live_pred_policies == [policy]

    builtin_cache, _ = _wire_flat_cache(LRUEviction(), num_layers=1, E=2, pool=2)
    assert builtin_cache._live_pred_policies == []


def test_iter_expert_waves_dispatches_live_prediction_once_per_pass():
    """`ExpertCacheOffloader.iter_expert_waves` must: call `_fate.record_behind`
    every layer-step it has `router_logits` for, call `_fate.new_pass` only
    at `cur_idx == 0`, and dispatch `on_live_prediction` to every policy in
    `cache._live_pred_policies` -- exactly once per pass, with the fate
    signal's own `predictions()` tuple, not per layer-step. `off._fate` is
    injected directly (bypassing `_LiveFateSignal`'s real gate-weight-file
    load, which needs a checkpoint on disk) since this test is about the
    DISPATCH wiring, not the probe's own math (covered separately in
    `additional_stuff/road_to_opt/policies_fused.py`'s `_self_test_live`)."""

    calls: list[tuple] = []

    class _FakeFate:
        def new_pass(self, hidden_states):
            calls.append(("new_pass", hidden_states.shape))

        def record_behind(self, layer_idx, router_logits):
            calls.append(("record_behind", layer_idx, router_logits.shape))

        def predictions(self):
            ahead = np.arange(2 * 3).reshape(2, 3)
            behind = np.arange(2 * 3).reshape(2, 3) + 100
            return ahead, behind, 7

    class _RecordingLivePredPolicy(VectorizedEvictionPolicy):
        features = frozenset()

        def score(self, keys, f, ctx):
            return np.zeros(len(keys))

        def on_live_prediction(self, ahead_top_k, behind_top_k, pass_idx):
            calls.append(("on_live_prediction", ahead_top_k.tolist(),
                          behind_top_k.tolist(), pass_idx))

    off, cache, mods = _wire(num_layers=2, E=8, pool_experts=8, waves=1)
    off._fate = _FakeFate()
    policy = _RecordingLivePredPolicy()
    cache._live_pred_policies = [policy]

    hidden0 = torch.randn(2, 4, device=DEVICE)
    router_logits0 = torch.randn(2, 8, device=DEVICE)
    list(off.iter_expert_waves(
        mods[0], torch.tensor([[0, 1]], device=DEVICE), hidden0, router_logits0
    ))
    hidden1 = torch.randn(2, 4, device=DEVICE)
    router_logits1 = torch.randn(2, 8, device=DEVICE)
    list(off.iter_expert_waves(
        mods[1], torch.tensor([[0, 1]], device=DEVICE), hidden1, router_logits1
    ))

    kinds = [c[0] for c in calls]
    assert kinds.count("new_pass") == 1, "new_pass must fire only at cur_idx==0"
    assert kinds.count("on_live_prediction") == 1, (
        "on_live_prediction must fire once per pass, not once per layer-step"
    )
    assert kinds.count("record_behind") == 2, (
        "record_behind must fire every layer-step router_logits is available"
    )
    assert calls[0] == ("new_pass", (2, 4))
    live_pred_call = next(c for c in calls if c[0] == "on_live_prediction")
    assert live_pred_call[1] == np.arange(6).reshape(2, 3).tolist()
    assert live_pred_call[3] == 7  # pass_idx passed through unchanged
    record_calls = [c for c in calls if c[0] == "record_behind"]
    assert record_calls[0][1] == 0 and record_calls[1][1] == 1  # cur_idx 0 then 1


def test_iter_expert_waves_no_fate_costs_nothing_extra():
    """The common case (`VLLM_EXPERT_CACHE_FATE_MODEL` unset -> `off._fate is
    None`): `iter_expert_waves` must run exactly as before, with no
    `on_live_prediction` dispatch at all, even when a policy declares it."""

    calls: list[str] = []

    class _RecordingLivePredPolicy(VectorizedEvictionPolicy):
        features = frozenset()

        def score(self, keys, f, ctx):
            return np.zeros(len(keys))

        def on_live_prediction(self, ahead_top_k, behind_top_k, pass_idx):
            calls.append("on_live_prediction")

    off, cache, mods = _wire(num_layers=1, E=8, pool_experts=8, waves=1)
    assert off._fate is None
    cache._live_pred_policies = [_RecordingLivePredPolicy()]
    hidden = torch.randn(2, 4, device=DEVICE)
    list(off.iter_expert_waves(mods[0], torch.tensor([[0, 1]], device=DEVICE), hidden))
    assert calls == []


# ---------------------------------------------------------------------------
# Round 4b: slot-indexed mirrors behind `_pick_victims_fast`'s gathers
# ---------------------------------------------------------------------------


def _fast_freq_view(cache, policy, ctx):
    """The `freq` array `_pick_victims_fast` would actually score with,
    keyed back to each candidate key."""
    s2k = cache.slot_to_key
    slots = [s for s in cache._occupied_slots if s2k[s] not in cache._step_pinned]
    return {s2k[s]: cache._slot_freq[s] for s in slots}


def test_slot_mirror_tracks_direct_dict_mutation():
    """`_SlotMirrorMap` must keep `freq`/`last_used` write-through-correct:
    the original contract explicitly allowed mutating these dicts directly
    (tests do it, e.g. `test_graded_eviction_protects_horizon_as_last_resort`),
    and the round-4b mirror must not turn that into a silently stale ranking."""
    off, cache, _ = _wire(num_layers=2, E=8, pool_experts=8, waves=1)
    cache.load([("layer.0", 0), ("layer.0", 1)], horizon=set(), cur_layer_idx=0)

    cache.freq[("layer.0", 0)] = 42
    cache.last_used[("layer.0", 0)] = 77
    slot = cache.key_to_slot[("layer.0", 0)]
    assert cache._slot_freq[slot] == 42
    assert cache._slot_last_used[slot] == 77
    # dict semantics preserved for readers
    assert cache.freq[("layer.0", 0)] == 42
    assert cache.freq.get(("layer.0", 99), 0) == 0
    assert ("layer.0", 0) in cache.freq


def test_slot_mirror_recovers_carried_over_stats_on_readmit():
    """`freq`/`last_used` deliberately survive eviction (global, not
    residency-scoped -- see `_GlobalExpertCache.freq`'s docstring). A
    re-admitted key must therefore come back with its accumulated values in
    the mirror, not a zeroed slot."""
    off, cache, _ = _wire(num_layers=2, E=8, pool_experts=2, waves=1)
    cache.bump("layer.0", [0])
    cache.bump("layer.0", [0])
    cache.load([("layer.0", 0)], horizon=set(), cur_layer_idx=0)
    assert cache.freq[("layer.0", 0)] == 2

    # Force it out, then back in.
    cache.pin_step(set())
    cache.load([("layer.1", 5), ("layer.1", 6)], horizon=set(), cur_layer_idx=1)
    assert not cache.is_resident("layer.0", 0)
    cache.load([("layer.0", 0)], horizon=set(), cur_layer_idx=0)

    slot = cache.key_to_slot[("layer.0", 0)]
    assert cache.freq[("layer.0", 0)] == 2, "global freq must survive eviction"
    assert cache._slot_freq[slot] == 2, (
        "re-admitted slot must recover the key's carried-over freq, not 0"
    )


def test_fast_and_slow_paths_agree_after_bumps_with_mirror():
    """End-to-end guard on the round-4b gather rewrite: after real `bump()`
    traffic, the vectorized path (reading slot mirrors) must pick the same
    victims as the per-candidate `rank()` reference path (reading the dicts).
    Divergence would mean a mirror went stale on an engine path."""
    for policy in (LRUEviction(), LFUEviction()):
        off, cache, _ = _wire(num_layers=2, E=8, pool_experts=6, waves=1)
        cache.eviction = policy
        cache.load(
            [("layer.0", g) for g in range(3)] + [("layer.1", g) for g in range(3)],
            horizon=set(),
            cur_layer_idx=0,
        )
        for _ in range(3):
            cache.bump("layer.0", [0, 1])
            cache.bump("layer.1", [2])
        cache.pin_step(set())
        ctx = EvictionContext(
            cur_layer_idx=0, num_layers=2, tick=cache._tick,
            max_freq=max(1, cache._max_freq),
        )
        fast = cache._pick_victims_fast(2, set(), ctx, policy)
        slow = cache._pick_victims_slow(2, set(), ctx, policy)
        assert fast is not None
        assert set(fast) == set(slow), f"{type(policy).__name__} fast/slow diverged"


def test_empty_horizon_shortcut_matches_explicit_horizon_path():
    """The round-4b `if not horizon:` fast exit must be behavior-identical to
    the general path it skips (which builds an all-False membership mask when
    the horizon is empty) -- not just faster."""
    policy = LRUEviction()
    cache, keys = _wire_flat_cache(policy, num_layers=2, E=4, pool=8)
    for i, k in enumerate(keys):
        cache.last_used[k] = i
    ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=100, max_freq=1)

    got = cache._pick_victims_fast(3, set(), ctx, policy)
    # Reference: same selection computed the long way, with a real (but
    # disjoint) horizon set so the shortcut does not trigger.
    ref = cache._pick_victims_fast(3, {("layer.9", 999)}, ctx, policy)
    assert got == ref
    assert got == cache._pick_victims_slow(3, set(), ctx, policy)


def test_slot_key_id_matches_layer_times_experts_plus_gid():
    """Round 4c: `VictimFeatures.key_id` replaced a per-candidate Python
    re-derivation of `layer_idx * global_num_experts + gid` inside every
    policy's `score()`. The engine-side mirror must reproduce that formula
    exactly -- a wrong `key_id` would silently index the wrong per-key state
    (and `BeladyEviction` would read the wrong next-use), changing eviction
    decisions without any error."""
    E = 8
    off, cache, _ = _wire(num_layers=2, E=E, pool_experts=8, waves=1)
    cache.load(
        [("layer.0", 3), ("layer.1", 5)], horizon=set(), cur_layer_idx=0
    )
    for layer_name, gid in (("layer.0", 3), ("layer.1", 5)):
        slot = cache.key_to_slot[(layer_name, gid)]
        expected = cache._layer_idx_of[layer_name] * E + gid
        assert cache._slot_key_id[slot] == expected

    # And it must reach `score()` intact for a policy that declares it.
    seen = {}

    class _CapturesKeyId(VectorizedEvictionPolicy):
        features = frozenset({"key_id"})

        def score(self, keys, f, ctx):
            seen["key_id"] = f.key_id.copy()
            seen["keys"] = list(keys)
            return np.zeros(len(keys))

    policy = _CapturesKeyId()
    cache.pin_step(set())
    ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=5, max_freq=1)
    cache._pick_victims_fast(1, set(), ctx, policy)
    for kid, key in zip(seen["key_id"], seen["keys"]):
        assert kid == cache._layer_idx_of[key[0]] * E + key[1]


def test_eviction_by_btype_overrides_bucket_selection():
    """Stage 4 (agents_isolation/PLAN_STUDY2_BTYPE.md): `eviction_by_btype`
    is checked BEFORE the existing bucket-based `eviction`/`eviction_prefill`
    split in `_eviction_for`, and an unconfigured btype (e.g.
    "unclassified", or any btype simply absent from the dict) falls back to
    the bucket-based selection completely unchanged -- `eviction_by_btype`
    empty (the default, every pre-Stage-4 caller) must reproduce prior
    behavior exactly, which `test_bump_and_load_wire_stateful_hooks` and
    every other pre-existing test already exercises without setting it."""

    class _EvictHighest(VectorizedEvictionPolicy):
        features = frozenset()

        def score(self, keys, f, ctx):
            return -np.array([k[1] for k in keys], dtype=np.float64)

    class _EvictLowest(VectorizedEvictionPolicy):
        features = frozenset()

        def score(self, keys, f, ctx):
            return np.array([k[1] for k in keys], dtype=np.float64)

    default_policy = _EvictLowest()
    mixed_policy = _EvictHighest()
    cache = _GlobalExpertCache(
        param_names=["w13_weight"],
        pool_experts=4,
        global_num_experts=2,
        device=torch.device("cpu"),
        eviction=default_policy,
        per_expert_bytes=4,
        eviction_by_btype={"mixed": mixed_policy},
    )
    cache._layer_idx_of = {"layer.0": 0, "layer.1": 1}
    keys = [(f"layer.{i}", g) for i in range(2) for g in range(2)]
    for slot, key in enumerate(keys):
        cache.slot_to_key[slot] = key
        cache.key_to_slot[key] = slot
        cache._occupied_slots.add(slot)
        cache._free_slots_set.discard(slot)
    cache._rebuild_slot_arrays()

    assert cache._eviction_for("decode", btype="mixed") is mixed_policy
    assert cache._eviction_for("decode", btype="decode_only") is default_policy
    assert cache._eviction_for("decode", btype="unclassified") is default_policy

    # btype="mixed" -> _EvictHighest: both gid=1 keys are most evictable.
    victims_mixed = cache._pick_victims(2, set(), 0, "decode", "mixed")
    assert set(victims_mixed) == {("layer.0", 1), ("layer.1", 1)}
    # btype="decode_only" (not in eviction_by_btype) -> falls back to
    # default_policy (_EvictLowest): both gid=0 keys instead.
    victims_decode = cache._pick_victims(2, set(), 0, "decode", "decode_only")
    assert set(victims_decode) == {("layer.0", 0), ("layer.1", 0)}


def test_create_eviction_loads_custom_module_class_spec():
    """`--expert-cache-eviction-policy module.path:ClassName` -- the
    zero-repo-edit custom-policy loading path `create_eviction` dispatches
    to for any spec containing ':'."""
    mod = types.ModuleType("_expert_cache_test_custom_policy_mod")

    class _TestPolicy(VectorizedEvictionPolicy):
        features = frozenset({"freq"})

        def score(self, keys, f: VictimFeatures, ctx):
            return f.freq

    mod._TestPolicy = _TestPolicy
    sys.modules[mod.__name__] = mod
    try:
        policy = create_eviction(f"{mod.__name__}:_TestPolicy")
        assert isinstance(policy, _TestPolicy)
    finally:
        del sys.modules[mod.__name__]


def test_create_eviction_custom_spec_rejects_missing_class_name():
    with pytest.raises(ValueError, match="module.path:ClassName"):
        create_eviction("some_module:")


def test_create_eviction_custom_spec_rejects_non_eviction_policy_class():
    mod = types.ModuleType("_expert_cache_test_not_a_policy_mod")
    mod.NotAPolicy = object
    sys.modules[mod.__name__] = mod
    try:
        with pytest.raises(ValueError, match="EvictionPolicy subclass"):
            create_eviction(f"{mod.__name__}:NotAPolicy")
    finally:
        del sys.modules[mod.__name__]


def test_lfu_distance_weight_zero_reproduces_plain_lfu():
    """`distance_weight=0` must be a pure passthrough to plain graded-LFU --
    a regression guard for the pre-Phase-5 behavior."""
    plain = LFUEviction(distance_weight=0.0)
    ctx = EvictionContext(cur_layer_idx=10, num_layers=48, tick=100, max_freq=20)
    # layer_idx varies wildly but must have zero effect at w=0.
    r_near = plain.rank(("l", 0), 5, 0, False, 11, ctx)
    r_far = plain.rank(("l", 0), 5, 0, False, 9, ctx)
    assert r_near == r_far == (False, 5 / 20)


def test_lfu_distance_weight_prioritizes_next_layer_over_previous():
    """At layer i, the i-1 experts (just executed, furthest from next use)
    must be more evictable than the i+1 experts (about to run), at equal
    frequency -- the exact intuition requested: least priority weight for
    what was just used, most for what's coming up next."""
    policy = LFUEviction(distance_weight=1.0)
    n = 8
    ctx = EvictionContext(cur_layer_idx=4, num_layers=n, tick=10, max_freq=1)
    prev_layer_rank = policy.rank(("l", 3), 0, 0, False, 3, ctx)  # i-1
    next_layer_rank = policy.rank(("l", 5), 0, 0, False, 5, ctx)  # i+1
    assert prev_layer_rank < next_layer_rank


def test_lru_distance_weight_prioritizes_next_layer_over_previous():
    policy = LRUEviction(distance_weight=1.0)
    n = 8
    ctx = EvictionContext(cur_layer_idx=4, num_layers=n, tick=10, max_freq=1)
    prev_layer_rank = policy.rank(("l", 3), 0, 0, False, 3, ctx)
    next_layer_rank = policy.rank(("l", 5), 0, 0, False, 5, ctx)
    assert prev_layer_rank < next_layer_rank


# ---------------------------------------------------------------------------
# Tier A: single-writer residency + 1/2-wave publish
# ---------------------------------------------------------------------------


def test_waves1_single_pass_resolves_all_needed():
    off, cache, mods = _wire(E=8, pool_experts=8, waves=1)
    topk_ids = torch.tensor([[1, 4], [5, 6], [7, 1]], device=DEVICE)
    yielded = list(off.iter_expert_waves(mods[0], topk_ids))
    assert len(yielded) == 1
    needed = [1, 4, 5, 6, 7]
    assert sorted(_resident_gids(mods[0], 8)) == needed
    _assert_resident_and_correct(mods[0], cache, 0, needed)


def test_waves2_hits_then_misses_each_expert_once():
    off, cache, mods = _wire(E=8, pool_experts=8, waves=2)
    # Pre-resident hits {1,2}; needed {1,2,5,6} -> wave0 hits, wave1 misses.
    cache.load([("layer.0", 1), ("layer.0", 2)], horizon=set())
    topk_ids = torch.tensor([[1, 2], [5, 6]], device=DEVICE)
    seen_per_wave = []
    for _ in off.iter_expert_waves(mods[0], topk_ids):
        seen_per_wave.append(sorted(_resident_gids(mods[0], 8)))
    assert len(seen_per_wave) == 2
    assert seen_per_wave[0] == [1, 2]  # wave 0 resolves only hits
    assert seen_per_wave[1] == [5, 6]  # wave 1 resolves only misses
    # each needed expert resolved in exactly one wave
    assert sorted(seen_per_wave[0] + seen_per_wave[1]) == [1, 2, 5, 6]
    _assert_resident_and_correct(mods[0], cache, 0, [5, 6])


@requires_cuda
def test_waves2_mixed_hits_misses_times_each_wave_separately():
    """The compute-timing sample for a mixed hits+misses step under waves=2
    must bracket each wave's compute separately (one (start, end) pair per
    wave), so the wait for the miss-copy between wave 0 and wave 1 is never
    included in the measured compute time -- that wait used to get folded
    into a single start/end bracket spanning both waves, inflating
    `_layer_time_ema` by roughly 2x and making `_transfer_budget` overestimate
    available prefetch slack."""
    off, cache, mods = _wire(E=8, pool_experts=8, waves=2)
    cache.load([("layer.0", 1), ("layer.0", 2)], horizon=set())
    topk_ids = torch.tensor([[1, 2], [5, 6]], device=DEVICE)
    list(off.iter_expert_waves(mods[0], topk_ids))

    pending = off._pending_timing["layer.0"]
    assert len(pending) == 1
    _, _, events = pending[0]
    assert len(events) == 2  # one pair for wave 0 (hits), one for wave 1 (misses)


def test_waves2_no_hits_degenerates_to_single_wave():
    off, _, mods = _wire(E=8, pool_experts=8, waves=2)
    topk_ids = torch.tensor([[4, 5]], device=DEVICE)
    yielded = list(off.iter_expert_waves(mods[0], topk_ids))
    assert len(yielded) == 1
    assert sorted(_resident_gids(mods[0], 8)) == [4, 5]


# ---------------------------------------------------------------------------
# Tier A: eviction safety + graded policy + memory accounting
# ---------------------------------------------------------------------------


def test_load_never_evicts_pinned_current_step():
    # Pool holds exactly one layer. 6 pinned needs + 2 unpinned stragglers.
    off, cache, _ = _wire(E=8, pool_experts=8)
    cache.load([("layer.0", g) for g in range(6)], horizon=set())  # will pin these
    cache.load([("layer.1", 90 % 8), ("layer.1", 91 % 8)], horizon=set())  # unpinned
    # mark the 6 layer-0 experts as the current step's working set
    cache.pin_step({("layer.0", g) for g in range(6)})
    before_unpinned = {
        cache.slot_to_key[s]
        for s in range(8)
        if cache.slot_to_key[s] is not None
        and cache.slot_to_key[s][0] == "layer.1"
    }
    # need 2 new slots -> must evict, and may only take the 2 unpinned ones
    cache.load([("layer.0", 6), ("layer.0", 7)], horizon=set())
    for g in range(8):
        assert cache.is_resident("layer.0", g), f"pinned/new expert {g} was evicted"
    assert not (before_unpinned & set(cache.key_to_slot)), (
        "expected the unpinned stragglers to be the eviction victims"
    )


def test_only_current_step_is_protected_from_eviction():
    """Only `_step_pinned` (the current step's working set) restricts
    eviction now -- there is no separate "always-on" protection tier any
    more (removed per request: the only limit on eviction is the current
    step's needs; every other resident expert, including ones warmed via
    `_always_on_experts`, is fair game)."""
    off, cache, _ = _wire(E=8, pool_experts=4)
    cache.load([("layer.0", 0)], horizon=set())
    cache.load([("layer.1", g) for g in range(1, 4)], horizon=set())
    # bump everything except ("layer.0", 0) so it is uniquely least-frequent
    # and therefore the deterministic LFU eviction victim.
    for g in range(1, 4):
        cache.bump("layer.1", [g])
    cache.pin_step(set())
    cache.load([("layer.1", 4)], horizon=set())
    assert not cache.is_resident("layer.0", 0), (
        "no protection tier survives outside _step_pinned any more"
    )


def test_graded_eviction_protects_horizon_as_last_resort():
    off, cache, _ = _wire(E=8, pool_experts=4)
    # Two non-horizon (freq bumped high) + two horizon (low freq) resident.
    cache.load(
        [("layer.0", 0), ("layer.0", 1), ("layer.1", 2), ("layer.1", 3)],
        horizon=set(),
    )
    cache.freq[("layer.0", 0)] = 9
    cache.freq[("layer.0", 1)] = 9
    horizon = {("layer.1", 2), ("layer.1", 3)}
    # Need 2 victims: high-freq non-horizon should still be picked before the
    # low-freq horizon experts (horizon = last resort).
    victims = cache._pick_victims(2, horizon, cur_layer_idx=0)
    assert set(victims) == {("layer.0", 0), ("layer.0", 1)}


def test_horizon_protected_as_last_resort_under_all_policies():
    """LRU and MRU must also keep horizon experts as a last resort, not just
    LFU (the only policy this was previously tested against)."""
    for eviction in (LRUEviction(), MRUEviction()):
        off, cache, _ = _wire(E=8, pool_experts=4)
        cache.eviction = eviction
        cache.load(
            [("layer.0", 0), ("layer.0", 1), ("layer.1", 2), ("layer.1", 3)],
            horizon=set(),
        )
        # Recency-bump the non-horizon pair so they are not the "oldest"
        # candidates either -- isolates the horizon tier from recency.
        cache.bump("layer.0", [0, 1])
        horizon = {("layer.1", 2), ("layer.1", 3)}
        victims = cache._pick_victims(2, horizon, cur_layer_idx=0)
        assert set(victims) == {("layer.0", 0), ("layer.0", 1)}, eviction


def test_mru_pick_victims_evicts_unconfirmed_prefetch_first():
    """P7.14 end-to-end: with both pool slots occupied, a genuinely-used
    expert must survive eviction over a same-pool key that was merely
    `load()`-ed (like a prefetch) and never bumped since -- exercising the
    real `_pick_victims` -> `_pick_victims_fast` wiring, not just `rank()`
    in isolation."""
    off, cache, _ = _wire(E=8, pool_experts=2)
    cache.eviction = MRUEviction()
    cache.load([("layer.0", 0)], horizon=set())
    cache.bump("layer.0", [0])  # confirmed real hit: last_used=1
    cache.load([("layer.1", 1)], horizon=set())  # never bumped since loaded
    # Advance the clock via an unrelated, non-resident key so ("layer.0", 0)'s
    # last_used=1 reads as clearly stale, isolating the effect under test.
    for _ in range(10):
        cache.bump("layer.0", [7])
    victims = cache._pick_victims(1, horizon=set(), cur_layer_idx=0)
    assert victims == [("layer.1", 1)]


def test_pool_exhausted_when_all_pinned_raises():
    off, cache, _ = _wire(E=4, pool_experts=4)
    cache.load([("layer.0", g) for g in range(4)], horizon=set())
    cache.pin_step({("layer.0", g) for g in range(4)})
    with pytest.raises(RuntimeError, match="pool exhausted"):
        cache.load([("layer.1", 0)], horizon=set())


def test_freq_is_global_and_survives_an_evict_reload_cycle():
    """`freq` is keyed globally (all layers, hit+miss via `bump`), never reset
    or deleted on eviction -- so a cold-then-hot-again expert's history isn't
    lost while it's non-resident."""
    off, cache, _ = _wire(E=8, pool_experts=4)
    cache.load([("layer.0", 0)], horizon=set())
    cache.bump("layer.0", [0])
    cache.bump("layer.0", [0])
    cache.bump("layer.0", [0])
    assert cache.freq[("layer.0", 0)] == 3

    # Fill the rest of the pool with keys bumped MORE, so ("layer.0", 0) is
    # the globally least-frequent resident -- the deterministic LFU victim
    # once one more slot is needed.
    cache.load([("layer.1", g) for g in range(3)], horizon=set())
    for g in range(3):
        for _ in range(5):
            cache.bump("layer.1", [g])
    cache.load([("layer.1", 3)], horizon=set())  # pool full -> forces 1 eviction
    assert not cache.is_resident("layer.0", 0)
    assert cache.freq[("layer.0", 0)] == 3, "freq must survive eviction, not reset"

    # Reload it -- prior history must still be there, now incremented further.
    cache.load([("layer.0", 0)], horizon=set())
    cache.bump("layer.0", [0])
    assert cache.freq[("layer.0", 0)] == 4


def test_memory_accounting_independent_of_routing():
    off, cache, mods = _wire(E=8, pool_experts=5)
    # P7.4 (structural): only the pool (5 slots) is GPU-resident, each row 16 B.
    assert cache.resident_bytes() == 5 * (4 * 2 * 2)
    before = cache.resident_bytes()
    list(off.iter_expert_waves(mods[0], torch.tensor([[0, 1, 2, 3]], device=DEVICE)))
    assert cache.resident_bytes() == before  # pool size fixed regardless of load


# ---------------------------------------------------------------------------
# Tier A: transfer budget + prefetch scheduling
# ---------------------------------------------------------------------------


def test_batch_bucket_prefill_vs_decode_without_forward_context():
    off, _, _ = _wire()
    assert off._batch_bucket(torch.zeros(1, 2, device=DEVICE)) == "decode"
    assert off._batch_bucket(torch.zeros(32, 2, device=DEVICE)) == "prefill"


def test_batch_bucket_uses_runner_split_for_verified_drafts():
    """Phase 7: a verify step runs 1 + K rows per decode request; once the
    runner sets the split, row counts no longer decide the bucket."""
    off, _, _ = _wire()
    off.set_step_has_prefill(False)
    assert off._batch_bucket(torch.zeros(28, 2, device=DEVICE)) == "decode"
    off.set_step_has_prefill(True)
    assert off._batch_bucket(torch.zeros(1, 2, device=DEVICE)) == "prefill"


def test_transfer_budget_zero_until_warmed_then_sizes_to_free_window():
    """The budget is 0 until the compute EMA warms, then sizes to the
    copy-free window (last-wave compute + gap). `num_misses` no longer
    subtracts from it -- the reactive misses are excluded by construction
    (they finish before the last wave starts), so the budget is independent
    of how many misses this step had."""
    off, _, _ = _wire()
    off._t_per_expert_ms = 1.0
    off._layer_time_ema["prefill"] = None  # not warmed -> no speculation
    assert off._transfer_budget("prefill", num_tokens=100, num_misses=10) == 0
    off._layer_time_ema["prefill"] = 0.5  # falls back to this until last-wave warms
    # A huge miss count must NOT zero the budget any more.
    many = off._transfer_budget("prefill", num_tokens=100, num_misses=200)
    none = off._transfer_budget("prefill", num_tokens=100, num_misses=0)
    assert many > 0
    assert many == none  # budget independent of num_misses


def test_transfer_budget_sizes_to_last_wave_not_total_compute():
    """Once the last-wave EMA is warm, the budget uses it (the copy-free
    window is only the last wave's compute + gap), NOT the full-step compute
    EMA -- so a small last wave caps the budget below what total compute
    would allow, even when total compute is large."""
    off, _, _ = _wire()
    off._t_per_expert_ms = 1.0
    off._layer_time_ema["prefill"] = 1.0  # large total-step compute
    off._last_wave_time_ema["prefill"] = 0.1  # but the last wave is small
    budget = off._transfer_budget("prefill", num_tokens=100, num_misses=0)
    # window = last_wave(0.1) * 100 * 0.9 safety = 9 experts, not 90.
    assert budget == 9


def test_consume_timing_tracks_last_wave_separately():
    """`_consume_timing` must feed BOTH the total-compute EMA (sum of all
    waves) and the last-wave EMA (only the final wave's pair)."""
    off, _, _ = _wire()
    wave0 = (_FakeEvent(ready=True, elapsed=3.0), _FakeEvent(ready=True))
    wave1 = (_FakeEvent(ready=True, elapsed=1.0), _FakeEvent(ready=True))
    off._pending_timing["layer.0"] = deque([("decode", 1, [wave0, wave1])])
    off._consume_timing("layer.0")
    assert off._layer_time_ema["decode"] == pytest.approx(4.0)  # 3+1 summed
    assert off._last_wave_time_ema["decode"] == pytest.approx(1.0)  # last only


def test_transfer_budget_includes_interlayer_gap_ema():
    """`_transfer_budget` must count the measured inter-layer gap (attention
    + other non-MoE work between this layer's prefetch decision and the next
    layer's need) as additional available slack, not just this layer's own
    compute time -- that gap was previously invisible/unused."""
    off, _, _ = _wire()
    off._t_per_expert_ms = 1.0
    off._layer_time_ema["prefill"] = 0.1  # 100*0.1=10ms window from compute alone
    without_gap = off._transfer_budget("prefill", num_tokens=100, num_misses=0)
    off._layer_gap_ema["prefill"] = 50.0  # a large measured inter-layer gap
    with_gap = off._transfer_budget("prefill", num_tokens=100, num_misses=0)
    assert with_gap > without_gap


def test_consume_gap_timing_retries_unready_sample_instead_of_discarding():
    off, _, _ = _wire()
    start, end = _FakeEvent(ready=False, elapsed=5.0), _FakeEvent(ready=False)
    off._pending_gap_timing.append(("decode", start, end))

    off._consume_gap_timing()
    assert off._gap_resolved_count["decode"] == 0
    assert len(off._pending_gap_timing) == 1
    assert off._layer_gap_ema["decode"] is None

    end.ready = True
    off._consume_gap_timing()
    assert off._gap_resolved_count["decode"] == 1
    assert len(off._pending_gap_timing) == 0
    assert off._layer_gap_ema["decode"] == pytest.approx(5.0)


@requires_cuda
def test_iter_expert_waves_measures_real_interlayer_gap():
    """Two consecutive `iter_expert_waves` calls (as happens once per layer
    in a real forward pass) must produce one resolved gap sample spanning
    from the first call's prefetch-issue point to the second call's entry."""
    off, cache, mods = _wire(num_layers=2, E=8, pool_experts=8, waves=1)
    list(off.iter_expert_waves(mods[0], torch.tensor([[0, 1]], device=DEVICE)))
    assert off._last_step_done_ev is not None
    list(off.iter_expert_waves(mods[1], torch.tensor([[2, 3]], device=DEVICE)))
    torch.cuda.synchronize()
    off._consume_gap_timing()
    assert off._gap_resolved_count["decode"] == 1
    assert off._layer_gap_ema["decode"] is not None
    assert off._layer_gap_ema["decode"] >= 0.0


def test_effective_transfer_rate_falls_back_to_startup_calibration():
    """Before any real transfer has been measured (`real_ms_per_expert_ema`
    is None), `_transfer_budget` must use the once-at-startup calibration."""
    off, cache, _ = _wire()
    off._t_per_expert_ms = 2.0
    assert cache.real_ms_per_expert_ema is None
    assert off._effective_t_per_expert_ms() == 2.0


def test_effective_transfer_rate_prefers_live_ema_once_measured():
    """Once real transfers have been measured, the live EMA -- not the
    once-at-startup snapshot -- must drive the budget calculation (fixes the
    measured ~16% overestimate from the once-at-startup calibration, exp12)."""
    off, cache, _ = _wire()
    off._t_per_expert_ms = 2.0  # stale/inaccurate startup calibration
    cache.real_ms_per_expert_ema = 0.5  # live-measured, much faster
    assert off._effective_t_per_expert_ms() == 0.5

    off._layer_time_ema["prefill"] = 1.0
    # 100 tokens * 1.0ms = 100ms compute; 10 misses * 0.5ms = 5ms transfer.
    # Using the stale 2.0ms/expert instead would compute t_miss=20ms and a
    # smaller budget -- confirm the live rate, not the stale one, is used.
    budget_live = off._transfer_budget("prefill", num_tokens=100, num_misses=10)
    cache.real_ms_per_expert_ema = None  # revert to the stale calibration
    budget_stale = off._transfer_budget("prefill", num_tokens=100, num_misses=10)
    assert budget_live > budget_stale


@requires_cuda
def test_drain_transfer_timing_updates_live_ema():
    """`drain_transfer_timing` must update `real_ms_per_expert_ema` (not just
    the lifetime sum/count) from a real, resolved `load()`."""
    off, cache, mods = _wire(E=8, pool_experts=8, waves=1)
    assert cache.real_ms_per_expert_ema is None
    cache.load([("layer.0", 3), ("layer.0", 4)], horizon=set())
    torch.cuda.synchronize()
    cache.drain_transfer_timing()
    assert cache.real_ms_per_expert_ema is not None
    assert cache.real_ms_per_expert_ema >= 0.0


# ---------------------------------------------------------------------------
# Tier A: compute-timing accuracy diagnostics (never-discard redesign)
# ---------------------------------------------------------------------------


class _FakeEvent:
    """Deterministic stand-in for a CUDA event -- avoids racing real GPU
    timing to exercise the not-ready-yet / now-ready code paths."""

    def __init__(self, ready: bool, elapsed: float = 1.0):
        self.ready = ready
        self._elapsed = elapsed

    def query(self) -> bool:
        return self.ready

    def elapsed_time(self, _other) -> float:
        return self._elapsed


def test_consume_timing_retries_unready_sample_instead_of_discarding():
    """The redesigned `_pending_timing` must retry a not-yet-resolved sample
    on the next call rather than silently dropping it -- the bug the old
    single-slot (plain dict, overwritten each call) design had."""
    off, _, _ = _wire()
    start, end = _FakeEvent(ready=False), _FakeEvent(ready=False)
    off._pending_timing["layer.0"] = deque([("decode", 4, [(start, end)])])

    off._consume_timing("layer.0")
    assert off._timing_resolved_count["decode"] == 0
    assert len(off._pending_timing["layer.0"]) == 1  # retried, not discarded
    assert off._layer_time_ema["decode"] is None

    end.ready = True  # the "GPU work" has now completed
    off._consume_timing("layer.0")
    assert off._timing_resolved_count["decode"] == 1
    assert len(off._pending_timing["layer.0"]) == 0
    assert off._layer_time_ema["decode"] == pytest.approx(1.0 / 4)


@requires_cuda
def test_pending_timing_write_site_detects_would_have_discarded():
    """If a prior compute-timing sample for a layer is still unresolved when
    a new one is about to be recorded, the OLD single-slot design would have
    silently overwritten (discarded) it. Verify the new design instead
    retries the old sample AND counts the near-miss."""
    off, cache, mods = _wire(E=8, pool_experts=8, waves=1)
    stuck_start, stuck_end = _FakeEvent(ready=False), _FakeEvent(ready=False)
    off._pending_timing["layer.0"] = deque([("decode", 1, [(stuck_start, stuck_end)])])

    list(off.iter_expert_waves(mods[0], torch.tensor([[0, 1]], device=DEVICE)))

    pending = off._pending_timing["layer.0"]
    # not discarded
    assert any(stuck_end in (e for _, e in entry[2]) for entry in pending)
    assert off._timing_would_have_discarded_count["decode"] == 1


@requires_cuda
def test_drain_transfer_timing_accumulates_real_load_time():
    """A real `load()` call's returned event, once resolved, must feed
    `real_transfer_ms_sum`/`real_transfer_expert_count` -- the live
    counterpart to the once-at-startup PCIe calibration."""
    off, cache, mods = _wire(E=8, pool_experts=8, waves=1)
    assert cache.real_transfer_expert_count == 0
    ev = cache.load([("layer.0", 3), ("layer.0", 4)], horizon=set())
    assert ev is not None
    torch.cuda.synchronize()  # let the real H2D copy actually complete
    cache.drain_transfer_timing()
    assert cache.real_transfer_expert_count == 2
    assert cache.real_transfer_ms_sum >= 0.0


def test_timing_diagnostics_exposed_in_get_stats():
    off, _, _ = _wire()
    off._pending_timing["layer.0"] = deque(
        [("decode", 2, [(_FakeEvent(ready=True, elapsed=2.0), _FakeEvent(ready=True))])]
    )
    off._consume_timing("layer.0")
    stats = off.get_stats()
    assert stats["decode"]["resolved"] == 1
    assert stats["decode"]["would_have_discarded"] == 0
    assert stats["decode"]["current_ema_ms_per_token"] == pytest.approx(1.0)
    assert "transfer_calibration" in stats
    assert stats["transfer_calibration"]["real_sample_experts"] == 0


def test_horizon_keys_only_upcoming_layers():
    off, _, _ = _wire(num_layers=4, predict_k=2, prefetch_horizon=2)
    keys = off._horizon_keys(cur_idx=1)  # layers 2,3
    assert keys == {("layer.2", 0), ("layer.2", 1), ("layer.3", 0), ("layer.3", 1)}
    # Cyclic: the last layer's horizon wraps into the *next* forward pass's
    # early layers (decode runs layer N-1 then layer 0 back-to-back, so this
    # is a real prefetch opportunity, not a bug).
    assert off._horizon_keys(cur_idx=3) == {
        ("layer.0", 0),
        ("layer.0", 1),
        ("layer.1", 0),
        ("layer.1", 1),
    }


def test_horizon_keys_wraps_cyclically_from_last_layer():
    off, _, _ = _wire(num_layers=3, predict_k=1, prefetch_horizon=1)
    # cur_idx=2 is the last layer; horizon of 1 wraps to layer 0 of the next pass.
    assert off._horizon_keys(cur_idx=2) == {("layer.0", 0)}


def test_horizon_keys_caps_at_num_layers_minus_one_never_revisits_cur_idx():
    off, _, _ = _wire(num_layers=3, predict_k=1, prefetch_horizon=10)
    # prefetch_horizon (10) far exceeds num_layers-1 (2); must cap rather than
    # wrap all the way back around to predicting cur_idx itself.
    assert off._upcoming_layers(cur_idx=0) == [1, 2]
    assert off._horizon_keys(cur_idx=0) == {("layer.1", 0), ("layer.2", 0)}


def test_upcoming_layers_empty_for_single_layer_model():
    off, _, _ = _wire(num_layers=1, predict_k=1, prefetch_horizon=1)
    assert off._upcoming_layers(cur_idx=0) == []


def test_prefetch_skips_already_resident_and_loads_predicted():
    off, cache, mods = _wire(
        num_layers=2, E=8, pool_experts=8, waves=1, predict_k=3, prefetch_horizon=1
    )
    # Force a positive budget.
    off._t_per_expert_ms = 0.001
    off._layer_time_ema["decode"] = 1.0
    # Predicted for layer.1 = {0,1,2}; make {0} already resident (promote-on-hit skip).
    cache.load([("layer.1", 0)], horizon=set())
    # Single-token (decode) step: P7.3 bypasses predict_k-based prediction
    # entirely for "prefill" steps (see test_prefetch_loaded_bucketed_by_
    # triggering_step for that behavior instead), and this test is
    # specifically about predict_k-driven prediction + promote-on-hit skip.
    list(off.iter_expert_waves(mods[0], torch.zeros(1, 2, dtype=torch.long, device=DEVICE)))
    assert cache.is_resident("layer.1", 1)
    assert cache.is_resident("layer.1", 2)
    assert off.prefetch_loaded == 2  # expert 0 was already resident, not re-loaded


def test_prefetch_budget_zero_counted(monkeypatch):
    """`_transfer_budget` returning 0 (no slack) is a distinct diagnostic
    bucket from either candidates-ran-out or budget-hit-the-ceiling -- no
    candidates were even considered."""
    off, cache, mods = _wire(
        num_layers=2, E=8, pool_experts=8, predict_k=3, prefetch_horizon=1
    )
    monkeypatch.setattr(off, "_transfer_budget", lambda *a, **k: 0)
    off._issue_prefetch(
        "decode",
        "unclassified",
        num_tokens=1,
        num_misses=0,
        predicted=[("layer.1", 0)],
        cur_layer_idx=0,
    )
    assert off.prefetch_budget_zero["decode"] == 1
    assert off.prefetch_queue_exhausted["decode"] == 0
    assert off.prefetch_budget_limited["decode"] == 0
    assert off.get_stats()["decode"]["budget_zero"] == 1


def test_prefetch_queue_exhausted_when_candidates_run_out_first(monkeypatch):
    """Budget far exceeds the candidate count -> the queue empties before the
    budget ceiling is ever hit. More budget would NOT have changed the
    outcome this step."""
    off, cache, mods = _wire(
        num_layers=2, E=8, pool_experts=8, predict_k=3, prefetch_horizon=1
    )
    monkeypatch.setattr(off, "_transfer_budget", lambda *a, **k: 100)
    predicted = [("layer.1", 0), ("layer.1", 1)]
    off._issue_prefetch(
        "decode",
        "unclassified",
        num_tokens=1,
        num_misses=0,
        predicted=predicted,
        cur_layer_idx=0,
    )
    assert off.prefetch_queue_exhausted["decode"] == 1
    assert off.prefetch_budget_limited["decode"] == 0
    assert off.prefetch_loaded == 2
    stats = off.get_stats()["decode"]
    assert stats["queue_exhausted"] == 1
    assert stats["avg_budget"] == 100.0


def test_prefetch_budget_limited_when_ceiling_hit_first(monkeypatch):
    """Budget is smaller than the candidate count -> the ceiling is hit while
    candidates remain. This is the "more budget would help" signal."""
    off, cache, mods = _wire(
        num_layers=2, E=8, pool_experts=8, predict_k=3, prefetch_horizon=1
    )
    monkeypatch.setattr(off, "_transfer_budget", lambda *a, **k: 1)
    predicted = [("layer.1", 0), ("layer.1", 1), ("layer.1", 2)]
    off._issue_prefetch(
        "decode",
        "unclassified",
        num_tokens=1,
        num_misses=0,
        predicted=predicted,
        cur_layer_idx=0,
    )
    assert off.prefetch_budget_limited["decode"] == 1
    assert off.prefetch_queue_exhausted["decode"] == 0
    assert off.prefetch_loaded == 1  # only 1 of 3 candidates got through


# ---------------------------------------------------------------------------
# Tier A: bucketed hit-rate / prefetch-ratio instrumentation
# ---------------------------------------------------------------------------


def test_bucketed_hits_misses_land_in_correct_bucket():
    off, cache, mods = _wire(E=8, pool_experts=8, waves=1)
    cache.load([("layer.0", 0)], horizon=set())  # pre-resident hit
    # decode step: single token, needs {0 (hit), 1 (miss)}.
    list(off.iter_expert_waves(mods[0], torch.tensor([[0, 1]], device=DEVICE)))
    assert off.bucket_stats["decode"] == {"hits": 1, "misses": 1, "prefetch_loaded": 0}
    assert off.bucket_stats["prefill"] == {"hits": 0, "misses": 0, "prefetch_loaded": 0}
    # prefill step (many tokens): needs {2,3,4} (all misses).
    list(
        off.iter_expert_waves(
            mods[0], torch.tensor([[2], [3], [4]] * 8, device=DEVICE)
        )
    )
    assert off.bucket_stats["prefill"]["misses"] == 3
    assert off.bucket_stats["decode"] == {"hits": 1, "misses": 1, "prefetch_loaded": 0}


def test_get_stats_bucket_hit_rate_and_prefetch_ratio():
    off, cache, mods = _wire(E=8, pool_experts=8, waves=1)
    off.bucket_stats["prefill"] = {"hits": 3, "misses": 1, "prefetch_loaded": 4}
    stats = off.get_stats()
    pf = stats["prefill"]
    assert pf["hit_rate"] == pytest.approx(3 / 4)  # 3 hits / (3 hits + 1 miss)
    assert pf["prefetch_ratio"] == pytest.approx(4 / 5)  # 4 prefetch / (1 miss + 4 prefetch)
    assert stats["decode"]["hit_rate"] == 0.0  # no traffic yet -> 0, not NaN/error


def test_prefetch_loaded_bucketed_by_triggering_step():
    # pool_experts > E: P7.3 makes a "prefill" step prefetch *every* expert of
    # the upcoming layer (not just `predict_k`), so the pool needs room for
    # that full set (E) plus layer.0's own single resident expert.
    off, cache, mods = _wire(
        num_layers=2, E=8, pool_experts=16, waves=1, predict_k=3, prefetch_horizon=1
    )
    off._t_per_expert_ms = 0.001
    off._layer_time_ema["prefill"] = 1.0
    # A 32-token step (bucketed "prefill" by the no-forward-context heuristic)
    # triggers the prefetch; the loaded experts must be attributed to "prefill".
    list(off.iter_expert_waves(mods[0], torch.zeros(32, 2, dtype=torch.long, device=DEVICE)))
    assert off.bucket_stats["prefill"]["prefetch_loaded"] == off.prefetch_loaded
    assert off.bucket_stats["decode"]["prefetch_loaded"] == 0


def test_predict_called_once_per_step_even_when_prefetch_fires():
    """The predictor is queried exactly once per (layer, step): the
    eviction-protection horizon and the prefetch queue share that one call,
    not one each. Matters for a costly predictor (e.g. the hybrid MLP whose
    predict() forces a GPU sync) -- a second call would double its overhead."""

    class _CountingPredictor(ExpertPredictor):
        def __init__(self):
            self.calls = 0

        def predict(self, layer_idx: int, k: int) -> list[int]:
            self.calls += 1
            return list(range(k))

    off, cache, mods = _wire(
        num_layers=2, E=8, pool_experts=8, waves=1, predict_k=3, prefetch_horizon=1
    )
    off.predictor = _CountingPredictor()
    # Force a positive transfer budget so _issue_prefetch actually runs its
    # queue-building path (the second historical predict() call site).
    off._t_per_expert_ms = 0.001
    off._layer_time_ema["decode"] = 1.0
    # Single-token (decode) step: P7.3 bypasses the predictor entirely for
    # "prefill" steps, which would make `calls` stay 0 -- this test is
    # specifically about the predictor being queried at most once per step.
    list(off.iter_expert_waves(mods[0], torch.zeros(1, 2, dtype=torch.long, device=DEVICE)))
    # prefetch_horizon=1 -> exactly one upcoming layer -> exactly one predict().
    assert off.predictor.calls == 1


def test_periodic_stats_log_fires_only_on_layer_zero_at_interval(monkeypatch):
    off, cache, mods = _wire(num_layers=3, E=8, pool_experts=8, waves=1)
    off._STATS_LOG_INTERVAL = 2
    calls = []
    monkeypatch.setattr(off, "_log_stats_line", lambda: calls.append(off._pass_count))
    topk = torch.tensor([[0, 1]], device=DEVICE)
    for _ in range(2):  # two full passes over all 3 layers
        for m in mods:
            list(off.iter_expert_waves(m, topk))
    assert off._pass_count == 2  # only layer-0 calls increment the pass counter
    assert calls == [2]  # logged once, at pass 2 (the interval)


# ---------------------------------------------------------------------------
# Tier B: numerical equality via the real cache.publish path (CUDA)
# ---------------------------------------------------------------------------


class _MoEModule(nn.Module):
    """Fake routed-experts holding both fused-MoE weight params on device."""

    def __init__(self, layer_name, E, w1_shape, w2_shape):
        super().__init__()
        self.layer_name = layer_name
        self.global_num_experts = E
        self.local_num_experts = E
        self.register_parameter(
            "w13_weight",
            nn.Parameter(torch.zeros(1, *w1_shape, device=DEVICE), requires_grad=False),
        )
        self.register_parameter(
            "w2_weight",
            nn.Parameter(torch.zeros(1, *w2_shape, device=DEVICE), requires_grad=False),
        )


def _run_moe_production_path(
    x, w1, w2, tw, ti, global_num_experts, expert_map, top_k
):
    """Replicates `TritonExperts.apply()`'s actual assignment path (the one
    `ExpertCacheOffloader` is validated against via `_validate_kernel_support`)
    -- `_prepare_expert_assignment(..., ignore_invalid_experts=False)`, the
    default -- rather than going through the top-level `fused_experts()`
    convenience wrapper, which hardcodes `ignore_invalid_experts=True`. That
    flag controls two DIFFERENT low-level code paths for resolving
    `expert_map`: `True` passes it straight into the `moe_align_block_size`
    CUDA op, which (empirically verified) assumes a dense/small local index
    range and silently produces garbage for arbitrary local indices (e.g. our
    scattered pool slots); `False` (production's default) resolves it via a
    plain `expert_ids = expert_map[expert_ids]` gather afterward, which is
    correct for ANY local index. Using the wrong one here would validate a
    kernel path this offloader never actually exercises."""
    import triton.language as tl

    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _get_config_dtype_str,
        _prepare_expert_assignment,
        dispatch_fused_moe_kernel,
        try_get_optimal_moe_config,
    )

    num_tokens = x.shape[0]
    N, K = w1.shape[1], w2.shape[1]
    inter = N // 2
    dtype = x.dtype
    compute_type = {
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
        torch.float32: tl.float32,
    }[dtype]

    config_dtype = _get_config_dtype_str(
        use_fp8_w8a8=False, use_int8_w8a16=False, use_int4_w4a16=False, dtype=dtype
    )
    config = try_get_optimal_moe_config(
        w1.size(), w2.size(), top_k, config_dtype, num_tokens, block_shape=None
    )
    sorted_token_ids, expert_ids, num_tokens_post_padded = _prepare_expert_assignment(
        ti, config, num_tokens, top_k, global_num_experts, expert_map,
        ignore_invalid_experts=False,
    )

    cache13 = torch.empty(
        num_tokens * top_k * max(N, K), device=x.device, dtype=dtype
    )
    intermediate_cache1 = cache13[: num_tokens * top_k * N].view(num_tokens, top_k, N)
    intermediate_cache3 = cache13[: num_tokens * top_k * K].view(num_tokens, top_k, K)
    intermediate_cache2 = torch.empty(
        (num_tokens * top_k, inter), device=x.device, dtype=dtype
    )

    dispatch_fused_moe_kernel(
        x, w1, intermediate_cache1, None, None, None, tw,
        sorted_token_ids, expert_ids, num_tokens_post_padded, False, top_k, config,
        compute_type=compute_type, use_fp8_w8a8=False, use_int8_w8a8=False,
        use_int8_w8a16=False, use_int4_w4a16=False, per_channel_quant=False,
        block_shape=None, B_bias=None,
    )
    act_out = (
        F.silu(intermediate_cache1[..., :inter]) * intermediate_cache1[..., inter:]
    )
    intermediate_cache2.copy_(act_out.reshape(-1, inter))

    dispatch_fused_moe_kernel(
        intermediate_cache2, w2, intermediate_cache3, None, None, None, tw,
        sorted_token_ids, expert_ids, num_tokens_post_padded, True, 1, config,
        compute_type=compute_type, use_fp8_w8a8=False, use_int8_w8a8=False,
        use_int8_w8a16=False, use_int4_w4a16=False, per_channel_quant=False,
        block_shape=None, B_bias=None,
    )
    return intermediate_cache3.sum(dim=1)


@requires_cuda
@pytest.mark.parametrize("waves", [1, 2])
def test_pool_wave_sum_equals_full_residency(waves):
    """Driving the real cache: experts sit at non-identity, scattered pool
    slots; each wave's `publish()` points params at the pool directly and
    resolves `_expert_map` to those slots (P7.4 structural -- no gather), and
    summing the per-wave kernel outputs (via the production assignment path,
    see `_run_moe_production_path`) equals the single full-residency output
    -- for both wave modes."""
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    torch.manual_seed(0)
    num_tokens, hidden, inter = 64, 128, 128
    E, top_k, pool_experts = 8, 2, 20
    dtype = torch.float16

    x = torch.randn(num_tokens, hidden, device=DEVICE, dtype=dtype)
    w1 = torch.randn(E, 2 * inter, hidden, device=DEVICE, dtype=dtype) / 10
    w2 = torch.randn(E, hidden, inter, device=DEVICE, dtype=dtype) / 10
    logits = torch.randn(num_tokens, E, device=DEVICE, dtype=torch.float32)
    tw, ti = torch.topk(torch.softmax(logits, dim=-1), top_k)
    tw, ti = tw.to(dtype), ti.to(torch.int32)

    reference = fused_experts(x, w1, w2, tw, ti, global_num_experts=E).float()

    module = _MoEModule("layer.0", E, w1.shape[1:], w2.shape[1:])
    cache = _GlobalExpertCache(
        param_names=["w13_weight", "w2_weight"],
        pool_experts=pool_experts,
        global_num_experts=E,
        device=DEVICE,
        eviction=LFUEviction(),
        per_expert_bytes=(w1[0].numel() + w2[0].numel()) * 2,
    )
    # A decoy first layer occupies slots 0..E-1 so layer.0's experts land at
    # non-identity slots E..2E-1 — exercising the pool-slot indirection.
    decoy = _MoEModule("decoy", E, w1.shape[1:], w2.shape[1:])
    cache.register_layer(
        "decoy",
        decoy,
        {"w13_weight": torch.zeros_like(w1), "w2_weight": torch.zeros_like(w2)},
        0,
    )
    cache.register_layer(
        "layer.0", module, {"w13_weight": w1.clone(), "w2_weight": w2.clone()}, 1
    )
    cache.build_pool()
    cache.load([("decoy", g) for g in range(E)], horizon=set())
    cache.load([("layer.0", g) for g in range(E)], horizon=set())
    assert cache.key_to_slot[("layer.0", 0)] != 0  # genuinely scattered

    needed = list(range(E))
    wave_groups = [needed] if waves == 1 else [needed[: E // 2], needed[E // 2 :]]

    summed = torch.zeros_like(reference)
    for group in wave_groups:
        cache.publish("layer.0", group)
        torch.cuda.synchronize()
        summed += _run_moe_production_path(
            x,
            module.w13_weight.data,
            module.w2_weight.data,
            tw,
            ti,
            E,
            module._expert_map,
            top_k,
        ).float()

    torch.testing.assert_close(summed, reference, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# Phase 7: P7.3 (prefill stream-ahead), P7.5 (fixed+marginal transfer fit)
# ---------------------------------------------------------------------------


def test_prefill_bypasses_predictor_and_uses_full_expert_range():
    """P7.3: a "prefill"-bucketed step must not call the predictor at all
    (prediction is worthless when a chunk touches ~every expert anyway, and
    the MLP forward is pure waste on a large token count) and must instead
    treat every expert of the upcoming layer as a horizon/prefetch
    candidate."""

    class _CountingPredictor(ExpertPredictor):
        def __init__(self):
            self.calls = 0

        def predict(self, layer_idx: int, k: int) -> list[int]:
            self.calls += 1
            return list(range(k))

    off, cache, mods = _wire(
        num_layers=2, E=4, pool_experts=8, waves=1, predict_k=1, prefetch_horizon=1
    )
    off.predictor = _CountingPredictor()
    off._t_per_expert_ms = 0.001
    off._layer_time_ema["prefill"] = 1.0
    # 32 tokens with no forward context -> bucketed "prefill".
    topk_ids = torch.zeros(32, 2, dtype=torch.long, device=DEVICE)
    list(off.iter_expert_waves(mods[0], topk_ids))
    assert off.predictor.calls == 0, "predictor must be bypassed during prefill"
    # All E=4 experts of layer.1 (not just predict_k=1) must be horizon/
    # prefetch candidates -- verified indirectly via residency after a
    # prefetch-permitting budget.
    for g in range(4):
        assert cache.is_resident("layer.1", g), f"expert {g} should be prefetched"


def test_prefill_full_range_respects_predict_k_zero_disable():
    """`predict_k=0` (prediction explicitly disabled) must still mean "predict
    nothing" during prefill, not "use the full range" -- P7.3's bypass is
    gated on this. The predictor is still queried (with `k=0`, same as any
    other disabled-prediction step) rather than skipped outright -- disabling
    prediction means an empty *result*, not a special no-call path."""

    class _CountingPredictor(ExpertPredictor):
        def __init__(self):
            self.calls = 0

        def predict(self, layer_idx: int, k: int) -> list[int]:
            self.calls += 1
            return list(range(k))

    off, cache, mods = _wire(
        num_layers=2, E=4, pool_experts=8, waves=1, predict_k=0, prefetch_horizon=1
    )
    off.predictor = _CountingPredictor()
    predicted = off._predict_upcoming(cur_idx=0, k=0, bucket="prefill")
    assert predicted == []
    assert off.predictor.calls == 1


def test_transfer_regression_fits_fixed_plus_marginal():
    """P7.5: fitting `elapsed = fixed + marginal * n` over varying-size
    samples should recover a marginal rate close to the true per-expert cost
    when a fixed per-batch overhead is present, whereas plain `elapsed / n`
    (on a small batch) would overestimate it."""
    off, cache, _ = _wire()
    true_fixed, true_marginal = 0.2, 0.05
    # Deterministic samples at a few different batch sizes; every sample sees
    # a fixed cost plus a per-expert marginal cost.
    for n in [1, 2, 3, 4, 5, 6, 7, 8] * 4:
        elapsed = true_fixed + true_marginal * n
        cache._update_transfer_regression(n, elapsed)
    assert cache._transfer_marginal_ms_ema is not None
    assert cache._transfer_marginal_ms_ema == pytest.approx(true_marginal, rel=0.05)
    assert cache._transfer_fixed_ms_ema == pytest.approx(true_fixed, rel=0.05)
    # Plain elapsed/n on a small batch overestimates the marginal rate --
    # confirms the fit is actually doing something different (and better).
    naive_small_batch = (true_fixed + true_marginal * 2) / 2
    assert naive_small_batch > cache._transfer_marginal_ms_ema


def test_transfer_regression_ignored_until_enough_samples():
    """Before enough (varied) samples have been seen, the fit must not
    produce a value -- `_effective_t_per_expert_ms` should keep falling back
    to `real_ms_per_expert_ema`/the startup calibration rather than act on a
    noisy/ill-conditioned regression."""
    off, cache, _ = _wire()
    assert cache._transfer_marginal_ms_ema is None
    cache._update_transfer_regression(3, 1.0)
    assert cache._transfer_marginal_ms_ema is None  # only one sample so far


def test_effective_transfer_rate_prefers_fitted_marginal_once_available():
    """Once the P7.5 regression has a value, it must take priority over the
    plain `real_ms_per_expert_ema` in `_effective_t_per_expert_ms`."""
    off, cache, _ = _wire()
    cache.real_ms_per_expert_ema = 0.9
    cache._transfer_marginal_ms_ema = 0.4
    assert off._effective_t_per_expert_ms() == 0.4


# ---------------------------------------------------------------------------
# Phase 7 (round 2): P7.5 fix (variance gate), P7.8 (per-bucket eviction),
# P7.4 structural (direct pool publish), P7.12 (persistent _expert_map buffer)
# ---------------------------------------------------------------------------


def test_transfer_regression_rejects_low_variance_window():
    """P7.5 fix: a window where `n` barely varies (here 5/6, coefficient of
    variation ~0.09, well under `_XFER_MIN_CV=0.15`) must never be trusted,
    even with many samples and a technically nonzero `denom` -- this is
    exactly the "merely noisy, not exactly degenerate" case the original
    `abs(denom) < 1e-6` guard didn't catch (measured in production: fitted
    marginal swinging 2x+ between consecutive samples of the same run)."""
    off, cache, _ = _wire()
    for n in [5, 6] * 30:
        cache._update_transfer_regression(n, 0.2 + 0.05 * n)
    assert cache._transfer_marginal_ms_ema is None


def test_transfer_regression_requires_dedicated_min_effective_samples():
    """The slower, dedicated regression decay (`_XFER_REGRESSION_ALPHA`) means
    the fit must not fire off just 2 effective samples (the old threshold) --
    it needs `_XFER_MIN_EFFECTIVE_SAMPLES` of the SLOWER-decaying weight."""
    off, cache, _ = _wire()
    cache._update_transfer_regression(2, 0.3)
    cache._update_transfer_regression(8, 0.6)
    assert cache._xfer_ew_w < cache._XFER_MIN_EFFECTIVE_SAMPLES
    assert cache._transfer_marginal_ms_ema is None


def test_eviction_prefill_defaults_to_none_reuses_main_policy():
    """`eviction_prefill=None` (the default) must resolve to the same policy
    object for both buckets -- no behavior change for existing configs that
    don't opt into P7.8."""
    cache = _GlobalExpertCache(
        param_names=["w13_weight"],
        pool_experts=4,
        global_num_experts=4,
        device=DEVICE,
        eviction=LRUEviction(),
        per_expert_bytes=16,
    )
    assert cache._eviction_for("decode") is cache.eviction
    assert cache._eviction_for("prefill") is cache.eviction


def test_bucket_selects_distinct_eviction_policy():
    """P7.8: with an explicit `eviction_prefill`, a "prefill"-bucketed
    `_pick_victims` call must use it instead of the default `eviction`, and a
    "decode"-bucketed call must still use the default -- LRU and MRU pick
    opposite victims from the same recency state, so this is directly
    observable."""
    off, cache, _ = _wire(E=8, pool_experts=4)
    cache.eviction = LRUEviction()
    cache.eviction_prefill = MRUEviction()
    keys = [("layer.0", 0), ("layer.0", 1), ("layer.1", 2), ("layer.1", 3)]
    cache.load(keys, horizon=set())
    # `load()` itself doesn't bump recency -- establish it explicitly,
    # oldest -> newest: 0, 1, 2, 3.
    for layer, gid in keys:
        cache.bump(layer, [gid])
    decode_victims = cache._pick_victims(1, set(), cur_layer_idx=0, bucket="decode")
    prefill_victims = cache._pick_victims(
        1, set(), cur_layer_idx=0, bucket="prefill"
    )
    assert decode_victims == [("layer.0", 0)]  # LRU: oldest first
    assert prefill_victims == [("layer.1", 3)]  # MRU: newest first


def test_load_bucket_argument_reaches_eviction_policy():
    """`load(..., bucket=...)` must thread through to `_pick_victims` -- not
    just `_pick_victims` called directly, since that's what
    `iter_expert_waves`/`_issue_prefetch` actually call."""
    off, cache, _ = _wire(E=8, pool_experts=4)
    cache.eviction = LRUEviction()
    cache.eviction_prefill = MRUEviction()
    keys = [("layer.0", 0), ("layer.0", 1), ("layer.1", 2), ("layer.1", 3)]
    cache.load(keys, horizon=set())
    for layer, gid in keys:
        cache.bump(layer, [gid])
    cache.load([("layer.0", 4)], horizon=set(), bucket="prefill")
    # MRU (prefill) should have evicted the newest (("layer.1", 3)), not the
    # oldest (("layer.0", 0), which LRU/decode would have picked).
    assert not cache.is_resident("layer.1", 3)
    assert cache.is_resident("layer.0", 0)


def test_offloader_builds_eviction_prefill_from_config():
    """`ExpertCacheOffloader` must build a distinct `eviction_prefill` object
    only when `eviction_policy_prefill` is explicitly set, honoring a
    distance-weight override when given and falling back to the main
    `eviction_distance_weight` otherwise."""
    off_default = ExpertCacheOffloader(pool_experts=4)
    assert off_default.eviction_prefill is None

    off_explicit = ExpertCacheOffloader(
        pool_experts=4,
        eviction_policy="lru",
        eviction_policy_prefill="mru",
    )
    assert isinstance(off_explicit.eviction_prefill, MRUEviction)

    off_weighted = ExpertCacheOffloader(
        pool_experts=4,
        eviction_policy="lru",
        eviction_distance_weight=0.2,
        eviction_policy_prefill="lru",
        eviction_distance_weight_prefill=0.7,
    )
    assert off_weighted.eviction.distance_weight == 0.2
    assert off_weighted.eviction_prefill.distance_weight == 0.7

    off_inherited = ExpertCacheOffloader(
        pool_experts=4,
        eviction_policy="lru",
        eviction_distance_weight=0.3,
        eviction_policy_prefill="lru",
    )
    assert off_inherited.eviction_prefill.distance_weight == 0.3


def test_publish_local_num_experts_is_pool_size_not_wave_size():
    """P7.4 (structural): `local_num_experts` must be the constant pool size,
    not the (varying, small) number of experts this wave actually needs --
    the kernel indexes via `_expert_map`, not a dense wave-sized range."""
    off, cache, mods = _wire(E=4, pool_experts=8)
    cache.load([("layer.0", g) for g in range(4)], horizon=set())
    cache.publish("layer.0", [0, 1])
    assert mods[0].local_num_experts == 8


def test_publish_points_param_directly_at_pool_no_gather():
    """P7.4 (structural): `param.data` must alias the shared pool tensor
    itself (same storage), not a separate gathered/copied buffer."""
    off, cache, mods = _wire(E=4, pool_experts=8)
    cache.load([("layer.0", g) for g in range(4)], horizon=set())
    cache.publish("layer.0", [0, 1])
    assert mods[0].w13_weight.data.data_ptr() == cache.pool["w13_weight"].data_ptr()
    assert mods[0].w13_weight.data.shape[0] == cache.pool_experts


def test_expert_map_buffer_reused_across_publishes():
    """P7.12: the `_expert_map` buffer object must be the SAME tensor across
    repeated `publish()` calls for a layer (refilled in place), not freshly
    allocated and re-registered every call."""
    off, cache, mods = _wire(E=4, pool_experts=8)
    cache.load([("layer.0", g) for g in range(4)], horizon=set())
    cache.publish("layer.0", [0, 1])
    first = mods[0]._expert_map
    cache.publish("layer.0", [2, 3])
    second = mods[0]._expert_map
    assert first is second
    assert first is cache._expert_map_buf["layer.0"]


def test_expert_map_buffer_correctly_refilled_between_publishes():
    """The in-place refill (P7.12) must not leak a stale mapping from a
    previous `publish()` call -- an expert resident this wave but NOT in the
    new `gids` must read back as -1 (non-resident), not its old slot."""
    off, cache, mods = _wire(E=4, pool_experts=8)
    cache.load([("layer.0", g) for g in range(4)], horizon=set())
    cache.publish("layer.0", [0, 1])
    assert mods[0]._expert_map[0].item() != -1
    cache.publish("layer.0", [2, 3])
    assert mods[0]._expert_map[0].item() == -1
    assert mods[0]._expert_map[2].item() != -1


# ---------------------------------------------------------------------------
# Phase 8: 3-way btype classification, hit provenance, 3C miss decomposition,
# prefetch satisfaction, predictor quality, and iteration/moe_forward timing.
# All of this is stats-only -- it must never change residency, eviction, or
# what gets prefetched, only what gets counted.
# ---------------------------------------------------------------------------


class _FakeAttnMetadata:
    def __init__(self, query_start_loc=None, max_query_len=None):
        self.query_start_loc = query_start_loc
        self.max_query_len = max_query_len


class _FakeForwardContext:
    def __init__(self, attn_metadata):
        self.attn_metadata = attn_metadata


def _patch_query_lens(monkeypatch, lens: list[int]) -> None:
    """Patch `get_forward_context()` so `_compute_btype` sees per-request
    query lengths `lens` via `query_start_loc = cumsum([0] + lens)`. Leaves
    `max_query_len` unset so `_batch_bucket`'s own (already-tested) heuristic
    is unaffected -- these two labels are deliberately independent (see the
    `BTYPES` module docstring)."""
    starts = [0]
    for length in lens:
        starts.append(starts[-1] + length)
    qsl = torch.tensor(starts, dtype=torch.int32, device=DEVICE)
    md = _FakeAttnMetadata(query_start_loc=qsl)
    monkeypatch.setattr(
        "vllm.forward_context.get_forward_context",
        lambda: _FakeForwardContext(md),
    )


def test_compute_btype_all_multi_token_is_prefill_only(monkeypatch):
    off, _, _ = _wire()
    _patch_query_lens(monkeypatch, [5, 3, 7])
    assert off._compute_btype() == "prefill_only"


def test_compute_btype_all_single_token_is_decode_only(monkeypatch):
    off, _, _ = _wire()
    _patch_query_lens(monkeypatch, [1, 1, 1])
    assert off._compute_btype() == "decode_only"


def test_compute_btype_mixed_lengths_is_mixed(monkeypatch):
    off, _, _ = _wire()
    _patch_query_lens(monkeypatch, [1, 5, 1])
    assert off._compute_btype() == "mixed"


def test_compute_btype_unclassified_without_forward_context():
    off, _, _ = _wire()
    assert off._compute_btype() == "unclassified"


def test_compute_btype_unclassified_when_query_start_loc_missing(monkeypatch):
    off, _, _ = _wire()
    md = _FakeAttnMetadata(query_start_loc=None)
    monkeypatch.setattr(
        "vllm.forward_context.get_forward_context",
        lambda: _FakeForwardContext(md),
    )
    assert off._compute_btype() == "unclassified"


def test_pass_btype_computed_once_and_reused_across_layers(monkeypatch):
    """`_compute_btype` must run exactly once per forward pass (layer 0),
    not once per layer -- verified by making it drift on each call and
    checking every layer-step in the pass still lands in the FIRST value."""
    off, cache, mods = _wire(num_layers=2, E=8, pool_experts=8, waves=1)
    calls = {"n": 0}
    labels = ["prefill_only", "decode_only"]

    def fake_compute_btype():
        label = labels[min(calls["n"], len(labels) - 1)]
        calls["n"] += 1
        return label

    monkeypatch.setattr(off, "_compute_btype", fake_compute_btype)
    tokens = torch.tensor([[0, 1]], device=DEVICE)
    list(off.iter_expert_waves(mods[0], tokens))
    list(off.iter_expert_waves(mods[1], tokens))
    assert calls["n"] == 1  # only layer 0 (cur_idx==0) triggers a recompute
    stats = off.get_stats()
    assert stats["btype"]["prefill_only"]["passes"] == 1
    assert stats["btype"]["decode_only"]["passes"] == 0
    # both layers' hits/misses landed under the SAME (first) btype.
    assert stats["btype"]["prefill_only"]["hits"] + stats["btype"]["prefill_only"][
        "misses"
    ] == 4  # 2 tokens/step (needed={0,1}) * 2 layers


def test_unique_experts_touched_counts_distinct_keys_per_btype(monkeypatch):
    """`unique_experts_touched` (P7.14) is the size of the DISTINCT (layer,
    gid) set actually routed-to under a btype, not a running sum -- a gid
    needed again on a later pass, or shared by name with another layer, must
    not double count or conflate across layers."""
    off, cache, mods = _wire(num_layers=2, E=8, pool_experts=8, waves=1)
    monkeypatch.setattr(off, "_compute_btype", lambda: "decode_only")
    # layer.0 needs {1, 4}; layer.1 needs {1, 6} -- gid 1 repeats, but
    # ("layer.0", 1) and ("layer.1", 1) are distinct keys.
    list(off.iter_expert_waves(mods[0], torch.tensor([[1, 4]], device=DEVICE)))
    list(off.iter_expert_waves(mods[1], torch.tensor([[1, 6]], device=DEVICE)))
    # Re-needing the same layer.0 gids on a later pass must not inflate it.
    list(off.iter_expert_waves(mods[0], torch.tensor([[1, 4]], device=DEVICE)))

    stats = off.get_stats()
    assert stats["btype"]["decode_only"]["unique_experts_touched"] == 4
    assert stats["btype"]["prefill_only"]["unique_experts_touched"] == 0


def test_unique_experts_touched_excludes_resident_but_unneeded_experts(monkeypatch):
    """Only experts actually NEEDED this step (hits + misses) count as
    "touched" -- an expert merely resident in the pool (e.g. left over from
    an earlier prefetch) that this step's tokens don't route to must not
    inflate the working-set-size metric. Regression guard against someday
    swapping the `needed` union for something broader like `resident`."""
    off, cache, mods = _wire(num_layers=2, E=8, pool_experts=8, waves=1)
    monkeypatch.setattr(off, "_compute_btype", lambda: "decode_only")
    cache.load([("layer.0", 5)], horizon=set())  # resident, but not routed-to below
    list(off.iter_expert_waves(mods[0], torch.tensor([[1, 4]], device=DEVICE)))
    stats = off.get_stats()
    assert stats["btype"]["decode_only"]["unique_experts_touched"] == 2  # {1, 4} only


def test_detailed_stats_off_by_default_and_skips_compute_btype(monkeypatch):
    """Production default (no env vars set): `_detailed_stats` is False, and
    `_compute_btype` -- which forces a host-device sync that measurably
    regressed decode ITL/TPOT (see the `_detailed_stats` field docstring) --
    must never be called. The pre-existing 2-way `bucket_stats`/`hot_hits`
    instrumentation is untouched by the gate and keeps working exactly as
    before; only the Phase 8 per-`btype` counters stay at zero (not
    populated at all, not just unlabeled) -- `get_stats()` still returns a
    well-formed (all-zero) `btype` section, no exception."""
    off, cache, mods = _wire(E=8, pool_experts=8, waves=1)
    off._detailed_stats = False  # override _wire's test default
    calls = {"n": 0}

    def fake_compute_btype():
        calls["n"] += 1
        return "prefill_only"

    monkeypatch.setattr(off, "_compute_btype", fake_compute_btype)
    list(off.iter_expert_waves(mods[0], torch.tensor([[0, 1]], device=DEVICE)))
    assert calls["n"] == 0
    assert off._pass_btype == "unclassified"

    # Pre-existing (ungated) 2-way stats: unaffected.
    assert off.hot_hits + off.cold_streamed == 2
    dec = off.bucket_stats["decode"]
    assert dec["hits"] + dec["misses"] == 2

    # Phase 8 per-btype stats: gated off, genuinely never populated.
    stats = off.get_stats()
    assert stats["btype"]["unclassified"]["hits"] == 0
    assert stats["btype"]["unclassified"]["misses"] == 0
    assert stats["btype"]["unclassified"]["miss_compulsory"] == 0
    assert stats["btype"]["unclassified"]["hits_from_demand"] == 0


def test_3c_miss_decomposition_compulsory_then_capacity():
    """A key's first-ever load is a compulsory miss; loading it again after
    an intervening eviction is a capacity miss."""
    off, cache, mods = _wire(E=4, pool_experts=3, waves=1)
    # decode step needing only expert 0 -> compulsory miss (never loaded).
    list(off.iter_expert_waves(mods[0], torch.tensor([[0]], device=DEVICE)))
    cst = cache.btype_cache_stats["unclassified"]
    assert cst.miss_compulsory == 1
    assert cst.miss_capacity == 0

    # Pool holds only 3 of the 4 experts: loading the other 3 (1, 2, 3) into
    # a 3-slot pool that already holds expert 0 must evict expert 0 -- it is
    # the only occupied, unpinned slot once `iter_expert_waves` has returned.
    cache.load([("layer.0", 1), ("layer.0", 2), ("layer.0", 3)], horizon=set())
    assert not cache.is_resident("layer.0", 0)

    # Need expert 0 again: it WAS loaded before (in `_ever_loaded`) -> capacity.
    list(off.iter_expert_waves(mods[0], torch.tensor([[0]], device=DEVICE)))
    assert cst.miss_compulsory == 1
    assert cst.miss_capacity == 1


def test_hit_provenance_demand_vs_prefetch():
    off, cache, mods = _wire(E=8, pool_experts=8, waves=1)
    cache.load([("layer.0", 0)], horizon=set(), source="demand")
    cache.load([("layer.0", 1)], horizon=set(), source="prefetch")

    # A single decode step hitting both -- attribution must split by how
    # EACH slot was populated, not by the step as a whole.
    list(off.iter_expert_waves(mods[0], torch.tensor([[0, 1]], device=DEVICE)))
    cst = cache.btype_cache_stats["unclassified"]
    assert cst.hits_from_demand == 1
    assert cst.hits_from_prefetch == 1
    assert cst.first_hits_from_demand == 1
    assert cst.first_hits_from_prefetch == 1

    # A second hit on the same two (already-hit) slots must NOT double-count
    # as a first hit.
    list(off.iter_expert_waves(mods[0], torch.tensor([[0, 1]], device=DEVICE)))
    assert cst.hits_from_demand == 2
    assert cst.hits_from_prefetch == 2
    assert cst.first_hits_from_demand == 1
    assert cst.first_hits_from_prefetch == 1


def test_warm_seeded_hit_counts_as_warm_not_demand():
    off, cache, mods = _wire(E=8, pool_experts=8, waves=1)
    cache.load([("layer.0", 0)], horizon=set(), source="warm")
    list(off.iter_expert_waves(mods[0], torch.tensor([[0]], device=DEVICE)))
    cst = cache.btype_cache_stats["unclassified"]
    assert cst.hits_from_warm == 1
    assert cst.hits_from_demand == 0


def test_pf_used_vs_pf_wasted_on_eviction():
    """A prefetched expert that gets hit before eviction is `pf_used`; one
    that never gets hit is `pf_wasted` -- and the latter also counts as
    `evictions_of_prefetched_unused`."""
    off, cache, mods = _wire(E=4, pool_experts=2, waves=1)
    # A 2-slot pool holding exactly {0, 1} is full -- loading anything else
    # must evict both (the only two occupied, unpinned slots).
    cache.load([("layer.0", 0), ("layer.0", 1)], horizon=set(), source="prefetch")
    # Hit expert 0 only.
    list(off.iter_expert_waves(mods[0], torch.tensor([[0]], device=DEVICE)))

    cache.load([("layer.0", 2), ("layer.0", 3)], horizon=set())
    cst = cache.btype_cache_stats["unclassified"]
    assert cst.pf_used == 1
    assert cst.pf_wasted == 1
    assert cst.evictions_of_prefetched_unused == 1


def test_free_slots_at_load_and_loads_with_eviction_tracked():
    # E=5 (5 distinct experts) into a 4-slot pool: the 5th load, for an
    # expert that isn't already resident, must evict.
    off, cache, mods = _wire(E=5, pool_experts=4, waves=1)
    cache.load([("layer.0", 0)], horizon=set())  # 4 free slots, no eviction
    cst = cache.btype_cache_stats["unclassified"]
    assert cst.free_slots_at_load_count == 1
    assert cst.free_slots_at_load_sum == 4
    assert cst.loads_with_eviction == 0

    cache.load([("layer.0", 1), ("layer.0", 2), ("layer.0", 3)], horizon=set())
    cache.load([("layer.0", 4)], horizon=set())  # pool full -> must evict
    assert cst.loads_with_eviction == 1


def test_satisfaction_full_none_and_na(monkeypatch):
    off, cache, mods = _wire(
        num_layers=2, E=8, pool_experts=8, predict_k=2, prefetch_horizon=1
    )
    btype = "unclassified"

    # sat_full: budget covers every fetchable candidate.
    monkeypatch.setattr(off, "_transfer_budget", lambda *a, **k: 100)
    off._issue_prefetch(
        "decode", btype, num_tokens=1, num_misses=0,
        predicted=[("layer.1", 0), ("layer.1", 1)], cur_layer_idx=0,
    )
    pst = off.btype_prefetch[btype]
    assert pst.sat_full == 1
    assert pst.sat_none == 0
    assert pst.sat_na == 0

    # sat_none: budget is 0 -> nothing issued, but candidates existed.
    monkeypatch.setattr(off, "_transfer_budget", lambda *a, **k: 0)
    off._issue_prefetch(
        "decode", btype, num_tokens=1, num_misses=0,
        predicted=[("layer.1", 2), ("layer.1", 3)], cur_layer_idx=0,
    )
    assert pst.sat_full == 1
    assert pst.sat_none == 1
    assert pst.sat_na == 0

    # sat_na: everything predicted is already resident -> nothing TO satisfy,
    # must be excluded from sat_full/sat_none rather than counted as sat_full.
    cache.load([("layer.1", 4), ("layer.1", 5)], horizon=set())
    monkeypatch.setattr(off, "_transfer_budget", lambda *a, **k: 100)
    off._issue_prefetch(
        "decode", btype, num_tokens=1, num_misses=0,
        predicted=[("layer.1", 4), ("layer.1", 5)], cur_layer_idx=0,
    )
    assert pst.sat_full == 1
    assert pst.sat_none == 1
    assert pst.sat_na == 1
    assert pst.sat_ratio_count == 2  # the na case is excluded from this denom


def test_pf_fetchable_excludes_already_resident_independent_of_budget():
    """`pf_fetchable` must reflect true candidate demand (predicted AND not
    resident) even when the budget-limited loop below never gets far enough
    to see every candidate."""
    off, cache, mods = _wire(
        num_layers=2, E=8, pool_experts=8, predict_k=3, prefetch_horizon=1
    )
    cache.load([("layer.1", 0)], horizon=set())  # already resident
    result = off._issue_prefetch(
        "decode", "unclassified", num_tokens=1, num_misses=0,
        predicted=[("layer.1", 0), ("layer.1", 1), ("layer.1", 2)],
        cur_layer_idx=0,
    )
    pf_proposed, pf_fetchable, _pf_issued, _budget = result
    assert pf_proposed == 3
    assert pf_fetchable == 2  # expert 0 excluded: already resident


def test_predictor_quality_recall_and_precision():
    """`pred_recall`/`pred_precision` score a layer's PRIOR prediction against
    its true `needed` set once that layer actually executes."""
    off, cache, mods = _wire(
        num_layers=2, E=8, pool_experts=8, waves=1, predict_k=2, prefetch_horizon=1
    )
    off._t_per_expert_ms = 0.001
    off._layer_time_ema["decode"] = 1.0
    off.predictor = DummyFirstKPredictor()  # predicts [0, 1] for k=2

    # layer.0's step predicts layer.1 will need {0, 1} (DummyFirstKPredictor).
    list(off.iter_expert_waves(mods[0], torch.tensor([[2]], device=DEVICE)))
    # layer.1 actually needs {1, 5}: 1 of 2 predicted experts was right.
    list(off.iter_expert_waves(mods[1], torch.tensor([[1, 5]], device=DEVICE)))

    pst = off.btype_prefetch["unclassified"]
    assert pst.pred_count == 1
    assert pst.pred_recall_sum == pytest.approx(0.5)  # 1 of {1,5} predicted
    assert pst.pred_precision_sum == pytest.approx(0.5)  # 1 of {0,1} correct


def test_consume_iter_timing_retries_unready_sample_and_records():
    off, _, _ = _wire()
    start, end = _FakeEvent(ready=False, elapsed=3.0), _FakeEvent(ready=False)
    off._pending_iter_timing.append(("decode_only", start, end))

    off._consume_iter_timing()
    assert off.btype_timing["decode_only"].iter_count == 0
    assert len(off._pending_iter_timing) == 1  # retried, not discarded

    end.ready = True
    off._consume_iter_timing()
    assert off.btype_timing["decode_only"].iter_count == 1
    assert off.btype_timing["decode_only"].iter_sum_ms == pytest.approx(3.0)
    assert len(off._pending_iter_timing) == 0


def test_consume_moe_timing_retries_unready_sample_and_records():
    off, _, _ = _wire()
    start, end = _FakeEvent(ready=False, elapsed=2.5), _FakeEvent(ready=False)
    off._pending_moe_timing.append(("mixed", start, end))

    off._consume_moe_timing()
    assert off.btype_timing["mixed"].moe_count == 0
    assert len(off._pending_moe_timing) == 1

    end.ready = True
    off._consume_moe_timing()
    assert off.btype_timing["mixed"].moe_count == 1
    assert off.btype_timing["mixed"].moe_sum_ms == pytest.approx(2.5)


def test_hist_bin_monotonic_and_bounded():
    from vllm.model_executor.offloader.expert_cache import _HIST_BINS, _hist_bin

    assert _hist_bin(0.0) == 0
    assert _hist_bin(0.05) == 0  # below the floor clamps to bin 0
    assert _hist_bin(50_000.0) == _HIST_BINS - 1  # above the ceiling clamps
    assert _hist_bin(1.0) < _hist_bin(100.0) < _hist_bin(5000.0)


def test_btype_metrics_present_for_all_four_labels_with_no_traffic():
    off, _, _ = _wire()
    stats = off.get_stats()
    assert set(stats["btype"].keys()) == {
        "prefill_only", "mixed", "decode_only", "unclassified",
    }
    for bt in stats["btype"].values():
        assert bt["hit_rate"] == 0.0
        assert bt["sat_na"] == 0
        assert bt["iteration_ms"]["count"] == 0


def test_dump_stats_json_writes_and_is_valid(tmp_path, monkeypatch):
    import json

    off, cache, mods = _wire(E=4, pool_experts=4, waves=1)
    out = tmp_path / "stats.json"
    monkeypatch.setattr(off, "_stats_json_path", str(out))
    list(off.iter_expert_waves(mods[0], torch.tensor([[0]], device=DEVICE)))
    off._dump_stats_json()
    assert out.exists()
    payload = json.loads(out.read_text())
    assert "btype" in payload
    assert not list(tmp_path.glob("*.tmp.*"))  # atomic rename left no temp file


def test_trace_write_buffers_then_flushes_at_threshold(tmp_path, monkeypatch):
    off, _, _ = _wire()
    out = tmp_path / "trace.jsonl"
    monkeypatch.setattr(off, "_trace_path", str(out))
    monkeypatch.setattr(off, "_TRACE_FLUSH_EVERY", 3)
    for i in range(2):
        off._trace_write({"type": "step", "i": i})
    assert not out.exists()  # below threshold: still buffered
    off._trace_write({"type": "step", "i": 2})
    assert out.exists()
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 3


def test_trace_write_noop_when_env_unset():
    off, _, _ = _wire()
    assert off._trace_path == ""
    off._trace_write({"type": "step"})  # must not raise, nothing buffered
    assert off._trace_buffer == []


def test_trace_routing_adds_needed_only_when_enabled(tmp_path, monkeypatch):
    """`VLLM_EXPERT_CACHE_TRACE_ROUTING` (oracle-replay support) must add the
    full `needed` gid list to each step record when set, and be absent
    otherwise -- the default step record shape must not change for existing
    trace consumers."""
    import json

    off, cache, mods = _wire(E=8, pool_experts=8, waves=1)
    out = tmp_path / "trace.jsonl"
    monkeypatch.setattr(off, "_trace_path", str(out))
    monkeypatch.setattr(off, "_trace_routing", True)
    list(off.iter_expert_waves(mods[0], torch.tensor([[1, 4]], device=DEVICE)))
    off._flush_trace()
    record = json.loads(out.read_text().strip().splitlines()[0])
    assert sorted(record["needed"]) == [1, 4]

    monkeypatch.setattr(off, "_trace_routing", False)
    out2 = tmp_path / "trace2.jsonl"
    monkeypatch.setattr(off, "_trace_path", str(out2))
    list(off.iter_expert_waves(mods[1], torch.tensor([[2, 6]], device=DEVICE)))
    off._flush_trace()
    record2 = json.loads(out2.read_text().strip().splitlines()[0])
    assert "needed" not in record2


def test_occ_mask_tracks_occupied_slots_through_evict_and_admit():
    """Round 4d: `_pick_victims_fast` derives its candidate set from
    `_occ_mask`, so that mask drifting from the canonical `_occupied_slots`
    set would silently change WHICH experts are eviction candidates. Drive a
    real evict+admit cycle and assert they never disagree."""
    cache, keys = _wire_flat_cache(LRUEviction(), num_layers=2, E=2, pool=4)
    cache._assert_masks_consistent()

    # Free two slots the way `load()`'s eviction loop does.
    for vkey in (keys[0], keys[1]):
        vslot = cache.key_to_slot.pop(vkey)
        cache.slot_to_key[vslot] = None
        cache._occupied_slots.discard(vslot)
        cache._occ_mask[vslot] = False
        cache._free_slots_set.add(vslot)
    cache._assert_masks_consistent()
    assert int(cache._occ_mask.sum()) == 2

    # Re-admit through the real path.
    cache.layer_cpu = {
        "layer.0": {"w13_weight": torch.zeros(2, 1)},
        "layer.1": {"w13_weight": torch.zeros(2, 1)},
    }
    cache.pool = {"w13_weight": torch.zeros(4, 1)}
    cache._copy_into([keys[0], keys[1]], [0, 1])
    cache._assert_masks_consistent()
    assert int(cache._occ_mask.sum()) == 4


def test_pinned_mask_covers_keys_admitted_after_pin_step():
    """Round 4d's load-bearing hazard: `pin_step()` runs BEFORE `load()`, so a
    key that is part of the current step's working set but still MISSING has
    no slot to mark yet. `_copy_into` must pin it on admission, or a second
    `_pick_victims_fast` inside the same `load()` could evict the expert this
    very step is about to compute with."""
    cache, keys = _wire_flat_cache(LRUEviction(), num_layers=2, E=2, pool=4)
    victim, incoming = keys[0], ("layer.1", 7)

    # The step needs `incoming`, which is not resident yet.
    cache.pin_step({incoming})
    assert not cache._pinned_mask.any(), "not resident -> nothing to pin yet"

    vslot = cache.key_to_slot.pop(victim)
    cache.slot_to_key[vslot] = None
    cache._occupied_slots.discard(vslot)
    cache._occ_mask[vslot] = False
    cache._free_slots_set.add(vslot)

    cache.layer_cpu = {"layer.1": {"w13_weight": torch.zeros(8, 1)}}
    cache.pool = {"w13_weight": torch.zeros(4, 1)}
    cache._copy_into([incoming], [vslot])

    assert cache._pinned_mask[vslot], "just-admitted current-step key must be pinned"
    cache._assert_masks_consistent()
    # ...and it must not be offered as a victim.
    ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=cache._tick or 1,
                          max_freq=max(1.0, cache._max_freq))
    victims = cache._pick_victims_fast(4, set(), ctx, cache.eviction)
    assert incoming not in victims

    cache.unpin_step()
    assert not cache._pinned_mask.any()
    cache._assert_masks_consistent()


def test_slot_keys_view_matches_a_materialized_list():
    """Round 4d replaced the materialized `keys` list with a lazy view. Any
    policy that indexes, iterates, slices or takes `len()` of it must see
    exactly what the old list held."""
    cache, keys = _wire_flat_cache(LRUEviction(), num_layers=2, E=2, pool=4)
    sl = np.flatnonzero(cache._occ_mask)
    view = _SlotKeysView(cache.slot_to_key, sl)
    expected = [cache.slot_to_key[s] for s in sl]

    assert len(view) == len(expected)
    assert list(view) == expected
    assert [view[i] for i in range(len(view))] == expected
    assert view[1:3] == expected[1:3]
    assert view[-1] == expected[-1]


def test_pick_victims_fast_matches_prior_materialized_implementation():
    """Round 4d changed HOW candidates are collected (bool masks + lazy view)
    but must not change WHICH victims come out -- including under a partially
    occupied pool with some slots pinned."""
    for pinned_keys in ([], [("layer.0", 0)], [("layer.0", 1), ("layer.1", 0)]):
        cache, keys = _wire_flat_cache(LRUEviction(), num_layers=2, E=2, pool=4)
        for i, k in enumerate(keys):
            cache.last_used[k] = float(10 - i)
        cache.pin_step(set(pinned_keys))
        ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=100,
                              max_freq=1.0)

        # Reference: the pre-4d collection, scored by the same policy.
        ref_keys = [
            cache.slot_to_key[s]
            for s in sorted(cache._occupied_slots)
            if cache.slot_to_key[s] not in cache._step_pinned
        ]
        ref = sorted(ref_keys, key=lambda k: cache.last_used[k])[:2]

        got = cache._pick_victims_fast(2, set(), ctx, cache.eviction)
        assert got == ref, f"pinned={pinned_keys}: {got} != {ref}"


def test_horizon_tier_split_evicts_non_horizon_first_with_lazy_keys_view():
    """Round 4d replaced the materialized `keys` list with `_SlotKeysView`,
    and the non-empty-horizon branch iterates it for the `k in horizon`
    membership mask. Every cell in the road_to_OPT study runs `horizon=set()`
    so that branch is never exercised there -- but a waves=2/prefetch-enabled
    configuration hits it on every eviction. Pin the tier ordering: predicted
    ("horizon") experts must survive while non-horizon ones are evicted, even
    when the horizon OVERLAPS the resident candidate set (the pre-existing
    test only used a disjoint horizon, so the split never actually split)."""
    policy = LRUEviction()
    cache, keys = _wire_flat_cache(policy, num_layers=2, E=4, pool=8)
    # Make the horizon members the MOST evictable by pure LRU, so anything
    # other than correct tier handling would evict them first.
    for i, k in enumerate(keys):
        cache.last_used[k] = 100 + i
    horizon = {keys[0], keys[1]}
    for k in horizon:
        cache.last_used[k] = 0
    cache._rebuild_slot_arrays()
    ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=200, max_freq=1)

    victims = cache._pick_victims_fast(3, horizon, ctx, policy)
    assert len(victims) == 3
    assert not (set(victims) & horizon), (
        f"horizon experts must be protected while non-horizon victims exist: "
        f"{victims} intersects {horizon}"
    )
    # Draining past the non-horizon tier must then fall back to horizon keys
    # rather than returning short.
    all_victims = cache._pick_victims_fast(8, horizon, ctx, policy)
    assert len(all_victims) == len(keys) - 0
    assert set(all_victims) == set(keys)
    # ...and the horizon ones come LAST.
    assert set(all_victims[-2:]) == horizon, all_victims


def test_horizon_path_matches_slow_path_with_overlapping_horizon():
    """Same overlapping-horizon condition, cross-checked against the scalar
    reference implementation rather than a hand-written expectation."""
    policy = LRUEviction()
    cache, keys = _wire_flat_cache(policy, num_layers=2, E=4, pool=8)
    for i, k in enumerate(keys):
        cache.last_used[k] = i
    cache._rebuild_slot_arrays()
    horizon = {keys[0], keys[2], keys[5]}
    ctx = EvictionContext(cur_layer_idx=1, num_layers=2, tick=100, max_freq=1)
    for count in (1, 3, 6):
        fast = cache._pick_victims_fast(count, horizon, ctx, policy)
        slow = cache._pick_victims_slow(count, horizon, ctx, policy)
        assert fast == slow, f"count={count}: fast={fast} slow={slow}"


# --------------------------------------------------------------------------
# ROUND 7 phase 12b: adaptive wave selection (`waves=0`).
#
# The rule is `min(wave0_compute, miss_transfer) > split_ms`. These tests pin
# the two properties the live sweep depends on: that the threshold's extremes
# reproduce the fixed-wave behaviour exactly (so `waves=0` is a strict
# generalization, not a third behaviour), and that between the extremes the
# choice moves with cache pressure rather than with anything else.
# --------------------------------------------------------------------------


# Round-6 measured decode values at batch 4: ~1.9 ms of MoE compute per layer
# over 4 tokens, and 0.373 ms per expert transferred.
_PER_TOK_MS = 1.9 / 4
_MS_PER_EXPERT = 0.373


def _adaptive_offloader(split_ms, per_tok=_PER_TOK_MS, t_per_expert=_MS_PER_EXPERT):
    off = ExpertCacheOffloader(pool_experts=8, waves=0, wave_split_ms=split_ms)
    off._layer_time_ema["decode"] = per_tok
    off._t_per_expert_ms = t_per_expert
    return off


def test_adaptive_waves_extremes_reproduce_the_fixed_wave_arms():
    """split_ms=inf must never split; split_ms=0 must always split when both
    sets are non-empty. Without this, `waves=0` could not be reported as a
    superset of the round-6 fixed arms."""
    never = _adaptive_offloader(float("inf"))
    always = _adaptive_offloader(0.0)
    for n_hits, n_misses in [(1, 1), (100, 5), (5, 100), (64, 64)]:
        assert not never._use_two_waves("decode", 32, n_hits, n_misses)
        assert always._use_two_waves("decode", 32, n_hits, n_misses)


def test_adaptive_waves_declines_split_on_degenerate_sets():
    """A wave over an empty set publishes nothing -- the single-wave path is a
    correctness requirement here, not an optimization, so it must hold even at
    split_ms=0 where the rule otherwise always splits."""
    off = _adaptive_offloader(0.0)
    assert not off._use_two_waves("decode", 32, 0, 10)  # no hits: wave 0 empty
    assert not off._use_two_waves("decode", 32, 10, 0)  # no misses: wave 1 empty


def test_adaptive_waves_gain_is_bounded_by_both_sides_of_the_overlap():
    """The gain is `min(wave0_compute, miss_transfer)`. Round 5's overlap
    ceiling was wrong because it used the transfer alone; a case with plenty of
    transfer but almost no resident compute to hide it behind must NOT split."""
    off = _adaptive_offloader(1.0)
    # 200 misses = 74.6 ms of transfer, but only 1 resident hit to compute
    # over: wave0 = 1.9 * 1/201 = 0.009 ms, far below the split cost.
    assert not off._use_two_waves("decode", 4, 1, 200)
    # Same transfer, now with enough residency to hide behind (wave0 = 0.95 ms
    # at a 50% hit fraction is still under 1.0; 128 hits per 8 misses is the
    # realistic pressured shape and clears it).
    assert off._use_two_waves("decode", 4, 128, 8)


def test_adaptive_waves_tracks_cache_pressure_not_batch_size_alone():
    """The round-7 premise: at high capacity (few misses) the split stops
    paying even though compute is unchanged. Same tokens, same EMAs -- only the
    hit/miss composition moves."""
    off = _adaptive_offloader(1.0)
    # Per-layer shapes measured in round 6 at batch 4 with LearnedGapEviction:
    # cap1843 ran ~26 experts/layer at a 0.766 hit rate, cap3072 ~27 at 0.928.
    # The rule must reproduce round 6's measured flip between them.
    assert off._use_two_waves("decode", 4, 20, 6)  # cap1843: 1.46 ms hideable
    assert not off._use_two_waves("decode", 4, 25, 2)  # cap3072: 0.75 ms


def test_adaptive_waves_falls_back_to_static_setting_while_ema_is_cold():
    """Before `_layer_time_ema` has a sample there is nothing to reason from.
    `waves=0` is constructed with the same default the fixed arms use, so the
    cold-start fallback must be the 2-wave path, matching the shipped default."""
    off = ExpertCacheOffloader(pool_experts=8, waves=0)
    assert off._layer_time_ema["decode"] is None
    assert off._use_two_waves("decode", 32, 10, 10)


def test_adaptive_waves_split_ms_env_override_reads_zero_by_presence():
    """0.0 is a meaningful split cost (always split), so the env var must be
    read by presence rather than truthiness -- a `or default` fallback would
    silently discard it."""
    import os

    prev = os.environ.get("VLLM_EXPERT_CACHE_WAVE_SPLIT_MS")
    os.environ["VLLM_EXPERT_CACHE_WAVE_SPLIT_MS"] = "0.0"
    try:
        off = ExpertCacheOffloader(pool_experts=8, waves=0, wave_split_ms=9.0)
        assert off._wave_split_ms == 0.0
    finally:
        if prev is None:
            del os.environ["VLLM_EXPERT_CACHE_WAVE_SPLIT_MS"]
        else:
            os.environ["VLLM_EXPERT_CACHE_WAVE_SPLIT_MS"] = prev


def test_wave_split_ms_config_default_matches_module_default():
    """`ExpertCacheOffloadConfig` cannot import the constant without a circular
    import, so the two defaults are duplicated. A silent drift would mean the
    live CLI path and the direct-construction path calibrate differently --
    which is precisely how this was caught the first time."""
    from vllm.config.offload import ExpertCacheOffloadConfig
    from vllm.model_executor.offloader.expert_cache import _DEFAULT_WAVE_SPLIT_MS

    assert ExpertCacheOffloadConfig.wave_split_ms == _DEFAULT_WAVE_SPLIT_MS


def test_horizon_tier_split_matches_the_prior_fromiter_implementation():
    """ROUND 7 P12d: the horizon membership test was inverted from
    O(candidates) tuple hashing to O(|horizon|) `key_to_slot` lookups. It must
    produce a bit-identical mask, including for horizon keys that are NOT
    resident (the common case -- the horizon is mostly predicted FUTURE
    experts) and horizon keys whose slot is pinned out of the candidate set."""
    cache, keys = _wire_flat_cache(LRUEviction(), num_layers=4, E=4, pool=16)
    cache.pin_step({keys[0], keys[1]})  # pinned slots leave the candidate set
    horizon = {
        keys[2],
        keys[5],
        keys[0],          # resident but PINNED -- must not corrupt the mask
        ("layer.0", 999),  # predicted, never resident -- the common case
        ("layer.9", 3),    # unknown layer entirely
    }
    sl = np.flatnonzero(cache._occ_mask & ~cache._pinned_mask)
    expected = np.fromiter(
        (cache.slot_to_key[s] in horizon for s in sl), dtype=bool, count=sl.size
    )

    mask = cache._horizon_mask
    touched = []
    for k in horizon:
        s = cache.key_to_slot.get(k)
        if s is not None:
            mask[s] = True
            touched.append(s)
    got = mask[sl]
    for s in touched:
        mask[s] = False

    assert np.array_equal(got, expected)
    assert not cache._horizon_mask.any(), "scratch must be clean after use"


def test_pick_victims_fast_with_horizon_leaves_scratch_clean():
    """The scratch is reused across calls, so a leaked bit would silently
    protect an unrelated expert on every later eviction."""
    cache, keys = _wire_flat_cache(LRUEviction(), num_layers=2, E=4, pool=8)
    for i, k in enumerate(keys):
        cache.last_used[k] = float(i)
    ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=100, max_freq=1.0)
    for horizon in ({keys[0], keys[1]}, set(), {("layer.0", 77)}):
        cache._pick_victims_fast(2, horizon, ctx, cache.eviction)
        assert not cache._horizon_mask.any(), f"leaked after horizon={horizon}"


# --------------------------------------------------------------------------
# ROUND 7 P12e: horizon protection off + deferred prediction.
#
# Measured motivation: `evictions_of_horizon` is 0 across 8.1M evictions at
# both capacities, so the protection tier never fires. Dropping it removes the
# only consumer that forces the prediction to resolve BEFORE `load()`, which
# lets the predictor's device work be enqueued early and read after the waves.
# --------------------------------------------------------------------------


def test_horizon_protect_off_still_pins_the_current_working_set():
    """The two 'pins' are different things and only one is droppable. Dropping
    the predicted-experts tier must NOT weaken the current step's working-set
    pin, which is a correctness invariant: a load may never evict an expert the
    running kernel is about to read."""
    cache, keys = _wire_flat_cache(LRUEviction(), num_layers=2, E=4, pool=8)
    for i, k in enumerate(keys):
        cache.last_used[k] = float(i)  # keys[0] is the LRU victim
    cache.pin_step({keys[0], keys[1]})
    ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=100, max_freq=1.0)
    victims = cache._pick_victims_fast(3, _NO_HORIZON, ctx, cache.eviction)
    assert keys[0] not in victims and keys[1] not in victims
    assert len(victims) == 3


def test_empty_horizon_takes_the_fast_path_and_matches_the_tiered_result():
    """`horizon_protect=False` passes a shared empty frozenset, which routes
    into `_pick_victims_fast`'s round-4b no-horizon branch. Since the horizon
    tier is measured never to fire, that branch must return exactly what the
    tiered branch would with a horizon that does not intersect the candidates."""
    cache, keys = _wire_flat_cache(LRUEviction(), num_layers=2, E=4, pool=8)
    for i, k in enumerate(keys):
        cache.last_used[k] = float(i)
    ctx = EvictionContext(cur_layer_idx=0, num_layers=2, tick=100, max_freq=1.0)
    fast = cache._pick_victims_fast(3, _NO_HORIZON, ctx, cache.eviction)
    # A horizon of never-resident keys exercises the tiered branch but cannot
    # protect anything -- the measured real-world case.
    tiered = cache._pick_victims_fast(
        3, {("layer.9", 1), ("layer.9", 2)}, ctx, cache.eviction
    )
    assert fast == tiered


def test_predict_enqueue_default_is_a_noop_and_predict_is_unchanged():
    """`predict_enqueue` is optional: a predictor that does not override it
    (e.g. `first_k`) must behave exactly as before, so the deferral is safe to
    enable for any predictor."""
    p = DummyFirstKPredictor()
    assert p.predict_enqueue(3, 4) is None
    assert p.predict(3, 4) == [0, 1, 2, 3]
    p.predict_enqueue(3, 4)
    assert p.predict(3, 4) == [0, 1, 2, 3]


def test_offloader_defaults_keep_horizon_protection_on():
    """The optimization is opt-in: an existing command line must not silently
    change eviction behaviour."""
    off = ExpertCacheOffloader(pool_experts=8)
    assert off.horizon_protect is True
    assert ExpertCacheOffloader(pool_experts=8, horizon_protect=False).horizon_protect is False


def test_topk_slice_equivalence_underpins_the_shared_graph_capture():
    """ROUND 7 P12f: graphs are captured at one shared `_GRAPH_K` and the
    result sliced, instead of one graph per requested k. That is only valid
    because `torch.topk` returns indices ordered by descending value, so
    slicing a wider top-k reproduces the narrower one EXACTLY. If this ever
    stopped holding, predictions would silently change."""
    torch.manual_seed(0)
    scores = torch.randn(128)
    wide = torch.topk(scores, 64).indices
    for k in (1, 8, 24, 31, 64):
        assert torch.equal(wide[:k], torch.topk(scores, k).indices), f"k={k}"


def test_graph_k_shares_one_capture_across_drifting_predict_k():
    """`predict_k` is auto-sized from a drifting EMA, so a per-k graph key
    exhausted `_MAX_GRAPHS` and dumped every novel shape onto the eager path
    (measured: 8.46 ms/pass). All k at or below the shared width must now map
    to a single capture."""
    p = HybridExpertPredictor.__new__(HybridExpertPredictor)
    p._marginal = np.zeros((48, 128), dtype=np.float32)
    shared = {p._graph_k(k) for k in (16, 20, 24, 25, 31, 48, 64)}
    assert shared == {64}, shared
    # Above the shared width a request keeps its own graph rather than
    # silently returning too few experts.
    assert p._graph_k(96) == 96


# ---------------------------------------------------------------------------
# agents_horizon_opt_MTP Gate 2a: horizon-OPT over live forecast blocks
# ---------------------------------------------------------------------------
from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
    _FC_NEVER,
    HorizonOPTEviction,
    HorizonOPTLFUEviction,
    ShadowEviction,
    soft_merge,
)


def _fc_cache(eviction, num_layers, E, pool, eviction_prefill=None):
    cache = _GlobalExpertCache(
        param_names=["w13_weight"],
        pool_experts=pool,
        global_num_experts=E,
        device=torch.device("cpu"),
        eviction=eviction,
        per_expert_bytes=16,
        eviction_prefill=eviction_prefill,
    )
    for layer in range(num_layers):
        name = f"layer.{layer}"
        cpu = torch.zeros(E, 2, 2)
        cache.register_layer(name, _FakeRoutedExperts(name, E), {"w13_weight": cpu}, layer)
    cache.build_pool()
    return cache


def _fc_drive(cache, schedule, installs=None, buckets=None):
    """One engine layer-step per `(layer, gids)`: optional install (as
    `ForecastManager.poll` does, before the bump), bump, pin, demand load.
    Returns per-step hit tuples and victims."""
    hits, victims = [], []
    for i, (layer, gids) in enumerate(schedule):
        if installs and i in installs:
            mask, t0, *soft = installs[i]
            cache.eviction.on_forecast(mask, t0, cache._tick, **({"soft": soft[0]} if soft else {}))
        name = f"layer.{layer}"
        res = {g for g in gids if cache.is_resident(name, g)}
        hits.append(tuple(g in res for g in gids))
        cache.bump(name, gids)
        cache.pin_step({(name, g) for g in gids})
        before = set(cache.key_to_slot)
        bucket = buckets[i] if buckets else "decode"
        cache.load([(name, g) for g in gids if g not in res], set(), layer, bucket)
        victims.append(sorted(before - set(cache.key_to_slot)))
        cache.unpin_step()
    return hits, victims


def _fc_block(entries, T0, L, E):
    """{(layer, gid): [depths]} -> uint16 mask."""
    m = np.zeros(L * E, np.uint16)
    for (layer, g), depths in entries.items():
        for d in depths:
            m[layer * E + g] |= 1 << d
    return m


def _ref_block_sim(routing, L, E, capacity, blocks):
    """Pure-Python `simulator_for_caching.kernel.run_kernel_blocks` with
    `score_horizon_opt_lru`, scan eviction, no prefetch. `routing[t][l]` is
    the gid list of step `t*L + l`; `blocks[t]` = {(l, g): [depths]}, visible
    from the first step of iteration t. Ties are impossible by construction
    in the fixtures that call this (top-1 routing, <= 1 prediction/step)."""
    INF = float("inf")
    resident, last_used, pnext, ents = set(), {}, {}, {}
    hits = []
    for t, it in enumerate(routing):
        if t in blocks:
            pnext, ents = {}, {}
            for (layer, g), depths in blocks[t].items():
                steps = sorted((t + d) * L + layer for d in depths)
                ents[(layer, g)] = steps
                pnext[(layer, g)] = steps[0]
        for layer in range(L):
            s = t * L + layer
            keys = [(layer, g) for g in it[layer]]
            hits.append(tuple(k in resident for k in keys))
            for k in keys:
                last_used[k] = s
            miss = [k for k in keys if k not in resident]
            need = len(resident) + len(miss) - capacity
            if need > 0:
                cand = [k for k in resident if k not in keys]

                def score(k):
                    p = pnext.get(k, INF)
                    return (-p, k) if p != INF else (-(2**62) + last_used[k], k)

                for k in sorted(cand, key=score)[:need]:
                    resident.discard(k)
            resident.update(miss)
            for k, steps in ents.items():
                if pnext.get(k) == s:
                    later = [x for x in steps if x > s]
                    pnext[k] = later[0] if later else INF
    return hits


def test_horizon_opt_score_order_tick_offset_and_consumed_depths():
    L, E = 3, 4
    ev = HorizonOPTEviction()
    ev.bind_num_experts(E)
    ev.bind_num_layers(L)
    # key (2, 1): depth 0 at layer 2; key (0, 3): depths 1 and 2 at layer 0
    m = _fc_block({(2, 1): [0], (0, 3): [1, 2]}, 0, L, E)
    ev.on_forecast(m, t0=30, now_tick=30)
    nt = ev.next_tick(np.array([2 * E + 1, 0 * E + 3, 5]))
    assert nt.tolist() == [30 + 0 * L + 2 + 1, 30 + 1 * L + 0 + 1, _FC_NEVER]
    ctx = EvictionContext(cur_layer_idx=0, num_layers=L, tick=31, max_freq=1)
    f = VictimFeatures(
        last_used=np.array([5.0, 1.0, 9.0, 3.0]),
        key_id=np.array([2 * E + 1, 0 * E + 3, 5, 6]),
    )
    s = ev.score([None] * 4, f, ctx)
    # unpredicted (LRU among them) < farther predicted < nearer predicted
    assert np.argsort(s).tolist() == [3, 2, 1, 0]
    # layer 0 executes at ticks 31 and 34: depth 1 is consumed at 34 only
    # after the step (the simulator advances pnext after the step)
    for tick, layer in ((31, 0), (32, 1), (33, 2), (34, 0)):
        ev.on_step(layer, tick)
    assert ev.next_tick(np.array([3])).tolist() == [34]
    ev.on_step(1, 35)
    assert ev.next_tick(np.array([3, 2 * E + 1])).tolist() == [37, _FC_NEVER]


def test_horizon_opt_late_install_drops_executed_layers():
    L, E = 4, 2
    ev = HorizonOPTEviction()
    ev.bind_num_experts(E)
    ev.bind_num_layers(L)
    m = _fc_block({(0, 0): [0, 1], (3, 1): [0]}, 0, L, E)
    ev.on_forecast(m, t0=100, now_tick=102)  # layers 0, 1 already ran
    assert ev.next_tick(np.array([0, 3 * E + 1])).tolist() == [100 + L + 1, 104]


def test_horizon_opt_rebuild_removes_contributor_bits():
    L, E = 2, 4
    ev = HorizonOPTEviction()
    ev.bind_num_experts(E)
    ev.bind_num_layers(L)
    ev.on_forecast(_fc_block({(0, 1): [1], (1, 2): [0]}, 0, L, E), 10, 10)
    ev.on_forecast(_fc_block({(1, 2): [0]}, 0, L, E), 10, 11)  # rebuild, same T0
    assert ev.next_tick(np.array([1, E + 2])).tolist() == [_FC_NEVER, 12]


def test_horizon_opt_empty_block_is_lru():
    rng = np.random.default_rng(0)
    L, E, pool = 3, 6, 7
    sched = [(i % L, sorted(rng.choice(E, 3, replace=False).tolist())) for i in range(300)]
    _, v_lru = _fc_drive(_fc_cache(LRUEviction(), L, E, pool), sched)
    _, v_hz = _fc_drive(_fc_cache(HorizonOPTEviction(), L, E, pool), sched)
    assert v_lru == v_hz


def _tie_free_fixture(seed, L=3, E=5, n_iters=40, H=4, p_true=0.7, p_false=0.2):
    rng = np.random.default_rng(seed)
    routing = [[[int(rng.integers(E))] for _ in range(L)] for _ in range(n_iters)]
    blocks = {}
    for t in range(1, n_iters):
        blk = {}
        for d in range(min(H, n_iters - t)):
            for layer in range(L):
                u = rng.random()
                g = routing[t + d][layer][0] if u < p_true else (
                    int(rng.integers(E)) if u < p_true + p_false else None)
                if g is not None:
                    blk.setdefault((layer, g), []).append(d)
        blocks[t] = blk
    return routing, blocks


@pytest.mark.parametrize("seed", range(8))
def test_horizon_opt_matches_simulator_block_kernel(seed):
    """Tie-free fixtures: identical hit/miss sequence to the simulator's
    semantics, with each block installed at its iteration's layer 0. Dense
    false positives make "a key predicted for the executing step is still
    protected during that step" (the simulator advances pnext after the step)
    decide victims often enough to be checked."""
    L, E, pool = 3, 5, 6
    routing, blocks = _tie_free_fixture(seed, L, E, n_iters=120, p_true=0.5, p_false=0.45)
    sched = [(layer, it[layer]) for it in routing for layer in range(L)]
    installs = {t * L: (_fc_block(b, t * L, L, E), t * L) for t, b in blocks.items()}
    got, _ = _fc_drive(_fc_cache(HorizonOPTEviction(), L, E, pool), sched, installs)
    assert got == _ref_block_sim(routing, L, E, pool, blocks)


def _ref_block_sim_codes(routing, L, E, capacity, blocks):
    """`_ref_block_sim` with rank codes (simulator `score_hopt_w_rank`):
    `blocks[t]` = {(l, g): {depth: code}}, code 1..8 top-8, 9..32 soft. A
    key carries the code of its next predicted step; tiers unpredicted (LRU)
    < soft (deepest code first, then LRU) < top-8 (farthest first)."""
    INF = float("inf")
    resident, last_used, pnext, code, ents = set(), {}, {}, {}, {}
    hits = []
    for t, it in enumerate(routing):
        if t in blocks:
            pnext, code, ents = {}, {}, {}
            for (layer, g), dc in blocks[t].items():
                steps = sorted(((t + d) * L + layer, c) for d, c in dc.items())
                ents[(layer, g)] = steps
                pnext[(layer, g)], code[(layer, g)] = steps[0]
        for layer in range(L):
            s = t * L + layer
            keys = [(layer, g) for g in it[layer]]
            hits.append(tuple(k in resident for k in keys))
            for k in keys:
                last_used[k] = s
            miss = [k for k in keys if k not in resident]
            need = len(resident) + len(miss) - capacity
            if need > 0:
                cand = [k for k in resident if k not in keys]

                def score(k):
                    p = pnext.get(k, INF)
                    if p == INF:
                        return (-(2**62) + last_used[k], k)
                    if code[k] > 8:
                        return (-(2**61) - (code[k] << 25) + last_used[k], k)
                    return (-p, k)

                for k in sorted(cand, key=score)[:need]:
                    resident.discard(k)
            resident.update(miss)
            for k, steps in ents.items():
                if pnext.get(k) == s:
                    later = [x for x in steps if x[0] > s]
                    pnext[k], code[k] = later[0] if later else (INF, 0)
    return hits


def _soft_fixture(seed, L, E, n_iters, H=4):
    """Top-1 routing; per (iteration, depth, layer) at most one top-8 key
    (the true expert or a random one) and one other soft key (random code
    9..32): no two keys tie on any tier's order."""
    rng = np.random.default_rng(seed)
    routing = [[[int(rng.integers(E))] for _ in range(L)] for _ in range(n_iters)]
    blocks = {}
    for t in range(1, n_iters):
        blk: dict = {}
        for d in range(min(H, n_iters - t)):
            for layer in range(L):
                u = rng.random()
                g8 = routing[t + d][layer][0] if u < 0.4 else (
                    int(rng.integers(E)) if u < 0.7 else None)
                if g8 is not None:
                    blk.setdefault((layer, g8), {})[d] = int(rng.integers(1, 9))
                gs = routing[t + d][layer][0] if rng.random() < 0.4 else int(rng.integers(E))
                if gs != g8 and rng.random() < 0.8:
                    blk.setdefault((layer, gs), {})[d] = int(rng.integers(9, 33))
        blocks[t] = blk
    return routing, blocks


def _soft_install(blk, L, E):
    """{(l, g): {depth: code}} -> (top-8 uint16 mask, (16, L*E) soft codes)."""
    mask = np.zeros(L * E, np.uint16)
    soft = np.zeros((16, L * E), np.uint8)
    for (layer, g), dc in blk.items():
        for d, c in dc.items():
            if c <= 8:
                mask[layer * E + g] |= 1 << d
            else:
                soft[d, layer * E + g] = c
    return mask, soft


def test_horizon_opt_soft_tier_matches_simulator_block_kernel():
    """Soft tier (simulator hopt_w_rank) on tie-free fixtures: the same
    hit/miss sequence as the simulator's semantics, and it changes the
    result against top-8 H-OPT on most seeds (the tiers decide victims)."""
    L, E, pool = 3, 5, 6
    differs = 0
    for seed in range(8):
        routing, blocks = _soft_fixture(seed, L, E, n_iters=120)
        sched = [(layer, it[layer]) for it in routing for layer in range(L)]
        installs = {}
        for t, b in blocks.items():
            mask, soft = _soft_install(b, L, E)
            installs[t * L] = (mask, t * L, soft)
        got, _ = _fc_drive(_fc_cache(HorizonOPTEviction(), L, E, pool), sched, installs)
        assert got == _ref_block_sim_codes(routing, L, E, pool, blocks), seed
        top8 = {t: {k: {d: c for d, c in dc.items() if c <= 8} for k, dc in b.items()}
                for t, b in blocks.items()}
        top8 = {t: {k: dc for k, dc in b.items() if dc} for t, b in top8.items()}
        differs += got != _ref_block_sim_codes(routing, L, E, pool, top8)
    assert differs >= 4


def test_horizon_opt_soft_tier_next_step_code_and_drop():
    """A key's tier is its next usable step's: soft at depth 0 then top-8 at
    depth 1 scores soft until depth 0's step has run; the next install
    without a soft tier drops it."""
    L, E = 2, 4
    ev = HorizonOPTEviction()
    ev.bind_num_experts(E)
    ev.bind_num_layers(L)
    mask, soft = _soft_install({(0, 1): {0: 20, 1: 3}, (1, 2): {0: 9}, (1, 3): {0: 30}}, L, E)
    ev.on_forecast(mask, t0=10, now_tick=10, soft=soft)
    ctx = EvictionContext(cur_layer_idx=0, num_layers=L, tick=11, max_freq=1)
    kid = np.array([1, E + 2, E + 3, 0])
    f = VictimFeatures(last_used=np.array([4.0, 2.0, 5.0, 7.0]), key_id=kid)
    # unpredicted < soft code 30 < soft code 20 (LRU irrelevant) < soft code 9
    assert np.argsort(ev.score([None] * 4, f, ctx)).tolist() == [3, 2, 0, 1]
    ev.on_step(0, 11)
    ev.on_step(1, 12)  # layer 0's depth-0 step (tick 11) has run: (0, 1) is top-8 now
    s = ev.score([None] * 4, f, ctx)
    assert s[0] == ev._OFF - 13 and np.argsort(s).tolist() == [3, 2, 1, 0]
    # rebuild: a code at a top-8 step is ignored (the top-8 wins)
    ev.on_forecast(mask, t0=10, now_tick=12, soft=_soft_install({(0, 1): {1: 12}}, L, E)[1])
    assert ev.score([None] * 4, f, ctx).tolist() == [ev._OFF - 13, 2.0, 5.0, 7.0]
    ev.on_forecast(mask, t0=12, now_tick=12)
    assert ev._s1 is None
    s = ev.score([None] * 4, f, ctx)
    assert s.tolist()[1:] == [2.0, 5.0, 7.0]


def test_soft_merge_best_code_per_request_top8_wins():
    rows = np.zeros((3, 2, 4), np.uint8)
    rows[0, 0, 0], rows[1, 0, 0] = 20, 12
    rows[1, 1, 1] = 25
    rows[2, 0, 2] = 9
    rows[0, 0, 3], rows[2, 1, 3] = 10, 13  # step 0 of key 3 is top-8
    top8 = np.array([0, 0, 0, 0b01], np.uint16)
    out = soft_merge(rows, top8)
    assert out.tolist() == [[12, 0, 9, 0], [0, 25, 0, 13]]
    assert soft_merge(rows[:0], top8).tolist() == [[0] * 4, [0] * 4]


def _ref_belady(sched, capacity):
    resident, hits = set(), []
    for i, (layer, gids) in enumerate(sched):
        keys = [(layer, g) for g in gids]
        hits.append(tuple(k in resident for k in keys))
        miss = [k for k in keys if k not in resident]
        need = len(resident) + len(miss) - capacity
        if need > 0:
            def nxt(k):
                for j in range(i + 1, len(sched)):
                    if sched[j][0] == k[0] and k[1] in sched[j][1]:
                        return j
                return float("inf")
            cand = [k for k in resident if k not in keys]
            for k in sorted(cand, key=lambda k: (-nxt(k), k))[:need]:
                resident.discard(k)
        resident.update(miss)
    return hits


def test_horizon_opt_truth_block_covering_the_future_is_belady():
    rng = np.random.default_rng(5)
    L, E, pool, n_iters = 3, 6, 7, 15
    routing = [[[int(rng.integers(E))] for _ in range(L)] for _ in range(n_iters)]
    sched = [(layer, it[layer]) for it in routing for layer in range(L)]
    truth = {}
    for t in range(n_iters):
        for layer in range(L):
            truth.setdefault((layer, routing[t][layer][0]), []).append(t)
    m = _fc_block(truth, 0, L, E)
    got, _ = _fc_drive(_fc_cache(HorizonOPTEviction(), L, E, pool), sched, {0: (m, 0)})
    assert got == _ref_belady(sched, pool)


def _next_tick_recompute(mask, t0, L, E, threshold):
    out = np.full(L * E, _FC_NEVER, np.int64)
    for k in range(L * E):
        for d in range(16):
            tick = t0 + d * L + k // E + 1
            if mask[k] >> d & 1 and tick >= threshold:
                out[k] = tick
                break
    return out


def test_horizon_opt_incremental_next_tick_equals_recompute():
    rng = np.random.default_rng(3)
    L, E = 5, 4
    ev = HorizonOPTEviction()
    ev.bind_num_experts(E)
    ev.bind_num_layers(L)
    tick = 0
    for blk in range(6):
        mask = rng.integers(0, 1 << 7, L * E).astype(np.uint16)
        mask[rng.random(L * E) < 0.5] = 0
        t0 = tick
        late = int(rng.integers(0, 3))
        for layer in range(late):  # a late install: some layers already ran
            tick += 1
            ev.on_step(layer, tick)
        ev.on_forecast(mask, t0, tick)
        assert np.array_equal(ev._next, _next_tick_recompute(mask, t0, L, E, tick + 1))
        for step in range(late, late + 3 * L):
            tick += 1
            ev.on_step(step % L, tick)
            assert np.array_equal(ev._next, _next_tick_recompute(mask, t0, L, E, tick))
        # finish the iteration so the next block starts at layer 0
        while (tick - t0) % L:
            tick += 1
            ev.on_step((tick - t0 - 1) % L, tick)


def test_horizon_opt_prefill_steps_use_prefill_policy_and_count_forecast_evictions():
    """Mixed/prefill steps evict with MRU without reading the block; the next
    pure-decode step uses it."""
    L, E, pool = 2, 4, 4
    cache = _fc_cache(HorizonOPTEviction(), L, E, pool, eviction_prefill=MRUEviction())
    # fill: layer 0 experts 0..3, one per step
    sched = [(0, [g]) for g in range(4)]
    _fc_drive(cache, sched)
    # protect (0,3) -- the MRU choice -- with the forecast
    cache.eviction.on_forecast(_fc_block({(0, 3): [0]}, 0, L, E), cache._tick, cache._tick)
    _, v = _fc_drive(cache, [(1, [0])], buckets=["prefill"])
    assert v == [[("layer.0", 3)]]  # MRU ignored the forecast
    assert cache.evictions_of_forecast == 1
    assert cache.evictions_by_bucket["prefill"] == 1
    cache.eviction.on_forecast(_fc_block({(0, 2): [1]}, 0, L, E), cache._tick, cache._tick)
    _, v = _fc_drive(cache, [(1, [1])], buckets=["decode"])
    assert v == [[("layer.0", 0)]]  # decode: unpredicted LRU first
    assert cache.evictions_of_forecast == 1


def test_horizon_opt_lfu_unpredicted_tier():
    ev = HorizonOPTLFUEviction()
    ev.bind_num_experts(4)
    ev.bind_num_layers(1)
    ctx = EvictionContext(cur_layer_idx=0, num_layers=1, tick=100, max_freq=9)
    f = VictimFeatures(freq=np.array([3.0, 1.0, 1.0]), last_used=np.array([10.0, 90.0, 20.0]),
                       key_id=np.array([0, 1, 2]))
    assert np.argsort(ev.score([None] * 3, f, ctx)).tolist() == [2, 1, 0]


def test_shadow_returns_primary_victims_and_maintains_shadow():
    rng = np.random.default_rng(1)
    L, E, pool = 3, 6, 7
    sched = [(i % L, sorted(rng.choice(E, 2, replace=False).tolist())) for i in range(240)]
    installs = {}
    for t in range(0, 80, 5):
        m = rng.integers(0, 1 << 4, L * E).astype(np.uint16)
        installs[t * L] = (m, t * L)
    _, v_lru = _fc_drive(_fc_cache(LRUEviction(), L, E, pool), sched)
    shadow = ShadowEviction(LRUEviction(), HorizonOPTEviction())
    solo = HorizonOPTEviction()
    c_sh = _fc_cache(shadow, L, E, pool)
    _, v_sh = _fc_drive(c_sh, sched, installs)
    assert v_sh == v_lru
    assert shadow.shadow_calls > 0
    _fc_drive(_fc_cache(solo, L, E, pool), sched, installs)
    assert np.array_equal(shadow.shadow._next, solo._next)
    assert create_eviction("shadow(lru,horizon_opt)").__class__ is ShadowEviction


@pytest.mark.parametrize("seed", range(4))
def test_horizon_opt_key_id_tiebreak_matches_simulator_with_ties(seed):
    """With `tiebreak_key_id` (offline replay only) ties resolve like the
    simulator (lower key id first), so even tie-heavy traces -- top-3
    routing, several predictions per step -- give identical hits."""
    rng = np.random.default_rng(100 + seed)
    L, E, pool, n_iters = 3, 8, 10, 60
    routing = [[sorted(rng.choice(E, 3, replace=False).tolist()) for _ in range(L)]
               for _ in range(n_iters)]
    blocks = {}
    for t in range(1, n_iters):
        blk = {}
        for d in range(min(3, n_iters - t)):
            for layer in range(L):
                for g in rng.choice(E, 3, replace=False).tolist():
                    blk.setdefault((layer, g), []).append(d)
        blocks[t] = {k: sorted(set(v)) for k, v in blk.items()}
    sched = [(layer, it[layer]) for it in routing for layer in range(L)]
    installs = {t * L: (_fc_block(b, t * L, L, E), t * L) for t, b in blocks.items()}
    ev = HorizonOPTEviction(tiebreak_key_id=True)
    got, _ = _fc_drive(_fc_cache(ev, L, E, pool), sched, installs)
    assert got == _ref_block_sim(routing, L, E, pool, blocks)


def test_horizon_opt_recompute_bitwise_equals_int64_form():
    """Phase 5d O3: the uint16/table `_recompute` equals the original int64
    formula bit for bit (q1 and q2, NaN where no depth is left)."""
    from vllm.model_executor.offloader.expert_cache import (
        _FC_KEEP_BITS,
        _FC_MAX_DEPTHS,
        _LOWEST_BIT,
    )

    rng = np.random.default_rng(11)
    L, E = 40, 256
    ev = HorizonOPTEviction()
    ev.bind_num_experts(E)
    ev.bind_num_layers(L)
    for _ in range(20):
        mask = rng.integers(0, 1 << 16, L * E).astype(np.uint16)
        mask[rng.random(L * E) < 0.3] = 0
        t0 = int(rng.integers(0, 10**6))
        thr = t0 + 1 + int(rng.integers(0, 17 * L))
        ev.on_forecast(mask, t0, thr - 1)
        base = (t0 + 1 + np.arange(L, dtype=np.int64))[:, None]
        dmin = np.clip(-((base - thr) // L), 0, _FC_MAX_DEPTHS)
        m1 = mask.astype(np.int64).reshape(L, E) & _FC_KEEP_BITS[dmin]
        m2 = m1 & (m1 - 1)
        off = HorizonOPTEviction._OFF - base
        for got, m in ((ev._q1, m1), (ev._q2, m2)):
            want = (off - _LOWEST_BIT[m] * L).astype(np.float64)
            want[m == 0] = np.nan
            assert np.array_equal(got, want.reshape(-1), equal_nan=True)


# ---------------------------------------------------------------------------
# agents_horizon_opt_MTP Phase 6: fast paths must be observationally identical
# ---------------------------------------------------------------------------


_FC_STAT_KEYS = ("issued", "used", "candidates", "truncated", "budget_sum",
                 "evict_unpredicted", "evict_predicted", "stop_no_victim",
                 "victim_queue_builds", "ahead_ticks_sum")


def _phase6_run(monkeypatch, waves: int, knobs: dict[str, str], steps,
                eviction=None, forecasts=None, fc_budget: int | None = None,
                probs=None) -> dict:
    """Drive `steps` (per step: one topk tensor per layer) through a fresh
    cache (LRU decode unless `eviction`, MRU prefill, frequent eviction) and
    record every published map, the pool weights behind it, and the residency
    after each layer-step. `forecasts[(step, layer)] = mask` installs a
    forecast block (T0 = the step's layer-0 tick) before that layer-step, as
    `ForecastManager.poll` does. `fc_budget`: 7G prefetch budget per decode
    layer-step, fixed (no timing; the guard always allows). `probs[(step,
    layer)] = (table, rows)`: a pEAM install (`on_forecast_probs`), likewise."""
    for k in ("VLLM_EC_LEAN", "VLLM_EC_ROUTE_PINNED", "VLLM_EC_STATIC_MAP",
              "VLLM_EC_FOREACH_COPY", "VLLM_EC_FC_PREFETCH", "VLLM_EC_NATIVE",
              "VLLM_EC_NATIVE_CHECK"):
        monkeypatch.setenv(k, knobs.get(k, "0"))
    off, cache, mods = _wire(num_layers=4, E=16, pool_experts=20, waves=waves,
                             eviction=eviction)
    off._detailed_stats = False
    cache.eviction_prefill = MRUEviction()
    off._resolve_fast_paths()
    if fc_budget is not None:
        fcp = off._fcp
        fcp.budget = lambda idx: fc_budget
        fcp.on_inflight = lambda inflight, has_misses: True
        fcp.allow_next = lambda capacity: True
    maps, residency = [], []
    for i, step in enumerate(steps):
        t0 = cache._tick
        for layer_idx, (m, topk) in enumerate(zip(mods, step)):
            if forecasts and (i, layer_idx) in forecasts:
                fc = forecasts[(i, layer_idx)]
                mask, soft = fc if isinstance(fc, tuple) else (fc, None)
                cache.eviction.on_forecast(mask, t0, cache._tick,
                                           **({"soft": soft} if soft is not None else {}))
            if probs and (i, layer_idx) in probs:
                cache.eviction.on_forecast_probs(*probs[(i, layer_idx)])
            for _ in off.iter_expert_waves(m, topk.to(DEVICE)):
                emap = m._expert_map.cpu()
                maps.append(emap.tolist())
                live = [g for g in range(16) if emap[g] >= 0]
                _assert_resident_and_correct(m, cache, layer_idx, live)
            residency.append(list(cache.slot_to_key))
    return {
        "maps": maps, "residency": residency, "lean": off._lean,
        "gpu_paths": (off._route_bufs is not None, cache._static_map,
                      cache._foreach_copy),
        "counters": (off.hot_hits, off.cold_streamed, dict(off.bucket_stats),
                     dict(cache.evictions_by_bucket), off._pass_count, cache._tick,
                     dict(off.prefetch_budget_zero)),
        "last_used": dict(cache.last_used.items()),
        "fc": ({k: off._fcp.stats[k] for k in _FC_STAT_KEYS} if off._fcp else None,
               sorted(cache.fc_prefetch_unused), cache.fc_prefetch_wasted),
        "native": off._native is not None,
        "check": ({k: v for k, v in off._fcp.stats.items() if k.startswith("native_check")}
                  if off._fcp else None),
        "cache": cache,
    }


@pytest.mark.parametrize("waves", [1, 2])
def test_phase6_fast_paths_match_original(monkeypatch, waves):
    """B1 lean, B2 pinned routing readback, B3 static map publication and B6
    batched copy submission (Phase 6) change no hit/miss, victim, map, weight
    or counter."""
    g = torch.Generator().manual_seed(7)
    steps = []
    for i in range(30):
        n_tok = 5 if i % 10 == 0 else 1  # a prefill-sized step every 10
        steps.append([torch.randint(0, 16, (n_tok, 4), generator=g) for _ in range(4)])
    base = _phase6_run(monkeypatch, waves, {}, steps)
    fast = _phase6_run(monkeypatch, waves, {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1",
                                            "VLLM_EC_STATIC_MAP": "1",
                                            "VLLM_EC_FOREACH_COPY": "1"}, steps)
    assert fast["lean"] and not base["lean"]
    assert fast["gpu_paths"] == (
        (True, True, True) if DEVICE.type == "cuda" else (False, False, False)
    )
    assert base["counters"][1] > 0 and sum(base["counters"][3].values()) > 0  # evicts
    for key in ("maps", "residency", "counters", "last_used"):
        assert fast[key] == base[key], key


@pytest.mark.parametrize("policy", ["horizon_opt", "shadow"])
def test_phase6_fast_paths_match_original_forecast_policy(monkeypatch, policy):
    """Phase 5e: the Phase 6 paths (B1 lean included) under the stateful
    forecast policies, with forecast installs at layer 0 and late (layer 2),
    change no victim, map, weight or counter."""
    L, E = 4, 16
    g = torch.Generator().manual_seed(11)
    rng = np.random.default_rng(11)
    steps, forecasts = [], {}
    for i in range(40):
        n_tok = 5 if i % 10 == 0 else 1
        steps.append([torch.randint(0, 16, (n_tok, 4), generator=g) for _ in range(L)])
        if i % 10:  # decode steps get a block; some arrive late
            mask = np.zeros(L * E, np.uint16)
            for key in rng.choice(L * E, 24, replace=False):
                mask[key] = rng.integers(1, 1 << 7)
            forecasts[(i, 2 if i % 3 == 0 else 0)] = mask

    def make():
        return (HorizonOPTEviction() if policy == "horizon_opt"
                else ShadowEviction(LRUEviction(), HorizonOPTEviction()))

    knobs = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1"}
    base = _phase6_run(monkeypatch, 1, {}, steps, make(), forecasts)
    fast = _phase6_run(monkeypatch, 1, knobs, steps, make(), forecasts)
    assert fast["lean"] and not base["lean"]
    assert sum(base["counters"][3].values()) > 0  # evicts
    for key in ("maps", "residency", "counters", "last_used"):
        assert fast[key] == base[key], key


def _tie_free_steps(L: int, E: int, n: int, seed: int):
    """One expert per layer-step (a 2-token "prefill" step every 7th routes
    both tokens to it), after a warm-up touching every key once: every key's
    last use is a distinct tick, so no eviction score ties."""
    g = np.random.default_rng(seed)
    steps = [[torch.tensor([[(i + layer) % E]]) for layer in range(L)] for i in range(E)]
    for i in range(n):
        rows = 2 if i % 7 == 3 else 1
        steps.append([torch.full((rows, 1), int(g.integers(E))) for _ in range(L)])
    return steps


def _tie_free_forecasts(steps, L: int, E: int, first: int, seed: int):
    """A block at layer 0 (every 5th late, at layer 2) of each decode step
    from `first`: one expert per (layer, depth), depths 0..3, so predicted
    keys never share a tick."""
    g = np.random.default_rng(seed)
    out = {}
    for i in range(first, len(steps)):
        if steps[i][0].shape[0] > 1:
            continue
        mask = np.zeros(L * E, np.uint16)
        for layer in range(L):
            for d in range(4):
                mask[layer * E + int(g.integers(E))] |= 1 << d
        out[(i, 2 if i % 5 == 0 else 0)] = mask
    return out


@requires_cuda
@pytest.mark.parametrize("policy", ["lru", "horizon_opt"])
def test_native_core_matches_python_path(monkeypatch, policy):
    """7H N1: decode layer-steps through the native core (prefill steps stay
    on the Python path, sharing its state) give the same hits, victims,
    prefetches, slots, maps, weights and counters as the Python path when no
    eviction scores tie; check mode finds no q1/q2, candidate or key -> slot
    difference."""
    L, E = 4, 16
    steps = _tie_free_steps(L, E, 60, seed=3)
    knobs = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1"}
    kw: dict = {}
    if policy == "horizon_opt":
        knobs["VLLM_EC_FC_PREFETCH"] = "1"
        kw = {"forecasts": _tie_free_forecasts(steps, L, E, E, seed=5), "fc_budget": 2}

    def make():
        return LRUEviction() if policy == "lru" else HorizonOPTEviction()

    base = _phase6_run(monkeypatch, 1, knobs, steps, make(), **kw)
    nat = _phase6_run(monkeypatch, 1, {**knobs, "VLLM_EC_NATIVE": "1",
                                       "VLLM_EC_NATIVE_CHECK": "1"}, steps, make(), **kw)
    assert nat["native"] and not base["native"]
    assert sum(base["counters"][3].values()) > 0  # evicts
    if policy == "horizon_opt":
        assert base["fc"][0]["issued"] > 0 and base["fc"][0]["evict_unpredicted"] > 0
        chk = nat["check"]
        assert chk["native_check_calls"] > 0
        assert not any(v for k, v in chk.items() if k != "native_check_calls"), chk
    for key in ("maps", "residency", "counters", "last_used", "fc"):
        assert nat[key] == base[key], key


@requires_cuda
@pytest.mark.parametrize("policy", ["lru", "horizon_opt"])
def test_native_core_state_consistent_under_ties(monkeypatch, policy):
    """7H N1 with top-4 routing (ties broken differently than numpy's): every
    published expert holds its own weights (`_phase6_run` checks), and the
    Python containers the core writes through stay mutually consistent."""
    L, E = 4, 16
    g = torch.Generator().manual_seed(9)
    steps = [[torch.randint(0, E, (5 if i % 10 == 0 else 1, 4), generator=g)
              for _ in range(L)] for i in range(40)]
    rng = np.random.default_rng(9)
    forecasts, kw = {}, {}
    knobs = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1",
             "VLLM_EC_NATIVE": "1"}
    if policy == "horizon_opt":
        for i in range(40):
            if i % 10:
                mask = np.zeros(L * E, np.uint16)
                for key in rng.choice(L * E, 24, replace=False):
                    mask[key] = rng.integers(1, 1 << 7)
                forecasts[(i, 2 if i % 3 == 0 else 0)] = mask
        knobs["VLLM_EC_FC_PREFETCH"] = "1"
        kw = {"forecasts": forecasts, "fc_budget": 3}
    run = _phase6_run(monkeypatch, 1, knobs, steps,
                      LRUEviction() if policy == "lru" else HorizonOPTEviction(), **kw)
    c = run["cache"]
    assert run["native"] and run["counters"][1] > 0
    assert all(c.key_to_slot[k] == s for s, k in enumerate(c.slot_to_key) if k is not None)
    assert len(c.key_to_slot) == sum(k is not None for k in c.slot_to_key)
    c._assert_masks_consistent()
    assert c._free_slots_set == set(range(c.pool_experts)) - c._occupied_slots
    for s in c._occupied_slots:
        layer, gid = c.slot_to_key[s]
        assert c._slot_key_id[s] == c._layer_idx_of[layer] * E + gid
        assert c._slot_last_used[s] == c.last_used.get((layer, gid), 0)
    assert not c._pinned_mask.any()
    if policy == "horizon_opt":
        assert run["fc"][0]["issued"] > 0
        assert set(run["fc"][1]) <= set(c.key_to_slot)


@requires_cuda
def test_native_core_matches_python_path_soft_tier(monkeypatch):
    """Soft tier: native decode layer-steps give the Python path's hits,
    victims, maps and counters when no eviction scores tie (one top-8 and
    six soft keys per (layer, depth), distinct last uses), with victims
    taken from the unpredicted and the soft tier."""
    L, E = 4, 16
    steps = _tie_free_steps(L, E, 60, seed=3)
    g = np.random.default_rng(6)
    forecasts = {}
    for key, mask in _tie_free_forecasts(steps, L, E, E, seed=5).items():
        # two requests' rows: min code wins, codes at top-8 steps are ignored
        soft = np.zeros((2, 4, L * E), np.uint8)
        for layer in range(L):
            for d in range(4):
                free = [e for e in range(E) if not (mask[layer * E + e] >> d) & 1]
                for e in g.choice(free, 6, replace=False):
                    soft[g.integers(2), d, layer * E + e] = g.integers(9, 33)
                    if g.random() < 0.3:
                        soft[g.integers(2), d, layer * E + e] = g.integers(9, 33)
                top = [e for e in range(E) if (mask[layer * E + e] >> d) & 1]
                soft[g.integers(2), d, layer * E + top[0]] = g.integers(9, 33)
        forecasts[key] = (mask, soft)
    knobs = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1"}
    base = _phase6_run(monkeypatch, 1, knobs, steps, HorizonOPTEviction(), forecasts)
    nat = _phase6_run(monkeypatch, 1, {**knobs, "VLLM_EC_NATIVE": "1", "VLLM_EC_NATIVE_CHECK": "1"},
                      steps, HorizonOPTEviction(), forecasts)
    plain = _phase6_run(monkeypatch, 1, knobs, steps, HorizonOPTEviction(),
                        {k: m for k, (m, _) in forecasts.items()})
    assert nat["native"] and not base["native"]
    assert sum(base["counters"][3].values()) > 0  # evicts
    for key in ("maps", "residency", "counters", "last_used"):
        assert nat[key] == base[key], key
    assert plain["residency"] != base["residency"]  # the soft tier decided victims
    unpred, soft, top8 = nat["cache"].eviction._native.tier_victims()
    assert soft > 0 and unpred > 0


@requires_cuda
@pytest.mark.parametrize("pf_victim", ["current", "policy"])
def test_native_core_matches_python_path_soft_tier_prefetch(monkeypatch, pf_victim):
    """Soft tier with 7G prefetch: native decode layer-steps (demand victims
    by the soft tier, prefetch victims from either queue) give the Python
    path's hits, victims, prefetches, maps and counters when no score ties;
    the policy-order queue takes prefetch victims from the soft tier."""
    L, E = 4, 16
    steps = _tie_free_steps(L, E, 60, seed=3)
    g = np.random.default_rng(6)
    forecasts = {}
    for key, mask in _tie_free_forecasts(steps, L, E, E, seed=5).items():
        soft = np.zeros((4, L * E), np.uint8)
        for layer in range(L):
            for d in range(4):
                free = [e for e in range(E) if not (mask[layer * E + e] >> d) & 1]
                for e in g.choice(free, 6, replace=False):
                    soft[d, layer * E + e] = g.integers(9, 33)
        forecasts[key] = (mask, soft)
    monkeypatch.setenv("VLLM_EC_FC_PF_VICTIM", pf_victim)
    knobs = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1",
             "VLLM_EC_FC_PREFETCH": "1"}
    kw = {"forecasts": forecasts, "fc_budget": 3}
    base = _phase6_run(monkeypatch, 1, knobs, steps, HorizonOPTEviction(), **kw)
    nat = _phase6_run(monkeypatch, 1, {**knobs, "VLLM_EC_NATIVE": "1", "VLLM_EC_NATIVE_CHECK": "1"},
                      steps, HorizonOPTEviction(), **kw)
    assert nat["native"] and not base["native"]
    assert base["fc"][0]["issued"] > 0 and sum(base["counters"][3].values()) > 0
    chk = nat["check"]
    assert chk["native_check_calls"] > 0
    assert not any(v for k, v in chk.items() if k != "native_check_calls"), chk
    for key in ("maps", "residency", "counters", "last_used", "fc"):
        assert nat[key] == base[key], key
    pf = nat["cache"].eviction._native.pf_tier_victims()
    if pf_victim == "policy":
        assert pf[1] > 0, pf  # soft-tier prefetch victims
    else:
        assert pf == (0, 0, 0)


def _tie_free_peams(steps, L: int, E: int, first: int, seed: int):
    """MoE-Infinity Phase 9: a pEAM install (2 requests, each row a random
    distribution per layer) at layer 0 (every 5th late, at layer 2) of each
    decode step from `first`: continuous values, so no Algorithm 1 score ties."""
    g = np.random.default_rng(seed)
    out = {}
    for i in range(first, len(steps)):
        if steps[i][0].shape[0] > 1:
            continue
        rows = g.dirichlet(np.ones(E), size=(2, L)).reshape(2, L * E)
        out[(i, 2 if i % 5 == 0 else 0)] = (rows.sum(axis=0), rows)
    return out


@requires_cuda
def test_native_core_matches_python_path_mil(monkeypatch):
    """MoE-Infinity Phase 9: MI-L (`MoEInfinityPEAMEviction`) decode
    layer-steps through the native core -- Algorithm 1 + proximity demand
    victims, the pEAM prefetch under a fixed budget -- give the same hits,
    victims, prefetches, slots, maps, weights, counters and policy calls as the
    Python path when no scores tie (LRU order before the first install); check
    mode finds no score, candidate or Algorithm 1 difference."""
    L, E = 4, 16
    steps = _tie_free_steps(L, E, 60, seed=3)
    knobs = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1",
             "VLLM_EC_FC_PREFETCH": "1"}
    kw = {"probs": _tie_free_peams(steps, L, E, E + 5, seed=5), "fc_budget": 2}
    base = _phase6_run(monkeypatch, 1, knobs, steps, MoEInfinityPEAMEviction(), **kw)
    nat = _phase6_run(monkeypatch, 1, {**knobs, "VLLM_EC_NATIVE": "1",
                                       "VLLM_EC_NATIVE_CHECK": "1"},
                      steps, MoEInfinityPEAMEviction(), **kw)
    assert nat["native"] and not base["native"]
    assert sum(base["counters"][3].values()) > 0  # evicts
    assert base["fc"][0]["issued"] > 0 and base["fc"][0]["truncated"] > 0
    for key in ("maps", "residency", "counters", "last_used", "fc"):
        assert nat[key] == base[key], key
    pb, pn = base["cache"].eviction, nat["cache"].eviction
    assert (pn.calls, pn.unpredicted_calls) == (pb.calls, pb.unpredicted_calls)
    assert pb.unpredicted_calls > 0 and pb.calls > pb.unpredicted_calls
    chk = dict(nat["cache"].alg1_check_stats)
    assert chk["calls"] > 0 and not chk.get("fail") and not chk.get("native_score_diff"), chk
    assert nat["check"]["native_check_calls"] > 0
    assert not nat["check"].get("native_check_cand_diff"), nat["check"]


@requires_cuda
def test_native_core_state_consistent_under_ties_mil(monkeypatch):
    """MoE-Infinity Phase 9, MI-L with top-4 routing and pEAM installs (ties
    broken by slot natively): weights behind every published map, mutually
    consistent Python containers, prefetches issued and accounted, and the
    live Algorithm 1 self-check (tie-aware) finds no failure."""
    L, E = 4, 16
    g = torch.Generator().manual_seed(9)
    steps = [[torch.randint(0, E, (5 if i % 10 == 0 else 1, 4), generator=g)
              for _ in range(L)] for i in range(40)]
    rng = np.random.default_rng(9)
    probs = {}
    for i in range(3, 40):
        if i % 10:
            rows = rng.dirichlet(np.ones(E), size=(3, L)).reshape(3, L * E)
            probs[(i, 2 if i % 3 == 0 else 0)] = (rows.sum(axis=0), rows)
    knobs = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1",
             "VLLM_EC_NATIVE": "1", "VLLM_EC_NATIVE_CHECK": "1", "VLLM_EC_FC_PREFETCH": "1"}
    run = _phase6_run(monkeypatch, 1, knobs, steps, MoEInfinityPEAMEviction(),
                      probs=probs, fc_budget=3)
    c = run["cache"]
    assert run["native"] and run["counters"][1] > 0
    assert all(c.key_to_slot[k] == s for s, k in enumerate(c.slot_to_key) if k is not None)
    assert len(c.key_to_slot) == sum(k is not None for k in c.slot_to_key)
    c._assert_masks_consistent()
    assert c._free_slots_set == set(range(c.pool_experts)) - c._occupied_slots
    for s in c._occupied_slots:
        layer, gid = c.slot_to_key[s]
        assert c._slot_key_id[s] == c._layer_idx_of[layer] * E + gid
        assert c._slot_last_used[s] == c.last_used.get((layer, gid), 0)
    assert not c._pinned_mask.any()
    assert run["fc"][0]["issued"] > 0
    assert set(run["fc"][1]) <= set(c.key_to_slot)
    chk = dict(c.alg1_check_stats)
    assert chk["calls"] > 0 and not chk.get("fail") and not chk.get("native_score_diff"), chk


# ---------------------------------------------------------------------------
# agents_horizon_opt_MTP 7G: forecast-driven prefetch
# ---------------------------------------------------------------------------
from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
    _FcPrefetchState,
    fc_prefetch_candidates,
    fc_prefetch_victim_floor,
)


def test_fc_prefetch_candidates_cover_forecast_nearest_first():
    """Targets are every not-yet-run predicted expert of the in-force block
    (all drafted iterations), nearest tick first, residents skipped;
    `max_tick` and `limit` truncate. The victim floor of a target is the
    first tick of the iteration after the target's."""
    L, E, T0 = 4, 8, 20
    ev = HorizonOPTEviction()
    ev.bind_num_experts(E)
    ev.bind_num_layers(L)
    blk = _fc_block({(2, 5): [0], (3, 1): [0], (3, 6): [0], (0, 4): [1],
                     (1, 2): [0], (1, 3): [2]}, T0, L, E)
    ev.on_forecast(blk, T0, T0)
    for layer in range(2):  # layers 0, 1 of the block's first iteration run
        ev.on_step(layer, T0 + layer + 1)
    now = T0 + 2  # tick of layer 1
    res = np.zeros(L * E, bool)
    res[3 * E + 6] = True
    kid, tk = fc_prefetch_candidates(ev._q1, now, res, 99)
    # (1, 2) already ran; (3, 6) resident; (1, 3) is two iterations ahead
    assert kid.tolist() == [2 * E + 5, 3 * E + 1, 0 * E + 4, 1 * E + 3]
    assert tk.tolist() == [23, 24, 25, 30]
    assert fc_prefetch_victim_floor(tk, now, 1, L).tolist() == [25, 25, 29, 33]
    kid, _ = fc_prefetch_candidates(ev._q1, now, res, 99, max_tick=now - 1 + L - 1)
    assert kid.tolist() == [2 * E + 5, 3 * E + 1]
    kid, _ = fc_prefetch_candidates(ev._q1, now, res, 3)
    assert kid.tolist() == [2 * E + 5, 3 * E + 1, 0 * E + 4]


def test_fc_prefetch_state_window_budget_and_aimd():
    """Window = entry-to-entry time minus the layer's demand copies (decode to
    decode, consecutive layers only); budget after WARM samples; an in-flight
    batch at entry blocks the layer and shrinks the safety factor."""
    st = _FcPrefetchState(num_layers=2, ms_per_expert=0.5, safety=1.0, next_min_ratio=0.5)
    t = 0.0
    for _ in range(_FcPrefetchState.WARM):
        st.on_entry(0, t, True)
        st.on_layer(0, 10, 2)  # 2 misses = 1 ms of demand copies
        t += 0.005  # 5 ms to the next layer entry
        st.on_entry(1, t, True)
        st.on_layer(1, 10, 0)
        t += 0.010
    assert st.window[0] == pytest.approx(4.0)
    assert st.budget(0) == 8  # 1.0 * 4 ms / 0.5 ms
    st.on_entry(0, t + 1.0, False)  # prefill entry: no window update
    assert st.samples[1] == _FcPrefetchState.WARM - 1
    assert st.on_inflight(True, True) is False
    assert st.stats["demand_blocked"] == 1 and st.s == pytest.approx(0.8)
    assert st.budget(0) == 6
    assert st.on_inflight(False, True) is True and st.s == pytest.approx(0.81)
    assert st.refs_per_step == 20
    assert st.allow_next(10) and not st.allow_next(9)
    # measured copies replace the start-up calibration, then are tracked
    st.on_copy_sample(4, 1.0)
    assert st.ms_per_expert == pytest.approx(0.25) and st.budget(0) == 12  # int(.81 * 4 / .25)
    st.on_copy_sample(2, 1.0)
    assert st.ms_per_expert == pytest.approx(0.275)
    assert st.summary()["ms_per_expert_startup"] == 0.5


def test_load_spare_until_evicts_unpredicted_then_later_predicted():
    """A prefetch load evicts unpredicted experts first, then predicted ones
    farthest first while their next tick clears the floor of the key they
    make room for, and truncates at the first key without such a victim
    instead of raising; an evicted never-hit prefetch counts wasted."""
    L, E, pool = 2, 4, 4
    cache = _fc_cache(HorizonOPTEviction(), L, E, pool)
    for g in range(4):  # fill with layer 0's experts 0..3
        cache.bump("layer.0", [g])
        cache.load([("layer.0", g)], set(), 0, "decode")
    t0 = cache._tick
    # layer 0: expert 0 predicted next iteration, expert 1 the one after
    blk = _fc_block({(0, 0): [1], (0, 1): [2]}, t0, L, E)
    cache.eviction.on_forecast(blk, t0, t0)
    assert cache.eviction.next_tick(np.array([0, 1])).tolist() == [t0 + 3, t0 + 5]
    cache.fc_prefetch_unused.add(("layer.0", 2))
    keys = [("layer.1", g) for g in range(4)]
    floor = dict(zip(keys, [0, 0, t0 + 4, t0 + 4]))
    cache.load(keys, set(), 1, "decode", source="prefetch", spare_until=floor)
    # g0, g1 <- unpredicted 2, 3; g2 <- expert 1 (t0+5 >= t0+4); expert 0
    # (t0+3) is below g3's floor: g3 not loaded
    assert set(cache.key_to_slot) == {("layer.0", 0), ("layer.1", 0), ("layer.1", 1), ("layer.1", 2)}
    assert cache.fc_prefetch_wasted == 1 and not cache.fc_prefetch_unused
    assert cache.evictions_by_bucket["decode"] == 3


def test_fc_prefetch_victim_queue_order_and_floor():
    """Lean prefetch victims: unpredicted residents oldest first, then
    predicted ones farthest first down to the floor, then stop; pinned and
    changed entries are skipped."""
    import types
    from vllm.model_executor.offloader.expert_cache import ExpertCacheOffloader

    L, E, pool = 2, 4, 6
    cache = _fc_cache(HorizonOPTEviction(), L, E, pool)
    for g in range(3):
        for layer in range(2):
            cache.bump(f"layer.{layer}", [g])
            cache.load([(f"layer.{layer}", g)], set(), layer, "decode")
    # residents (layer, g): (0,0) (1,0) (0,1) (1,1) (0,2) (1,2), in that LRU order
    t0 = cache._tick
    blk = _fc_block({(0, 0): [1], (1, 0): [2], (0, 1): [2]}, t0, L, E)
    cache.eviction.on_forecast(blk, t0, t0)
    q1 = cache.eviction._q1
    cache._pinned_mask[cache.key_to_slot[("layer.1", 2)]] = True
    off = types.SimpleNamespace(_cache=cache, _fcp=None, _FCP_VQ_LEN=128,
                                _fcp_vq=[], _fcp_vq_i=0, _fcp_vq_tick=-1)
    off._fcp_build_victims = lambda q: ExpertCacheOffloader._fcp_build_victims(off, q)
    nxt = lambda f: ExpertCacheOffloader._fcp_next_victim(off, q1, f)  # noqa: E731
    k = {s: (cache.slot_to_key[s][0][-1], cache.slot_to_key[s][1]) for s in range(pool)}
    got = []
    for floor in [0, 0, t0 + 5, t0 + 5]:
        s = nxt(floor)
        got.append(None if s < 0 else k[s])
    # unpredicted (1,1), (0,2) [(1,2) pinned]; then farthest predicted:
    # (0,1) at t0+5 and (1,0) at t0+6 -> (1,0) first; (0,1) clears t0+5
    assert got == [("1", 1), ("0", 2), ("1", 0), ("0", 1)]
    assert nxt(t0 + 4) == -1  # left: (0,0) at t0+3, below the floor
    assert k[nxt(t0 + 3)] == ("0", 0)


def test_fc_prefetch_gate_economics_and_probe():
    """7H gate: open when issued x used fraction x copy time x kappa covers
    the planning time not hidden behind this layer's demand copies; a closed
    gate still plans every `gate_probe`-th time; the used fraction follows
    resolved prefetches every USE_PERIOD layer-steps."""
    st = _FcPrefetchState(num_layers=2, ms_per_expert=0.25, gate=True, gate_kappa=1.0,
                          gate_probe=4)
    st.plan_ms, st.issued_per_call, st.use_rate = 0.2, 2.0, 0.5  # saves 0.25 ms
    assert st.gate(0)
    st.use_rate = 0.3  # saves 0.15 < 0.2
    assert [st.gate(0) for _ in range(8)] == [False, False, False, True] * 2
    assert st.gate(1)  # one demand copy (0.25 ms) hides the planning
    assert st.stats["gate_closed"] == 6 and st.stats["gate_probe"] == 2
    st.on_plan(1.2, 4)
    assert st.plan_ms == pytest.approx(0.3) and st.issued_per_call == pytest.approx(2.2)
    for i in range(1, 2 * _FcPrefetchState.USE_PERIOD + 1):
        st.on_resolved(used=i // 2, wasted=i - i // 2)  # half used
    assert st.use_rate == pytest.approx(0.3 + 0.2 * 0.2 + 0.2 * (0.5 - 0.34))
    assert _FcPrefetchState(num_layers=2, ms_per_expert=0.25).gate(0)  # gate off


def test_fc_preselect_matches_post_bump_selection():
    """7H preselect (before the routing wait, tick not yet bumped) picks the
    same candidates as the post-bump scan, including keys of the previous
    layer whose tick just passed (on_step moves them to their next depth);
    it is skipped at layer 0 (on_step recomputes the block there)."""
    import types
    from vllm.model_executor.offloader.expert_cache import ExpertCacheOffloader as Off

    L, E, pool = 4, 8, 6
    cache = _fc_cache(HorizonOPTEviction(), L, E, pool)
    for g in range(3):
        cache.bump("layer.3", [g])
        cache.load([("layer.3", g)], set(), 3, "decode")
    t0 = cache._tick
    # (1, 2) runs at layer 1 now and is predicted again one iteration later
    blk = _fc_block({(1, 2): [0, 1], (2, 5): [0], (3, 1): [0], (3, 6): [1],
                     (0, 4): [1], (2, 3): [2]}, t0, L, E)
    cache.eviction.on_forecast(blk, t0, t0)
    fcp = _FcPrefetchState(num_layers=L, ms_per_expert=0.5, safety=1.0)
    fcp.window[:], fcp.samples[:] = 100.0, _FcPrefetchState.WARM
    off = types.SimpleNamespace(_cache=cache, _fcp=fcp, _fcp_pre=None,
                                _layer_order=[f"layer.{i}" for i in range(L)],
                                _FCP_PRESELECT_SLACK=Off._FCP_PRESELECT_SLACK)
    off._fcp_resident_mask = lambda c: Off._fcp_resident_mask(off, c)
    off._fcp_max_tick = lambda *a: Off._fcp_max_tick(off, *a)
    # engine order per layer-step: preselect (before the routing wait), bump, demand load;
    # (1, 2) is not routed at layer 1, so its next tick moves to depth 1
    seen_swap = False
    for layer, gids in ((0, [7]), (1, [0]), (2, [5]), (3, [1]), (0, [4])):
        name = f"layer.{layer}"
        Off._fc_preselect(off, layer)
        pre = off._fcp_pre
        cache.bump(name, gids)
        if layer == 0:
            assert pre is None
        else:
            now = cache._tick
            kid, tk = fc_prefetch_candidates(cache.eviction._q1, now,
                                             off._fcp_resident_mask(cache), 99)
            assert pre[0] == now and pre[3] == cache.eviction._recomputed_at
            assert pre[1].tolist() == kid.tolist() and pre[2].tolist() == tk.tolist()
            seen_swap |= layer == 2 and 1 * E + 2 in kid.tolist()
        cache.load([(name, g) for g in gids if not cache.is_resident(name, g)], set(), layer,
                   "decode")
    assert seen_swap


def test_horizon_opt_cleared_forecast_scores_like_lru():
    """7H: after on_forecast_cleared the policy has no block and orders by
    last use only (the depth controller's "off" mode = LRU eviction)."""
    L, E = 2, 4
    ev = HorizonOPTEviction()
    ev.bind_num_experts(E)
    ev.bind_num_layers(L)
    ev.on_forecast(_fc_block({(0, 1): [0]}, 10, L, E), 10, 10)
    assert ev.has_block
    ev.on_forecast_cleared()
    assert not ev.has_block and ev._q1 is None
    import types
    f = types.SimpleNamespace(last_used=np.array([5.0, 3.0, 9.0]),
                              key_ids_or_derive=lambda keys, e: np.array([0, 1, 2]))
    assert ev.score([], f, None).tolist() == [5.0, 3.0, 9.0]

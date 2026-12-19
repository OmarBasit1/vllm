# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Global cross-layer expert cache with single-pass (selectable 1/2 wave) compute.

One GPU pool of expert rows is shared across *all* MoE layers (only one layer
runs at a time). Experts a step needs that are already resident ("hits") cost no
transfer; the rest ("misses") are loaded on demand into the pool, evicting the
least-valuable resident experts. Because one layer's full working set
(``<= global_num_experts`` experts) always fits the pool, a layer never has to be
tiled into ``ceil(cold/width)`` waves — the wave count is a fixed knob:

* ``waves=1`` (stall): high-priority load *all* misses, sync, then one kernel over
  hits+misses.
* ``waves=2`` (overlap): wave 0 computes the resident hits while the copy stream
  fetches all misses; wave 1 computes the misses. The runner sums the two.

Residency is published by indirection: ``param.data`` points at the whole pool
once, ``local_num_experts = pool_experts`` is constant, and each wave registers an
``_expert_map`` resolving only that wave's experts to their pool slots (all others
map to ``-1`` and contribute exactly zero, so summing waves reconstructs the
full-residency result — same invariant the runner relies on).

A predicted set of upcoming-layer experts is prefetched on the same copy stream
*after* the current misses, throttled by a measured PCIe budget so speculation only
ever consumes transfer slack. Eviction is graded (LFU, with predicted-soon experts
held back to last resort) and can never evict an expert the current step needs: the
step's whole working set is pinned before any speculative eviction runs.

Eager-mode only: wave/eviction decisions inspect runtime ``topk_ids`` values, which
is incompatible with CUDA graph capture. Reuses ``_CpuParamOffloader`` from
``prefetch.py`` for the CPU-pinned storage half of the offload.
"""

import atexit
import heapq
import importlib
import json
import math
import os
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from typing import Any
from collections.abc import Generator, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.model_executor.offloader import moe_infinity as _mi
from vllm.model_executor.offloader import s3_beacons
from vllm.model_executor.offloader.base import BaseOffloader
from vllm.model_executor.offloader.expert_predictor_mlp import ExpertPredictorMLP
from vllm.model_executor.offloader.prefetch import _CpuParamOffloader

logger = init_logger(__name__)

# Round 7 (`waves=0`): modelled cost of splitting one MoE kernel into two.
# Below this much hideable transfer, the split costs more than the overlap
# buys. Backed out of round 6's four no-prefetch fixed-wave pairs by solving
# `min(wave0, xfer) - split = (moe_w1 - moe_w2)/48` per layer: implied split is
# 1.372 / 1.468 ms at cap1843 (lru / LearnedGap) and 0.998 / 0.862 ms at
# cap3072. Note it is NOT constant across those cells -- the `min()` model
# assumes 100% overlap efficiency and reality falls short, so the spread is
# model error, not measurement noise. What matters operationally is that a
# threshold here separates all four correctly: cap1843 has 1.33-1.51 ms of
# hideable work (split), cap3072 only 0.67-0.84 ms (do not). Phase 12c sweeps
# it live.
_DEFAULT_WAVE_SPLIT_MS = 1.0

# Wave count `waves=0` uses until `_layer_time_ema` has its first sample.
_COLD_START_WAVES = 2

# Round 7 (P12e): shared empty horizon, so disabling the protection tier
# allocates nothing per (layer, step). Never mutated -- `load`/
# `_pick_victims_fast` only ever test membership and truthiness.
_NO_HORIZON: frozenset = frozenset()

# agents_horizon_opt_MTP Phase 6 B0: coarse `ec: *` NVTX ranges in the
# per-layer control path, under vLLM's own profiling-scope switch.
_NVTX = os.environ.get("VLLM_NVTX_SCOPES_FOR_PROFILING", "0") == "1"
_nvtx_push = torch.cuda.nvtx.range_push
_nvtx_pop = torch.cuda.nvtx.range_pop

# (layer_name, global_expert_id) uniquely identifies a cached expert.
Key = tuple[str, int]


class ExpertPredictor(ABC):
    """Pluggable predictor for which experts an upcoming layer will need."""

    @abstractmethod
    def predict(self, layer_idx: int, k: int) -> list[int]:
        """Return up to k predicted global expert ids for the given layer."""
        raise NotImplementedError

    def predict_enqueue(self, layer_idx: int, k: int) -> None:  # noqa: B027
        """Start the prediction for ``(layer_idx, k)`` without waiting on it.

        Round 7 (P12e). Optional: the default is a no-op and ``predict`` then
        behaves exactly as before, so a predictor with no device work (e.g.
        ``first_k``) needs no changes. For a GPU predictor this is the half
        that enqueues device work; the matching ``predict`` call becomes the
        cheap read. Enqueue as early as possible and read as late as possible
        -- everything the caller does in between overlaps the device work.

        A second ``predict_enqueue`` for a different ``(layer_idx, k)`` before
        the pending one is read discards it; callers pair the two 1:1.
        """
        return None

    def observe(
        self,
        layer_idx: int,
        topk_ids: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
    ) -> None:  # noqa: B027
        """Record this step's routing/hidden-state signal for ``layer_idx``.

        Called once per (layer, step) from ``iter_expert_waves``, before
        ``predict`` is queried for any upcoming layer. Default no-op; override
        in predictors that condition on runtime signal (e.g.
        ``HybridExpertPredictor``).
        """
        return


class DummyFirstKPredictor(ExpertPredictor):
    """Static predictor: always predicts global expert ids 0..k-1.

    Ignores router logits, layer index, and request. The interface exists so a
    router-logit-aware predictor can be swapped in without touching the caching
    or streaming machinery; ``first_k`` is the placeholder shipped in v2.
    """

    def predict(self, layer_idx: int, k: int) -> list[int]:
        return list(range(k))


class HybridExpertPredictor(ExpertPredictor):
    """Per-layer MLP (lookahead=1) with an unconditional-frequency fallback.

    For layer ``L``, ``predict(L, k)`` runs a per-layer ``ExpertPredictorMLP``
    on the layer-``(L-1)`` hidden state cached by the most recent
    ``observe(L-1, ...)`` call, aggregating the predicted per-token
    distributions across the step's tokens (summed probability mass) before
    taking the top-k -- a step's true "needed" set is the union of every
    token's routed experts, not any single token's. Runs unconditionally: no
    confidence gate, no fallback to a second predictor past this class.

    Falls back to that layer's marginal (unconditional expert-routing
    frequency, from the Markov table's cold-start column) whenever no
    layer-(L-1) hidden has been observed yet for this step -- always true for
    layer 0 (no predecessor exists), and also true for any layer beyond the
    1-hop lookahead the MLP was trained for if ``prefetch_horizon`` is
    configured deeper than 1.

    Loads all artifacts from ``artifacts_dir`` (see
    ``ExpertCacheOffloadConfig.predictor_artifacts``); MLP weights are moved
    to the compute device lazily, on the first ``observe`` call, since the
    device is not yet known at construction time (layer/device discovery in
    ``ExpertCacheOffloader`` happens after the predictor is created). The
    MLPs are owned only by this predictor -- never registered as
    ``routed_experts`` or listed in ``offload_params`` -- so neither the
    expert-cache pool nor ``--cpu-offload-gb`` can page them out; they stay
    GPU-resident for the life of the process.

    The per-layer forward is tiny but launch-bound (3 GEMMs + activations +
    topk = ~6 eager kernel launches, ~0.25 ms/call), which sits on the
    prefetch critical path. To cut that, the MLP+topk is captured as a
    replayable CUDA graph per (layer, token-count, dtype) -- collapsing those
    launches into one replay (~0.057 ms/call, measured 4.4x). Capture is lazy
    (first time a given shape is seen), bounded (``_MAX_GRAPHS`` total, only
    for token counts <= ``_MAX_GRAPH_BATCH`` so large prefill chunks stay on
    the eager path), and fail-safe: any capture error disables graphs globally
    and falls back to the plain eager forward, which is numerically identical.
    """

    _MAX_GRAPH_BATCH = 64
    _MAX_GRAPHS = 512
    # Round 7 (P12f): capture every graph at ONE generous k and slice the
    # result, instead of keying a separate graph per requested k. `predict_k`
    # is auto-sized from a drifting working-set EMA (`_effective_predict_k`),
    # so a per-k key made the cache key `(layer, batch, k, dtype)` churn until
    # `_MAX_GRAPHS` was exhausted -- after which EVERY novel shape fell back to
    # the eager MLP forward. Measured: only 18306 of 56544 layer-steps reached
    # the graph path, and the eager fallback cost 8.46 ms/pass, which is the
    # bulk of the predictor's whole cost. Slicing is exact, not an
    # approximation: `torch.topk` returns indices ordered by descending value,
    # so `topk(g).indices[:k] == topk(k).indices` for any `k <= g`.
    _GRAPH_K = 64

    def __init__(self, artifacts_dir: str) -> None:
        if not artifacts_dir:
            raise ValueError(
                "predictor='hybrid' requires --expert-cache-predictor-artifacts "
                "to point at a directory with markov_table.npz and "
                "mlp_ckpts/raw_hidden/layer_{L:02d}/best_model.pt checkpoints."
            )
        artifacts = Path(artifacts_dir)
        markov_path = artifacts / "markov_table.npz"
        if not markov_path.exists():
            raise FileNotFoundError(
                f"expert-cache hybrid predictor: {markov_path} not found"
            )
        markov = np.load(markov_path)
        self._marginal: np.ndarray = markov["marginal"]  # (num_layers, num_experts)

        self._mlps: dict[int, ExpertPredictorMLP] = {}
        ckpt_root = artifacts / "mlp_ckpts" / "raw_hidden"
        for layer_dir in sorted(ckpt_root.glob("layer_*")):
            ckpt_path = layer_dir / "best_model.pt"
            if not ckpt_path.exists():
                continue
            layer = int(layer_dir.name.split("_")[1])
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            mlp = ExpertPredictorMLP(
                ckpt["input_dim"], ckpt["h1"], ckpt["h2"], ckpt["num_experts"]
            )
            mlp.load_state_dict(ckpt["state_dict"])
            mlp.eval()
            for p in mlp.parameters():
                p.requires_grad_(False)
            self._mlps[layer] = mlp
        if not self._mlps:
            raise FileNotFoundError(
                f"expert-cache hybrid predictor: no checkpoints found under {ckpt_root}"
            )

        self._device: torch.device | None = None
        self._hidden: dict[int, torch.Tensor] = {}

        # CUDA-graph cache: (layer_idx, batch, k, dtype) -> (graph, in, out).
        self._graphs: dict[tuple, tuple] = {}
        self._graph_pool = None
        self._cuda_graphs_ok = True
        # Round 7 (P12e) async predict: one outstanding (layer_idx, k, host)
        # enqueue, its completion event, and per-k pinned host staging buffers.
        # Round 7 (P12e/P12f) CPU-time accounting, so "the predictor costs X"
        # is measured rather than inferred from a cross-arm difference.
        self.prof = {
            "enqueue_ms": 0.0, "read_ms": 0.0, "sync_ms": 0.0,
            "eager_ms": 0.0, "marginal_ms": 0.0,
            "enqueues": 0, "reads_deferred": 0, "reads_sync": 0, "graphs": 0,
        }
        self._pending: tuple[int, int, torch.Tensor] | None = None
        self._pending_event: "torch.cuda.Event | None" = None
        self._pending_host: dict[int, torch.Tensor] = {}

    def _ensure_device(self, device: torch.device) -> None:
        if self._device == device:
            return
        for mlp in self._mlps.values():
            mlp.to(device)
        self._device = device

    def observe(
        self,
        layer_idx: int,
        topk_ids: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
    ) -> None:
        if hidden_states is None:
            return
        self._ensure_device(hidden_states.device)
        # Only the immediately-next layer's predict() needs this; a single
        # entry bounds memory regardless of prefetch_horizon.
        self._hidden = {layer_idx: hidden_states}

    def _marginal_topk(self, layer_idx: int, k: int) -> list[int]:
        layer_idx = min(layer_idx, self._marginal.shape[0] - 1)
        row = self._marginal[layer_idx]
        k = min(k, row.shape[0])
        return np.argsort(-row)[:k].tolist()

    @staticmethod
    def _mlp_topk(
        mlp: ExpertPredictorMLP, hidden: torch.Tensor, k: int
    ) -> torch.Tensor:
        """Per-token expert-prob prediction aggregated (summed mass) across the
        step's tokens, returning the top-k expert ids as a GPU tensor."""
        probs = torch.softmax(mlp(hidden.to(torch.float32)), dim=-1)
        return torch.topk(probs.sum(dim=0), k).indices

    def _predict_eager(
        self, mlp: ExpertPredictorMLP, hidden: torch.Tensor, k: int
    ) -> list[int]:
        with torch.no_grad():
            return self._mlp_topk(mlp, hidden, k).tolist()

    def _capture_graph(
        self, mlp: ExpertPredictorMLP, hidden: torch.Tensor, k: int
    ) -> tuple | None:
        """Capture MLP+topk for this fixed (batch, dtype) as a replayable graph.
        Returns (graph, static_in, static_out) or None if capture fails (in
        which case graphs are disabled globally and callers use the eager
        path)."""
        try:
            static_in = torch.empty_like(hidden)
            static_in.copy_(hidden)
            warm = torch.cuda.Stream(device=hidden.device)
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm), torch.no_grad():
                for _ in range(3):
                    self._mlp_topk(mlp, static_in, k)
            torch.cuda.current_stream().wait_stream(warm)

            graph = torch.cuda.CUDAGraph()
            if self._graph_pool is None:
                capture = torch.cuda.graph(graph)
            else:
                capture = torch.cuda.graph(graph, pool=self._graph_pool)
            with capture, torch.no_grad():
                static_out = self._mlp_topk(mlp, static_in, k)
            if self._graph_pool is None:
                self._graph_pool = graph.pool()
            return (graph, static_in, static_out)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "expert-cache hybrid predictor: CUDA graph capture failed (%s); "
                "falling back to eager predict for all layers.",
                e,
            )
            self._cuda_graphs_ok = False
            return None

    def _graph_k(self, k: int) -> int:
        """The k a captured graph uses for `k` (see `_GRAPH_K`). Requests above
        the shared width keep their own graph rather than losing results."""
        width = int(self._marginal.shape[1])
        return min(self._GRAPH_K, width) if k <= min(self._GRAPH_K, width) else k

    def _predict_graphed(
        self, layer_idx: int, mlp: ExpertPredictorMLP, hidden: torch.Tensor, k: int
    ) -> list[int] | None:
        gk = self._graph_k(k)
        key = (layer_idx, hidden.shape[0], gk, hidden.dtype)
        entry = self._graphs.get(key)
        if entry is None:
            if len(self._graphs) >= self._MAX_GRAPHS:
                return None
            entry = self._capture_graph(mlp, hidden, gk)
            if entry is None:
                return None
            self._graphs[key] = entry
        graph, static_in, static_out = entry
        static_in.copy_(hidden)
        graph.replay()
        return static_out[:k].tolist()

    def _enqueue_graphed(
        self, layer_idx: int, mlp: ExpertPredictorMLP, hidden: torch.Tensor, k: int
    ) -> bool:
        """Replay the graph and start an async D2H copy of its output, without
        synchronizing. Returns False if the graphed path is unavailable (the
        caller then falls back to a plain eager `predict`).

        Round 7 (P12e). The whole point is the missing sync: `static_out
        .tolist()` blocks the CPU until the device reaches this point, which
        also destroys the CPU's run-ahead over kernel launches. Copying into
        pinned host memory and recording an event lets the read happen after
        the caller has enqueued a layer's worth of real work -- and because an
        `Event.synchronize()` waits only until THAT event, not for whatever was
        enqueued after it, the read never waits on the waves."""
        gk = self._graph_k(k)
        key = (layer_idx, hidden.shape[0], gk, hidden.dtype)
        entry = self._graphs.get(key)
        if entry is None:
            if len(self._graphs) >= self._MAX_GRAPHS:
                return False
            entry = self._capture_graph(mlp, hidden, gk)
            if entry is None:
                return False
            self._graphs[key] = entry
        graph, static_in, static_out = entry
        static_in.copy_(hidden)
        graph.replay()
        host = self._pending_host.get(gk)
        if host is None:
            host = torch.empty(
                static_out.shape, dtype=static_out.dtype, device="cpu"
            ).pin_memory()
            self._pending_host[gk] = host
        host.copy_(static_out, non_blocking=True)
        if self._pending_event is None:
            self._pending_event = torch.cuda.Event()
        self._pending_event.record()
        self._pending = (layer_idx, k, host)
        return True

    def predict_enqueue(self, layer_idx: int, k: int) -> None:
        t0 = time.perf_counter()
        self._pending = None
        if layer_idx == 0:
            return
        mlp = self._mlps.get(layer_idx)
        hidden = self._hidden.get(layer_idx - 1)
        if mlp is None or hidden is None:
            return
        k = min(k, self._marginal.shape[1])
        if (
            self._cuda_graphs_ok
            and hidden.is_cuda
            and hidden.shape[0] <= self._MAX_GRAPH_BATCH
        ):
            if self._enqueue_graphed(layer_idx, mlp, hidden, k):
                self.prof["enqueues"] += 1
        self.prof["graphs"] = len(self._graphs)
        self.prof["enqueue_ms"] += (time.perf_counter() - t0) * 1000.0

    def predict(self, layer_idx: int, k: int) -> list[int]:
        # Round 7 (P12e): consume a matching `predict_enqueue` if one is
        # outstanding. The device work is long since done by the time a caller
        # that enqueued early reads here, so this is a near-free event wait
        # plus a host-side `tolist`.
        t0 = time.perf_counter()
        pending = self._pending
        if pending is not None:
            p_layer, p_k, host = pending
            if p_layer == layer_idx and p_k == min(k, self._marginal.shape[1]):
                self._pending = None
                if self._pending_event is not None:
                    ts = time.perf_counter()
                    self._pending_event.synchronize()
                    self.prof["sync_ms"] += (time.perf_counter() - ts) * 1000.0
                out = host[:k].tolist()
                self.prof["reads_deferred"] += 1
                self.prof["read_ms"] += (time.perf_counter() - t0) * 1000.0
                return out
            self._pending = None
        if layer_idx == 0:
            self.prof["marginal_ms"] += (time.perf_counter() - t0) * 1000.0
            return self._marginal_topk(0, k)
        mlp = self._mlps.get(layer_idx)
        hidden = self._hidden.get(layer_idx - 1)
        if mlp is None or hidden is None:
            self.prof["marginal_ms"] += (time.perf_counter() - t0) * 1000.0
            return self._marginal_topk(layer_idx, k)
        k = min(k, self._marginal.shape[1])
        if (
            self._cuda_graphs_ok
            and hidden.is_cuda
            and hidden.shape[0] <= self._MAX_GRAPH_BATCH
        ):
            out = self._predict_graphed(layer_idx, mlp, hidden, k)
            if out is not None:
                self.prof["reads_sync"] += 1
                self.prof["read_ms"] += (time.perf_counter() - t0) * 1000.0
                return out
        out = self._predict_eager(mlp, hidden, k)
        self.prof["eager_ms"] += (time.perf_counter() - t0) * 1000.0
        return out


_PREDICTOR_REGISTRY: dict[str, type[ExpertPredictor]] = {
    "first_k": DummyFirstKPredictor,
    "hybrid": HybridExpertPredictor,
}


def create_predictor(name: str, artifacts_dir: str = "") -> ExpertPredictor:
    if name not in _PREDICTOR_REGISTRY:
        raise ValueError(
            f"Unknown expert-cache predictor {name!r}. "
            f"Available: {sorted(_PREDICTOR_REGISTRY)}"
        )
    if name == "hybrid":
        return HybridExpertPredictor(artifacts_dir)
    return _PREDICTOR_REGISTRY[name]()


@dataclass(frozen=True)
class EvictionContext:
    """Key-independent state for one eviction decision (``_pick_victims``
    builds one and shares it across every candidate key's ``rank()`` call).

    Attributes:
        cur_layer_idx: Ordinal of the layer executing right now.
        num_layers: Total MoE layers, for the cyclic distance modulus.
        tick: Monotonic step counter (bumped once per ``bump()`` call) --
            "now", for recency.
        max_freq: Running max of ``_GlobalExpertCache.freq``, >= 1, for
            normalizing frequency into ``[0, 1]``.
    """

    cur_layer_idx: int
    num_layers: int
    tick: int
    max_freq: int


class EvictionPolicy(ABC):
    """Pluggable eviction ordering over resident keys."""

    @abstractmethod
    def rank(
        self,
        key: Key,
        freq: int,
        last_used: int,
        in_horizon: bool,
        layer_idx: int,
        ctx: EvictionContext,
        episode_start_tick: int = 0,
    ) -> tuple:
        """Sort key for a resident expert; *smaller ranks are evicted first*.

        ``episode_start_tick`` (P7.14) is the tick at which the key's CURRENT
        residency began (``_GlobalExpertCache.slot_load_tick`` for its slot),
        for policies that want to distinguish "used since this copy was
        loaded" from "used, but only in some earlier, now-evicted episode."
        Defaults to 0 (never restricts anything) so policies that don't care
        about it can ignore the parameter entirely.
        """
        raise NotImplementedError


class _SlotKeysView(Sequence):
    """Round 4d: the `keys` argument to `EvictionPolicy.score()`, as a lazy
    view over `slot_to_key` for a candidate slot array.

    Materializing this list was 58% of `_pick_victims_fast` after round 4b/4c,
    and post-4c nothing needs the tuples: policies take their ids from
    `VictimFeatures.key_id` (see `key_ids_or_derive`) and use `keys` for at
    most `len()`, while the caller maps only the few PICKED indices back to
    keys. Indexing and iteration still work for any policy that wants them --
    they just resolve one slot at a time instead of all `n` up front.
    """

    __slots__ = ("_s2k", "_sl")

    def __init__(self, s2k: list, sl: np.ndarray):
        self._s2k = s2k
        self._sl = sl

    def __len__(self) -> int:
        return int(self._sl.size)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._s2k[s] for s in self._sl[i]]
        return self._s2k[self._sl[i]]

    def __iter__(self):
        s2k = self._s2k
        return (s2k[s] for s in self._sl)


class _SlotMirrorMap(MutableMapping):
    """``dict[Key, float]`` that also write-through-mirrors each value into a
    SLOT-indexed numpy array (agents_road_to_OPT round 4b).

    Why: ``_pick_victims_fast`` used to materialize every ``VictimFeatures``
    field with ``np.fromiter`` over a Python generator doing one dict lookup
    per candidate -- ~196 us per field across a ~1.8k-candidate resident set,
    and a policy declaring three fields paid it three times, ~46x per decode
    pass. Measured live, that marshalling was ~85% of the eviction fast path
    and ~29% of the whole TPOT gap to Bélády (see ``PROGRESS.md`` "ROUND 4b").
    Mirroring into a slot-indexed array turns each gather into one vectorized
    fancy-index.

    The dict remains the source of truth and keeps exact ``dict`` semantics,
    so the original contract still holds: values may be mutated directly from
    outside (tests do this deliberately) and the mirror stays correct, because
    every write goes through ``__setitem__``. The one case the mirror cannot
    observe is a slot being populated WITHOUT going through ``_copy_into``
    (only test/bench fixtures do that) -- those must call
    ``_GlobalExpertCache._rebuild_slot_arrays()`` after populating.
    """

    __slots__ = ("_d", "_owner", "_arr")

    def __init__(self, owner: "_GlobalExpertCache", arr: np.ndarray) -> None:
        self._d: dict = {}
        self._owner = owner
        self._arr = arr

    def __getitem__(self, k):
        return self._d[k]

    def __setitem__(self, k, v) -> None:
        self._d[k] = v
        slot = self._owner.key_to_slot.get(k)
        if slot is not None:
            self._arr[slot] = v

    def __delitem__(self, k) -> None:
        del self._d[k]

    def __iter__(self):
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)

    # `get`/`__contains__` are the hot reads (`bump()` calls them once per
    # referenced expert per layer-step); delegate straight to the dict rather
    # than inheriting MutableMapping's `__getitem__`-plus-try/except versions.
    def get(self, k, default=None):
        return self._d.get(k, default)

    def __contains__(self, k) -> bool:
        return k in self._d


@dataclass
class VictimFeatures:
    """Batched per-candidate arrays for one `_pick_victims_fast` call, each
    aligned index-for-index to that call's `keys` list. Covers only the
    fields backed directly by `_GlobalExpertCache`'s own canonical dicts --
    the cheap, shared raw materials every policy would otherwise redundantly
    re-gather. A field is populated only if the policy's `features` declares
    it; undeclared fields are `None` (skip the gather, not just skip the
    use). Anything policy-specific (Bélády's oracle-table lookup, a stateful
    policy's own ghost-list bookkeeping) is computed by that policy's own
    `score()` from `keys` directly, against state the policy maintains
    itself -- `VictimFeatures` intentionally does not try to anticipate it.
    """

    freq: np.ndarray | None = None
    last_used: np.ndarray | None = None
    episode_start: np.ndarray | None = None
    layer_idx: np.ndarray | None = None
    #: (round 4c) ``layer_idx * global_num_experts + gid`` per candidate --
    #: the flat per-expert id every stateful policy here indexes its own
    #: per-key state with. Provided because policies were otherwise
    #: re-deriving it from the `keys` tuples with
    #: ``np.fromiter((k[1] for k in keys), ...)``, a Python-level loop over
    #: the whole ~1.8k candidate set that measured 80% of `score()`'s total
    #: cost (see `PROGRESS.md` "ROUND 4c"). Same key-id convention as
    #: `bind_num_experts`/`build_oracle_table.py`.
    key_id: np.ndarray | None = None

    def key_ids_or_derive(self, keys: list, num_experts: int) -> np.ndarray:
        """``key_id`` if the caller supplied it, else derive it the old way.

        Round 4c. The engine's `_pick_victims_fast` and `replay_sim`'s
        `ReplayCache` both populate `key_id` from a maintained slot-indexed
        array, which is the whole point of the field. This fallback keeps any
        OTHER `VictimFeatures` producer working unchanged -- policy modules'
        own `_self_test()` fixtures, and any external/custom caller -- rather
        than silently indexing with `None` (numpy reads that as `np.newaxis`
        and yields a confusing broadcast error, not a clean failure).
        """
        if self.key_id is not None:
            return self.key_id
        return self.layer_idx * num_experts + np.fromiter(
            (k[1] for k in keys), np.int64, len(keys)
        )


class VectorizedEvictionPolicy(EvictionPolicy):
    """Base for eviction policies with a vectorized `_pick_victims_fast`
    path. Subclass this and a policy gets the fast path for free --
    `_pick_victims_fast` dispatches to any `VectorizedEvictionPolicy`
    generically (`isinstance` check only, no per-class branch), gathering
    only the `VictimFeatures` fields the policy's `features` declares.
    Only `EvictionPolicy` subclasses that do NOT inherit this still fall to
    the O(resident candidates) Python `_pick_victims_slow`.

    `rank()` (the scalar, per-candidate interface `_pick_victims_slow` and
    tests use) is implemented here once, in terms of `score()` -- a
    single-candidate `VictimFeatures` slice through the exact same scoring
    function the vectorized path calls. There is exactly one scoring
    implementation per policy; the scalar path is not a second one to keep
    in sync by hand.
    """

    #: Subset of {"freq","last_used","episode_start","layer_idx"} this
    #: policy's `score()` reads from `VictimFeatures`. A `@property` if the
    #: set depends on instance state (e.g. LFU/LRU only need `layer_idx`
    #: when `distance_weight != 0`).
    features: frozenset[str] = frozenset()

    def score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        """Per-candidate keep-score, aligned to `keys`; SMALLER is evicted
        first (same convention as `rank()`'s second tuple element). Must be
        pure numpy -- no torch or vLLM imports anywhere reachable from a
        policy module -- so the identical class can run unmodified in both
        the live engine and the offline replay simulator; a parallel
        reimplementation for the simulator is exactly the drift risk this
        design avoids.
        """
        raise NotImplementedError

    def tiebreak_score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray | None:
        """Optional secondary key: among candidates with exactly equal
        `score()`, smaller is evicted first (`_GlobalExpertCache._smallest_lex`).
        `None` (default) keeps the engine's own order for ties."""
        return None

    def on_reference(
        self, key_ids: np.ndarray, hit_mask: np.ndarray, ctx: EvictionContext
    ) -> None:
        """Optional hook for stateful policies (ARC/2Q/LIRS/...): called once
        per layer-step with every key referenced this step (hit or miss) and
        which of them hit. No-op by default; stateless policies (LFU/LRU/
        MRU/Bélády) don't need it since `score()` reads straight from the
        shared `freq`/`last_used` dicts `bump()` already maintains."""

    def on_admit(self, key_ids: np.ndarray, ctx: EvictionContext) -> None:
        """Optional hook: called with keys newly loaded into the pool
        (misses just resolved). No-op by default."""

    def on_evict(self, key_ids: np.ndarray, ctx: EvictionContext) -> None:
        """Optional hook: called with keys just evicted. No-op by default."""

    def on_live_prediction(
        self, ahead_top_k: np.ndarray, behind_top_k: np.ndarray, pass_idx: int
    ) -> None:
        """Optional hook (round 4, `_LiveFateSignal`): called once per pass,
        at ``cur_layer_idx == 0``, with this pass's live-computed
        rank-ordered top-k prediction arrays -- ``ahead_top_k``/
        ``behind_top_k`` shape ``(num_layers, k)``, row ``L'`` holding the
        predicted expert ids for layer ``L'`` ordered highest-confidence
        first (index 0 = rank 0). Mirrors ``build_piece_ab_trace.py``'s
        offline ``ahead``/``behind`` arrays, computed live from data already
        flowing through ``iter_expert_waves`` instead of read from a stored
        capture file. No-op by default."""

    def rank(
        self,
        key: Key,
        freq: int,
        last_used: int,
        in_horizon: bool,
        layer_idx: int,
        ctx: EvictionContext,
        episode_start_tick: int = 0,
    ) -> tuple:
        feats = self.features
        f = VictimFeatures(
            freq=np.array([freq], dtype=np.float64) if "freq" in feats else None,
            last_used=(
                np.array([last_used], dtype=np.float64)
                if "last_used" in feats
                else None
            ),
            episode_start=(
                np.array([episode_start_tick], dtype=np.float64)
                if "episode_start" in feats
                else None
            ),
            layer_idx=(
                np.array([layer_idx], dtype=np.int64) if "layer_idx" in feats else None
            ),
            # Round 4c: keep the scalar path's `key_id` byte-identical to the
            # vectorized one (`_slot_key_id`), or fast/slow would silently
            # disagree for any policy declaring it. `_num_experts` is bound by
            # `bind_num_experts` with the same `global_num_experts` the engine
            # builds `_slot_key_id` from.
            key_id=(
                np.array(
                    [layer_idx * getattr(self, "_num_experts", 0) + key[1]],
                    dtype=np.int64,
                )
                if "key_id" in feats
                else None
            ),
        )
        return (in_horizon, float(self.score([key], f, ctx)[0]))


def _staleness_arr(layer_idx: np.ndarray, ctx: EvictionContext) -> np.ndarray:
    """Normalized cyclic forward distance from ``ctx.cur_layer_idx`` to each
    of ``layer_idx``'s entries, in ``[0, 1]``: ~0 = needed next (protect
    most), 1 = just executed (evict first). ``layer_idx == cur_layer_idx``
    (distance 0, same layer as now) also lands near 0 -- a resident-but-not-
    currently-needed expert of the executing layer is exactly one full pass
    from its next possible use, the same as any other layer's "just wrapped
    around" case. Array-valued so `LFUEviction`/`LRUEviction`'s vectorized
    `score()` and the scalar `rank()` fallback (a length-1 array) share the
    identical formula."""
    d = (layer_idx - ctx.cur_layer_idx) % ctx.num_layers
    return d / max(1, ctx.num_layers - 1)


class LFUEviction(VectorizedEvictionPolicy):
    """Graded least-frequently-used, optionally blended with layer-distance.

    Non-horizon experts are evicted before predicted-soon ("horizon") ones, and
    within each tier a blend of global frequency and layer-distance ranks
    evictability. ``distance_weight=0`` (default) is textbook graded-LFU: the
    least-frequently-used goes first, using the GLOBAL frequency (all layers,
    hits AND misses -- see ``_GlobalExpertCache.bump``), not a
    residency-scoped count. ``distance_weight>0`` additionally protects
    experts whose layer is about to execute and prioritizes evicting experts
    whose layer just executed (see ``_staleness_arr``). Protecting horizon
    experts as a last resort keeps a prefetched expert from being thrown out by
    an intervening layer's miss-load before its own layer runs — unless that
    layer's demand is large enough to exhaust every non-horizon victim, in which
    case a present need correctly outranks a future guess.
    """

    def __init__(self, distance_weight: float = 0.0):
        if not 0.0 <= distance_weight <= 1.0:
            raise ValueError(
                f"eviction distance_weight must be in [0, 1], got {distance_weight}"
            )
        self.distance_weight = distance_weight

    @property
    def features(self) -> frozenset[str]:
        return (
            frozenset({"freq", "layer_idx"})
            if self.distance_weight
            else frozenset({"freq"})
        )

    def score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        base = f.freq / ctx.max_freq
        w = self.distance_weight
        if w == 0.0:
            return base
        return (1 - w) * base + w * (1 - _staleness_arr(f.layer_idx, ctx))


class LRUEviction(VectorizedEvictionPolicy):
    """Least-recently-used, optionally blended with layer-distance.

    Recency is measured in layer-steps (``_GlobalExpertCache._tick``, bumped
    once per ``bump()`` call), not wall-clock time. ``distance_weight``
    semantics mirror ``LFUEviction``.
    """

    def __init__(self, distance_weight: float = 0.0):
        if not 0.0 <= distance_weight <= 1.0:
            raise ValueError(
                f"eviction distance_weight must be in [0, 1], got {distance_weight}"
            )
        self.distance_weight = distance_weight

    @property
    def features(self) -> frozenset[str]:
        return (
            frozenset({"last_used", "layer_idx"})
            if self.distance_weight
            else frozenset({"last_used"})
        )

    def score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        base = f.last_used / ctx.tick
        w = self.distance_weight
        if w == 0.0:
            return base
        return (1 - w) * base + w * (1 - _staleness_arr(f.layer_idx, ctx))


class MRUEviction(VectorizedEvictionPolicy):
    """Most-recently-used: the mirror image of LRU (evict the most recently
    used first), no distance term -- the deliberate control arm separating
    "recency direction" from "distance awareness" as independent axes.

    P7.14: a resident key never actually routed-to since its CURRENT
    residency began (``last_used < episode_start_tick`` -- a speculative
    prefetch that missed, or a stale hit carried over from an earlier, since-
    evicted episode) ranks as MRU's most evictable, ahead of any confirmed
    hit. Plain ``1 - last_used/tick`` defaults ``last_used`` to 0 for a
    never-bumped key, which reads as "safely ancient" under MRU's inverted
    scale -- the opposite of intended -- and would otherwise let a
    mispredicted prefetch squat in the cache indefinitely, wasting a slot
    until the (possibly never-arriving) day it's actually used.
    """

    features = frozenset({"last_used", "episode_start"})

    def score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        return np.where(
            f.last_used < f.episode_start, 0.0, 1.0 - f.last_used / ctx.tick
        )


_ORACLE_NEVER = np.iinfo(np.int64).max


class _OracleTable:
    """CPU-resident next-use lookup for `BeladyEviction`, built once from a
    `build_oracle_table.py` `.npz` (a `VLLM_EXPERT_CACHE_TRACE_ROUTING`
    routing trace of a PRIOR run of the identical workload, flattened to
    `key_id = layer_idx * num_experts + gid`).

    `next_use[key_id]` is the step index this key is next referenced at (or
    `_ORACLE_NEVER` if it never recurs after the current tick). `advance()`
    is the only mutator: called once per layer-step (from
    `_GlobalExpertCache.bump`, which already runs unconditionally every
    step) with that step's `needed` key ids, it moves each referenced key's
    per-key pointer past every recorded occurrence `<= tick` -- O(len(needed))
    per call, since every other key's cached `next_use` is still in the
    future and still correct. This also makes replay drift (the live tick
    running a little ahead of or behind the recorded step index -- see
    PLAN.md Phase 4C) self-correcting: advancing past every occurrence
    `<= tick` is exactly a resync, with no separate resync path needed.
    """

    def __init__(self, table_path: str):
        data = np.load(table_path)
        self.occ_flat = data["occ_flat"].astype(np.int64)
        self.occ_start = data["occ_start"].astype(np.int64)
        num_keys = len(self.occ_start) - 1
        self.ptr = np.zeros(num_keys, dtype=np.int64)
        self.next_use = np.full(num_keys, _ORACLE_NEVER, dtype=np.int64)
        has_occ = self.occ_start[:-1] < self.occ_start[1:]
        self.next_use[has_occ] = self.occ_flat[self.occ_start[:-1][has_occ]]
        self._last_tick = -1

    def advance(self, tick: int, key_ids: list[int]) -> None:
        if tick <= self._last_tick:
            return  # already observed this tick (e.g. eviction + eviction_prefill
            # both bound to this table -- see `_GlobalExpertCache.bump`)
        self._last_tick = tick
        for kid in key_ids:
            if not (0 <= kid < len(self.ptr)):
                continue
            start, end = self.occ_start[kid], self.occ_start[kid + 1]
            p = self.ptr[kid]
            while p < end - start and self.occ_flat[start + p] <= tick:
                p += 1
            self.ptr[kid] = p
            self.next_use[kid] = (
                self.occ_flat[start + p] if p < end - start else _ORACLE_NEVER
            )


_ORACLE_TABLE_CACHE: dict[str, _OracleTable] = {}


def _get_oracle_table(table_path: str) -> _OracleTable:
    table = _ORACLE_TABLE_CACHE.get(table_path)
    if table is None:
        table = _OracleTable(table_path)
        _ORACLE_TABLE_CACHE[table_path] = table
    return table


class BeladyEviction(VectorizedEvictionPolicy):
    """Offline-optimal (Bélády) eviction: evicts whichever resident key's
    next use -- per a pre-recorded oracle routing table -- is farthest in
    the future, with never-recurring keys evicted first. This is the upper
    bound any online eviction policy (LRU/LFU/MRU/...) is measured against,
    not a deployable policy: it requires the FULL future routing sequence
    recorded in advance (`VLLM_EXPERT_CACHE_ORACLE_TABLE`, built by
    `build_oracle_table.py` from a prior identical-workload run's
    `VLLM_EXPERT_CACHE_TRACE_ROUTING` trace).

    `bind_num_experts` is called once by `_GlobalExpertCache.__init__`
    (which is where `global_num_experts` first becomes known -- this policy
    is constructed earlier, in `ExpertCacheOffloader.__init__`, before any
    model layer has been discovered) to resolve `key_id = layer_idx *
    num_experts + gid` the same way `build_oracle_table.py` did. `next_use`
    itself comes from `self._table`, not `VictimFeatures` -- it's not a
    shared/cheap dict-backed field any other policy would want -- so only
    `layer_idx` is declared; `score()` combines it with each key's own gid
    (read straight off `keys`, no dict lookup needed) to form `key_id`.
    """

    features = frozenset({"key_id"})

    def __init__(self, table_path: str):
        if not table_path:
            raise ValueError(
                "eviction_policy='opt' requires VLLM_EXPERT_CACHE_ORACLE_TABLE "
                "to point at a table built by build_oracle_table.py"
            )
        self._table = _get_oracle_table(table_path)
        self._num_experts: int | None = None

    def bind_num_experts(self, num_experts: int) -> None:
        self._num_experts = num_experts

    def score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        return -self._table.next_use[f.key_id].astype(np.float64)


_FC_NEVER = np.iinfo(np.int64).max
# Unpredicted keys score `_FC_NEG_BIG + <recency>`, below every predicted key.
# Integers stay exact in float64 up to 2**53, so the LRU/LFU order inside the
# tier is exact for any realistic tick count.
_FC_NEG_BIG = -4.0e15
_FC_MAX_DEPTHS = 16
# Soft tier (simulator `hopt_w_rank`): `_FC_SOFT - code * _FC_CODE_STEP +
# last_used` lies between the unpredicted tier (last_used) and the top-8 tier
# (`_OFF - tick`); the code step exceeds any tick, so the deepest code goes
# first and LRU breaks ties, all exact in float64.
_FC_SOFT = 2.0e15
_FC_CODE_STEP = float(1 << 34)


def soft_merge(rows: np.ndarray, top8: np.ndarray) -> np.ndarray:
    """Per-request soft codes (n, steps, keys) uint8 -> the block's (steps,
    keys): the best (lowest) code per step and key, 0 where none or where the
    step is in the key's top-8 mask `top8` (the top-8 wins)."""
    if rows.shape[0]:
        # uint8 wrap: 0 -> 255 before the min, back to 0 after
        out = rows[0] - np.uint8(1)
        for r in rows[1:]:
            np.minimum(out, r - np.uint8(1), out=out)
        out += np.uint8(1)
    else:
        out = np.zeros(rows.shape[1:], np.uint8)
    for j in range(out.shape[0]):
        out[j][(top8 >> j) & 1 == 1] = 0
    return out


def _lowest_bit_table() -> np.ndarray:
    """uint16 -> index of its lowest set bit (16 for 0)."""
    v = np.arange(1 << _FC_MAX_DEPTHS, dtype=np.int64)
    out = np.full(v.shape, _FC_MAX_DEPTHS, dtype=np.int64)
    for d in range(_FC_MAX_DEPTHS - 1, -1, -1):
        out[(v >> d) & 1 == 1] = d
    return out


_LOWEST_BIT = _lowest_bit_table()
# `_FC_KEEP_BITS[d]` clears depth bits below `d` (d = 16 clears all).
_FC_KEEP_BITS = np.array(
    [~((1 << d) - 1) & 0xFFFF for d in range(_FC_MAX_DEPTHS + 1)], dtype=np.int64
)
_FC_KEEP_BITS16 = _FC_KEEP_BITS.astype(np.uint16)


def _lowest_bit_ticks(num_layers: int) -> np.ndarray:
    """uint16 -> ticks to its lowest set depth (`lowest_bit * L`, float64),
    NaN for 0 (no usable depth left)."""
    t = _LOWEST_BIT.astype(np.float64) * num_layers
    t[0] = np.nan
    return t


class HorizonOPTEviction(VectorizedEvictionPolicy):
    """Horizon-OPT over the in-force MTP forecast block (agents_horizon_opt_MTP
    PLAN D5); same semantics as `simulator_for_caching`'s
    `score_horizon_opt_lru`.

    A block is a per-key uint16 depth mask (bit `d` = predicted in the
    `d`-th iteration after the block's source iteration) plus `T0`, the engine
    tick at which that first target iteration begins. Depth `d` of key
    `(l, e)` is used at tick `T0 + d*L + l + 1` (`bump` increments the tick
    before the layer's eviction). A key's next predicted tick is its first
    depth tick not yet passed; keys with one are evicted farthest-first, keys
    without one go first, LRU among them. Like the simulator, which advances
    a key only after its step, a key predicted for the executing layer-step
    keeps that tick through the step's own eviction.

    Cost model (PLAN D7): every layer runs once per iteration, so between two
    iteration starts a key's tick is consumed at most once. Each iteration
    start (and each install/rebuild) stores every key's first and second
    usable depth ticks; `on_step` then only swaps first <- second for the
    previous layer's just-consumed keys (one masked copy over E entries).
    Ticks are stored as `_OFF - tick` (NaN = unpredicted): ordering by that
    equals ordering by `-(tick - now)`, and since it exceeds any `last_used`,
    one `fmax(q[kid], last_used)` scores both tiers.

    Soft tier (`on_forecast(..., soft=)`, simulator `score_hopt_w_rank`): per step
    and key the best rank code 9..32 of the forecast's top-32, for steps
    outside the top-8 mask. A key whose next usable predicted step is soft
    scores between the unpredicted keys and the top-8 (deepest code first,
    then LRU); `_s1`/`_c1` hold that step as `_OFF - tick` and its code (with
    the native core: its eviction tables `_qe`/`_sa`, score = fmax(last_used +
    sa, qe)). The top-8 tables (`_q1`/`_q2`, prefetch, `next_tick`) are
    unchanged.
    """

    features = frozenset({"key_id", "last_used"})
    _OFF = -_FC_NEG_BIG
    accepts_soft = True

    def __init__(self, tiebreak_key_id: bool = False) -> None:
        # Offline only (Gate 2b): break score ties by lower key id first, the
        # simulator's rule, instead of the engine's candidate (slot) order.
        self.tiebreak_key_id = tiebreak_key_id
        self._num_experts: int | None = None
        self._num_layers: int | None = None
        self._mask: np.ndarray | None = None  # (L, E) uint16 copy of the block
        self._lb_ticks: np.ndarray | None = None
        self._q1: np.ndarray | None = None
        self._q2: np.ndarray | None = None
        self._t0 = 0
        self._recomputed_at = 0  # threshold tick of the last full recompute
        self._prev_layer: int | None = None
        self._native = None  # 7H N1: q1/q2 kept by the native core
        self._shadow: HorizonOPTEviction | None = None  # VLLM_EC_NATIVE_CHECK reference
        self._soft: np.ndarray | None = None  # (17, L*E) uint8 step codes, row 16 = 0
        self._smask: np.ndarray | None = None  # (L, E) uint16 soft steps
        self._s1: np.ndarray | None = None
        self._s2: np.ndarray | None = None
        self._c1: np.ndarray | None = None
        self._c2: np.ndarray | None = None
        self._qe: np.ndarray | None = None  # native soft eviction tables
        self._sa: np.ndarray | None = None
        self.soft_installs = 0

    def bind_num_experts(self, num_experts: int) -> None:
        self._num_experts = num_experts

    def bind_num_layers(self, num_layers: int) -> None:
        self._num_layers = num_layers
        self._lb_ticks = _lowest_bit_ticks(num_layers)

    def attach_native(self, core) -> None:
        """7H N1: the native core keeps q1/q2 (same values; `_q1`/`_q2` are
        views of its tables while a block is in force) and the forecast's
        (tick, key id) entries; `_recomputed_at`/`_prev_layer` go stale."""
        self._native = core
        self._nq = (core.q1(), core.q2())
        self._ns = (core.qe(), core.sa())
        if self._mask is not None:
            if self._soft is not None:
                core.set_forecast_soft(self._mask.reshape(-1), self._soft[:_FC_MAX_DEPTHS],
                                       1, _FC_MAX_DEPTHS, self._t0, self._recomputed_at - 1)
                self._s1 = self._s2 = self._c1 = self._c2 = None
                self._qe, self._sa = self._ns
            else:
                core.set_forecast(self._mask.reshape(-1), self._t0, self._recomputed_at - 1)
            self._q1, self._q2 = self._nq

    @property
    def has_block(self) -> bool:
        return self._mask is not None

    def on_forecast(self, mask: np.ndarray, t0: int, now_tick: int,
                    soft: np.ndarray | None = None) -> None:
        """Install (or rebuild) the in-force block. `now_tick` is the tick of
        the last executed layer-step, so the earliest tick still usable is
        `now_tick + 1`: depth entries of already-executed layers are dropped,
        which is how a late install is honoured. `soft`: the block's soft
        tier, (n, steps <= 16, L*E) uint8, per kept request the rank code
        9..32 per step and key, 0 where none, merged by `soft_merge` (a
        (steps, L*E) array is one request); without it, none."""
        E, L = self._num_experts, self._num_layers
        assert E is not None and L is not None
        if mask.shape != (L * E,):
            raise ValueError(f"forecast mask shape {mask.shape} != ({L * E},)")
        self._mask = mask.astype(np.uint16).reshape(L, E)
        self._t0 = int(t0)
        self._drop_soft()
        rows = None
        if soft is not None:
            if type(self) is not HorizonOPTEviction or self.tiebreak_key_id:
                raise NotImplementedError("soft tier: LRU unpredicted order only")
            rows = np.ascontiguousarray(soft, dtype=np.uint8)
            if rows.ndim == 2:
                rows = rows[None]
            if rows.ndim != 3 or rows.shape[2] != L * E or rows.shape[1] > _FC_MAX_DEPTHS:
                raise ValueError(f"soft codes shape {rows.shape}")
            self.soft_installs += 1
            if not rows.shape[0]:
                rows = None
        if self._native is not None:
            if rows is not None:
                self._native.set_forecast_soft(self._mask.reshape(-1), rows, rows.shape[0],
                                               rows.shape[1], self._t0, now_tick)
                self._qe, self._sa = self._ns
            else:
                self._native.set_forecast(self._mask.reshape(-1), self._t0, now_tick)
            self._q1, self._q2 = self._nq
            if self._shadow is not None:
                self._shadow.on_forecast(mask, t0, now_tick, soft=soft)
            return
        if rows is not None:
            codes = soft_merge(rows, self._mask.reshape(-1))
            smask = np.zeros(L * E, np.uint16)
            for j in range(codes.shape[0]):
                smask |= (codes[j] != 0).astype(np.uint16) << np.uint16(j)
            self._soft = np.zeros((_FC_MAX_DEPTHS + 1, L * E), np.uint8)
            self._soft[: codes.shape[0]] = codes
            self._smask = smask.reshape(L, E)
        self._recompute(now_tick + 1)

    def _drop_soft(self) -> None:
        self._soft = self._smask = self._s1 = self._s2 = self._c1 = self._c2 = None
        self._qe = self._sa = None

    def clear_forecast(self) -> None:
        self._mask = self._q1 = self._q2 = None
        self._drop_soft()
        if self._native is not None:
            self._native.clear_forecast()
            if self._shadow is not None:
                self._shadow.clear_forecast()

    on_forecast_cleared = clear_forecast

    def _recompute(self, threshold: int) -> None:
        """q1/q2 := _OFF - (first/second depth tick >= threshold), NaN if none."""
        L, lbt = self._num_layers, self._lb_ticks
        assert self._mask is not None and L is not None and lbt is not None
        base = (self._t0 + 1 + np.arange(L, dtype=np.int64))[:, None]
        dmin = np.clip(-((base - threshold) // L), 0, _FC_MAX_DEPTHS)
        m1 = self._mask & _FC_KEEP_BITS16[dmin]
        m2 = m1 & (m1 - 1)
        # Phase 5d O3: uint16 masks + a float64 tick table (NaN at 0) give the
        # same exact integer-valued float64 as the int64 form, ~5x faster.
        off = self._OFF - base
        self._q1 = (off - lbt[m1]).reshape(-1)
        self._q2 = (off - lbt[m2]).reshape(-1)
        if self._soft is not None:
            self._recompute_soft(threshold)
        self._recomputed_at = threshold

    def _recompute_soft(self, threshold: int) -> None:
        """`_recompute` over the soft steps: s1/s2 and their codes c1/c2."""
        L, lbt = self._num_layers, self._lb_ticks
        assert self._smask is not None and self._soft is not None
        assert L is not None and lbt is not None
        base = (self._t0 + 1 + np.arange(L, dtype=np.int64))[:, None]
        dmin = np.clip(-((base - threshold) // L), 0, _FC_MAX_DEPTHS)
        m1 = self._smask & _FC_KEEP_BITS16[dmin]
        m2 = m1 & (m1 - 1)
        off = self._OFF - base
        self._s1 = (off - lbt[m1]).reshape(-1)
        self._s2 = (off - lbt[m2]).reshape(-1)
        cols = np.arange(self._soft.shape[1])
        self._c1 = self._soft[_LOWEST_BIT[m1].reshape(-1), cols].astype(np.float64)
        self._c2 = self._soft[_LOWEST_BIT[m2].reshape(-1), cols].astype(np.float64)

    def on_step(self, layer: int, tick: int) -> None:
        """Called by `_GlobalExpertCache.bump` once per layer-step, after the
        tick increment and before the step's eviction."""
        if self._native is not None:
            self._native.on_step(layer, tick)
            if self._shadow is not None:
                self._shadow.on_step(layer, tick)
            return
        prev = self._prev_layer
        self._prev_layer = layer
        if self._mask is None:
            return
        L = self._num_layers
        assert L is not None
        if (layer == 0 and tick != self._recomputed_at) or tick - self._recomputed_at >= L:
            self._recompute(tick)
        elif prev is not None and tick > self._recomputed_at:
            E = self._num_experts
            assert E is not None and self._q1 is not None and self._q2 is not None
            q1 = self._q1[prev * E : (prev + 1) * E]
            np.copyto(q1, self._q2[prev * E : (prev + 1) * E], where=q1 == self._OFF - (tick - 1))
            if self._s1 is not None:
                assert self._s2 is not None and self._c1 is not None and self._c2 is not None
                sl = slice(prev * E, (prev + 1) * E)
                s1, c1 = self._s1[sl], self._c1[sl]
                done = s1 == self._OFF - (tick - 1)
                np.copyto(c1, self._c2[sl], where=done)
                np.copyto(s1, self._s2[sl], where=done)

    def next_tick(self, key_ids: np.ndarray, now: int | None = None) -> np.ndarray:
        """Next predicted tick per key id (`_FC_NEVER` if none)."""
        out = np.full(len(key_ids), _FC_NEVER, dtype=np.int64)
        if self._q1 is None:
            return out
        q = self._q1[key_ids]
        ok = ~np.isnan(q)
        out[ok] = (self._OFF - q[ok]).astype(np.int64)
        return out

    @property
    def _next(self) -> np.ndarray | None:
        """Next predicted tick of every key (as of the last `on_step`)."""
        if self._q1 is None:
            return None
        return self.next_tick(np.arange(self._q1.shape[0]))

    def _unpredicted_order(self, f: VictimFeatures, ctx: EvictionContext) -> np.ndarray:
        """Order inside the unpredicted tier (smaller evicted first)."""
        return f.last_used

    def score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        kid = f.key_ids_or_derive(keys, self._num_experts or 0)
        unpred = self._unpredicted_order(f, ctx)
        if self.tiebreak_key_id:
            # 2**14 > any key id; both tiers stay exact integers in float64.
            base = _FC_NEG_BIG + (unpred * 16384.0 + kid)
            if self._q1 is None:
                return base
            q = self._q1[kid]
            return np.where(np.isnan(q), base, (q - self._OFF) * 16384.0 + kid)
        if self._q1 is None:
            return unpred
        if self._qe is not None:
            assert self._sa is not None
            return np.fmax(unpred + self._sa[kid], self._qe[kid])
        q = self._q1[kid]
        out = np.fmax(q, unpred)
        if self._s1 is not None:
            assert self._c1 is not None
            s = self._s1[kid]
            with np.errstate(invalid="ignore"):
                soft = ~np.isnan(s) & ~(q >= s)
            out = np.where(soft, _FC_SOFT - self._c1[kid] * _FC_CODE_STEP + unpred, out)
        return out


def fc_prefetch_candidates(
    q1: np.ndarray,
    now_tick: int,
    resident: np.ndarray,
    limit: int,
    max_tick: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """agents_horizon_opt_MTP 7G: key ids (`layer * E + gid`) the in-force
    forecast expects after `now_tick` (every drafted step's layers, up to
    `max_tick` if given), not `resident` (bool per key id), nearest tick
    first (ties: lower key id), at most `limit`; returns (key ids, ticks).
    `q1` is `HorizonOPTEviction._q1` (`_OFF - next predicted tick`, NaN if
    none)."""
    t = HorizonOPTEviction._OFF - q1
    ok = t > now_tick  # NaN: unpredicted
    if max_tick is not None:
        ok &= t <= max_tick
    ok &= ~resident
    kid = np.flatnonzero(ok)
    tk = t[kid]
    order = tk * 16384.0 + kid  # exact in float64; 2**14 > any key id
    if len(kid) > limit:
        part = np.argpartition(order, limit - 1)[:limit]
        kid, tk, order = kid[part], tk[part], order[part]
    o = np.argsort(order, kind="stable")
    return kid[o], tk[o].astype(np.int64)


def fc_prefetch_victim_floor(
    ticks: np.ndarray, now_tick: int, cur_layer: int, num_layers: int
) -> np.ndarray:
    """7G victim rule: a prefetch for a key used in (relative) iteration `s`
    may evict a predicted expert only if that expert's next predicted tick
    falls in iteration `s + 1` or later; returns that first allowed tick per
    target tick. Iteration 0 is the current one (its layer 0 ran at tick
    `now_tick - cur_layer`)."""
    base = now_tick - cur_layer
    return base + ((ticks - base) // num_layers + 1) * num_layers


class _FcPrefetchState:
    """agents_horizon_opt_MTP 7G: prefetch budget per decode layer-step.

    Prefetches issued at layer l run on the copy stream behind l's demand
    copies and must finish before layer l+1's demand copies arrive (one copy
    stream, FIFO, no preemption). The host meets every layer at its routing
    readback, so the copy engine's idle window after layer l is measured as
    (entry of l+1 - entry of l) - l's demand copies; EMA per layer index,
    decode-to-decode transitions only (layer L-1 -> 0 spans the step's tail:
    sampling, drafter, scheduler). Budget = `s * window / ms_per_expert`.
    AIMD guard: a prefetch batch still in flight at the next layer's entry
    means the estimate overshot -> `s *= 0.8` (floor 0.2) and no prefetch at
    that layer; every clean layer-step `s += 0.01` up to its start value."""

    EMA_ALPHA = 0.1
    WARM = 3
    USE_PERIOD = 256  # decode layer-steps between used-fraction updates

    def __init__(
        self,
        num_layers: int,
        ms_per_expert: float,
        safety: float = 0.95,
        ahead: int = 0,
        next_min_ratio: float = 0.0,
        gate: bool = False,
        gate_kappa: float = 0.8,
        gate_probe: int = 16,
    ) -> None:
        self.num_layers = num_layers
        self.ms_per_expert = ms_per_expert
        self.ms_per_expert_startup = ms_per_expert
        self.s_max = safety
        self.s = safety
        self.ahead = ahead
        self.next_min_ratio = next_min_ratio
        self.window = np.full(num_layers, np.nan)
        self.samples = np.zeros(num_layers, np.int64)
        self._prev: tuple[int, float, bool] | None = None
        self._prev_misses = 0
        self._step_refs = 0
        self.refs_per_step: float | None = None
        self.stats: dict[str, float] = defaultdict(float)
        # 7H cost/benefit gate: plan a prefetch only when its expected saving
        # (issued x used fraction x copy time x kappa) exceeds the planning
        # host time not hidden behind this layer's demand copies
        self.gate_on = gate
        self.gate_kappa = gate_kappa
        self.gate_probe = max(1, gate_probe)
        self.plan_ms = 0.0
        self.issued_per_call = 1.0
        self.use_rate = 0.5
        self._gate_skips = 0
        self._use_mark = (0.0, 0)
        self._use_steps = 0

    def on_plan(self, ms: float, issued: int) -> None:
        """One planned prefetch (host `ms`, `issued` experts)."""
        a = self.EMA_ALPHA
        self.plan_ms += a * (ms - self.plan_ms)
        self.issued_per_call += a * (issued - self.issued_per_call)

    def on_resolved(self, used: float, wasted: int) -> None:
        """Cumulative used / wasted prefetch counts, every decode layer-step;
        the used fraction is updated every USE_PERIOD layer-steps."""
        self._use_steps += 1
        if self._use_steps % self.USE_PERIOD:
            return
        u0, w0 = self._use_mark
        du, dw = used - u0, wasted - w0
        self._use_mark = (used, wasted)
        if du + dw > 0:
            self.use_rate += 0.2 * (du / (du + dw) - self.use_rate)

    def gate(self, n_misses: int) -> bool:
        """7H: True if a prefetch at this layer-step is expected to save more
        than its exposed planning time; a closed gate still plans every
        `gate_probe`-th time so the estimates stay current."""
        if not self.gate_on:
            return True
        st = self.stats
        exposed = self.plan_ms - n_misses * self.ms_per_expert
        save = self.issued_per_call * self.use_rate * self.ms_per_expert * self.gate_kappa
        if save >= exposed:
            st["gate_open"] += 1
            return True
        self._gate_skips += 1
        if self._gate_skips % self.gate_probe == 0:
            st["gate_probe"] += 1
            return True
        st["gate_closed"] += 1
        return False

    def on_entry(self, idx: int, t_now: float, decode: bool) -> None:
        """Layer entry (routing known): closes the previous layer's window."""
        p = self._prev
        if p is not None and decode and p[2] and idx == (p[0] + 1) % self.num_layers:
            w = (t_now - p[1]) * 1e3 - self._prev_misses * self.ms_per_expert
            i = p[0]
            self.window[i] = w if self.samples[i] == 0 else (
                self.window[i] + self.EMA_ALPHA * (w - self.window[i])
            )
            self.samples[i] += 1
        self._prev = (idx, t_now, decode)
        self._prev_misses = 0

    def on_copy_sample(self, n: int, ms: float) -> None:
        """Measured demand copy batch: `n` experts in `ms` on the copy
        stream. Replaces the start-up calibration (first sample) and then
        tracks it (EMA): the calibration times cold first copies (A10: 1.1 vs
        0.25 ms/expert measured), which zeroes the window when copy-bound."""
        if n <= 0 or ms <= 0:
            return
        per = ms / n
        k = self.stats["copy_samples"]
        self.ms_per_expert = per if k == 0 else (
            self.ms_per_expert + self.EMA_ALPHA * (per - self.ms_per_expert)
        )
        self.stats["copy_samples"] = k + 1

    def on_layer(self, idx: int, n_needed: int, n_misses: int) -> None:
        """Decode layer-step: demand misses (for the window) and the distinct
        experts per step (for `allow_next`)."""
        self._prev_misses = n_misses
        self._step_refs += n_needed
        if idx == self.num_layers - 1:
            r = self._step_refs
            self.refs_per_step = r if self.refs_per_step is None else (
                self.refs_per_step + self.EMA_ALPHA * (r - self.refs_per_step)
            )
            self._step_refs = 0
        elif idx == 0:
            self._step_refs = n_needed

    def on_inflight(self, overshot: bool, has_misses: bool) -> bool:
        """AIMD; returns True if prefetch is allowed at this layer-step."""
        st = self.stats
        if overshot:
            st["inflight_at_entry"] += 1
            if has_misses:
                st["demand_blocked"] += 1
            self.s = max(0.2, self.s * 0.8)
            return False
        self.s = min(self.s_max, self.s + 0.01)
        return True

    def budget(self, idx: int) -> int:
        if self.samples[idx] < self.WARM or self.ms_per_expert <= 0:
            return 0
        w = self.window[idx]
        return max(0, int(self.s * w / self.ms_per_expert + 1e-6))

    def allow_next(self, capacity: int) -> bool:
        """Next-iteration targets only while the cache holds >= next_min_ratio
        steps of demand (7F: below ~0.5 a 2-step look-ahead churns the cache)."""
        r = self.refs_per_step
        return r is None or r <= 0 or capacity / r >= self.next_min_ratio

    def summary(self) -> dict:
        st = dict(self.stats)
        ok = self.samples > 0
        st["s"] = self.s
        st["ms_per_expert"] = self.ms_per_expert
        st["ms_per_expert_startup"] = self.ms_per_expert_startup
        st["window_ms_mean"] = float(self.window[ok].mean()) if ok.any() else 0.0
        st["window_ms_last_layer"] = float(self.window[-1]) if ok[-1] else 0.0
        st["refs_per_step"] = self.refs_per_step or 0.0
        st["plan_ms_ema"] = self.plan_ms
        st["issued_per_call_ema"] = self.issued_per_call
        st["use_rate_ema"] = self.use_rate
        return st


class _FineMoEPrefetchBudget(_FcPrefetchState):
    """agents/paper_mlsys/finemoe D13: V4p's copy-idle-window measurement with
    the scale fixed at 1 (no AIMD). Prefetch only at a layer boundary without
    a demand miss ("pause on a miss", S7) and with no earlier prefetch batch
    still copying (the code's one-at-a-time copies)."""

    def __init__(self, num_layers: int, ms_per_expert: float) -> None:
        super().__init__(num_layers, ms_per_expert, safety=1.0)

    def on_inflight(self, overshot: bool, has_misses: bool) -> bool:
        if overshot:
            self.stats["skipped_inflight"] += 1
            return False
        if has_misses:
            self.stats["skipped_miss"] += 1
            return False
        return True


class HorizonOPTLFUEviction(HorizonOPTEviction):
    """`horizon_opt_lfu`: as `HorizonOPTEviction`, but the unpredicted tier is
    least-frequently-used first, ties least-recently-used (the simulator's
    `score_horizon_opt_lfu`)."""

    features = frozenset({"key_id", "last_used", "freq"})

    def __init__(self, tiebreak_key_id: bool = False) -> None:
        if tiebreak_key_id:
            raise ValueError("horizon_opt_lfu has no exact key-id tie-break")
        super().__init__()

    def _unpredicted_order(self, f: VictimFeatures, ctx: EvictionContext) -> np.ndarray:
        return f.freq * (ctx.tick + 1) + f.last_used


class MoEInfinityEviction(VectorizedEvictionPolicy):
    """MoE-Infinity Algorithm 1 (arXiv:2401.14361 v3; contract
    `agents/paper_mlsys/moe-infinty/PLAN.md`).

    Keep-score = `moe_infinity.alg1_keep_score` over the pEAM that the
    attached `MoEInfinityPredictor` refreshes after each layer's routing;
    exact ties evict the least recently used (`tiebreak_score`, PLAN O3).
    Without a prediction (no predictor, or a step that was not decode-only)
    every score is 0, i.e. plain LRU.
    """

    features = frozenset({"key_id", "last_used"})

    def __init__(self) -> None:
        self._num_experts: int | None = None
        self.predictor: _mi.MoEInfinityPredictor | None = None
        self.calls = 0
        self.unpredicted_calls = 0

    def bind_num_experts(self, num_experts: int) -> None:
        self._num_experts = num_experts

    def attach(self, predictor: "_mi.MoEInfinityPredictor") -> None:
        self.predictor = predictor

    def score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        kid = f.key_ids_or_derive(keys, self._num_experts or 0)
        self.calls += 1
        pr = self.predictor
        if pr is None or not pr.has_prediction:
            self.unpredicted_calls += 1
            return np.zeros(kid.shape, np.float64)
        return pr.keep_score(kid)

    def tiebreak_score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray | None:
        return f.last_used


class MoEInfinityForecastEviction(HorizonOPTEviction):
    """MoE-Infinity Algorithm 1 on the V4p stack (`agents/paper_mlsys/moe-infinty`
    PLAN Phase 5, arm `MI-fc`; not the paper baseline).

    The pEAM is the forecaster's probability table (`on_forecast_probs`:
    per request, slots 0..K summed and row-normalized, summed over
    requests), kept until the next install or rebuild (U2). Keep-score =
    `moe_infinity.alg1_keep_score` (U3); exact ties evict the least recently
    used; without a table every score is 0 (LRU). The horizon-OPT state
    (`on_forecast` masks -> `_q1`) is inherited only for the 7G prefetch's
    candidates; it never orders victims here.
    """

    features = frozenset({"key_id", "last_used"})
    EPS = _mi.EPS

    def __init__(self) -> None:
        super().__init__()
        self._table: np.ndarray | None = None  # summed pEAM, float64 (L * E,)
        self._row_sum: np.ndarray | None = None
        self._p: np.ndarray | None = None  # Algorithm 1 keep-score per key id
        self.version = 0
        self.calls = 0
        self.unpredicted_calls = 0
        self.installs = 0
        self.bad_row_sums = 0

    def on_forecast_probs(self, table: np.ndarray, rows: np.ndarray | None = None) -> None:
        E, L = self._num_experts, self._num_layers
        assert E is not None and L is not None
        if table.shape != (L * E,):
            raise ValueError(f"forecast probs shape {table.shape} != ({L * E},)")
        t: np.ndarray = table.astype(np.float64, copy=False)
        rs: np.ndarray = t.reshape(L, E).sum(axis=1)
        self._table, self._row_sum = t, rs
        # each kept request adds one row-normalized table: row sums are integers
        if not np.allclose(rs, np.rint(rs), atol=1e-3):
            self.bad_row_sums += 1
        self._p = _mi.alg1_keep_score(t, rs, np.arange(L * E), E)
        self.version += 1
        self.installs += 1

    @property
    def has_table(self) -> bool:
        return self._table is not None

    def clear_forecast(self) -> None:
        super().clear_forecast()
        self._table = self._row_sum = self._p = None
        self.version += 1

    def keep_score(self, key_id: np.ndarray) -> np.ndarray:
        if self._p is None:
            return np.zeros(key_id.shape, np.float64)
        return self._p[key_id]

    def reference_score(self, key_id: np.ndarray, cur_layer: int = 0) -> np.ndarray:
        """`alg1_keep_score` recomputed from the stored table (self-check)."""
        if self._table is None or self._row_sum is None:
            return np.zeros(key_id.shape, np.float64)
        return _mi.alg1_keep_score(self._table, self._row_sum, key_id, self._num_experts or 0)

    def score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        kid = f.key_ids_or_derive(keys, self._num_experts or 0)
        self.calls += 1
        if self._p is None:
            self.unpredicted_calls += 1
            return np.zeros(kid.shape, np.float64)
        return self._p[kid]

    def tiebreak_score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray | None:
        return f.last_used


class MoEInfinityPEAMEviction(MoEInfinityForecastEviction):
    """MI-L (`agents/paper_mlsys/moe-infinty` PLAN Phase 6): the paper's
    algorithm over a learned PredictEAM. The table is the summed per-request
    pEAMs (each layer-normalized) from the forecaster's pEAM head (L1-L5);
    keep-score = `alg1_keep_score` on it after the paper's layer-proximity
    scaling at the current layer (Figure 5 step 3); prefetch candidates =
    each request's top-8 per layer, union ordered by the summed pEAM (L7).
    """

    def __init__(self) -> None:
        super().__init__()
        self._cand: list[np.ndarray] = []
        self._g: np.ndarray | None = None
        self._prox: np.ndarray | None = None
        self._mil_core = None  # Phase 9: native core keeping the table

    def _ensure_prox(self) -> np.ndarray:
        L = self._num_layers
        assert L is not None
        if self._prox is None:
            self._g = 1.0 - np.arange(L) / L
            self._prox = np.stack([_mi.layer_proximity(i, L) for i in range(L)])
        return self._prox

    def attach_mil_native(self, core) -> None:
        """Phase 9: the native core scores victims from this policy's table
        (handed over at every install; same values, no copy)."""
        core.enable_mil(self._ensure_prox(), self.EPS)
        self._mil_core = core
        if self._table is not None:
            core.set_mil_table(self._table, self._row_sum)

    def on_forecast_probs(self, table: np.ndarray, rows: np.ndarray | None = None) -> None:
        super().on_forecast_probs(table, rows)
        E, L = self._num_experts, self._num_layers
        assert E is not None and L is not None
        self._ensure_prox()
        if self._mil_core is not None:
            self._mil_core.set_mil_table(self._table, self._row_sum)
        x = table.reshape(L, E)
        r = rows.reshape(-1, L, E) if rows is not None and len(rows) else x[None]
        top = np.argsort(-r, axis=-1, kind="stable")[..., : _mi.PREFETCH_TOP]   # [R, L, 8]
        cand = []
        for layer in range(L):
            u = np.unique(top[:, layer])
            cand.append(u[np.lexsort((u, -x[layer, u]))])
        self._cand = cand

    def clear_forecast(self) -> None:
        super().clear_forecast()
        self._cand = []
        if self._mil_core is not None:
            self._mil_core.clear_mil_table()

    def prefetch_candidates(self, layer: int) -> np.ndarray:
        """Expert ids of `layer`: every request's top-8 by pEAM, union
        ordered by the summed pEAM (descending, ties to the lower id)."""
        if not self._cand:
            return np.zeros(0, np.int64)
        return self._cand[layer]

    def _scores(self, kid: np.ndarray, cur_layer: int) -> np.ndarray:
        assert self._table is not None and self._row_sum is not None and self._prox is not None
        E, L = self._num_experts or 0, self._num_layers or 0
        f = self._prox[min(max(cur_layer, 0), L - 1)]
        layer: np.ndarray = kid // E
        s = (f * self._row_sum)[layer]
        num = (f[layer] * self._table[kid] + self.EPS) * (1.0 - layer / L)
        return np.divide(num, s, out=np.zeros(kid.shape, np.float64), where=s > 0)

    def reference_score(self, key_id: np.ndarray, cur_layer: int = 0) -> np.ndarray:
        if self._table is None or self._row_sum is None or self._prox is None:
            return np.zeros(key_id.shape, np.float64)
        E, L = self._num_experts or 0, self._num_layers or 0
        f = self._prox[min(max(cur_layer, 0), L - 1)]
        scaled = (f[:, None] * self._table.reshape(L, E)).reshape(-1)
        return _mi.alg1_keep_score(scaled, f * self._row_sum, key_id, E)

    def keep_score(self, key_id: np.ndarray, cur_layer: int = 0) -> np.ndarray:
        if self._table is None:
            return np.zeros(key_id.shape, np.float64)
        return self._scores(key_id, cur_layer)

    def score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        kid = f.key_ids_or_derive(keys, self._num_experts or 0)
        self.calls += 1
        if self._table is None:
            self.unpredicted_calls += 1
            return np.zeros(kid.shape, np.float64)
        return self._scores(kid, ctx.cur_layer_idx)


class ShadowEviction(VectorizedEvictionPolicy):
    """Scores `primary` and `shadow` on every eviction but returns only the
    primary's order (PLAN D9, arm A2f: the full cost of the forecast path
    except the decision). Binding, `on_forecast` and `on_step` are forwarded
    to both, so the shadow's state (horizon-OPT's next ticks) is maintained
    exactly as if it were deciding. Policies needing `on_reference` /
    `on_admit` / `on_evict` are rejected."""

    def __init__(
        self, primary: VectorizedEvictionPolicy, shadow: VectorizedEvictionPolicy
    ) -> None:
        base = VectorizedEvictionPolicy
        for ev in (primary, shadow):
            for hook in ("on_reference", "on_admit", "on_evict"):
                if getattr(type(ev), hook) is not getattr(base, hook):
                    # Forwarding them would put every shadow cell on bump()'s
                    # per-step key-array path; no arm of this study needs it.
                    raise ValueError(f"ShadowEviction does not forward {hook}")
        self.primary = primary
        self.shadow = shadow
        self.shadow_calls = 0

    def _both(self) -> tuple[VectorizedEvictionPolicy, VectorizedEvictionPolicy]:
        return self.primary, self.shadow

    @property
    def features(self) -> frozenset[str]:  # type: ignore[override]
        return self.primary.features | self.shadow.features

    def bind_num_experts(self, num_experts: int) -> None:
        for ev in self._both():
            if hasattr(ev, "bind_num_experts"):
                ev.bind_num_experts(num_experts)

    def bind_num_layers(self, num_layers: int) -> None:
        for ev in self._both():
            if hasattr(ev, "bind_num_layers"):
                ev.bind_num_layers(num_layers)

    def bind_capacity(self, capacity: int) -> None:
        for ev in self._both():
            if hasattr(ev, "bind_capacity"):
                ev.bind_capacity(capacity)

    def on_forecast(self, mask: np.ndarray, t0: int, now_tick: int,
                    soft: np.ndarray | None = None) -> None:
        kw = {} if soft is None else {"soft": soft}
        for ev in self._both():
            if hasattr(ev, "on_forecast"):
                ev.on_forecast(mask, t0, now_tick, **kw)

    @property
    def has_block(self) -> bool:
        return getattr(self.shadow, "has_block", False)

    def next_tick(self, key_ids: np.ndarray, now: int | None = None) -> np.ndarray:
        return self.shadow.next_tick(key_ids, now)  # type: ignore[attr-defined]

    def on_step(self, layer: int, tick: int) -> None:
        for ev in self._both():
            if hasattr(ev, "on_step"):
                ev.on_step(layer, tick)

    def score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        self.shadow.score(keys, f, ctx)
        self.shadow_calls += 1
        return self.primary.score(keys, f, ctx)

    def tiebreak_score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray | None:
        return self.primary.tiebreak_score(keys, f, ctx)


class FineMoEEviction(VectorizedEvictionPolicy):
    """FineMoE eviction (arXiv:2502.05370 section 4.5; agents/paper_mlsys/
    finemoe PLAN S6, C1, C2): evict the lowest `p * freq` first.

    `freq` is the cache's own global use count (+1 per key per layer-step it
    is routed to, kept across evictions; needs `freq_decay == 1`). `p` is the
    latest searched probability of each key: `set_layer_p` overwrites a whole
    layer's row with the batch-maximum prediction, `reset_p` sets every key
    (1.0 at start, 1/J at a prefill). The live path breaks ties in the
    engine's candidate order; `tiebreak_key_id` (offline replay only, ~0.3 ms
    per call at 3k candidates) breaks them by lower key id (PLAN C6).
    """

    features = frozenset({"freq", "key_id"})

    def __init__(self, tiebreak_key_id: bool = False) -> None:
        self.tiebreak_key_id = tiebreak_key_id
        self._num_experts: int | None = None
        self._num_layers: int | None = None
        self._p: np.ndarray | None = None

    def bind_num_experts(self, num_experts: int) -> None:
        self._num_experts = num_experts
        self._alloc()

    def bind_num_layers(self, num_layers: int) -> None:
        self._num_layers = num_layers
        self._alloc()

    def _alloc(self) -> None:
        if self._num_experts and self._num_layers and self._p is None:
            self._p = np.ones(self._num_layers * self._num_experts, np.float64)

    @property
    def p(self) -> np.ndarray:
        if self._p is None:
            raise RuntimeError("FineMoEEviction used before bind_num_experts/layers")
        return self._p

    def reset_p(self, value: float) -> None:
        self.p[:] = value

    def set_layer_p(self, layer: int, row: np.ndarray) -> None:
        e = self._num_experts or 0
        self.p[layer * e : (layer + 1) * e] = row

    def score(
        self, keys: list[Key], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        kid = f.key_ids_or_derive(keys, self._num_experts or 0)
        keep = self.p[kid] * f.freq
        if not self.tiebreak_key_id:
            return keep
        rank = np.empty(keep.size, np.float64)
        rank[np.lexsort((kid, keep))] = np.arange(keep.size)
        return rank


_EVICTION_REGISTRY: dict[str, type[EvictionPolicy]] = {
    "lfu": LFUEviction,
    "lru": LRUEviction,
    "mru": MRUEviction,
    "opt": BeladyEviction,
    "horizon_opt": HorizonOPTEviction,
    "horizon_opt_lfu": HorizonOPTLFUEviction,
    "moe_infinity": MoEInfinityEviction,
    "moe_infinity_fc": MoEInfinityForecastEviction,
    "moe_infinity_peam": MoEInfinityPEAMEviction,
    "finemoe": FineMoEEviction,
}


def create_eviction(name: str, distance_weight: float = 0.0) -> EvictionPolicy:
    if name.startswith("shadow(") and name.endswith(")"):
        primary, sep, shadow = name[len("shadow(") : -1].partition(",")
        if not sep:
            raise ValueError(f"shadow policy must be 'shadow(primary,shadow)', got {name!r}")
        p = create_eviction(primary.strip(), distance_weight)
        s = create_eviction(shadow.strip(), distance_weight)
        if not (
            isinstance(p, VectorizedEvictionPolicy)
            and isinstance(s, VectorizedEvictionPolicy)
        ):
            raise ValueError(f"{name!r}: both policies must be vectorized")
        return ShadowEviction(p, s)
    if ":" in name:
        return _load_custom_eviction(name)
    if name not in _EVICTION_REGISTRY:
        raise ValueError(
            f"Unknown expert-cache eviction policy {name!r}. "
            f"Available: {sorted(_EVICTION_REGISTRY)}, or 'module.path:ClassName' "
            f"for a custom EvictionPolicy."
        )
    if name == "mru":
        return MRUEviction()
    if name == "opt":
        return BeladyEviction(os.environ.get("VLLM_EXPERT_CACHE_ORACLE_TABLE", ""))
    if name in ("horizon_opt", "horizon_opt_lfu", "moe_infinity", "moe_infinity_fc",
                "moe_infinity_peam", "finemoe"):
        return _EVICTION_REGISTRY[name]()
    return _EVICTION_REGISTRY[name](distance_weight=distance_weight)


def _load_custom_eviction(spec: str) -> EvictionPolicy:
    """Load a custom eviction policy from `module.path:ClassName` -- the
    "test custom policies with zero engine edits" path. `module.path` must
    be importable (e.g. on `PYTHONPATH`) and `ClassName` must be a no-arg-
    constructible `EvictionPolicy` subclass; a policy needing configuration
    should read its own env var, the same pattern `BeladyEviction` already
    uses for `VLLM_EXPERT_CACHE_ORACLE_TABLE`. Subclass
    `VectorizedEvictionPolicy` (not bare `EvictionPolicy`) to also get the
    vectorized `_pick_victims_fast` path instead of falling to
    `_pick_victims_slow`."""
    module_name, _, class_name = spec.partition(":")
    if not module_name or not class_name:
        raise ValueError(
            f"Custom eviction policy spec must be 'module.path:ClassName', "
            f"got {spec!r}"
        )
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name, None)
    if not (isinstance(cls, type) and issubclass(cls, EvictionPolicy)):
        raise ValueError(
            f"{spec!r} must name an EvictionPolicy subclass, found {cls!r}"
        )
    return cls()


def split_hits_misses(
    resident: set[int], needed: list[int]
) -> tuple[list[int], list[int]]:
    """Partition ``needed`` into experts already resident (hits) and not (misses).

    Every needed expert appears in exactly one of the two lists.
    """
    hits = [g for g in needed if g in resident]
    misses = [g for g in needed if g not in resident]
    return hits, misses


# Phase 8: 3-way batch-type label used ONLY for statistics/timing (see
# ``ExpertCacheOffloader._compute_btype``). Deliberately independent of the
# 2-way ``bucket`` ("prefill" if the step contains ANY prefill token, else
# "decode") that drives every EMA/eviction/prefetch-budget decision -- the
# policy axis this project sweeps groups "prefill_only" and "mixed" together,
# which is exactly what ``bucket == "prefill"`` already expresses, so the
# control plane is left alone and this finer label only feeds reporting.
BTYPES: tuple[str, ...] = ("prefill_only", "mixed", "decode_only", "unclassified")


@dataclass
class _BTypeCacheStats:
    """Phase 8 residency/eviction diagnostics, one instance per ``btype``,
    owned by ``_GlobalExpertCache`` (it alone knows per-slot provenance and
    when an eviction happens). Stats-only: nothing here is read by any
    eviction/prefetch decision."""

    miss_compulsory: int = 0  # key never loaded before in this process
    miss_capacity: int = 0  # key was resident before, evicted, now needed again
    hits_from_prefetch: int = 0
    hits_from_demand: int = 0
    hits_from_warm: int = 0
    first_hits_from_prefetch: int = 0  # first hit of a residency episode
    first_hits_from_demand: int = 0  # (warm-seeded episodes counted as demand here)
    evictions: int = 0
    evictions_of_horizon: int = 0  # last-resort tier was reached
    evictions_of_prefetched_unused: int = 0  # prefetched, evicted, never hit
    refetch_within_pass: int = 0  # reloaded < num_layers ticks after eviction
    pf_used: int = 0  # prefetched key was hit at least once before eviction
    pf_wasted: int = 0  # prefetched key evicted having never been hit
    pf_lead_ticks_sum: float = 0.0  # sum of (first_hit_tick - load_tick) for pf_used
    pf_lead_ticks_count: int = 0
    free_slots_at_load_sum: int = 0
    free_slots_at_load_count: int = 0
    loads_with_eviction: int = 0


_HIST_BINS = 64
_HIST_MIN_MS = 0.1
_HIST_MAX_MS = 10_000.0


def _hist_bin(ms: float) -> int:
    """Log-spaced histogram bin index in ``[0, _HIST_BINS)`` covering
    ``[_HIST_MIN_MS, _HIST_MAX_MS]`` ms, used for the iteration/moe_forward
    timing distributions (see ``_BTypeTimingStats``)."""
    if ms <= _HIST_MIN_MS:
        return 0
    if ms >= _HIST_MAX_MS:
        return _HIST_BINS - 1
    frac = math.log10(ms / _HIST_MIN_MS) / math.log10(_HIST_MAX_MS / _HIST_MIN_MS)
    return min(_HIST_BINS - 1, max(0, int(frac * _HIST_BINS)))


@dataclass
class _BTypeTimingStats:
    """Per-``btype`` iteration-time distributions (PLAN §3), owned by
    ``ExpertCacheOffloader``. ``iteration_ms`` spans one layer-0-entry to the
    next (full engine iteration: forward + sampling + scheduling), attributed
    to the PRIOR pass's ``btype`` (the one that just finished). ``moe_forward_ms``
    spans layer-0-entry to the last layer's compute end within the SAME pass,
    isolating the MoE/offloader path from engine overhead."""

    iter_count: int = 0
    iter_sum_ms: float = 0.0
    iter_min_ms: float = math.inf
    iter_max_ms: float = 0.0
    iter_hist: list[int] = field(default_factory=lambda: [0] * _HIST_BINS)
    moe_count: int = 0
    moe_sum_ms: float = 0.0
    moe_min_ms: float = math.inf
    moe_max_ms: float = 0.0
    moe_hist: list[int] = field(default_factory=lambda: [0] * _HIST_BINS)

    def record(self, elapsed_ms: float, *, iteration: bool) -> None:
        if iteration:
            self.iter_count += 1
            self.iter_sum_ms += elapsed_ms
            self.iter_min_ms = min(self.iter_min_ms, elapsed_ms)
            self.iter_max_ms = max(self.iter_max_ms, elapsed_ms)
            self.iter_hist[_hist_bin(elapsed_ms)] += 1
        else:
            self.moe_count += 1
            self.moe_sum_ms += elapsed_ms
            self.moe_min_ms = min(self.moe_min_ms, elapsed_ms)
            self.moe_max_ms = max(self.moe_max_ms, elapsed_ms)
            self.moe_hist[_hist_bin(elapsed_ms)] += 1


@dataclass
class _BTypePrefetchStats:
    """Per-``btype`` prefetch-request accounting (PLAN §2.3-2.6), owned by
    ``ExpertCacheOffloader`` and updated once per layer-step from
    ``_issue_prefetch``. ``pf_fetchable`` (predicted AND not already resident)
    is the honest denominator for satisfaction -- ``pf_proposed`` alone is
    inflated during prefill, where P7.3 bypasses the predictor and proposes
    every expert of the upcoming layer unconditionally."""

    pf_proposed_sum: int = 0
    pf_fetchable_sum: int = 0
    pf_issued_sum: int = 0
    pf_budget_sum: int = 0
    pf_budget_count: int = 0
    sat_full: int = 0  # pf_issued == pf_fetchable (and > 0)
    sat_none: int = 0  # pf_issued == 0 (and pf_fetchable > 0)
    sat_ge_half: int = 0
    sat_na: int = 0  # pf_fetchable == 0: nothing to satisfy (excluded from sat_*)
    sat_ratio_sum: float = 0.0
    sat_ratio_count: int = 0
    sat_histogram: list[int] = field(default_factory=lambda: [0] * 10)
    pred_recall_sum: float = 0.0
    pred_precision_sum: float = 0.0
    pred_count: int = 0
    bytes_demand: int = 0
    bytes_prefetch: int = 0


class _GlobalExpertCache:
    """One GPU pool of expert rows shared across all MoE layers.

    Single source of truth for residency: ``slot_to_key`` / ``key_to_slot`` and
    the per-param pool tensors are written only here. ``param.data`` is pointed at
    the whole pool once (in ``bind_params``) and never re-sliced; only the
    per-wave ``_expert_map`` changes.
    """

    _EMA_ALPHA = 0.3  # matches ExpertCacheOffloader._EMA_ALPHA (compute-time side)
    _DECAY_INTERVAL = 1000  # bump() calls between freq_decay applications
    # P7.5: dedicated (slower) decay for the fixed+marginal transfer-cost
    # regression -- ~20 effective samples of memory vs `_EMA_ALPHA`'s ~3.3,
    # since a 2-parameter fit needs more history to be statistically stable
    # than a plain running average does. See `_update_transfer_regression`.
    _XFER_REGRESSION_ALPHA = 0.05
    # Minimum effective sample weight and minimum coefficient of variation
    # (std/mean) of `n` required before trusting the fit -- rejects windows
    # that are merely non-degenerate (`denom` technically nonzero) but too
    # narrow a spread of batch sizes to pin down a slope reliably.
    _XFER_MIN_EFFECTIVE_SAMPLES = 5.0
    _XFER_MIN_CV = 0.15

    def __init__(
        self,
        param_names: list[str],
        pool_experts: int,
        global_num_experts: int,
        device: torch.device,
        eviction: EvictionPolicy,
        per_expert_bytes: int,
        freq_decay: float = 1.0,
        eviction_prefill: EvictionPolicy | None = None,
        eviction_by_btype: dict[str, EvictionPolicy] | None = None,
    ):
        self.param_names = param_names
        self.pool_experts = pool_experts
        self.global_num_experts = global_num_experts
        self.device = device
        self.eviction = eviction
        # P7.8: optional separate eviction policy for `bucket == "prefill"`
        # steps; `None` (default) reuses `eviction` for both buckets, so
        # existing configs/behavior are unchanged unless explicitly opted in.
        # See `_eviction_for`.
        self.eviction_prefill = eviction_prefill
        # Stage 4 (agents_isolation/PLAN_STUDY2_BTYPE.md): {btype: policy},
        # e.g. {"mixed": LFUEviction(), "decode_only": LRUEviction()} --
        # checked FIRST in `_eviction_for`, ahead of the bucket-based
        # `eviction`/`eviction_prefill` split, which remains the fallback
        # for any btype not named here (including "prefill_only"/
        # "unclassified"). Empty dict (default) reproduces every existing
        # behavior exactly -- `_eviction_for` degenerates back to its
        # original 2-way bucket check.
        self.eviction_by_btype = eviction_by_btype or {}
        # BeladyEviction resolves key_id = layer_idx * num_experts + gid the
        # same way build_oracle_table.py did, but is constructed earlier (in
        # ExpertCacheOffloader.__init__) before num_experts is known -- bind
        # it here instead, the first point global_num_experts exists. Generic
        # over `hasattr` (not `isinstance(ev, BeladyEviction)`) so a custom
        # stateful policy needing the same binding (segment-quota policies
        # like ARC/2Q/SLRU/LIRS/W-TinyLFU, see `custom_eviction_policies.py`)
        # gets it too, with zero engine edits -- same pattern
        # `replay_sim.ReplayCache.__init__` already uses.
        all_policies = (eviction, eviction_prefill, *self.eviction_by_btype.values())
        for ev in all_policies:
            if hasattr(ev, "bind_num_experts"):
                ev.bind_num_experts(global_num_experts)
            if hasattr(ev, "bind_capacity"):
                ev.bind_capacity(pool_experts)
        # Computed ONCE here, not per-call in `bump()`/`load()` (both hot
        # path, called every layer-step) -- checking whether a policy
        # actually OVERRIDES a hook (not just `isinstance
        # VectorizedEvictionPolicy`, which the 4 built-ins also are) means
        # LRU/LFU/MRU/Bélády correctly produce an empty list here, so their
        # hot-path cost is unchanged from before these hooks existed: an
        # `if self._stateful_policies:` check against an empty list, not a
        # per-step isinstance scan plus building unused key_id/hit_mask
        # arrays for hooks that would only no-op anyway.
        self._stateful_policies: list[VectorizedEvictionPolicy] = [
            ev
            for ev in all_policies
            if isinstance(ev, VectorizedEvictionPolicy)
            and (
                type(ev).on_reference is not VectorizedEvictionPolicy.on_reference
                or type(ev).on_admit is not VectorizedEvictionPolicy.on_admit
                or type(ev).on_evict is not VectorizedEvictionPolicy.on_evict
            )
        ]
        # Round 4: same generic hasattr/override-style filtering, precomputed
        # once, for the live Fate-probe prediction hook -- see
        # `_LiveFateSignal` and `on_live_prediction`. Empty unless a policy
        # actually overrides the hook, so this costs nothing for every
        # existing policy.
        self._live_pred_policies: list[VectorizedEvictionPolicy] = [
            ev
            for ev in all_policies
            if isinstance(ev, VectorizedEvictionPolicy)
            and type(ev).on_live_prediction is not VectorizedEvictionPolicy.on_live_prediction
        ]
        # agents_horizon_opt_MTP: `on_step(layer_idx, tick)` for policies
        # that only need the clock (horizon-OPT's next-tick advance), without
        # `on_reference`'s per-step key arrays. Empty for every other policy.
        self._step_policies = [ev for ev in all_policies if hasattr(ev, "on_step")]
        self.per_expert_bytes = per_expert_bytes
        self.freq_decay = freq_decay
        self._cuda = device.type == "cuda"

        # Per-layer CPU-pinned expert storage: layer_name -> {param -> (E, *shape)}.
        self.layer_cpu: dict[str, dict[str, torch.Tensor]] = {}
        # Per-layer routed_experts module (for publishing the expert map).
        self.layer_module: dict[str, nn.Module] = {}
        # The shared GPU pool, one tensor per param, allocated in build_pool.
        # `publish()` (P7.4 structural) points `param.data` at this tensor
        # directly and resolves `_expert_map` to pool slots -- no separate
        # per-wave compute buffer or gather.
        self.pool: dict[str, torch.Tensor] = {}
        # P7.12: one persistent `_expert_map` buffer per layer, allocated
        # once in `build_pool` and registered once; `publish()` refills it
        # in place (`fill_(-1)` + scatter) instead of allocating a fresh
        # tensor and re-registering a buffer every call. Safe because every
        # write and every kernel read of a given layer's map is issued on the
        # same (main) CUDA stream in program order -- the same invariant that
        # already lets `publish()` skip the P7.4 gather -- so a refill can
        # never race a still-in-flight read of the map it's replacing. Not
        # proven safe under a LoRA aux-stream schedule (`apply_w13_lora` also
        # reads `expert_map`, potentially on a separate stream joined back to
        # main later than this refill); this offloader isn't exercised with
        # LoRA today, but that combination should be re-verified before
        # relying on it in production.
        self._expert_map_buf: dict[str, torch.Tensor] = {}
        # layer_name -> ordinal, for the eviction distance term (`_staleness_arr`).
        self._layer_idx_of: dict[str, int] = {}

        self.slot_to_key: list[Key | None] = [None] * pool_experts
        self.key_to_slot: dict[Key, int] = {}
        # Incrementally maintained partition of slot indices (P7.7): avoids an
        # O(pool_experts) Python scan of `slot_to_key` on every `_free_slots()`/
        # `_pick_victims()` call. Updated at the two places occupancy actually
        # changes: `_copy_into` (occupy) and `load()`'s eviction loop (free).
        self._free_slots_set: set[int] = set(range(pool_experts))
        self._occupied_slots: set[int] = set()
        # Global (all-layer, hit+miss) usage stats feeding eviction ranking --
        # NOT residency-scoped, and never reset/deleted on eviction, so LFU/LRU
        # answer "globally hot/recent" even for currently-non-resident experts.
        # Round 4b: slot-indexed mirrors of the per-key ranking inputs, so
        # `_pick_victims_fast` gathers each `VictimFeatures` field with one
        # vectorized fancy-index instead of a Python generator doing a dict
        # lookup per candidate. `freq`/`last_used` keep exact dict semantics
        # via `_SlotMirrorMap` (see its docstring); `_slot_layer_idx` and
        # `_slot_load_tick` are pure slot-keyed state maintained in
        # `_copy_into`. All are sized to the pool and indexed by slot, so an
        # evicted slot's stale entry is unreachable (it is not in
        # `_occupied_slots`) and is overwritten on the next `_copy_into`.
        self._slot_freq = np.zeros(pool_experts, dtype=np.float64)
        self._slot_last_used = np.zeros(pool_experts, dtype=np.float64)
        self._slot_layer_idx = np.zeros(pool_experts, dtype=np.int64)
        self._slot_load_tick = np.zeros(pool_experts, dtype=np.float64)
        self._slot_key_id = np.zeros(pool_experts, dtype=np.int64)
        # Round 4d: bool mirrors of `_occupied_slots` and `_step_pinned`, so
        # `_pick_victims_fast` derives its candidate slot array with one
        # `np.flatnonzero` instead of a Python loop over the occupied set plus
        # an `np.fromiter`. Both are maintained O(1) at the same sites that
        # mutate the canonical structures; `_assert_masks_consistent()` (used
        # by the tests) checks they never drift.
        self._occ_mask = np.zeros(pool_experts, dtype=bool)
        self._pinned_mask = np.zeros(pool_experts, dtype=bool)
        self._pinned_slots: list[int] = []  # what to clear in `_pinned_mask`
        # Round 7 (P12d): scratch for the horizon tier split. Always all-False
        # between calls -- `_pick_victims_fast` sets only the resident horizon
        # slots and clears exactly those before returning.
        self._horizon_mask = np.zeros(pool_experts, dtype=bool)
        # P12g: how often the horizon tier changed the eviction choice.
        self.horizon_saves = 0
        self.horizon_save_calls = 0
        # agents_horizon_opt_MTP: cheap always-on counters for the basic stats
        # JSON; `evictions_of_forecast` = prefill-policy victims the decode
        # policy's in-force forecast still predicted (PLAN D5).
        self.evictions_by_bucket: dict[str, int] = defaultdict(int)
        self.evictions_of_forecast = 0
        # MI-fc Gate 5b (`VLLM_EC_MI_FC_CHECK=1`, debug): every decode eviction
        # must take the lowest Algorithm 1 scores (ties: least recently used).
        self.alg1_check = os.environ.get("VLLM_EC_MI_FC_CHECK", "0") == "1"
        self.alg1_check_stats: dict[str, int] = defaultdict(int)
        self.freq: MutableMapping = _SlotMirrorMap(self, self._slot_freq)
        self.last_used: MutableMapping = _SlotMirrorMap(self, self._slot_last_used)
        self._tick = 0  # monotonic, bumped once per `bump()` call; "now" for LRU/MRU
        # 7G: forecast-prefetched keys not hit yet; evicting one counts wasted
        self.fc_prefetch_unused: set[Key] = set()
        self.fc_prefetch_wasted = 0
        self.fc_prefetch_copy_ms = 0.0
        # 7G: the next lean `load()` brackets its copies with timing events
        # (appended as (n_experts, start, end)) for the live ms/expert
        self.copy_sample_next = False
        self.copy_samples: list = []
        self._max_freq = 0.0  # running max, for normalizing freq into [0, 1]
        self._step_pinned: set[Key] = set()  # current step's working set --
        # the ONLY eviction restriction; no separate "always-on" protection tier.

        # Phase 8 (stats-only): per-slot provenance for hit attribution and
        # prefetch usefulness, and per-key bookkeeping for the 3C miss split
        # and thrash detection. None of this feeds any eviction/prefetch
        # decision -- see ``_BTypeCacheStats``.
        self.slot_source: dict[int, str] = {}  # slot -> "demand"|"prefetch"|"warm"
        self.slot_episode_hit: dict[int, bool] = {}  # hit at least once this residency
        self.slot_load_tick: dict[int, int] = {}
        self.slot_first_hit_tick: dict[int, int | None] = {}
        self._ever_loaded: set[Key] = set()  # for compulsory-vs-capacity miss split
        # last eviction tick per key, for `refetch_within_pass` thrash detection
        self._evicted_tick: dict[Key, int] = {}
        self.btype_cache_stats: dict[str, _BTypeCacheStats] = defaultdict(
            _BTypeCacheStats
        )

        self._copy_stream: torch.cuda.Stream | None = None
        # P7.12: lazily-created, reused across every `load()` call -- see
        # the reuse-safety comment at its use site in `load()`.
        self._fork_event: torch.cuda.Event | None = None

        # Real (live-measured) transfer-time tracking, replacing reliance on
        # the once-at-startup PCIe calibration (`_t_per_expert_ms`) -- see
        # `ExpertCacheOffloader._calibrate_pcie` and `_effective_t_per_expert_ms`.
        # A FIFO, drained opportunistically (never discarded -- CUDA events on
        # the same stream complete in program order, so checking only the
        # oldest entry is sufficient and correct).
        self._transfer_timing_pending: deque[
            tuple[int, torch.cuda.Event, torch.cuda.Event]
        ] = deque()
        # Lifetime sum/count (diagnostic only: an all-time average for
        # get_stats()/logging). `real_ms_per_expert_ema` is the value actually
        # fed back into `_transfer_budget` -- an EMA (not a lifetime average)
        # so it can track drift over a long-running server, matching the
        # design already used for the compute-time estimate.
        self.real_transfer_ms_sum = 0.0
        self.real_transfer_expert_count = 0
        self.real_ms_per_expert_ema: float | None = None

        # P7.5: exponentially-weighted least-squares fit of
        # `elapsed = fixed + marginal * n`, updated alongside
        # `real_ms_per_expert_ema` in `drain_transfer_timing`. Plain
        # `elapsed / n` (what `real_ms_per_expert_ema` computes) folds fixed
        # per-batch launch/sync overhead into what's treated as a purely
        # marginal per-expert cost -- measured systematically too high on the
        # small (~2-4 expert) batches this cache usually transfers, which
        # under-sizes `_transfer_budget` and keeps batches small: a
        # self-reinforcing pessimism loop. `_transfer_marginal_ms_ema` (the
        # fitted slope) is what `_effective_t_per_expert_ms` should use
        # instead once the fit has enough samples to be well-conditioned;
        # `_transfer_fixed_ms_ema` (the intercept) is diagnostic-only.
        #
        # P7.5 fix: the first shipped version decayed these sums at the same
        # rate as this class's other EMAs (`_EMA_ALPHA=0.3` -> ~3.3 effective
        # samples of memory), which is far too short a window for a 2-parameter
        # fit -- measured in production oscillating >2x between consecutive
        # log samples of the SAME run (e.g. 0.44/0.62/0.83/0.35 ms/expert on
        # one ShareGPT batch=2 run) while the plain average stayed flat, and
        # the only existing guard (`abs(denom) < 1e-6`) only rejects an
        # EXACTLY-degenerate window, not a merely noisy/ill-conditioned one.
        # Fixed two ways: (1) a slower, dedicated decay
        # (`_XFER_REGRESSION_ALPHA`, ~20 effective samples) so the fit
        # averages over enough transfers to be stable, and (2) an explicit
        # relative-variance gate on `n` (see `_update_transfer_regression`)
        # so a window where recent batch sizes happen to be nearly identical
        # -- technically non-degenerate but still a poor basis for a 2-param
        # fit -- is rejected rather than trusted.
        self._xfer_ew_n = 0.0
        self._xfer_ew_e = 0.0
        self._xfer_ew_n2 = 0.0
        self._xfer_ew_ne = 0.0
        self._xfer_ew_w = 0.0
        self._transfer_marginal_ms_ema: float | None = None
        self._transfer_fixed_ms_ema: float | None = None

        # agents_horizon_opt_MTP Phase 6, set by the offloader (`set_lean`,
        # `enable_static_map`); all False = the original path.
        self._lean_timing = False  # B1: untimed, reused load-completion event
        self._lean_stats = False  # B1: no stats-only provenance bookkeeping
        self._lean_freq = False  # B1: no freq/_max_freq upkeep (no reader)
        self._load_done_ev: torch.cuda.Event | None = None
        self._static_map = False  # B3: pinned staging + one async map upload
        self._map_stage: list[tuple[torch.Tensor, np.ndarray, torch.cuda.Event]] = []
        self._map_stage_i = 0
        self._bound_layers: set[str] = set()
        self._foreach_copy = False  # B6: one `_foreach_copy_` per load
        self._dst_views: list[tuple[torch.Tensor, ...]] = []
        self._src_views: dict[Key, tuple[torch.Tensor, ...]] = {}
        # 7H: prefetch batches as one cudaMemcpyBatchAsync (VLLM_EC_FC_BATCH_COPY)
        self._batch_copy: tuple | None = None  # (runtime module, attrs)
        self._dst_ptrs: list[tuple[int, ...]] = []
        self._src_ptrs: dict[Key, tuple[int, ...]] = {}
        self._copy_nbytes: tuple[int, ...] = ()
        # 7H N1: native decode layer-step core (`enable_native`); a Python-path
        # admission marks its key -> slot table stale
        self._native = None
        self._native_dirty = True

    def enable_native(self) -> None:
        """7H N1 (`VLLM_EC_NATIVE`): decode layer-steps run in `ec_core.cpp`
        (same decisions up to eviction-score ties, written through to this
        object's containers). Needs the lean, static-map CUDA configuration."""
        from vllm.model_executor.offloader import ec_native

        ev = self.eviction
        fm = type(ev) is FineMoEEviction
        # FineMoE reads freq, so it is kept (`_lean_freq` off); lifetime counts (C1)
        lean_freq = self._lean_freq or (fm and self.freq_decay == 1.0)
        if not (self._cuda and self._lean_stats and lean_freq and self._static_map
                and not self._stateful_policies):
            raise ValueError("VLLM_EC_NATIVE needs lean stats/freq, a static map and CUDA")
        # decode victims: LRU (last_used / tick orders as last_used) or
        # horizon-OPT (fmax(q1, last_used)); the prefill policy stays in Python
        # MoE-Infinity Phase 9: MI-L (Algorithm 1 + layer proximity) victims
        if not ((type(ev) is LRUEviction and ev.distance_weight == 0.0)
                or (type(ev) is HorizonOPTEviction and not ev.tiebreak_key_id)
                or type(ev) is MoEInfinityPEAMEviction
                or type(ev) is MoEInfinityEviction or fm):
            raise ValueError(f"VLLM_EC_NATIVE: unsupported decode policy {ev!r}")
        if self.eviction_by_btype or isinstance(self.eviction_prefill, HorizonOPTEviction):
            raise ValueError("VLLM_EC_NATIVE: per-btype or horizon-OPT prefill policy")
        names = sorted(self._layer_idx_of, key=self._layer_idx_of.__getitem__)
        if [self._layer_idx_of[n] for n in names] != list(range(len(names))):
            raise ValueError("VLLM_EC_NATIVE needs layer indices 0..L-1")
        E, P = self.global_num_experts, self.pool_experts
        core = ec_native.load().Core(self, len(names), E, P,
                                     [(n, g) for n in names for g in range(E)])
        row = []
        for n in self.param_names:
            pool = self.pool[n]
            nbytes = pool[0].numel() * pool.element_size()
            if not pool.is_contiguous():
                raise ValueError(f"pool {n} not contiguous")
            for layer in names:
                cpu = self.layer_cpu[layer][n]
                if not cpu.is_contiguous() or cpu[0].numel() * cpu.element_size() != nbytes:
                    raise ValueError(f"{layer}.{n}: CPU experts not contiguous rows")
            row.append(nbytes)
        assert self._copy_stream is not None
        core.bind_copies(
            [self.pool[n].data_ptr() for n in self.param_names], row,
            [[self.layer_cpu[layer][n].data_ptr() for n in self.param_names]
             for layer in names],
            row, row, self._copy_stream.cuda_stream,
        )
        for _, _, stage_ev in self._map_stage:
            stage_ev.record()  # torch creates the CUDA event at its first record
        core.bind_map([self._expert_map_buf[n].data_ptr() for n in names],
                      [t.data_ptr() for t, _, _ in self._map_stage],
                      [e.cuda_event for _, _, e in self._map_stage])
        self._native = core
        self._native_dirty = False
        if type(ev) is HorizonOPTEviction:
            ev.attach_native(core)
        elif type(ev) is MoEInfinityPEAMEviction:
            ev.attach_mil_native(core)
        elif type(ev) is MoEInfinityEviction:
            core.enable_ptab()
        elif fm:
            # p * freq victims with ties by key id (finemoe PLAN D27), so the
            # Python path (prompt steps) decides by the same order
            ev.tiebreak_key_id = True
            core.set_finemoe(ev.p)

    def enable_batch_copy(self) -> None:
        """7H: submit prefetch copies with one `cudaMemcpyBatchAsync` per
        batch (CUDA >= 12.8; same pairs, stream order and bytes as the
        `_foreach_copy_` path, ~7x less host time). Raises if unsupported."""
        from cuda.bindings import runtime as rt

        attr = rt.cudaMemcpyAttributes()
        attr.srcAccessOrder = rt.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
        attr.flags = rt.cudaMemcpyFlags.cudaMemcpyFlagPreferOverlapWithCompute
        self._batch_copy = (rt, attr)
        self._dst_ptrs = [
            tuple(self.pool[n][slot].data_ptr() for n in self.param_names)
            for slot in range(self.pool_experts)
        ]
        self._copy_nbytes = tuple(
            self.pool[n][0].numel() * self.pool[n].element_size() for n in self.param_names
        )

    def _batch_copy_submit(self, keys: list[Key], slots: list[int], stream) -> None:
        rt, attr = self._batch_copy  # type: ignore[misc]
        dsts: list[int] = []
        srcs: list[int] = []
        for key, slot in zip(keys, slots):
            src = self._src_ptrs.get(key)
            if src is None:
                layer, gid = key
                src = self._src_ptrs[key] = tuple(
                    self.layer_cpu[layer][n][gid].data_ptr() for n in self.param_names
                )
            dsts.extend(self._dst_ptrs[slot])
            srcs.extend(src)
        sizes = list(self._copy_nbytes) * len(keys)
        out = rt.cudaMemcpyBatchAsync(dsts, srcs, sizes, len(sizes), [attr], [0], 1,
                                      stream.cuda_stream)
        err = out[0] if isinstance(out, tuple) else out
        if err != rt.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaMemcpyBatchAsync failed: {out}")

    def enable_foreach_copy(self, on: bool) -> None:
        """Phase 6 B6: submit a load's expert copies with one
        `torch._foreach_copy_` over cached pool-slot / pinned-source views
        (same pairs, order, stream and bytes; no per-copy Python)."""
        self._foreach_copy = on and self._cuda
        if self._foreach_copy and not self._dst_views:
            self._dst_views = [
                tuple(self.pool[n][slot] for n in self.param_names)
                for slot in range(self.pool_experts)
            ]

    def set_lean(self, on: bool) -> None:
        """Phase 6 B1. Only for configurations with no timing, prefetch or
        detailed-stats consumer (the offloader decides). `freq` is skipped
        only when no policy can read it."""
        self._lean_timing = self._lean_stats = on
        policies = [
            ev for ev in (self.eviction, self.eviction_prefill,
                          *self.eviction_by_btype.values()) if ev is not None
        ]
        self._lean_freq = (
            on
            and self.freq_decay == 1.0
            and not self._stateful_policies
            and all(
                isinstance(ev, VectorizedEvictionPolicy) and "freq" not in ev.features
                for ev in policies
            )
        )

    def enable_static_map(self, on: bool, ring: int = 4) -> None:
        """Phase 6 B3: `publish` fills a pinned host map and uploads it with
        one async copy into the layer's persistent `_expert_map` (no fill/
        scatter kernels, no pageable H2D + sync). A small ring of staging
        buffers, each reused only after its previous upload completed."""
        self._static_map = on and self._cuda
        if self._static_map and not self._map_stage:
            for _ in range(ring):
                t = torch.empty(self.global_num_experts, dtype=torch.int32,
                                pin_memory=True)
                self._map_stage.append((t, t.numpy(), torch.cuda.Event()))

    # -- setup -------------------------------------------------------------
    def register_layer(
        self,
        layer_name: str,
        module: nn.Module,
        cpu_storages: dict[str, torch.Tensor],
        layer_idx: int,
    ) -> None:
        self.layer_cpu[layer_name] = cpu_storages
        self.layer_module[layer_name] = module
        self._layer_idx_of[layer_name] = layer_idx

    def build_pool(self) -> None:
        """Allocate the shared pool (scattered cache residency), one tensor
        per param. `publish()` (P7.4 structural) points every layer's
        `param.data` at this same pool tensor directly -- no per-wave gather
        or separate compute buffer; only the wave's `_expert_map` (global id
        -> pool slot, or -1) changes. Each layer's `_expert_map` buffer (P7.12)
        is also allocated and registered once here; `publish()` refills it in
        place rather than allocating a fresh tensor per call."""
        example = next(iter(self.layer_cpu.values()))
        for name in self.param_names:
            shape = tuple(example[name].shape[1:])
            self.pool[name] = torch.empty(
                (self.pool_experts,) + shape,
                dtype=example[name].dtype,
                device=self.device,
            )
        if self._cuda:
            self._copy_stream = torch.cuda.Stream(device=self.device)
        for ev in (self.eviction, self.eviction_prefill, *self.eviction_by_btype.values()):
            if hasattr(ev, "bind_num_layers"):
                ev.bind_num_layers(len(self._layer_idx_of))
        for layer_name, module in self.layer_module.items():
            # Leave params pointing at a valid (empty) GPU view and no
            # resident experts until the first `publish()` call for that
            # layer.
            for name in self.param_names:
                getattr(module, name).data = self.pool[name][:0]
            module.local_num_experts = 0
            expert_map = torch.full(
                (self.global_num_experts,), -1, dtype=torch.int32, device=self.device
            )
            self._expert_map_buf[layer_name] = expert_map
            module.register_buffer("_expert_map", expert_map)

    # -- residency ---------------------------------------------------------
    def is_resident(self, layer: str, gid: int) -> bool:
        return (layer, gid) in self.key_to_slot

    def bump(self, layer: str, gids: list[int]) -> None:
        self._tick += 1
        for ev in self._step_policies:
            ev.on_step(self._layer_idx_of[layer], self._tick)
        if self.freq_decay != 1.0 and self._tick % self._DECAY_INTERVAL == 0:
            for k in self.freq:
                self.freq[k] *= self.freq_decay
            self._max_freq *= self.freq_decay
        stateful = self._stateful_policies
        if stateful:
            layer_idx = self._layer_idx_of[layer]
            key_ids = np.fromiter(
                (layer_idx * self.global_num_experts + g for g in gids),
                np.int64,
                len(gids),
            )
            hit_mask = np.fromiter(
                ((layer, g) in self.key_to_slot for g in gids), bool, len(gids)
            )
            ctx = EvictionContext(
                cur_layer_idx=layer_idx,
                num_layers=max(1, len(self._layer_idx_of)),
                tick=max(1, self._tick),
                max_freq=max(1, self._max_freq),
            )
            for ev in stateful:
                ev.on_reference(key_ids, hit_mask, ctx)
        if self._lean_freq:
            last_used, tick = self.last_used, self._tick
            for g in gids:
                last_used[(layer, g)] = tick
        else:
            for g in gids:
                key = (layer, g)
                freq = self.freq.get(key, 0) + 1
                self.freq[key] = freq
                self.last_used[key] = self._tick
                if freq > self._max_freq:
                    self._max_freq = freq
        self._advance_oracle(layer, gids)

    def _advance_oracle(self, layer: str, gids: list[int]) -> None:
        """No-op unless `eviction`/`eviction_prefill` is `BeladyEviction` --
        called unconditionally every layer-step (unlike `rank()`, which only
        runs on an actual eviction) so the oracle's next-use pointers stay
        current regardless of whether this step evicts anything."""
        for ev in (self.eviction, self.eviction_prefill):
            if isinstance(ev, BeladyEviction):
                layer_idx = self._layer_idx_of[layer]
                key_ids = [layer_idx * ev._num_experts + g for g in gids]
                ev._table.advance(self._tick, key_ids)

    def _rebuild_slot_arrays(self) -> None:
        """Resync every slot-indexed mirror from the canonical dicts.

        Round 4b. Not needed on any engine path -- ``_copy_into`` is the only
        way a slot becomes occupied in real use, and it seeds the mirrors
        itself. Provided for test/bench fixtures that populate
        ``slot_to_key``/``key_to_slot``/``_occupied_slots`` by hand and would
        otherwise leave the mirrors zeroed."""
        # Round 4d: the occupancy/pinned bool mirrors are rebuilt wholesale
        # here for the same reason -- a fixture that filled `_occupied_slots`
        # directly never went through `_copy_into`.
        self._occ_mask[:] = False
        self._occ_mask[list(self._occupied_slots)] = True
        self._clear_pinned_mask()
        # `_horizon_mask` is scratch, not a mirror: its canonical state is
        # "all False". Reset defensively so a fixture that poked at it, or a
        # `_pick_victims_fast` that raised mid-call, cannot leak bits.
        self._horizon_mask[:] = False
        for k in self._step_pinned:
            slot = self.key_to_slot.get(k)
            if slot is not None:
                self._pinned_mask[slot] = True
                self._pinned_slots.append(slot)
        for slot in self._occupied_slots:
            key = self.slot_to_key[slot]
            if key is None:
                continue
            self._slot_freq[slot] = self.freq.get(key, 0)
            self._slot_last_used[slot] = self.last_used.get(key, 0)
            layer_ord = self._layer_idx_of.get(key[0], 0)
            self._slot_layer_idx[slot] = layer_ord
            self._slot_load_tick[slot] = self.slot_load_tick.get(slot, 0)
            self._slot_key_id[slot] = layer_ord * self.global_num_experts + key[1]

    def pin_step(self, keys: set[Key]) -> None:
        self._step_pinned = keys
        self._clear_pinned_mask()
        k2s = self.key_to_slot
        for k in keys:
            slot = k2s.get(k)
            if slot is not None:
                self._pinned_mask[slot] = True
                self._pinned_slots.append(slot)

    def unpin_step(self) -> None:
        self._step_pinned = set()
        self._clear_pinned_mask()

    def _clear_pinned_mask(self) -> None:
        """Reset only the slots actually set (the current step's working set,
        ~25 entries) rather than the whole pool-sized mask."""
        if self._pinned_slots:
            self._pinned_mask[self._pinned_slots] = False
            self._pinned_slots.clear()

    def _assert_masks_consistent(self) -> None:
        """Round 4d test hook: the bool mirrors must agree exactly with the
        canonical `set`s they shadow. Not called on any engine path."""
        occ = np.flatnonzero(self._occ_mask).tolist()
        assert occ == sorted(self._occupied_slots), (
            f"_occ_mask drifted: mask={occ} set={sorted(self._occupied_slots)}"
        )
        pin = set(np.flatnonzero(self._pinned_mask).tolist())
        expect = {
            s for k in self._step_pinned if (s := self.key_to_slot.get(k)) is not None
        }
        assert pin == expect, f"_pinned_mask drifted: mask={pin} expected={expect}"

    def _evictable_keys(self) -> list[Key]:
        return [
            self.slot_to_key[s]  # type: ignore[misc]
            for s in self._occupied_slots
            if self.slot_to_key[s] not in self._step_pinned
        ]

    def _eviction_for(self, bucket: str, btype: str = "unclassified") -> EvictionPolicy:
        """Resolve the `EvictionPolicy` for this step: `eviction_by_btype[btype]`
        (Stage 4, agents_isolation/PLAN_STUDY2_BTYPE.md) FIRST if configured
        and present, else the existing P7.8 bucket-based split
        (`eviction_prefill` when set and `bucket == "prefill"`, else the
        default `eviction`). `eviction_by_btype` empty (the default) makes
        this identical to the pre-Stage-4 behavior -- the btype check is
        always a no-op dict lookup on an empty dict."""
        by_btype = self.eviction_by_btype.get(btype)
        if by_btype is not None:
            return by_btype
        if bucket == "prefill" and self.eviction_prefill is not None:
            return self.eviction_prefill
        return self.eviction

    def _pick_victims(
        self,
        count: int,
        horizon: set[Key],
        cur_layer_idx: int,
        bucket: str = "decode",
        btype: str = "unclassified",
    ) -> list[Key]:
        """Return up to ``count`` resident keys to evict, most-evictable first."""
        if count <= 0:
            return []
        ctx = EvictionContext(
            cur_layer_idx=cur_layer_idx,
            num_layers=max(1, len(self._layer_idx_of)),
            tick=max(1, self._tick),
            max_freq=max(1, self._max_freq),
        )
        ev = self._eviction_for(bucket, btype)
        victims = self._pick_victims_fast(count, horizon, ctx, ev)
        if victims is None:
            victims = self._pick_victims_slow(count, horizon, ctx, ev)
        self.evictions_by_bucket[bucket] += len(victims)
        if self.alg1_check and isinstance(ev, MoEInfinityForecastEviction):
            self._alg1_selfcheck(victims, ev, bool(horizon), cur_layer_idx)
        fc = self.eviction
        if bucket == "prefill" and ev is not fc and getattr(fc, "has_block", False):
            # PLAN D5: prefill steps never read the forecast; count what it costs.
            ids = np.fromiter(
                (self._layer_idx_of[k[0]] * self.global_num_experts + k[1]
                 for k in victims),
                np.int64,
                len(victims),
            )
            self.evictions_of_forecast += int(
                (fc.next_tick(ids, self._tick) != _FC_NEVER).sum()  # type: ignore[attr-defined]
            )
        return victims

    def _alg1_selfcheck(
        self, victims: list[Key], ev: "MoEInfinityForecastEviction", has_horizon: bool,
        cur_layer: int = 0,
    ) -> None:
        st = self.alg1_check_stats
        if has_horizon:
            st["skipped_horizon"] += 1
            return
        sl = np.flatnonzero(self._occ_mask & ~self._pinned_mask)
        kid = self._slot_key_id[sl]
        ref = ev.reference_score(kid, cur_layer)
        lu = self._slot_last_used[sl]
        o = np.lexsort((lu, ref))[: len(victims)]
        want = sorted(kid[o].tolist())
        E = self.global_num_experts
        got = sorted(self._layer_idx_of[k[0]] * E + k[1] for k in victims)
        st["calls"] += 1
        st["victims"] += len(victims)
        if want != got:
            # equal (score, last use) multisets: another pick among exact double
            # ties, which Algorithm 1 + LRU ties leaves open
            pos = {k: i for i, k in enumerate(kid.tolist())}
            gi = np.array([pos[k] for k in got], np.int64)
            if sorted(zip(ref[o].tolist(), lu[o].tolist())) == sorted(
                    zip(ref[gi].tolist(), lu[gi].tolist())):
                st["tie_only"] += 1
                return
            st["fail"] += 1
            if st["fail"] <= 5:
                logger.warning("MI-fc self-check: victims %s, Algorithm 1 wants %s", got, want)

    def _pick_victims_slow(
        self,
        count: int,
        horizon: set[Key],
        ctx: "EvictionContext",
        ev: EvictionPolicy,
    ) -> list[Key]:
        """Reference path: per-candidate `EvictionPolicy.rank()` via
        `heapq.nsmallest`. Kept as the ground truth for any `EvictionPolicy`
        the vectorized fast path below doesn't recognize -- i.e. any
        `EvictionPolicy` that isn't a `VectorizedEvictionPolicy`."""
        evictable = self._evictable_keys()
        return heapq.nsmallest(
            count,
            evictable,
            key=lambda k: ev.rank(
                k,
                self.freq.get(k, 0),
                self.last_used.get(k, 0),
                k in horizon,
                self._layer_idx_of[k[0]],
                ctx,
                self.slot_load_tick.get(self.key_to_slot[k], 0),
            ),
        )

    def _pick_victims_fast(
        self,
        count: int,
        horizon: set[Key],
        ctx: "EvictionContext",
        ev: EvictionPolicy,
    ) -> list[Key] | None:
        """Vectorized victim selection (P7.7): a single gather into numpy
        arrays followed by `ev.score()` (vectorized arithmetic) and
        `np.argpartition`, replacing a per-candidate Python `rank()` virtual
        dispatch (plus `heapq.nsmallest` bookkeeping).

        Generic over any `VectorizedEvictionPolicy` (built-in or custom) --
        dispatch is a single `isinstance` check, not a per-policy branch, so
        a new policy gets this path for free by subclassing it (see
        `VectorizedEvictionPolicy`). Returns `None` (caller falls back to
        `_pick_victims_slow`) for any other `EvictionPolicy`.

        Only the `VictimFeatures` fields `ev.features` declares are
        gathered -- e.g. `BeladyEviction` needs none of `freq`/`last_used`/
        `episode_start`, so those gathers are skipped entirely for it.
        `freq`/`last_used`/`episode_start` are read fresh from the canonical
        dicts every call rather than cached per-slot: either dict can be
        mutated directly (not only via `bump()` -- e.g. tests do this
        deliberately), so caching would risk silently ranking on stale
        values. The gather loop itself (O(occupied slots)) is unavoidable
        for that reason, but it replaces the far more expensive part: a
        virtual `rank()` call plus tuple construction per candidate.
        """
        if not isinstance(ev, VectorizedEvictionPolicy):
            return None

        # Round 4d: the candidate slot array comes straight off the bool
        # mirrors -- `occupied AND NOT pinned` -- so this is two vectorized
        # passes over a pool-sized bool array instead of a Python loop over
        # `_occupied_slots` doing a `slot_to_key` index and a tuple-hash set
        # membership test per candidate, followed by an `np.fromiter`. Those
        # two steps were 85% of this function's cost after round 4b/4c.
        if self._pinned_slots:
            sl = np.flatnonzero(self._occ_mask & ~self._pinned_mask)
        else:
            sl = np.flatnonzero(self._occ_mask)
        n = int(sl.size)
        if n == 0:
            return []
        # Round 4d: no policy reads the key TUPLES (every `score()` in this
        # study takes ids from `f.key_id` via `key_ids_or_derive`, and at most
        # `len(keys)` besides), and only the handful of PICKED indices are
        # mapped back to keys. So this is a lazy view rather than a
        # materialized list -- O(1) to build, still a real `Sequence` for any
        # policy that does index or iterate it.
        keys = _SlotKeysView(self.slot_to_key, sl)

        feats = ev.features
        f = VictimFeatures(
            freq=self._slot_freq[sl] if "freq" in feats else None,
            last_used=self._slot_last_used[sl] if "last_used" in feats else None,
            episode_start=self._slot_load_tick[sl] if "episode_start" in feats else None,
            layer_idx=self._slot_layer_idx[sl] if "layer_idx" in feats else None,
            key_id=self._slot_key_id[sl] if "key_id" in feats else None,
        )
        keep = ev.score(keys, f, ctx)

        # Round 4b: with prefetch disabled (`--expert-cache-predict-k 0`), or
        # any step whose predictor proposed nothing, `horizon` is empty and
        # every membership test is a guaranteed miss -- skip the O(n) scan and
        # the two `flatnonzero` passes entirely rather than building an
        # all-False mask. Same result, and it is the common case for every
        # decode-only configuration this study measures.
        tie = ev.tiebreak_score(keys, f, ctx)
        if not horizon:
            # Round 4d: with every index a candidate, `_smallest_indices`'
            # `keep[idx]` / `idx[...]` round trip through an explicit
            # `np.arange` is pure overhead -- select over `keep` directly.
            # Identical result: for `idx == arange(n)`, `keep[idx] is keep`
            # elementwise and `idx[x] == x`.
            if tie is not None:
                picks = self._smallest_lex(None, keep, tie, count)
            else:
                picks = self._smallest_indices(None, keep, count)
            return [keys[i] for i in picks]

        # Round 7 (P12d): INVERT the membership test. The old form ran a
        # Python generator over every candidate -- `np.fromiter((k in horizon
        # for k in keys), ...)` -- costing one `slot_to_key` index, one tuple
        # hash and one set lookup per RESIDENT expert, i.e. O(capacity) Python
        # work on every eviction. `horizon` is tiny (~24 predicted keys) while
        # candidates number in the thousands, so looking the horizon up in
        # `key_to_slot` instead is O(|horizon|) dict hits plus one vectorized
        # gather. Measured at cap3072's shape (2900 candidates, 24-key
        # horizon, 48 calls/pass): 25.0 -> 0.35 ms per pass, a 72x cut.
        #
        # This is why round 7's phase-12a isolation arm cost +34.5 ms/pass
        # while moving ZERO bytes: prefetch-off leaves `horizon` empty and
        # takes the round-4b fast path above, so this scan was the single
        # largest thing prefetch switched on.
        mask = self._horizon_mask
        touched = []
        k2s = self.key_to_slot
        for k in horizon:
            s = k2s.get(k)
            if s is not None:
                mask[s] = True
                touched.append(s)
        in_horizon_arr = mask[sl]
        for s in touched:
            mask[s] = False  # leave the scratch clean for the next call
        non_horizon_idx = np.flatnonzero(~in_horizon_arr)
        horizon_idx = np.flatnonzero(in_horizon_arr)
        if tie is not None:
            picks = self._smallest_lex(non_horizon_idx, keep, tie, count)
            if len(picks) < count:
                picks += self._smallest_lex(horizon_idx, keep, tie, count - len(picks))
        else:
            picks = self._smallest_indices(non_horizon_idx, keep, count)
            if len(picks) < count:
                picks += self._smallest_indices(horizon_idx, keep, count - len(picks))
        # Round 7 (P12g): does the tier actually CHANGE the decision?
        # `evictions_of_horizon` cannot answer that -- it counts evictions OF
        # horizon keys, which protection drives to 0 by construction whenever
        # the non-horizon tier can cover `count` (always here: 2-3 victims out
        # of ~2900 candidates). A 0 there is what a WORKING tier looks like,
        # not a dead one. The honest question is how many horizon experts
        # scored MORE evictable than the worst non-horizon key we evicted
        # instead -- those are the ones protection genuinely saved.
        if horizon_idx.size and picks:
            worst_picked = keep[picks].max()
            self.horizon_saves += int((keep[horizon_idx] < worst_picked).sum())
            self.horizon_save_calls += 1
        return [keys[i] for i in picks]

    @staticmethod
    def _smallest_indices(
        idx: np.ndarray | None, keep: np.ndarray, count: int
    ) -> list[int]:
        """Indices (into `keep`) of the `count` smallest values among `idx`,
        ascending. Uses `argpartition` (O(n)) instead of a full sort when a
        strict subset is requested.

        `idx=None` means "every index" and skips the `keep[idx]` gather and
        `idx[...]` remap that an explicit `np.arange(len(keep))` would force
        (round 4d) -- same result, two fewer O(n) passes.
        """
        if count <= 0:
            return []
        if idx is None:
            if keep.size == 0:
                return []
            if count >= keep.size:
                return np.argsort(keep, kind="stable").tolist()
            top = np.argpartition(keep, count - 1)[:count]
            return top[np.argsort(keep[top], kind="stable")].tolist()
        if idx.size == 0:
            return []
        if count >= idx.size:
            ordered = idx[np.argsort(keep[idx], kind="stable")]
        else:
            top = idx[np.argpartition(keep[idx], count - 1)[:count]]
            ordered = top[np.argsort(keep[top], kind="stable")]
        return ordered.tolist()

    @staticmethod
    def _smallest_lex(
        idx: np.ndarray | None, keep: np.ndarray, tie: np.ndarray, count: int
    ) -> list[int]:
        """`_smallest_indices` ordered by (`keep`, `tie`): exact ties in `keep`
        go to the smaller `tie` (MoE-Infinity PLAN O3). O(n): a partition finds
        the count-th smallest `keep`; only that value's ties are ranked by
        `tie`, and only the `count` picks are sorted."""
        if count <= 0:
            return []
        cand = np.arange(keep.size) if idx is None else idx
        if cand.size == 0:
            return []
        if count < cand.size:
            v = keep[cand]
            kth = np.partition(v, count - 1)[count - 1]
            below = cand[v < kth]
            eq = cand[v == kth]
            need = count - below.size
            if need < eq.size:
                eq = eq[np.argpartition(tie[eq], need - 1)[:need]]
            cand = np.concatenate([below, eq])
        return cand[np.lexsort((tie[cand], keep[cand]))].tolist()

    def _free_slots(self) -> list[int]:
        return list(self._free_slots_set)

    def load(
        self,
        keys: list[Key],
        horizon: set[Key],
        cur_layer_idx: int = 0,
        bucket: str = "decode",
        source: str = "demand",
        btype: str = "unclassified",
        spare_until: "dict[Key, int] | None" = None,
        done_event: "torch.cuda.Event | None" = None,
        fork_event: "torch.cuda.Event | None" = None,
        foreach: bool | None = None,
    ) -> "torch.cuda.Event | None":
        """Make ``keys`` resident, evicting as needed, and return a completion
        event (None on CPU / when nothing to load).

        7G prefetch: ``spare_until`` maps each key to the first predicted tick
        its victim may have (`fc_prefetch_victim_floor`): unpredicted victims
        go first, then predicted ones farthest first while they clear the
        floor of the key (in order) they make room for; ``keys`` is truncated
        at the first key without a victim, instead of raising; ``done_event`` is recorded instead of
        the shared lean event (a demand load's caller still waits on that);
        ``fork_event``, recorded by the caller earlier on the compute stream,
        orders the copies instead of a fork recorded now (a prefetch issued
        after the layer's compute launch must not wait for that compute).

        Victims are drawn only from non-current-step slots (``_step_pinned``)
        — so a load can never evict an expert the current step needs; every
        other resident expert is a fair eviction candidate. The fork-event
        discipline keeps a copy from overwriting a slot a prior wave's compute
        is still reading. ``bucket`` selects the eviction policy (P7.8; see
        ``_eviction_for``). ``source`` ("demand"|"prefetch"|"warm") and
        ``btype`` are stats-only labels (Phase 8): they feed
        ``btype_cache_stats``/``slot_source`` and never affect what gets
        loaded or evicted. ``foreach`` overrides the copy launch mode
        (`_copy_into`) for this call only.
        """
        to_load = [k for k in keys if k not in self.key_to_slot]
        if not to_load:
            return None

        free = self._free_slots()
        cstats = self.btype_cache_stats[btype]
        cstats.free_slots_at_load_sum += len(free)
        cstats.free_slots_at_load_count += 1
        need_evict = max(0, len(to_load) - len(free))
        if _NVTX:
            _nvtx_push("ec: victims")
        victims = (
            self._pick_victims(need_evict, horizon, cur_layer_idx, bucket, btype)
            if need_evict
            else []
        )
        if _NVTX:
            _nvtx_pop()
        if spare_until is not None:
            if victims:
                ids = np.fromiter(
                    (self._layer_idx_of[k[0]] * self.global_num_experts + k[1]
                     for k in victims),
                    np.int64,
                    len(victims),
                )
                nt = self.eviction.next_tick(ids, self._tick)  # type: ignore[attr-defined]
                o = np.argsort(-nt, kind="stable")  # unpredicted (_FC_NEVER) first
                keep = 0
                for j in o.tolist():
                    i = len(free) + keep
                    if i >= len(to_load) or nt[j] < spare_until[to_load[i]]:
                        break
                    keep += 1
                self.evictions_by_bucket[bucket] -= len(victims) - keep
                victims = [victims[j] for j in o[:keep].tolist()]
            to_load = to_load[: len(free) + len(victims)]
            if not to_load:
                return None
        if len(free) + len(victims) < len(to_load):
            # Should not happen: pool_experts >= global_num_experts guarantees a
            # single layer fits, and prefetch is budgeted below that. Surface it.
            raise RuntimeError(
                f"ExpertCache pool exhausted: need {len(to_load)} slots but only "
                f"{len(free) + len(victims)} available (pinned "
                f"{len(self._step_pinned)})."
            )
        if victims:
            cstats.loads_with_eviction += 1
        lean_stats = self._lean_stats
        fc_unused = self.fc_prefetch_unused
        for vkey in victims:
            vslot = self.key_to_slot.pop(vkey)
            if fc_unused and vkey in fc_unused:
                fc_unused.discard(vkey)
                self.fc_prefetch_wasted += 1
            if lean_stats:
                self.slot_to_key[vslot] = None
                self._occupied_slots.discard(vslot)
                self._occ_mask[vslot] = False
                self._free_slots_set.add(vslot)
                free.append(vslot)
                cstats.evictions += 1
                continue
            vsource = self.slot_source.pop(vslot, "demand")
            vhit = self.slot_episode_hit.pop(vslot, False)
            vload_tick = self.slot_load_tick.pop(vslot, self._tick)
            vfirst_hit = self.slot_first_hit_tick.pop(vslot, None)
            self.slot_to_key[vslot] = None
            self._occupied_slots.discard(vslot)
            self._occ_mask[vslot] = False
            self._free_slots_set.add(vslot)
            free.append(vslot)
            self._evicted_tick[vkey] = self._tick
            cstats.evictions += 1
            if vkey in horizon:
                cstats.evictions_of_horizon += 1
            if vsource == "prefetch":
                if vhit:
                    cstats.pf_used += 1
                    if vfirst_hit is not None:
                        cstats.pf_lead_ticks_sum += vfirst_hit - vload_tick
                        cstats.pf_lead_ticks_count += 1
                else:
                    cstats.pf_wasted += 1
                    cstats.evictions_of_prefetched_unused += 1

        stateful = self._stateful_policies
        if stateful and victims:
            victim_ids = np.fromiter(
                (
                    self._layer_idx_of[k[0]] * self.global_num_experts + k[1]
                    for k in victims
                ),
                np.int64,
                len(victims),
            )
            ctx = EvictionContext(
                cur_layer_idx=cur_layer_idx,
                num_layers=max(1, len(self._layer_idx_of)),
                tick=max(1, self._tick),
                max_freq=max(1, self._max_freq),
            )
            for ev in stateful:
                ev.on_evict(victim_ids, ctx)

        if self._cuda:
            # P7.12: reuse one persistent non-timing Event instead of
            # allocating a fresh one per `load()` call -- safe because it is
            # recorded and immediately consumed (via `wait_event`, which only
            # needs the event's *next* recorded point, not its prior one)
            # within this same call; nothing holds a reference to it across
            # calls the way `_transfer_timing_pending` does for the timing
            # events below.
            if fork_event is not None:
                fork = fork_event
            else:
                if self._fork_event is None:
                    self._fork_event = torch.cuda.Event()
                fork = self._fork_event
                torch.cuda.current_stream().record_event(fork)
            self._copy_stream.wait_event(fork)
            if self._lean_timing:
                # B1: consumed by the caller's `wait_event` before the next
                # `load()`, like `_fork_event`, so one untimed event suffices.
                if _NVTX:
                    _nvtx_push("ec: copy_submit")
                sample = self.copy_sample_next
                if sample:
                    # fires once the stream is free and the fork is met:
                    # end - start is these copies alone
                    self.copy_sample_next = False
                    t0 = torch.cuda.Event(enable_timing=True)
                    t0.record(self._copy_stream)
                with torch.cuda.stream(self._copy_stream):
                    self._copy_into(to_load, free, source, btype, cstats, foreach)
                if sample:
                    t1 = torch.cuda.Event(enable_timing=True)
                    t1.record(self._copy_stream)
                    self.copy_samples.append((len(to_load), t0, t1))
                if _NVTX:
                    _nvtx_pop()
                self._notify_admit(stateful, to_load, cur_layer_idx)
                if done_event is not None:
                    done_event.record(self._copy_stream)
                    return done_event
                if self._load_done_ev is None:
                    self._load_done_ev = torch.cuda.Event()
                self._load_done_ev.record(self._copy_stream)
                return self._load_done_ev
            xfer_start = torch.cuda.Event(enable_timing=True)
            xfer_start.record(self._copy_stream)
            if _NVTX:
                _nvtx_push("ec: copy_submit")
            with torch.cuda.stream(self._copy_stream):
                self._copy_into(to_load, free, source, btype, cstats, foreach)
            if _NVTX:
                _nvtx_pop()
            self._notify_admit(stateful, to_load, cur_layer_idx)
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(self._copy_stream)
            self._transfer_timing_pending.append((len(to_load), xfer_start, ev))
            return ev
        self._copy_into(to_load, free, source, btype, cstats)
        self._notify_admit(stateful, to_load, cur_layer_idx)
        return None

    def fc_prefetch_load(
        self,
        keys: list[Key],
        victim_floor: list[int],
        next_victim,
        fork_event: "torch.cuda.Event",
        done_event: "torch.cuda.Event",
    ) -> list[Key]:
        """7G, lean stats only: admit `keys` (in order) into free slots, then
        into slots `next_victim(victim_floor[i])` returns (-1 = no victim the
        rule allows: stop), with `load()`'s lean eviction bookkeeping but no
        victim scoring. Copies are ordered after `fork_event` and completed by
        `done_event`. Returns the keys admitted."""
        free = self._free_slots()
        fc_unused = self.fc_prefetch_unused
        cstats = self.btype_cache_stats["unclassified"]
        slots: list[int] = []
        for floor in victim_floor:
            if free:
                slots.append(free.pop())
                continue
            vslot = next_victim(floor)
            if vslot < 0:
                break
            vkey = self.slot_to_key[vslot]
            del self.key_to_slot[vkey]
            if vkey in fc_unused:
                fc_unused.discard(vkey)
                self.fc_prefetch_wasted += 1
            self.slot_to_key[vslot] = None
            self._occupied_slots.discard(vslot)
            self._occ_mask[vslot] = False
            self._free_slots_set.add(vslot)
            cstats.evictions += 1
            self.evictions_by_bucket["decode"] += 1
            slots.append(vslot)
        if not slots:
            return []
        loaded = keys[: len(slots)]
        t_copy = time.perf_counter()
        self._copy_stream.wait_event(fork_event)
        with torch.cuda.stream(self._copy_stream):
            # one `_foreach_copy_` launch (small batches: per-copy Python
            # dominates), or (7H) one cudaMemcpyBatchAsync
            batch = self._batch_copy is not None
            self._copy_into(loaded, slots, "prefetch", "unclassified", cstats,
                            foreach=not batch, bookkeep_only=batch)
            if batch:
                self._batch_copy_submit(loaded, slots, self._copy_stream)
        done_event.record(self._copy_stream)
        self.fc_prefetch_copy_ms += 1e3 * (time.perf_counter() - t_copy)
        return loaded

    def _notify_admit(
        self,
        stateful: list["VectorizedEvictionPolicy"],
        to_load: list[Key],
        cur_layer_idx: int,
    ) -> None:
        if not stateful or not to_load:
            return
        admit_ids = np.fromiter(
            (
                self._layer_idx_of[k[0]] * self.global_num_experts + k[1]
                for k in to_load
            ),
            np.int64,
            len(to_load),
        )
        ctx = EvictionContext(
            cur_layer_idx=cur_layer_idx,
            num_layers=max(1, len(self._layer_idx_of)),
            tick=max(1, self._tick),
            max_freq=max(1, self._max_freq),
        )
        for ev in stateful:
            ev.on_admit(admit_ids, ctx)

    def drain_transfer_timing(self) -> None:
        """Accumulate real (live-measured) H2D transfer time for completed
        loads. Updates both the lifetime `real_transfer_ms_sum`/
        `real_transfer_expert_count` (diagnostic-only, an all-time average)
        and `real_ms_per_expert_ema` (an EMA, like the compute-time estimate,
        so it tracks drift over a long-running server -- this is the value
        `_transfer_budget` actually uses). Events on the copy stream complete
        in program order, so checking only the oldest pending entry is
        sufficient -- if it isn't ready, none behind it are either. Never
        discards a sample; unready entries stay queued."""
        while self._transfer_timing_pending:
            n, start, end = self._transfer_timing_pending[0]
            if not end.query():
                break
            self._transfer_timing_pending.popleft()
            elapsed = start.elapsed_time(end)
            self.real_transfer_ms_sum += elapsed
            self.real_transfer_expert_count += n
            ms_per_expert = elapsed / max(1, n)
            prev = self.real_ms_per_expert_ema
            self.real_ms_per_expert_ema = (
                ms_per_expert
                if prev is None
                else (1 - self._EMA_ALPHA) * prev + self._EMA_ALPHA * ms_per_expert
            )
            self._update_transfer_regression(n, elapsed)

    def _update_transfer_regression(self, n: int, elapsed_ms: float) -> None:
        """Exponentially-weighted least-squares fit of
        `elapsed = fixed + marginal * n` (P7.5). See the field docstring in
        `__init__` for why this is needed, and for why the decay/gating below
        (P7.5 fix) is stricter than the first shipped version."""
        decay = 1 - self._XFER_REGRESSION_ALPHA
        self._xfer_ew_n = decay * self._xfer_ew_n + n
        self._xfer_ew_e = decay * self._xfer_ew_e + elapsed_ms
        self._xfer_ew_n2 = decay * self._xfer_ew_n2 + n * n
        self._xfer_ew_ne = decay * self._xfer_ew_ne + n * elapsed_ms
        self._xfer_ew_w = decay * self._xfer_ew_w + 1.0

        if self._xfer_ew_w < self._XFER_MIN_EFFECTIVE_SAMPLES:
            return
        mean_n = self._xfer_ew_n / self._xfer_ew_w
        if mean_n <= 0:
            return
        var_n = max(0.0, self._xfer_ew_n2 / self._xfer_ew_w - mean_n * mean_n)
        # Coefficient of variation of `n`: rejects windows where recent batch
        # sizes are too similar to pin down a 2-parameter fit reliably, even
        # though the raw `denom` below is technically nonzero.
        if var_n**0.5 / mean_n < self._XFER_MIN_CV:
            return
        denom = self._xfer_ew_w * self._xfer_ew_n2 - self._xfer_ew_n * self._xfer_ew_n
        if abs(denom) < 1e-6:
            return
        slope = (
            self._xfer_ew_w * self._xfer_ew_ne - self._xfer_ew_n * self._xfer_ew_e
        ) / denom
        intercept = (self._xfer_ew_e - slope * self._xfer_ew_n) / self._xfer_ew_w
        # Marginal cost per expert cannot be negative; a noisy/unstable fit
        # falls back to `real_ms_per_expert_ema` rather than propagate a
        # nonsensical (or negative) budget input.
        if slope > 0:
            self._transfer_marginal_ms_ema = slope
            self._transfer_fixed_ms_ema = max(0.0, intercept)

    def _copy_into(
        self,
        keys: list[Key],
        free: list[int],
        source: str = "demand",
        btype: str = "unclassified",
        cstats: "_BTypeCacheStats | None" = None,
        foreach: bool | None = None,
        bookkeep_only: bool = False,
    ) -> None:
        """Admit `keys` into `free` slots and copy them in (`bookkeep_only`:
        the caller submits the copies itself)."""
        self._native_dirty = True
        if foreach is None:
            foreach = self._foreach_copy
        elif foreach and not self._dst_views:
            self._dst_views = [
                tuple(self.pool[n][slot] for n in self.param_names)
                for slot in range(self.pool_experts)
            ]
        dsts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []
        for (layer, gid), slot in zip(keys, free):
            key = (layer, gid)
            if bookkeep_only:
                pass
            elif foreach:
                src = self._src_views.get(key)
                if src is None:
                    src = self._src_views[key] = tuple(
                        self.layer_cpu[layer][n][gid] for n in self.param_names
                    )
                dsts.extend(self._dst_views[slot])
                srcs.extend(src)
            else:
                for name in self.param_names:
                    self.pool[name][slot].copy_(
                        self.layer_cpu[layer][name][gid], non_blocking=self._cuda
                    )
            self.slot_to_key[slot] = key
            self.key_to_slot[key] = slot
            self._free_slots_set.discard(slot)
            self._occupied_slots.add(slot)
            self._occ_mask[slot] = True
            # Round 4d: a key in the CURRENT step's working set is pinned, but
            # at `pin_step()` time it had no slot yet if it was one of the
            # misses this `load()` is admitting. Marking it here is what keeps
            # a later `_pick_victims_fast` inside the SAME `load()` from
            # evicting an expert this step still needs.
            if key in self._step_pinned:
                self._pinned_mask[slot] = True
                self._pinned_slots.append(slot)
            if self._lean_stats:
                self._slot_freq[slot] = self.freq.get(key, 0)
                self._slot_last_used[slot] = self.last_used.get(key, 0)
                layer_ord = self._layer_idx_of.get(layer, 0)
                self._slot_layer_idx[slot] = layer_ord
                self._slot_load_tick[slot] = self._tick
                self._slot_key_id[slot] = layer_ord * self.global_num_experts + gid
                continue
            # Phase 8 (stats-only): record provenance for hit attribution
            # (see `load()`'s eviction loop) and detect capacity misses /
            # thrash. Never affects residency or eviction.
            self.slot_source[slot] = source
            self.slot_episode_hit[slot] = False
            self.slot_load_tick[slot] = self._tick
            self.slot_first_hit_tick[slot] = None
            # Round 4b: (re)seed this slot's mirrors. `freq`/`last_used` are
            # read from the dicts because a key carries its global stats
            # across residency episodes (they are never reset on eviction),
            # so a re-admitted key must recover its existing values, not 0.
            self._slot_freq[slot] = self.freq.get(key, 0)
            self._slot_last_used[slot] = self.last_used.get(key, 0)
            layer_ord = self._layer_idx_of.get(layer, 0)
            self._slot_layer_idx[slot] = layer_ord
            self._slot_load_tick[slot] = self._tick
            self._slot_key_id[slot] = layer_ord * self.global_num_experts + gid
            if cstats is not None:
                evicted_at = self._evicted_tick.get(key)
                if evicted_at is not None and self._tick - evicted_at < max(
                    1, len(self._layer_idx_of)
                ):
                    cstats.refetch_within_pass += 1
            self._ever_loaded.add(key)
        if dsts:
            torch._foreach_copy_(dsts, srcs, non_blocking=True)

    def publish(self, layer: str, gids: list[int]) -> None:
        """Point the module's params at the shared pool directly and register
        an ``_expert_map`` resolving each of ``gids`` to its pool slot (every
        other global id -> -1, contributing exactly zero).

        P7.4 (structural): no per-wave gather. Earlier revisions copied
        ``gids`` out of their scattered pool slots into a dense per-layer
        ``compute_buf`` and mapped global id -> that dense row; the kernel's
        ``expert_map`` indirection needs no such densification; it already
        resolves an arbitrary "local" index per global id (used elsewhere for
        expert-parallel sharding), so mapping straight to the pool slot and
        pointing ``param.data`` at the whole pool (constant across waves) is
        equally valid and skips the gather kernels entirely --
        `_prepare_expert_assignment` pads/sizes its per-expert blocks off
        ``global_num_experts``, not ``local_num_experts``, so a larger
        (pool-sized) local weight tensor
        does not add per-token compute. Safe under the existing residency
        invariants: eviction can never touch a slot this wave's ``gids``
        occupy (the whole step's working set is pinned before any load), and
        the fork-event/`_wait_for_pending_prefetch` discipline already
        guarantees a slot is never overwritten while a still-in-flight kernel
        from an earlier wave/layer might read it -- both apply identically
        whether the kernel reads a gathered copy or the pool slot itself.

        P7.12: the ``_expert_map`` buffer is refilled in place (one persistent
        tensor per layer, allocated in ``build_pool``) rather than allocated
        fresh and re-registered every call -- safe for the same single-stream,
        program-order reason the pool-slot indirection above is (see the
        `_expert_map_buf` field docstring for the one known caveat, LoRA's
        aux-stream schedule).
        """
        module = self.layer_module[layer]
        expert_map = self._expert_map_buf[layer]
        if self._static_map:
            stage, host, ev = self._map_stage[self._map_stage_i]
            self._map_stage_i = (self._map_stage_i + 1) % len(self._map_stage)
            ev.synchronize()  # its previous upload; long done in practice
            host.fill(-1)
            k2s = self.key_to_slot
            for g in gids:
                host[g] = k2s[(layer, g)]
            expert_map.copy_(stage, non_blocking=True)
            ev.record()
            if layer not in self._bound_layers:
                self.bind_layer(layer)
            return
        expert_map.fill_(-1)
        if gids:
            slots = torch.tensor(
                [self.key_to_slot[(layer, g)] for g in gids],
                dtype=torch.int32,
                device=self.device,
            )
            gid_tensor = torch.tensor(gids, dtype=torch.long, device=self.device)
            expert_map[gid_tensor] = slots
        for name in self.param_names:
            getattr(module, name).data = self.pool[name]
        module.local_num_experts = self.pool_experts

    def bind_layer(self, layer: str) -> None:
        """Static map: point the layer's params at the pool (once)."""
        module = self.layer_module[layer]
        for name in self.param_names:
            getattr(module, name).data = self.pool[name]
        module.local_num_experts = self.pool_experts
        self._bound_layers.add(layer)

    def resident_bytes(self) -> int:
        # P7.4 (structural): only the scattered pool is GPU-resident now --
        # no separate compute buffer.
        return self.pool_experts * self.per_expert_bytes


class _LiveFateSignal:
    """Live analytic Fate probe (agents_road_to_OPT ROUND 4): computes, once
    per pass, the same two rank-ordered top-k prediction sets
    `additional_stuff/road_to_opt/build_piece_ab_trace.py` captured OFFLINE
    from real routing logs -- "ahead" (layer 0's gate input pushed through
    every layer's own gate weights) and "behind" (each layer's own top-k
    router output, carried forward to that layer's next visit) -- computed
    from data already flowing through `iter_expert_waves` (`hidden_states`
    at `cur_idx == 0`, `router_logits` every step), so no offline capture or
    stored file is needed for a live run.

    Gate weights are a separate, tiny (a few tens of MB) artifact loaded
    once from the model's own checkpoint -- exactly like
    `HybridExpertPredictor` loads its MLP checkpoints as an artifact
    distinct from the served model's own weight loading -- never touches
    `routed_experts` or the offload pool, so it cannot be paged out.

    Entirely additive and off by default: constructed only when
    `VLLM_EXPERT_CACHE_FATE_MODEL` is set, and consumed only by eviction
    policies that implement `on_live_prediction` (see
    `_GlobalExpertCache._live_pred_policies`).
    """

    def __init__(
        self,
        model: str,
        num_layers: int,
        num_experts: int,
        k: int,
        device: torch.device,
    ) -> None:
        self.k = min(k, num_experts)
        self.num_layers = num_layers
        self.W = self._load_gate_weights(model, num_layers, device)  # (L, E, H) fp32
        self._behind_next = torch.zeros(
            (num_layers, self.k), dtype=torch.long, device=device
        )
        self._ahead_np = np.zeros((num_layers, self.k), dtype=np.int64)
        self._behind_np = np.zeros((num_layers, self.k), dtype=np.int64)
        self._pass_idx = -1

    @staticmethod
    def _load_gate_weights(
        model: str, num_layers: int, device: torch.device
    ) -> torch.Tensor:
        from safetensors import safe_open

        snap = Path(model)
        if not (snap / "config.json").exists():
            safe = "models--" + model.replace("/", "--")
            hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
            base = Path(hf_home) / "hub" / safe
            snaps = sorted((base / "snapshots").glob("*"))
            if not snaps:
                raise FileNotFoundError(
                    f"expert-cache live Fate probe: no cached HF snapshot or "
                    f"local directory for VLLM_EXPERT_CACHE_FATE_MODEL={model!r}"
                )
            snap = snaps[-1]
        index = json.loads((snap / "model.safetensors.index.json").read_text())
        weight_map = index["weight_map"]
        weights: list[torch.Tensor | None] = [None] * num_layers
        by_shard: dict[str, list[int]] = {}
        for i in range(num_layers):
            name = f"model.layers.{i}.mlp.gate.weight"
            if name not in weight_map:
                raise KeyError(
                    f"expert-cache live Fate probe: {name!r} not found in "
                    f"{snap}/model.safetensors.index.json"
                )
            by_shard.setdefault(weight_map[name], []).append(i)
        for shard, layers in by_shard.items():
            with safe_open(str(snap / shard), framework="pt") as f:
                for i in layers:
                    weights[i] = f.get_tensor(f"model.layers.{i}.mlp.gate.weight")
        return torch.stack(weights, dim=0).to(device=device, dtype=torch.float32)

    def record_behind(self, layer_idx: int, router_logits: torch.Tensor) -> None:
        """Called every layer-step with that layer's full router logits
        (pre-topk, `(num_tokens, num_experts)`). Stays GPU-resident; no
        host sync -- contributes to what becomes "behind" for the NEXT
        pass's visit of this layer."""
        if layer_idx >= self.num_layers:
            return
        k = min(self.k, router_logits.shape[-1])
        top = router_logits.sum(dim=0).topk(k, dim=-1).indices
        self._behind_next[layer_idx, :k] = top

    def new_pass(self, hidden_states: torch.Tensor) -> None:
        """Called once per pass at `cur_idx == 0`, with layer 0's gate-input
        hidden state. Computes "ahead" for every layer with one GEMM against
        the stored gate weights, swaps in the JUST-COMPLETED pass's "behind"
        accumulator (causal: only data from pass p-1 and earlier), and syncs
        both to numpy in ONE combined host transfer."""
        self._pass_idx += 1
        logits = torch.einsum(
            "bh,leh->ble", hidden_states.to(torch.float32), self.W
        )
        ahead = logits.sum(dim=0).topk(self.k, dim=-1).indices  # (L, k)
        combined = torch.cat([ahead, self._behind_next], dim=0).cpu().numpy()
        self._ahead_np = combined[: self.num_layers]
        self._behind_np = combined[self.num_layers :]
        self._behind_next.zero_()

    def predictions(self) -> tuple[np.ndarray, np.ndarray, int]:
        return self._ahead_np, self._behind_np, self._pass_idx


class ExpertCacheOffloader(BaseOffloader):
    """Global cross-layer expert cache offloader.

    Args:
        pool_experts: Total experts the shared GPU pool holds (across all layers).
            Must be ``>= global_num_experts`` so any single layer fits.
        waves: 1 (stall: load all misses then one kernel), 2 (compute hits while
            fetching misses, then compute misses), or 0 (adaptive: decide per
            (layer, step) from live cache pressure, see ``_use_two_waves``).
            1 and 2 pin the choice for the whole run; 0 lets it move with
            batch size, which is what varies cache pressure in a real serving
            run (round 7). Default 2 is unchanged.
        wave_split_ms: Modelled cost of splitting one MoE kernel into two
            (extra launch, extra ``publish``, extra event pair, lost
            occupancy). Only read when ``waves == 0``. Env override:
            ``VLLM_EXPERT_CACHE_WAVE_SPLIT_MS``.
        predict_k: Experts the predictor proposes per upcoming layer for prefetch.
            ``-1`` (default): auto-size to the observed per-bucket working-set
            EMA once warmed (else ``num_tokens * top_k``), capped at
            ``global_num_experts``. ``0`` disables prediction. A
            positive int is a static override.
        prefetch_horizon: How many layers ahead to prefetch.
        budget_gb: If > 0, assert measured GPU-resident pool bytes are within
            tolerance (memory-parity check). 0 disables.
        eviction_policy: Eviction policy identifier (``"lfu"``, ``"lru"``, or
            ``"mru"``).
        predictor: Predictor identifier (``"first_k"``).
        budget_safety: Fraction of the estimated copy-free window trusted for
            speculative prefetch (see ``_transfer_budget``).
        eviction_distance_weight: Blend weight (``[0, 1]``) for layer-distance
            awareness in ``lfu``/``lru`` (ignored by ``mru``); 0 = textbook
            policy, see ``LFUEviction``/``LRUEviction``.
        eviction_freq_decay: Geometric decay applied to all ``freq`` counts
            every ``_GlobalExpertCache._DECAY_INTERVAL`` steps; 1.0 (default)
            disables decay and reproduces the original never-decaying counts.
        eviction_policy_prefill: (P7.8) Eviction policy identifier used only
            for ``bucket == "prefill"`` steps; ``None`` (default) reuses
            ``eviction_policy`` for both buckets. Prefill's near-full-range
            horizon protection (P7.3) puts eviction pressure almost entirely
            on the horizon tier, where recency alone can correlate poorly
            with per-token need order -- a distinct policy is a candidate for
            that regime specifically.
        eviction_distance_weight_prefill: Distance-weight override paired
            with ``eviction_policy_prefill``; ``None`` (default) reuses
            ``eviction_distance_weight``. Ignored if
            ``eviction_policy_prefill`` is unset or ``"mru"``.
        offload_params: Parameter name segments to target (empty = all per-expert
            params of each MoE layer).
    """

    _BUDGET_TOLERANCE = 0.15
    _EMA_ALPHA = 0.3
    _MAX_EVENT_POOL = 256  # P7.12 pooled-Event free-list cap

    def __init__(
        self,
        pool_experts: int,
        waves: int = 2,
        wave_split_ms: float = _DEFAULT_WAVE_SPLIT_MS,
        horizon_protect: bool = True,
        predict_k: int = -1,
        prefetch_horizon: int = 1,
        budget_gb: float = 0.0,
        eviction_policy: str = "lfu",
        predictor: str = "first_k",
        predictor_artifacts: str = "",
        budget_safety: float = 0.9,
        eviction_distance_weight: float = 0.0,
        eviction_freq_decay: float = 1.0,
        eviction_policy_prefill: str | None = None,
        eviction_distance_weight_prefill: float | None = None,
        offload_params: set[str] | None = None,
        eviction_by_btype: str | None = None,
    ):
        if waves not in (0, 1, 2):
            raise ValueError(
                f"expert-cache waves must be 0 (adaptive), 1 or 2, got {waves}"
            )
        # Round 7: `split_cost` is the adaptive rule's only free parameter, so
        # it is env-overridable to be swept without a rebuild. 0.0 is a
        # meaningful value (always split when both sets are non-empty), so the
        # env var is read by presence, never by truthiness.
        self._wave_split_ms = float(
            os.environ.get("VLLM_EXPERT_CACHE_WAVE_SPLIT_MS", wave_split_ms)
        )
        self._adaptive_waves_count = {"prefill": 0, "decode": 0}
        self._adaptive_single_count = {"prefill": 0, "decode": 0}
        # Fraction of the estimated copy-free window (last-wave compute + the
        # inter-layer gap, see `_transfer_budget`) actually trusted for
        # prefetch; `1 - budget_safety` is held back as an unused buffer
        # against the estimate being wrong. Swept empirically (exp16/exp17):
        # low values (~0.1-0.3) leave the prefetch channel almost entirely
        # closed; ~0.7-0.9 opens it fully, where the `hybrid` predictor pulls
        # decisively ahead of `first_k` on both hit_rate and latency.
        self._budget_safety = budget_safety
        self.pool_experts = pool_experts
        self.waves = waves
        self.horizon_protect = horizon_protect
        self.predict_k = predict_k
        self.prefetch_horizon = max(0, prefetch_horizon)
        self.budget_gb = budget_gb
        self.predictor = create_predictor(predictor, artifacts_dir=predictor_artifacts)
        self.eviction = create_eviction(
            eviction_policy, distance_weight=eviction_distance_weight
        )
        # P7.8: only built when explicitly configured, so `_GlobalExpertCache`
        # gets `None` (reuse `self.eviction` for prefill too) by default.
        self.eviction_prefill = (
            create_eviction(
                eviction_policy_prefill,
                distance_weight=(
                    eviction_distance_weight
                    if eviction_distance_weight_prefill is None
                    else eviction_distance_weight_prefill
                ),
            )
            if eviction_policy_prefill is not None
            else None
        )
        # MoE-Infinity baseline (agents/paper_mlsys/moe-infinty PLAN Phase 3):
        # the decode policy reads a predictor that the runner arms per step
        # (`mi_begin_step`) and `iter_expert_waves` feeds per layer.
        self._mi: _mi.MoEInfinityPredictor | None = None
        self._mi_prefetch = False
        self._mi_armed = False
        self._mi_eager = False
        self._mi_rows = 0
        self._mi_next_layer = 0
        self._mi_fork: torch.cuda.Event | None = None
        self._mi_stats: dict[str, float] = defaultdict(float)
        # fair-baselines Gate 4c: the policy without its predictor (every score 0:
        # least recently used order, nothing prefetched)
        mi_off = os.environ.get("VLLM_MOE_INFINITY_OFF", "0") == "1"
        if isinstance(self.eviction, MoEInfinityEviction) and not mi_off:
            eamc_path = os.environ.get("VLLM_MOE_INFINITY_EAMC", "")
            if not eamc_path:
                raise ValueError(
                    "eviction policy moe_infinity needs VLLM_MOE_INFINITY_EAMC "
                    "(an eamc_counts.npy from additional_stuff/moe_infinity/build_eamc.py)"
                )
            self._mi = _mi.MoEInfinityPredictor(_mi.EAMC.from_counts(np.load(eamc_path)))
            self.eviction.attach(self._mi)
            self._mi_prefetch = os.environ.get("VLLM_MOE_INFINITY_PREFETCH", "1") == "1"
            # fair-baselines PLAN 4.3: match, Algorithm 1 and the next-layer
            # prefetch on prompt-including steps too (needs no prefill policy)
            self._mi.predict_prefill = (
                os.environ.get("VLLM_MOE_INFINITY_PREFILL", "0") == "1")
            # fair-baselines Phase 4e: each decode layer's predictor work in one kernel
            self._mi_eager = os.environ.get("VLLM_MOE_INFINITY_EAGER", "0") == "1"
            logger.info(
                "MoE-Infinity: EAMC %s (%d entries), next-layer prefetch %s",
                eamc_path, self._mi.eamc.size, "on" if self._mi_prefetch else "off",
            )
        self._eviction_freq_decay = eviction_freq_decay
        self.offload_params = offload_params or set()
        # Stage 4 (agents_isolation/PLAN_STUDY2_BTYPE.md): "mixed=X,decode_only=Y"
        # -> {btype: EvictionPolicy}. Parsed here (once, not per-step) so
        # `_GlobalExpertCache` only ever deals with already-constructed
        # policy objects, same as `eviction`/`eviction_prefill` above.
        self.eviction_by_btype: dict[str, EvictionPolicy] = {}
        if eviction_by_btype:
            for pair in eviction_by_btype.split(","):
                btype, _, name = pair.partition("=")
                btype = btype.strip()
                name = name.strip()
                if not btype or not name:
                    raise ValueError(
                        f"--expert-cache-eviction-by-btype entry {pair!r} must be "
                        "'btype=policy'"
                    )
                self.eviction_by_btype[btype] = create_eviction(name)

        self._param_offloaders: dict[str, dict[str, _CpuParamOffloader]] = {}
        self._routed_experts: dict[str, nn.Module] = {}
        self._devices: dict[str, torch.device] = {}
        self._layer_order: list[str] = []
        self._layer_index: dict[str, int] = {}
        self._cache: _GlobalExpertCache | None = None

        # Round 4 (agents_road_to_OPT): live Fate-probe signal for
        # `FusedLiveEviction`. Off unless `VLLM_EXPERT_CACHE_FATE_MODEL` is
        # set; costs nothing otherwise. Deferred construction (`post_init`)
        # since `num_layers`/`global_num_experts`/`device` aren't known yet
        # here -- see `_LiveFateSignal`.
        self._fate_model = os.environ.get("VLLM_EXPERT_CACHE_FATE_MODEL", "")
        self._fate_k = int(os.environ.get("VLLM_EXPERT_CACHE_FATE_K", "32"))
        self._fate: _LiveFateSignal | None = None

        # Transfer scheduling state.
        self._t_per_expert_ms = 0.0  # from startup PCIe calibration
        self._layer_time_ema: dict[str, float | None] = {
            "prefill": None,
            "decode": None,
        }
        # Per-layer FIFO of not-yet-resolved compute-timing samples. A deque
        # (not a single slot) so a sample that isn't ready yet is retried next
        # time, never silently discarded -- CUDA events recorded on the same
        # stream complete in program order, so checking only the oldest
        # pending entry per layer is sufficient and correct. Each sample's
        # event list has one (start, end) pair per wave -- under waves=2 this
        # excludes the wait for the miss-copy between wave 0 and wave 1, so
        # only genuine compute time is summed (see `iter_expert_waves`).
        self._pending_timing: dict[str, deque[tuple[str, int, list]]] = {}

        # In-flight prefetch batches not yet known-complete: (event, keys).
        # P7.9 -- a FIFO (mirroring `_pending_timing`'s never-discard design)
        # instead of a single slot, so a batch this step doesn't need is not
        # force-waited on and not silently dropped either; see
        # `_wait_for_pending_prefetch`.
        self._pending_prefetch: deque[tuple[torch.cuda.Event, frozenset]] = deque()
        # 7G forecast-driven prefetch (`VLLM_EC_FC_PREFETCH`, set in
        # `_resolve_fast_paths`) and its last issued batch's event
        self._fcp: _FcPrefetchState | None = None
        self._fcp_last_ev: "torch.cuda.Event | None" = None
        self._fcp_fork: "torch.cuda.Event | None" = None
        self._fcp_post = False  # VLLM_EC_FC_PREFETCH_POST: plan after the compute launch
        # victim queue: oldest unpredicted unpinned residents, rebuilt when
        # spent or one iteration old
        self._fcp_vq_tick = 0
        self._fcp_vq: list[tuple[int, int, float]] = []
        self._fcp_vq_i = 0
        self._fcp_vq_ver = -1  # MI-fc: table version the queue was built from
        self._fcp_done_ring: list = []
        self._fcp_done_i = 0
        # 7H N1 (VLLM_EC_NATIVE): decode layer-steps through the native core;
        # `_native_check` (VLLM_EC_NATIVE_CHECK) compares its prefetch
        # candidates and q1/q2 with the Python reference each layer-step
        self._native = None
        self._native_hopt = False
        # prefetch victims in the demand-eviction order (VLLM_EC_FC_PF_VICTIM=policy)
        self._fcp_pf_policy = False
        self._native_mil = False
        # paper MoE-Infinity on the native core: the predictor's keep-score
        # table last handed to it (`_mi_push_table`)
        self._native_mi = False
        self._mi_tab: np.ndarray | None = None
        self._mi_tab_ver = -1
        # FineMoE on the native core: its shield and pending batches live there
        self._native_fm = False
        self._fm_check_shield: set[int] = set()  # check mode: Python shadow
        # Phase 4e: queue.top in the core (VLLM_FINEMOE_QUEUE_NATIVE=1, fm-orig)
        self._fm_queue_native_env = os.environ.get("VLLM_FINEMOE_QUEUE_NATIVE", "0") == "1"
        self._fm_queue_native = False
        self._native_check = False
        self._native_dev = 0
        self._nat_ev: tuple = ()
        self._route_ptr: dict = {}
        # 7H: candidate selection during the routing readback wait
        # (VLLM_EC_FC_PRESELECT; `_CHECK` also runs the post-load selection
        # and counts differences); (tick, key ids, ticks, recompute tick)
        self._fcp_preselect = False
        self._fcp_preselect_check = False
        self._fcp_pre: tuple | None = None

        # P7.12: free-list of reusable wave-compute timing Events (the
        # highest-volume Event-creation site: up to 2/wave, 2 waves/layer,
        # 48 layers). Populated by `_release_pooled_events` once a
        # `_pending_timing` entry holding them is popped (fully consumed).
        self._event_pool: list[torch.cuda.Event] = []

        # Timing-accuracy diagnostics (2026-07-24): how many compute-timing
        # samples actually fed the EMA (`_timing_resolved_count`), and how
        # often the old single-slot discard-on-overwrite design would have
        # silently thrown one away rather than retrying it
        # (`_timing_would_have_discarded_count`) -- see `_consume_timing` and
        # its write site in `iter_expert_waves`.
        self._timing_resolved_count: dict[str, int] = {"prefill": 0, "decode": 0}
        self._timing_would_have_discarded_count: dict[str, int] = {
            "prefill": 0,
            "decode": 0,
        }

        # Inter-layer gap: the transfer budget only ever counted THIS layer's
        # own compute time as available slack, ignoring the (much larger)
        # window between "this layer's prefetch decision" and "the next
        # layer actually needs its experts" -- attention, norms, and any
        # other non-MoE work in between. Measured the same never-discard way
        # as compute timing, via one CUDA event pair spanning consecutive
        # `iter_expert_waves` calls, and folded into `_transfer_budget` so
        # that real (measured) idle copy-engine time unlocks more prefetch.
        self._layer_gap_ema: dict[str, float | None] = {"prefill": None, "decode": None}
        self._pending_gap_timing: deque[tuple] = deque()
        self._last_step_done_ev: torch.cuda.Event | None = None
        self._last_step_bucket: str | None = None
        # Phase 7 (verified drafts): the runner's prefill/decode split for
        # the current step; None = infer it from the attention metadata.
        self._runner_has_prefill: bool | None = None
        self._gap_resolved_count: dict[str, int] = {"prefill": 0, "decode": 0}

        # Last-wave compute EMA: the copy engine is free for prefetch only
        # AFTER this layer's reactive misses are resident, which (in every
        # branch of `iter_expert_waves`) is exactly when the LAST wave starts
        # -- `wait_event(miss_event)` always precedes it. So the real free
        # window is `last_wave_compute + gap`, and `_transfer_budget` sizes
        # prefetch to that instead of `total_compute - t_miss`. This both is
        # more accurate (no fragile t_miss cancellation) and bounds prefetch
        # so it finishes before the NEXT layer's misses contend for the
        # single shared copy stream.
        self._last_wave_time_ema: dict[str, float | None] = {
            "prefill": None,
            "decode": None,
        }

        self._resident_bytes = 0
        self.hot_hits = 0
        self.cold_streamed = 0
        self.wave_count = 0
        self.prefetch_loaded = 0
        self.bytes_streamed = 0

        # Per-bucket instrumentation: "prefill" = step contains at least one
        # prefill token (mixed prefill+decode under continuous batching);
        # "decode" = pure-decode step. hits/misses come from need (this
        # layer-step); prefetch_loaded comes from prediction (not needed yet).
        # `hits + misses` is every expert this step needed; `misses +
        # prefetch_loaded` is every actual fetch (H2D load) issued, split by
        # why it was issued.
        self.bucket_stats: dict[str, dict[str, int]] = {
            "prefill": {"hits": 0, "misses": 0, "prefetch_loaded": 0},
            "decode": {"hits": 0, "misses": 0, "prefetch_loaded": 0},
        }
        self._pass_count = 0
        self._STATS_LOG_INTERVAL = 50

        # Per-bucket EMA of the observed true working-set size
        # (`len(unique(topk_ids))`), fed once per layer-step. Used by
        # `_effective_predict_k`'s auto sizing once warmed, in place of the
        # raw `num_tokens * top_k` upper bound -- which overshoots badly at
        # high batch (measured 64 proposed vs 36.2 truly needed at batch=8)
        # and, per the Phase 7 P7.1 measurement, drives a real ITL/TPOT
        # regression from moving far more experts through the cache than
        # actually needed.
        self._working_set_ema: dict[str, float | None] = {
            "prefill": None,
            "decode": None,
        }

        # Prefetch-budget diagnostics: WHY did prefetch_loaded end up where it
        # did this step? Disambiguates "the predictor/queue ran out of
        # not-already-resident candidates" (queue_exhausted -- more transfer
        # budget would NOT have helped) from "the transfer-budget ceiling was
        # hit while candidates remained" (budget_limited -- more budget WOULD
        # have let more prefetch through). budget_zero is the separate case of
        # _transfer_budget computing no slack at all (no candidates even
        # considered). budget_sum/budget_count let get_stats() report the
        # mean computed budget (in experts) when it was positive.
        self.prefetch_budget_zero: dict[str, int] = {"prefill": 0, "decode": 0}
        self.prefetch_queue_exhausted: dict[str, int] = {"prefill": 0, "decode": 0}
        self.prefetch_budget_limited: dict[str, int] = {"prefill": 0, "decode": 0}
        self.prefetch_budget_sum: dict[str, int] = {"prefill": 0, "decode": 0}
        self.prefetch_budget_count: dict[str, int] = {"prefill": 0, "decode": 0}

        # -- Phase 8: 3-way batch-type stats (stats-only, see `BTYPES`) -----
        # `_pass_btype` is computed once per forward pass (layer index 0) via
        # `_compute_btype` and reused for the remaining layers of that pass;
        # `_btype_counts` is a sanity-check tally (see PLAN §1) confirming all
        # three labels actually occur rather than one being vanishingly rare.
        self._pass_btype: str = "unclassified"
        self._btype_counts: dict[str, int] = dict.fromkeys(BTYPES, 0)
        # Distinct (layer, gid) actually routed-to (hits + misses, NOT merely
        # prefetched) under each btype -- the working-set size per regime.
        # Bounded by num_layers * global_num_experts regardless of run
        # length, so unlike most Phase 8 counters this never grows unbounded.
        self.btype_unique_experts: dict[str, set[Key]] = defaultdict(set)
        self.btype_prefetch: dict[str, _BTypePrefetchStats] = defaultdict(
            _BTypePrefetchStats
        )
        self.btype_timing: dict[str, _BTypeTimingStats] = defaultdict(
            _BTypeTimingStats
        )
        # Most recent prediction made FOR this layer by an earlier layer-step
        # (grouped out of `_predict_upcoming`'s flat per-step result), so that
        # once the layer actually executes we can score `predict()` against
        # the truth (`needed`) independent of whether the cache had room /
        # budget to act on it -- see `pred_recall`/`pred_precision`.
        self._last_prediction_for: dict[str, list[int]] = {}

        # -- Phase 6b: layered-prefill visit-order hints (PLAN §11.3) --------
        # Set once per engine iteration by `note_layered_step` (runner-driven,
        # empty when there is no layered work) and read by `_upcoming_layers`
        # / `_predict_upcoming`. `_layered_seams` maps a boundary layer index
        # to the layers actually visited next, correcting the cyclic-order
        # assumption at the decode-pass/sub-pass seams. `_layered_subpass`
        # holds every layer this iteration's sub-pass will run, so the decode
        # pass's layer steps can spread those loads ahead of time instead of
        # the sub-pass taking them all on demand.
        self._layered_seams: dict[int, list[int]] = {}
        self._layered_subpass: list[int] = []

        # Iteration/moe_forward timing (PLAN §3): CUDA events at layer-0 entry
        # bracket one full engine iteration (`iteration_ms`, closed out one
        # pass later) and, within the same pass, the MoE-only span through the
        # last layer's compute end (`moe_forward_ms`). Reuses the never-discard
        # deque pattern already established for `_pending_timing`/
        # `_pending_gap_timing`.
        self._pass_start_ev: torch.cuda.Event | None = None
        self._moe_start_ev: torch.cuda.Event | None = None
        _IterTimingEntry = tuple[str, "torch.cuda.Event", "torch.cuda.Event"]
        self._pending_iter_timing: deque[_IterTimingEntry] = deque()
        self._pending_moe_timing: deque[_IterTimingEntry] = deque()

        # Output plumbing (PLAN §4): both env-gated, off by default.
        # `VLLM_EXPERT_CACHE_STATS_JSON`: full `get_stats()` dict, rewritten
        # atomically every `_STATS_LOG_INTERVAL` passes and at exit -- unlike
        # the atexit-only final log line, this survives a SIGTERM kill (the
        # sweep harness's normal shutdown path never reaches atexit handlers).
        self._stats_json_path = os.environ.get("VLLM_EXPERT_CACHE_STATS_JSON", "")
        # `VLLM_EXPERT_CACHE_TRACE`: one JSONL record per layer-step (hit/miss/
        # prefetch accounting) plus one record per resolved iteration/
        # moe_forward timing sample, buffered and flushed periodically.
        self._trace_path = os.environ.get("VLLM_EXPERT_CACHE_TRACE", "")
        self._trace_buffer: list[str] = []
        self._TRACE_FLUSH_EVERY = 200
        # `VLLM_EXPERT_CACHE_TRACE_ROUTING`: adds the full `needed` gid list
        # to each step record above, for offline oracle-replay studies (e.g.
        # the overlap simulator) that need ground-truth routing rather than
        # just hit/miss counts. Off by default: `needed` is O(num_tokens *
        # top_k) per step, far larger than the rest of the record.
        self._trace_routing = bool(os.environ.get("VLLM_EXPERT_CACHE_TRACE_ROUTING"))

        # `_detailed_stats`: master gate for the Phase 8 per-btype/provenance/
        # predictor-quality machinery, on by default whenever something would
        # actually consume it (a stats-JSON or trace path is configured) or
        # when explicitly requested via VLLM_EXPERT_CACHE_DETAILED_STATS.
        # Measured (2026-07-27, ShareGPT b4): computing `_compute_btype()`
        # unconditionally added an EXTRA host-device sync at the very top of
        # every pass, ahead of the P7.11-ordered async predictor/`unique()`
        # launches this file otherwise carefully pipelines -- a fixed
        # per-pass cost that decode (many small, latency-sensitive passes)
        # pays far more of than prefill (few large, compute-dominated
        # passes) pays, matching the observed +5.8%/+7.1% TPOT/ITL vs
        # -1.1%/+0.1% TTFT split. Gating the sync (and the other per-layer
        # Python bookkeeping this phase adds) behind an opt-in flag restores
        # default-path parity with pre-Phase-8 behavior; enabling it (e.g.
        # for the eviction-policy matrix, PLAN §5) accepts that cost in
        # exchange for the finer-grained stats.
        # Stage 4's eviction_by_btype selects on `btype`, which is only ever
        # anything other than "unclassified" when `_detailed_stats` is on
        # (see `iter_expert_waves`: `self._compute_btype() if
        # self._detailed_stats else "unclassified"`) -- warn rather than
        # silently no-op, since a user enabling this flag almost certainly
        # also wants it to actually take effect.
        if self.eviction_by_btype and not (
            os.environ.get("VLLM_EXPERT_CACHE_DETAILED_STATS")
            or os.environ.get("VLLM_EXPERT_CACHE_STATS_JSON")
            or os.environ.get("VLLM_EXPERT_CACHE_TRACE")
        ):
            logger.warning(
                "[ExpertCacheOffloader] eviction_by_btype=%s configured but "
                "detailed stats are off (btype will always be 'unclassified' "
                "and this falls back to eviction_policy/eviction_policy_prefill "
                "unchanged) -- set VLLM_EXPERT_CACHE_DETAILED_STATS=1 for it "
                "to take effect.",
                sorted(self.eviction_by_btype),
            )
        self._detailed_stats = bool(
            os.environ.get("VLLM_EXPERT_CACHE_DETAILED_STATS")
            or self._stats_json_path
            or self._trace_path
        )

        # agents_horizon_opt_MTP (PLAN D10): latency runs need counters
        # WITHOUT `_detailed_stats` (its layer-0 sync cost +5.8% TPOT). A
        # daemon thread rewrites the JSON shortly after the counters change,
        # so a snapshot taken once the server is idle is exact.
        self._basic_stats_path = os.environ.get(
            "VLLM_EXPERT_CACHE_BASIC_STATS_JSON", ""
        )
        self._basic_dirty = False
        self._decode_batch_hist: dict[int, int] = defaultdict(int)
        self._step_kinds: dict[str, int] = {"decode": 0, "prefill": 0, "mixed": 0}
        # Live MTP forecast runtime (`mtp_forecast.ForecastRuntime`), attached
        # by the model runner in draft-only mode; None = feature off.
        self._forecast_rt = None
        # agents/paper_mlsys/finemoe: gate-distribution capture
        # (`finemoe_runtime.FineMoECapture`), attached by the model runner.
        self._finemoe_capture = None
        # agents/paper_mlsys/finemoe: live FineMoE (`FineMoERuntime`)
        self._finemoe = None
        self._fm_t_begin: float | None = None
        self._fm_w0: float | None = None  # EMA ms, step start -> layer 0 entry
        self._fm_resident: np.ndarray | None = None  # scratch, flat key ids
        # agents_horizon_opt_MTP Phase 6 knobs, resolved in `post_init`.
        self._lean = False
        self._route_bufs: dict[torch.dtype, torch.Tensor] | None = None
        self._route_cap = 0
        self._route_ev: torch.cuda.Event | None = None

    # -- module discovery (mirrors the prefetch/uva backends) --------------
    def wrap_modules(
        self,
        modules_generator: Generator[nn.Module, None, None],
    ) -> list[nn.Module]:
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

        all_modules = []
        for module in modules_generator:
            all_modules.append(module)
            for _, submodule in module.named_modules():
                if isinstance(submodule, MoERunner):
                    self._wrap_routed_experts(submodule.routed_experts)
                    if submodule.routed_experts.layer_name in self._layer_index:
                        submodule.enable_out_ops()
        return all_modules

    def _wrap_routed_experts(self, routed_experts: nn.Module) -> None:
        layer_name = routed_experts.layer_name
        if layer_name in self._param_offloaders:
            return

        params = dict(routed_experts.named_parameters())
        if self.offload_params:
            target_names = [
                name
                for name in params
                if any(f".{p}." in f".{name}." for p in self.offload_params)
            ]
        else:
            target_names = list(params)
        if not target_names:
            return

        device = next(routed_experts.parameters()).device
        if device == torch.device("cpu"):
            return

        self._param_offloaders[layer_name] = {
            name: _CpuParamOffloader(module=routed_experts, param_name=name)
            for name in target_names
        }
        self._routed_experts[layer_name] = routed_experts
        self._devices[layer_name] = device
        self._layer_index[layer_name] = len(self._layer_order)
        self._layer_order.append(layer_name)

    def _validate_kernel_support(self, routed_experts: nn.Module) -> None:
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            TritonExperts,
        )

        moe_kernel = getattr(routed_experts.quant_method, "moe_kernel", None)
        fused_experts = None
        if moe_kernel is not None and not getattr(moe_kernel, "is_monolithic", True):
            fused_experts = moe_kernel.fused_experts
        if not isinstance(fused_experts, TritonExperts):
            kernel_name = (
                type(fused_experts).__name__ if fused_experts is not None else None
            )
            raise NotImplementedError(
                f"ExpertCacheOffloader only supports the Triton unquantized MoE "
                f"kernel (TritonExperts); layer {routed_experts.layer_name!r} "
                f"selected {kernel_name!r}. Other kernels either don't honor a "
                f"non-None expert_map or cache the local expert count at "
                f"construction time and would silently produce wrong output under "
                f"the pool-wide weight tensor."
            )

    def post_init(self) -> None:
        expert_shapes: dict[str, tuple] | None = None
        cache: _GlobalExpertCache | None = None
        per_expert_bytes = 0
        global_num_experts = 0

        for layer_name in self._layer_order:
            offloaders = self._param_offloaders[layer_name]
            routed_experts = self._routed_experts[layer_name]
            device = self._devices[layer_name]

            for offloader in offloaders.values():
                offloader.sync_cpu_storage()
            self._validate_kernel_support(routed_experts)

            cpu_storages = {
                name: offloader._cpu_storage for name, offloader in offloaders.items()
            }
            shapes = {name: tuple(s.shape[1:]) for name, s in cpu_storages.items()}
            if expert_shapes is None:
                expert_shapes = shapes
                global_num_experts = routed_experts.global_num_experts
                if self.pool_experts < global_num_experts:
                    raise ValueError(
                        f"--expert-cache-capacity ({self.pool_experts}) must be "
                        f">= the model's experts/layer ({global_num_experts}) so a "
                        f"single layer's working set always fits the pool."
                    )
                per_expert_bytes = sum(
                    s[0].numel() * s.element_size() for s in cpu_storages.values()
                )
                cache = _GlobalExpertCache(
                    param_names=list(offloaders.keys()),
                    pool_experts=self.pool_experts,
                    global_num_experts=global_num_experts,
                    device=device,
                    eviction=self.eviction,
                    per_expert_bytes=per_expert_bytes,
                    freq_decay=self._eviction_freq_decay,
                    eviction_prefill=self.eviction_prefill,
                    eviction_by_btype=self.eviction_by_btype,
                )
            elif shapes != expert_shapes:
                raise NotImplementedError(
                    "ExpertCacheOffloader requires homogeneous expert shapes "
                    f"across MoE layers; layer {layer_name!r} has {shapes}, "
                    f"expected {expert_shapes}."
                )

            cache.register_layer(
                layer_name, routed_experts, cpu_storages, self._layer_index[layer_name]
            )

        if cache is None:
            return
        cache.build_pool()
        self._cache = cache
        self._warm_always_on()
        self._resident_bytes = cache.resident_bytes()
        self._calibrate_pcie(per_expert_bytes)
        self._log_and_check_budget(global_num_experts, per_expert_bytes)
        if self._fate_model:
            self._fate = _LiveFateSignal(
                self._fate_model,
                num_layers=len(self._layer_order),
                num_experts=global_num_experts,
                k=self._fate_k,
                device=cache.device,
            )
            logger.info(
                "expert-cache: live Fate probe enabled (model=%s, k=%d)",
                self._fate_model,
                self._fate_k,
            )
        self._resolve_fast_paths()
        atexit.register(self._log_final_stats)
        if self._basic_stats_path:
            self._start_basic_stats_thread()

    def _resolve_fast_paths(self) -> None:
        """agents_horizon_opt_MTP Phase 6 knobs (default off = original path).

        - `VLLM_EC_LEAN` (B1): drop timing events, prediction/prefetch
          scaffolding and stats-only bookkeeping, only when nothing consumes
          them (fixed waves, no prediction/prefetch, no detailed stats, no
          Fate probe, a predictor with no device/observe work).
        - `VLLM_EC_ROUTE_PINNED` (B2): read small routings (<=
          `VLLM_EC_ROUTE_PINNED_MAX` ids) back through a persistent pinned
          buffer and one event, deduplicated on the CPU (same ascending
          order as `torch.unique`); larger ones keep `torch.unique`.
        - `VLLM_EC_STATIC_MAP` (B3): see `_GlobalExpertCache.enable_static_map`.
        """
        cache = self._cache
        env = os.environ.get
        pred = type(self.predictor)
        capable = (
            self.waves in (1, 2)
            and self.predict_k == 0
            and self.prefetch_horizon == 0
            and not self._detailed_stats
            and self._fate is None
            and pred.observe is ExpertPredictor.observe
            and pred.predict_enqueue is ExpertPredictor.predict_enqueue
        )
        self._lean = env("VLLM_EC_LEAN", "0") == "1" and capable
        cache.set_lean(self._lean)
        if env("VLLM_EC_ROUTE_PINNED", "0") == "1" and cache._cuda:
            self._route_bufs = {}
            self._route_cap = int(env("VLLM_EC_ROUTE_PINNED_MAX", "512"))
            self._route_ev = torch.cuda.Event()
        cache.enable_static_map(env("VLLM_EC_STATIC_MAP", "0") == "1")
        if env("VLLM_FINEMOE_STORE", "") and cache is not None and cache._cuda:
            self._fcp = _FineMoEPrefetchBudget(
                len(self._layer_order), self._t_per_expert_ms
            )
        elif env("VLLM_EC_FC_PREFETCH", "0") == "1" and cache._cuda:
            self._fcp = _FcPrefetchState(
                len(self._layer_order),
                self._t_per_expert_ms,
                safety=float(env("VLLM_EC_FC_PREFETCH_SAFETY", "0.95")),
                # 0: every layer-step the forecast covers
                ahead=int(env("VLLM_EC_FC_PREFETCH_AHEAD", "0")),
                next_min_ratio=float(env("VLLM_EC_FC_PREFETCH_NEXT_MIN_RATIO", "0")),
                gate=env("VLLM_EC_FC_GATE", "0") == "1",
                gate_kappa=float(env("VLLM_EC_FC_GATE_KAPPA", "0.8")),
                gate_probe=int(env("VLLM_EC_FC_GATE_PROBE", "16")),
            )
            self._fcp_post = env("VLLM_EC_FC_PREFETCH_POST", "0") == "1"
            pf_victim = env("VLLM_EC_FC_PF_VICTIM", "current")
            if pf_victim not in ("current", "policy"):
                raise ValueError(f"VLLM_EC_FC_PF_VICTIM={pf_victim!r}: current or policy")
            self._fcp_pf_policy = pf_victim == "policy"
            self._fcp_preselect = env("VLLM_EC_FC_PRESELECT", "0") == "1"
            if env("VLLM_EC_FC_BATCH_COPY", "0") == "1":
                cache.enable_batch_copy()
            self._fcp_preselect_check = env("VLLM_EC_FC_PRESELECT_CHECK", "0") == "1"
            if not cache._dst_views:  # prefetch copies use `_foreach_copy_` views
                cache._dst_views = [
                    tuple(cache.pool[n][slot] for n in cache.param_names)
                    for slot in range(cache.pool_experts)
                ]
            logger.info(
                "expert-cache 7G forecast prefetch: %.3f ms/expert, safety %.2f, "
                "ahead %d (0 = whole forecast), next-iteration min ratio %.2f, "
                "preselect %s, gate %s (kappa %.2f, probe 1/%d)",
                self._t_per_expert_ms, self._fcp.s_max, self._fcp.ahead,
                self._fcp.next_min_ratio, self._fcp_preselect, self._fcp.gate_on,
                self._fcp.gate_kappa, self._fcp.gate_probe,
            )
        cache.enable_foreach_copy(env("VLLM_EC_FOREACH_COPY", "0") == "1")
        if env("VLLM_EC_NATIVE", "0") == "1":
            self._enable_native(env("VLLM_EC_NATIVE_CHECK", "0") == "1")
        logger.info(
            "expert-cache Phase 6 paths: lean=%s (capable=%s, lean_freq=%s) "
            "route_pinned=%s (max %d ids) static_map=%s foreach_copy=%s",
            self._lean, capable, cache._lean_freq, self._route_bufs is not None,
            self._route_cap, cache._static_map, cache._foreach_copy,
        )

    def _route_buffer(self, dtype: torch.dtype) -> torch.Tensor:
        buf = self._route_bufs.get(dtype)  # type: ignore[union-attr]
        if buf is None:
            buf = torch.empty(self._route_cap, dtype=dtype, pin_memory=True)
            self._route_bufs[dtype] = buf  # type: ignore[index]
            self._route_ptr[dtype] = (buf.data_ptr(), buf.element_size())
        return buf

    def _warm_always_on(self) -> None:
        """Pre-load architecturally always-activated routed experts (empty on
        a load-balanced router; hook returns [] by default). This only seeds
        initial residency -- it grants no eviction protection beyond the
        current step's working set, same as any other resident expert."""
        assert self._cache is not None
        for layer_name in self._layer_order:
            always_on = self._always_on_experts(layer_name)
            if not always_on:
                continue
            keys = [(layer_name, g) for g in always_on]
            self._cache.load(keys, horizon=set(), source="warm")

    def _always_on_experts(self, layer_name: str) -> list[int]:
        return []

    def _calibrate_pcie(self, per_expert_bytes: int) -> None:
        assert self._cache is not None
        if not self._cache._cuda:
            return
        warm = min(16, self.pool_experts)
        example = next(iter(self._cache.layer_cpu.values()))
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        torch.cuda.synchronize()
        start.record()
        for name in self._cache.param_names:
            for s in range(warm):
                self._cache.pool[name][s].copy_(example[name][s], non_blocking=True)
        end.record()
        torch.cuda.synchronize()
        self._t_per_expert_ms = start.elapsed_time(end) / max(1, warm)

    def _log_and_check_budget(
        self, global_num_experts: int, per_expert_bytes: int
    ) -> None:
        resident_gb = self._resident_bytes / 1e9
        full_gb = (
            len(self._layer_order) * global_num_experts * per_expert_bytes / 1e9
        )
        logger.info_once(
            "[ExpertCacheOffloader] Global pool: %d experts across %d MoE layers "
            "(waves=%d, predict_k=%s, horizon=%d, eviction=%s, "
            "eviction_prefill=%s, predictor=%s, "
            "PCIe~%.3f ms/expert). Full expert weights in CPU pinned memory: "
            "%.4f GB. GPU-resident pool: %.4f GB.",
            self.pool_experts,
            len(self._layer_order),
            self.waves,
            "auto" if self.predict_k < 0 else self.predict_k,
            self.prefetch_horizon,
            type(self.eviction).__name__,
            (
                type(self.eviction_prefill).__name__
                if self.eviction_prefill is not None
                else "(same)"
            ),
            type(self.predictor).__name__,
            self._t_per_expert_ms,
            full_gb,
            resident_gb,
        )
        if self.budget_gb <= 0:
            return
        deviation = abs(resident_gb - self.budget_gb) / self.budget_gb
        if deviation > self._BUDGET_TOLERANCE:
            raise ValueError(
                f"ExpertCacheOffloader GPU-resident pool {resident_gb:.3f} GB "
                f"deviates {deviation:.0%} from --expert-cache-budget-gb "
                f"{self.budget_gb:.3f} GB (tolerance {self._BUDGET_TOLERANCE:.0%}). "
                f"Adjust --expert-cache-capacity to hit parity."
            )

    # -- runtime -----------------------------------------------------------
    def resident_bytes(self) -> int:
        return self._resident_bytes

    @staticmethod
    def _resolve_attn_metadata():
        """Best-effort lookup of the current step's (single) attention
        metadata object from the forward context; `None` if unavailable
        (e.g. in a unit test with no forward context), never raises."""
        try:
            from vllm.forward_context import get_forward_context

            md = get_forward_context().attn_metadata
            if isinstance(md, (list, tuple)):
                md = md[0] if md else None
            if isinstance(md, dict) and md:
                md = next(iter(md.values()))
            return md
        except Exception:
            return None

    def _batch_bucket(self, topk_ids: torch.Tensor) -> str:
        """'prefill' if the batch contains any prefill tokens, else 'decode'.

        Best-effort from the forward context; falls back to num_tokens vs
        num_reqs, then to a single-token heuristic (safe in tests with no
        forward context). Prefers `max_query_len` (> 1 means at least one
        request in this batch is multi-token, i.e. a prefill/prefill-chunk;
        pure decode is query_len==1 per request) over `num_prefill_tokens`:
        on FlashAttentionMetadata (this project's default backend) that
        field is only populated under decode-context-parallelism and
        otherwise silently stays 0, which reads as "no prefill" and
        misclassified every step as decode."""
        if self._runner_has_prefill is not None:
            return "prefill" if self._runner_has_prefill else "decode"
        num_tokens = topk_ids.shape[0]
        md = self._resolve_attn_metadata()
        mql = getattr(md, "max_query_len", None)
        if mql is not None:
            return "prefill" if mql > 1 else "decode"
        npt = getattr(md, "num_prefill_tokens", None)
        if npt is not None:
            return "prefill" if npt > 0 else "decode"
        nr = getattr(md, "num_reqs", None)
        if nr is not None:
            return "prefill" if num_tokens > nr else "decode"
        return "decode" if num_tokens <= 1 else "prefill"

    def _compute_btype(self) -> str:
        """Phase 8: 3-way batch-type label used only for stats/timing (see
        the `BTYPES` module docstring) -- independent of `_batch_bucket`'s
        2-way control-plane label. Derived from `query_start_loc` (each
        request's start offset in the flattened token dim): `.diff()` gives
        each request's query length this step, and length 1 is a pure-decode
        row (the same test `_batch_bucket` uses via `max_query_len`).
        Deliberately does NOT use `num_prefill_reqs`/`num_decode_reqs` --
        like `num_prefill_tokens` (see `_batch_bucket`'s docstring), those
        are only populated under FA2 decode-context-parallelism and silently
        read 0 otherwise. Falls back to "unclassified" (tallied separately in
        `_btype_counts`, never silently folded into a real label) whenever no
        forward context / no `query_start_loc` is available."""
        md = self._resolve_attn_metadata()
        qsl = getattr(md, "query_start_loc", None)
        if qsl is None or qsl.numel() < 2:
            return "unclassified"
        try:
            lens = (qsl[1:] - qsl[:-1]).tolist()
        except Exception:
            return "unclassified"
        if not lens:
            return "unclassified"
        n_decode = sum(1 for length in lens if length == 1)
        if n_decode == 0:
            return "prefill_only"
        if n_decode == len(lens):
            return "decode_only"
        return "mixed"

    def _upcoming_layers(self, cur_idx: int) -> list[int]:
        """Layer indices to predict for, up to `prefetch_horizon` steps ahead
        of `cur_idx`, treating layer order as cyclic: the last layer's wave
        can predict the *next* forward pass's early layers, since decode runs
        layers `0..N-1` back-to-back across consecutive token steps with no
        gap between the last layer of one step and the first of the next.
        Capped at `N-1` steps so it never wraps back around to `cur_idx`
        itself (and returns nothing for a single-layer model).

        Layered prefill breaks the cyclic assumption at two seams per
        iteration (decode's last layer is followed by the sub-pass's first,
        not layer 0; the sub-pass's last is followed by the *next*
        iteration's layer 0, not the layer after it). `note_layered_step`
        supplies the true successors for those boundaries -- PLAN §11.3, and
        the Phase 4 expert-cache audit's finding (2)."""
        n = len(self._layer_order)
        horizon = min(self.prefetch_horizon, max(0, n - 1))
        if self._layered_seams:
            override = self._layered_seams.get(cur_idx)
            if override is not None:
                return override[:horizon]
        return [(cur_idx + offset) % n for offset in range(1, horizon + 1)]

    def _update_working_set_ema(self, bucket: str, n: int) -> None:
        prev = self._working_set_ema[bucket]
        self._working_set_ema[bucket] = (
            float(n)
            if prev is None
            else (1 - self._EMA_ALPHA) * prev + self._EMA_ALPHA * n
        )

    def _effective_predict_k(self, num_tokens: int, top_k: int, bucket: str) -> int:
        """Resolve `self.predict_k` to the k actually queried this step.

        `-1` (auto, default): size to the per-bucket EMA of the *observed*
        true working-set size (`len(unique(topk_ids))`, tracked by
        `_update_working_set_ema`) once warmed, capped at `global_num_experts`
        as a hard ceiling. Falls back to the raw upper bound
        (`num_tokens * top_k`) before the EMA has a first sample. The raw
        bound alone overshoots badly at high batch (measured 64 proposed vs
        36.2 truly needed at batch=8) -- harmless for prediction accuracy
        (the horizon/queue just gets some already-resident padding) but not
        harmless for cost: the Phase 7 P7.1 measurement found it drove a real
        ITL/TPOT regression at batch>=4 from moving several times more
        experts through eviction-protection and prefetch than the step
        actually needed. Tracking the observed size instead closes most of
        that gap while preserving the batch-awareness that made batch=2
        (where the two bounds coincide) a clean win. `0` disables prediction
        outright; a positive int is a static override, mainly for ablation.
        """
        if self.predict_k >= 0:
            return self.predict_k
        raw_bound = num_tokens * top_k
        ema = self._working_set_ema.get(bucket)
        want = raw_bound if ema is None else min(raw_bound, round(ema))
        cap = self._cache.global_num_experts if self._cache is not None else None
        return min(cap, want) if cap is not None else want

    def _enqueue_prediction(self, cur_idx: int, k: int, bucket: str) -> None:
        """Round 7 (P12e): kick off the predictor's device work early.

        Only for the single-upcoming-layer case (`prefetch_horizon == 1`, the
        shipped default): the predictor holds exactly one outstanding enqueue,
        and a deeper horizon would need a queue for no measured benefit. Skips
        prefill, which bypasses the predictor entirely (P7.3), and `k == 0`,
        which disables prediction. A no-op for predictors that do not override
        `predict_enqueue`, so `first_k` is unaffected."""
        if k <= 0 or bucket == "prefill" or self._layered_subpass:
            return
        upcoming = self._upcoming_layers(cur_idx)
        if len(upcoming) == 1:
            self.predictor.predict_enqueue(upcoming[0], k)

    def _stash_prediction(self, predicted: list[Key]) -> None:
        """Phase 8 (gated by `_detailed_stats`): stash this step's prediction
        for each of ITS upcoming layers, so that when each of THOSE layers
        actually executes we can score `predict()` against the truth -- see
        `pred_recall`/`pred_precision` and `_BTypePrefetchStats`."""
        if not self._detailed_stats or not predicted:
            return
        by_layer: dict[str, list[int]] = {}
        for lname, gid in predicted:
            by_layer.setdefault(lname, []).append(gid)
        self._last_prediction_for.update(by_layer)

    def _predict_upcoming(
        self, cur_idx: int, k: int, bucket: str = "decode"
    ) -> list[Key]:
        """Query the predictor for the upcoming layers ONCE per step, returned
        in priority order (nearest layer first, predictor order within a
        layer) so `_issue_prefetch` can truncate to the transfer budget
        meaningfully. Both consumers -- the eviction-protection horizon
        (`set(...)`) and the prefetch queue (`deque(...)`) -- derive from this
        single call, so a costly predictor (e.g. the hybrid MLP) runs at most
        once per (layer, step) rather than once each in `_horizon_keys` and
        `_issue_prefetch`.

        P7.3 (prefill stream-ahead): during a `bucket == "prefill"` step, a
        chunk touches nearly every expert of the upcoming layer anyway (prefill
        hit_rate measured ~0.38-0.58), so predicting a *subset* is close to
        worthless and the MLP forward is pure waste on a large token count
        (this also delivers P7.10's benefit -- the predictor is never invoked
        during prefill). Bypass the predictor entirely and enqueue *every*
        expert of each upcoming layer instead; `_transfer_budget`'s prefill
        bucket already sizes to the much larger prefill compute window (once
        warmed), so the actual amount fetched is still budget-limited, not
        request-limited. `predict_k == 0` (prediction explicitly disabled)
        still means "predict nothing", even in prefill.

        Phase 6b (PLAN §11.3, layered prefill): when this iteration will also
        run a layered sub-pass later on, every expert of the sub-pass's layers
        is a *certainty*, not a prediction -- the scheduler fixed that layer
        range before the step began. Those keys are appended after the normal
        upcoming-layer keys (which stay first, since they are needed sooner),
        so `_issue_prefetch`'s budget truncation spends each decode layer-step's
        leftover copy-engine window pulling the group in ahead of time instead
        of the sub-pass stalling on all of it at once. Priority order within
        the tail follows sub-pass execution order for the same reason.
        """
        keys: list[Key] = []
        use_full_range = (
            bucket == "prefill" and self.predict_k != 0 and self._cache is not None
        )
        for tl in self._upcoming_layers(cur_idx):
            lname = self._layer_order[tl]
            ids = (
                range(self._cache.global_num_experts)
                if use_full_range
                else self.predictor.predict(tl, k)
            )
            for g in ids:
                keys.append((lname, g))
        if self._layered_subpass and self._cache is not None and self.predict_k != 0:
            seen = set(keys)
            for tl in self._layered_subpass:
                lname = self._layer_order[tl]
                for g in range(self._cache.global_num_experts):
                    key = (lname, g)
                    if key not in seen:
                        keys.append(key)
        return keys

    def note_layered_step(
        self,
        seams: list[tuple[int, list[int]]] | None = None,
        subpass_layers: list[int] | None = None,
    ) -> None:
        """Record this iteration's layered-prefill visit order (PLAN §11.3).

        Replaces the previous iteration's hints wholesale rather than merging,
        so a stale layer range can never leak into a later step -- the runner
        calls this every iteration while layered prefill is enabled, passing
        nothing on steps that happen to have no layered work.
        """
        self._layered_seams = {idx: list(nxt) for idx, nxt in (seams or [])}
        self._layered_subpass = list(subpass_layers or [])

    def _horizon_keys(self, cur_idx: int, k: int | None = None) -> set[Key]:
        if k is None:
            # No token-count context here to resolve "auto" (-1); only a
            # concrete predict_k is meaningful without it.
            k = self.predict_k if self.predict_k >= 0 else 0
        return set(self._predict_upcoming(cur_idx, k))

    def _effective_t_per_expert_ms(self) -> float:
        """The transfer-cost estimate `_transfer_budget` actually uses.

        Prefers, in order: (1) the P7.5 fitted marginal rate
        (`_transfer_marginal_ms_ema`, the slope of an `elapsed = fixed +
        marginal * n` regression over real transfer-timing samples) -- plain
        `elapsed / n` (what `real_ms_per_expert_ema` computes) folds fixed
        per-batch overhead into the marginal rate, systematically
        overestimating it on the small batches this cache usually transfers,
        which under-sizes the budget and keeps batches small (a
        self-reinforcing pessimism loop); (2) the live EMA of real H2D
        transfer time (`real_ms_per_expert_ema`) once it has a sample but
        before the regression is well-conditioned; (3) the once-at-startup
        `_calibrate_pcie` snapshot. Measured (2026-07-24, exp12): the startup
        calibration was ~16% slower than reality (0.446 vs 0.373 ms/expert
        measured live), so falling through to the live EMA already removes a
        systematic source of overly conservative budgeting; the regression
        removes a further, similarly-shaped bias in the EMA itself."""
        cache = self._cache
        if cache is not None and cache._transfer_marginal_ms_ema is not None:
            return cache._transfer_marginal_ms_ema
        if cache is not None and cache.real_ms_per_expert_ema is not None:
            return cache.real_ms_per_expert_ema
        return self._t_per_expert_ms

    def _use_two_waves(
        self, bucket: str, num_tokens: int, n_hits: int, n_misses: int
    ) -> bool:
        """Round 7: should this (layer, step) split into two waves?

        `waves=2` buys overlap -- wave 0's compute over the resident hits runs
        while this step's misses stream in -- and pays a fixed split cost. The
        gain is bounded by BOTH sides of the overlap, so it is
        `min(wave0_compute, miss_transfer)`, not the transfer alone: round 5's
        "perfect overlap would cut MoE time ~45%" ceiling was wrong precisely
        because it ignored that wave 0 only covers the resident-hit fraction of
        compute. At high capacity there are few misses and the gain collapses
        while the split cost does not, which is why round 6 measured `waves=2`
        winning at cap1843 and losing at cap3072 -- a static knob is wrong at
        one end of any run whose batch size moves.

        Both inputs are already maintained per bucket, so this adds no
        measurement plumbing. Until `_layer_time_ema` has a sample there is
        nothing to reason from, and the caller falls back to static `waves`.
        """
        if n_hits <= 0 or n_misses <= 0:
            return False  # a wave over an empty set publishes nothing
        per_tok = self._layer_time_ema[bucket]
        if per_tok is None:
            # Cold: no compute sample to reason from yet. Fall back to the
            # shipped fixed default (2) rather than to `self.waves`, which is
            # 0 here and would read as "never split" -- the same gate
            # `_transfer_budget` uses, but it can return 0; this cannot.
            return _COLD_START_WAVES == 2
        # Compute is linear in (token, expert) assignments; `n_hits/needed` is
        # the cheap proxy for wave 0's share of it available at this call site.
        wave0_ms = per_tok * num_tokens * n_hits / (n_hits + n_misses)
        miss_ms = n_misses * self._effective_t_per_expert_ms()
        return min(wave0_ms, miss_ms) > self._wave_split_ms

    def _transfer_budget(self, bucket: str, num_tokens: int, num_misses: int) -> int:
        """Size speculative prefetch to the copy-engine-free window.

        That window is `last_wave_compute + inter_layer_gap`: the reactive
        misses are already resident before the last wave starts (every branch
        of `iter_expert_waves` does `wait_event(miss_event)` before it), so
        the copy stream is idle for exactly the last wave's compute plus the
        gap until the next layer's router output. No `num_misses` term is
        subtracted -- the miss-loading window is excluded by construction, not
        by arithmetic -- which also stops this layer's prefetch from being
        sized to spill past the gap and contend with the next layer's misses
        on the single shared copy stream. `num_misses` is retained for the
        caller/diagnostics but no longer used here.
        """
        t_per_expert_ms = self._effective_t_per_expert_ms()
        if t_per_expert_ms <= 0:
            return 0
        # Fall back to the total-compute EMA until the last-wave EMA warms up;
        # `_layer_time_ema is None` is the "not warmed at all" gate.
        if self._layer_time_ema[bucket] is None:
            return 0  # not warmed yet: no speculation until we can size it
        last_wave = self._last_wave_time_ema[bucket]
        if last_wave is None:
            last_wave = self._layer_time_ema[bucket]
        gap_ms = self._layer_gap_ema[bucket] or 0.0
        window_ms = (last_wave * num_tokens + gap_ms) * self._budget_safety
        if window_ms <= 0:
            return 0
        return int(window_ms / t_per_expert_ms)

    def _consume_timing(self, layer: str) -> None:
        pending = self._pending_timing.get(layer)
        if not pending:
            return
        while pending:
            bucket, num_tokens, events = pending[0]
            if not events[-1][1].query():
                break  # not ready yet; leave it queued, retry next time
            pending.popleft()
            elapsed = sum(start.elapsed_time(end) for start, end in events)
            per_tok = elapsed / max(1, num_tokens)
            prev = self._layer_time_ema[bucket]
            self._layer_time_ema[bucket] = (
                per_tok
                if prev is None
                else (1 - self._EMA_ALPHA) * prev + self._EMA_ALPHA * per_tok
            )
            # The last wave is the one whose compute overlaps the copy-free
            # window (it starts only after this layer's misses are resident).
            last_start, last_end = events[-1]
            last_per_tok = last_start.elapsed_time(last_end) / max(1, num_tokens)
            last_prev = self._last_wave_time_ema[bucket]
            self._last_wave_time_ema[bucket] = (
                last_per_tok
                if last_prev is None
                else (1 - self._EMA_ALPHA) * last_prev
                + self._EMA_ALPHA * last_per_tok
            )
            self._timing_resolved_count[bucket] += 1
            self._release_pooled_events(events)

    def _get_pooled_event(self) -> "torch.cuda.Event":
        """P7.12: pop a reusable timing-enabled Event instead of allocating a
        fresh one for every wave (`_wave_events` creates up to 2 per wave,
        up to 2 waves per layer, 48 layers -- the highest-volume Event site
        in this class). Safe to reuse only once a pending `_pending_timing`
        entry holding it has been popped (its `elapsed_time()` already read),
        which is exactly when `_release_pooled_events` returns it here."""
        if self._event_pool:
            return self._event_pool.pop()
        return torch.cuda.Event(enable_timing=True)

    def _release_pooled_events(self, events: list[tuple]) -> None:
        for start, end in events:
            if len(self._event_pool) < self._MAX_EVENT_POOL:
                self._event_pool.append(start)
            if len(self._event_pool) < self._MAX_EVENT_POOL:
                self._event_pool.append(end)

    def _consume_gap_timing(self) -> None:
        pending = self._pending_gap_timing
        while pending:
            bucket, start, end = pending[0]
            if not end.query():
                break  # not ready yet; leave it queued, retry next time
            pending.popleft()
            elapsed = start.elapsed_time(end)
            prev = self._layer_gap_ema[bucket]
            self._layer_gap_ema[bucket] = (
                elapsed
                if prev is None
                else (1 - self._EMA_ALPHA) * prev + self._EMA_ALPHA * elapsed
            )
            self._gap_resolved_count[bucket] += 1

    def _consume_iter_timing(self) -> None:
        """Resolve completed `iteration_ms` samples (PLAN §3): one full
        engine iteration, from one pass's layer-0 entry to the next's.
        Never-discard deque, mirroring `_consume_timing`/`_consume_gap_timing`."""
        pending = self._pending_iter_timing
        while pending:
            btype, start, end = pending[0]
            if not end.query():
                break
            pending.popleft()
            elapsed = start.elapsed_time(end)
            self.btype_timing[btype].record(elapsed, iteration=True)
            self._trace_write(
                {"type": "iter_timing", "btype": btype, "elapsed_ms": elapsed}
            )

    def _consume_moe_timing(self) -> None:
        """Resolve completed `moe_forward_ms` samples (PLAN §3): layer-0
        entry through the last layer's compute end, within one pass."""
        pending = self._pending_moe_timing
        while pending:
            btype, start, end = pending[0]
            if not end.query():
                break
            pending.popleft()
            elapsed = start.elapsed_time(end)
            self.btype_timing[btype].record(elapsed, iteration=False)
            self._trace_write(
                {"type": "moe_timing", "btype": btype, "elapsed_ms": elapsed}
            )

    def _wait_for_pending_prefetch(self, needed_keys: set[Key]) -> None:
        """Wait only for in-flight prefetch batches this step will actually
        publish (read via a main-stream D2D copy out of the pool) -- not a
        blanket wait on every previous prefetch (P7.9). Pending batches are a
        FIFO (mirroring `_pending_timing`'s never-discard design): copy-stream
        ops complete in program order, so waiting on the newest intersecting
        entry also guarantees every earlier-enqueued entry is done, and all of
        them (through that index) can be dropped. Entries confirmed complete
        via `event.query()` are dropped opportunistically first, with no wait
        cost, keeping the deque from growing across steps that consistently
        miss."""
        pending = self._pending_prefetch
        while pending and pending[0][0].query():
            pending.popleft()
        if not pending:
            return
        match_idx = -1
        for i, (_, keys) in enumerate(pending):
            if keys & needed_keys:
                match_idx = i
        if match_idx < 0:
            return
        if self._fcp is not None and not pending[match_idx][0].query():
            self._fcp.stats["late_layer_steps"] += 1
        torch.cuda.current_stream().wait_event(pending[match_idx][0])
        for _ in range(match_idx + 1):
            pending.popleft()

    def iter_expert_waves(
        self,
        routed_experts: nn.Module,
        topk_ids: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        router_logits: torch.Tensor | None = None,
    ) -> Generator[None, None, None]:
        cache = self._cache
        layer = routed_experts.layer_name
        if cache is None or layer not in self._layer_index:
            yield
            return

        cuda = cache._cuda
        lean = self._lean
        if _NVTX:
            _nvtx_push("ec: entry")
        # B2: start the routing readback first; the host work below overlaps
        # the router's tail on the GPU.
        route_host = None
        if self._route_bufs is not None and topk_ids.numel() <= self._route_cap:
            route_host = self._route_buffer(topk_ids.dtype)[: topk_ids.numel()]
            route_host.copy_(topk_ids.reshape(-1), non_blocking=True)
            self._route_ev.record()  # type: ignore[union-attr]
        if not lean:
            self._consume_timing(layer)
            self._consume_gap_timing()
            self._consume_iter_timing()
            self._consume_moe_timing()
            if cuda:
                cache.drain_transfer_timing()

        if cuda and self._last_step_done_ev is not None:
            gap_end_ev = torch.cuda.Event(enable_timing=True)
            gap_end_ev.record()
            self._pending_gap_timing.append(
                (self._last_step_bucket, self._last_step_done_ev, gap_end_ev)
            )
            self._last_step_done_ev = None

        cur_idx = self._layer_index[layer]
        if s3_beacons.ENABLED:
            s3_beacons.beacon(f"L{cur_idx}")

        rt = self._forecast_rt
        if rt is not None:
            # PLAN D7: install a completed forecast before this layer-step's
            # bump/eviction; never waits.
            rt.manager.poll(cache._tick, cur_idx)
            if router_logits is not None:
                rt.capture_layer(cur_idx, router_logits, topk_ids)
        fmc = self._finemoe_capture
        if fmc is not None and router_logits is not None:
            fmc.capture_layer(cur_idx, router_logits, topk_ids)
        fmr = self._finemoe
        if fmr is not None and router_logits is not None:
            if cur_idx == 0 and self._fm_t_begin is not None:
                w = (time.perf_counter() - self._fm_t_begin) * 1e3
                self._fm_w0 = w if self._fm_w0 is None else self._fm_w0 + 0.1 * (
                    w - self._fm_w0
                )
                self._fm_t_begin = None
            fmr.consume(cur_idx)  # before capture_layer overwrites the pending layer
            fmr.capture_layer(cur_idx, router_logits)
        if cur_idx == 0:
            self._basic_dirty = True

        # Phase 8: the 3-way stats-only `btype` label is computed once per
        # forward pass (layer 0) and reused for the rest of the pass -- see
        # the `BTYPES` docstring for why this is independent of `bucket`
        # below. `iteration_ms` (one full engine iteration) is closed out
        # here too: it spans this pass's layer-0 entry back to the PRIOR
        # pass's layer-0 entry, so it is attributed to the prior pass's
        # (now-finished) `btype`, not the one about to start.
        if cur_idx == 0:
            # Gated behind `_detailed_stats`: `_compute_btype()` forces a
            # host-device sync (see the `_detailed_stats` field docstring for
            # why that's costly specifically on the decode path). When not
            # detailed, skip it entirely -- every btype-keyed counter then
            # just accumulates under "unclassified", identical in shape to
            # the detailed path, only unlabeled.
            new_btype = (
                self._compute_btype() if self._detailed_stats else "unclassified"
            )
            self._btype_counts[new_btype] += 1
            if cuda and self._detailed_stats:
                new_pass_start = torch.cuda.Event(enable_timing=True)
                new_pass_start.record()
                if self._pass_start_ev is not None:
                    self._pending_iter_timing.append(
                        (self._pass_btype, self._pass_start_ev, new_pass_start)
                    )
                self._pass_start_ev = new_pass_start
                self._moe_start_ev = new_pass_start
            self._pass_btype = new_btype
        btype = self._pass_btype

        bucket = self._batch_bucket(topk_ids)
        num_tokens = topk_ids.shape[0]
        top_k = topk_ids.shape[1] if topk_ids.dim() > 1 else 1

        # P7.11: launch the predictor (and `torch.unique`) before
        # materializing `needed` to a CPU list, so one sync captures both
        # instead of two separate serialized ones. `observe()` only needs
        # `hidden_states` (already in scope); the predictor call only needs
        # `predict_k`/`bucket`/`cur_idx` -- neither depends on `needed`.
        # CUDA ops on one stream execute in program order, so the
        # predictor's own sync (the `.tolist()` inside
        # `HybridExpertPredictor.predict`, when it runs one at all --
        # bypassed entirely in prefill by P7.3, and a no-op for `first_k`)
        # transitively waits for the just-queued `unique()` kernel too;
        # reading `needed` back afterward is then close to free rather than
        # a second, separate wait. Uses last step's working-set EMA
        # (one-step-stale, as any EMA read inherently is) since this step's
        # `len(needed)` isn't known yet at this point.
        if not lean:
            self.predictor.observe(cur_idx, topk_ids, hidden_states)
        # Round 4: live Fate-probe signal, entirely opt-in (`self._fate` is
        # `None` unless `VLLM_EXPERT_CACHE_FATE_MODEL` is set -- zero cost
        # for every existing deployment). `record_behind` stays GPU-resident
        # (no sync); `new_pass` syncs once per pass, not once per step, and
        # only fires `on_live_prediction` for policies that declared it.
        if self._fate is not None:
            if cur_idx == 0 and hidden_states is not None:
                self._fate.new_pass(hidden_states)
                ahead_np, behind_np, live_pass_idx = self._fate.predictions()
                for ev in cache._live_pred_policies:
                    ev.on_live_prediction(ahead_np, behind_np, live_pass_idx)
            if router_logits is not None:
                self._fate.record_behind(cur_idx, router_logits)
        predict_k = 0 if lean else self._effective_predict_k(num_tokens, top_k, bucket)
        if _NVTX:
            _nvtx_pop()
            _nvtx_push("ec: route")
        if (self._native is not None and route_host is not None and bucket == "decode"
                and not torch.cuda.is_current_stream_capturing()):
            yield from self._iter_native(cache, layer, cur_idx, topk_ids, route_host)
            return
        if self._fcp_preselect and bucket == "decode" and cuda:
            self._fc_preselect(cur_idx)
        if route_host is not None:
            self._route_ev.synchronize()  # type: ignore[union-attr]
            needed = np.unique(route_host.numpy()).tolist()
        else:
            needed_gpu = torch.unique(topk_ids)
            needed = needed_gpu.tolist()
        fcp = self._fcp
        if fcp is not None:
            fcp.on_entry(cur_idx, time.perf_counter(), bucket == "decode")
        if self._mi is not None:
            self._mi_observe(cur_idx, route_host, topk_ids)
        if not lean:
            self._update_working_set_ema(bucket, len(needed))

            # Round 7 (P12e): start the predictor's device work HERE -- straight
            # after the `tolist()` above, which is a sync this layer-step already
            # had to pay, so the device is caught up and the replay starts at
            # once. No-op unless the predictor implements `predict_enqueue`.
            self._enqueue_prediction(cur_idx, predict_k, bucket)

        # `horizon` is the eviction-protection tier. It is the ONLY reason the
        # prediction has to be resolved before `load()` rather than after the
        # waves -- and it is measured DEAD on this workload: 0 horizon-tier
        # evictions across 8.1M evictions at both 30% and 50% capacity, every
        # policy, every btype. A load needs 2-3 victims out of ~2900 unpinned
        # candidates, so the non-horizon tier is never exhausted and the second
        # tier is unreachable. With `horizon_protect=False` the tier is dropped
        # (an empty horizon also takes `_pick_victims_fast`'s round-4b fast
        # path) and the prediction is deferred past both waves, where its
        # remaining latency hides behind real compute.
        predicted: list[Key] | None = [] if lean else None
        horizon: set[Key] = _NO_HORIZON
        if self.horizon_protect and not lean:
            predicted = self._predict_upcoming(cur_idx, predict_k, bucket)
            horizon = set(predicted)
            self._stash_prediction(predicted)

        if _NVTX:
            _nvtx_pop()
            _nvtx_push("ec: control")
        # Phase 8: score the prediction a PRIOR layer-step made for THIS
        # layer, now that its true `needed` set is known. Independent of
        # whether the cache had budget/room to act on the prediction.
        if self._detailed_stats:
            prev_pred = self._last_prediction_for.pop(layer, None)
            if prev_pred is not None:
                pred_set = set(prev_pred)
                needed_set = set(needed)
                inter = len(pred_set & needed_set)
                pstats = self.btype_prefetch[btype]
                pstats.pred_recall_sum += (
                    inter / len(needed_set) if needed_set else 0.0
                )
                pstats.pred_precision_sum += (
                    inter / len(pred_set) if pred_set else 0.0
                )
                pstats.pred_count += 1

        if cuda and self._native is not None:
            self._native.wait_pending(
                np.asarray(needed, np.int64) + cur_idx * cache.global_num_experts,
                torch._C._cuda_getCurrentRawStream(self._native_dev))
        elif cuda and (self._pending_prefetch or not lean):
            # P7.9: only wait for in-flight prefetch batches this step will
            # actually publish (read via a main-stream D2D copy) -- not a
            # blanket wait on every previous prefetch, which stalled the
            # *entire* next layer even when it touched none of the
            # prefetched slots.
            self._wait_for_pending_prefetch({(layer, g) for g in needed})
        resident = {g for g in needed if cache.is_resident(layer, g)}
        hits, misses = split_hits_misses(resident, needed)
        cache.bump(layer, needed)
        if self._mi is not None and hits and cache.fc_prefetch_unused:
            unused = cache.fc_prefetch_unused
            for g in hits:
                if (layer, g) in unused:
                    unused.discard((layer, g))
                    self._mi_stats["pf_used"] += 1
        if fmr is not None and fmr.shield:
            # C3: a prefetched key is shielded until its layer has run
            done = [k for k in fmr.shield if k[0] == layer]
            if done:
                fmr.stats["prefetch_used"] += sum(k[1] in resident for k in done)
                fmr.shield.difference_update(done)
        self.hot_hits += len(hits)
        self.cold_streamed += len(misses)
        self.bucket_stats[bucket]["hits"] += len(hits)
        self.bucket_stats[bucket]["misses"] += len(misses)
        if self._detailed_stats:
            self.btype_unique_experts[btype].update((layer, g) for g in needed)

        # Phase 8 (gated by `_detailed_stats`): 3C miss decomposition and
        # hit-provenance attribution (stats-only -- see `_BTypeCacheStats`).
        # Must run AFTER `cache.bump` so `cache._tick` reflects this step
        # when a first-hit tick is recorded.
        if self._detailed_stats:
            cstats = cache.btype_cache_stats[btype]
            for g in misses:
                if (layer, g) in cache._ever_loaded:
                    cstats.miss_capacity += 1
                else:
                    cstats.miss_compulsory += 1
            for g in hits:
                slot = cache.key_to_slot[(layer, g)]
                src = cache.slot_source.get(slot, "demand")
                if src == "prefetch":
                    cstats.hits_from_prefetch += 1
                elif src == "warm":
                    cstats.hits_from_warm += 1
                else:
                    cstats.hits_from_demand += 1
                if not cache.slot_episode_hit.get(slot, False):
                    cache.slot_episode_hit[slot] = True
                    cache.slot_first_hit_tick[slot] = cache._tick
                    if src == "prefetch":
                        cstats.first_hits_from_prefetch += 1
                    else:
                        cstats.first_hits_from_demand += 1

        # Reserve the whole current-iteration working set before any eviction.
        cache.pin_step({(layer, g) for g in needed})
        fcp_ok = False
        if (fcp is not None and bucket == "decode" and self._native is None
                and (isinstance(cache.eviction, MoEInfinityForecastEviction)
                     or getattr(cache.eviction, "has_block", True))):
            # (no block in force, e.g. forecasting paused: nothing to plan;
            # MoE-Infinity's guard runs regardless, as when its arms were locked)
            t_guard = time.perf_counter()
            unused = cache.fc_prefetch_unused
            if unused:
                for g in hits:
                    if (layer, g) in unused:
                        unused.discard((layer, g))
                        fcp.stats["used"] += 1
            fcp.on_layer(cur_idx, len(needed), len(misses))
            samples = cache.copy_samples
            while samples and samples[0][2].query():
                n, t0, t1 = samples.pop(0)
                fcp.on_copy_sample(n, t0.elapsed_time(t1))
            if (misses and not samples and fcp.stats["decode_layer_steps"] % 32 == 0
                    and cuda and not torch.cuda.is_current_stream_capturing()):
                cache.copy_sample_next = True
            # 7G guard: a prefetch batch still on the copy stream now puts
            # this layer's demand copies behind it
            last = self._fcp_last_ev
            inflight = last is not None and not last.query()
            if last is not None and not inflight:
                self._fcp_last_ev = None
            fcp_ok = fcp.on_inflight(inflight, bool(misses))
            if fcp.gate_on:
                fcp.on_resolved(fcp.stats["used"], cache.fc_prefetch_wasted)
                if fcp_ok:
                    fcp_ok = fcp.gate(len(misses))
            fcp.stats["guard_ms"] += 1e3 * (time.perf_counter() - t_guard)
            fcp.stats["decode_layer_steps"] += 1
        if _NVTX:
            _nvtx_pop()
            _nvtx_push("ec: load" if misses else "ec: load0")
        miss_event = cache.load(
            [(layer, g) for g in misses],
            horizon,
            cur_idx,
            bucket,
            source="demand",
            btype=btype,
        )
        fc_fork = None
        if fcp_ok and cuda and not torch.cuda.is_current_stream_capturing():
            # 7G: queued behind this layer's demand copies and ordered only
            # after kernels launched before now (not this layer's compute);
            # planned here, or after the compute launch with
            # VLLM_EC_FC_PREFETCH_POST
            fc_fork = self._fcp_fork
            if fc_fork is None:
                fc_fork = self._fcp_fork = torch.cuda.Event()
            fc_fork.record()
            if not self._fcp_post:
                self._fc_prefetch(cur_idx, fcp, fc_fork)
                if fmr is not None and fmr.searching and fcp is not None:
                    if self._native_fm:  # its shield and pending batches live in the core
                        fmr.stats["prefetch_skipped_python_path"] += 1
                    else:
                        self._finemoe_prefetch(cur_idx, fcp.budget(cur_idx), fc_fork)
                fc_fork = None
        mi_fork = None
        if (self._mi_prefetch and self._mi_armed and cuda
                and (bucket == "decode" or self._mi.predict_prefill)
                and cur_idx + 1 < len(self._layer_order)
                and not torch.cuda.is_current_stream_capturing()):
            mi_fork = self._mi_fork
            if mi_fork is None:
                mi_fork = self._mi_fork = torch.cuda.Event()
            mi_fork.record()
        nbytes_demand = len(misses) * cache.per_expert_bytes
        self.bytes_streamed += nbytes_demand
        self.btype_prefetch[btype].bytes_demand += nbytes_demand
        if _NVTX:
            _nvtx_pop()
            _nvtx_push("ec: publish")

        # Each wave gets its own (start, end) event pair bracketing only its
        # compute kernel(s). Under waves=2 this deliberately excludes the
        # wait_event for the miss-copy between wave 0 and wave 1 -- that wait
        # is idle time, not compute, and including it would inflate
        # `_layer_time_ema` (it used to, by ~2x whenever a step mixed hits
        # and misses, see git history) and make `_transfer_budget` believe
        # there was far more spare time than genuinely existed.
        compute_events: list[tuple] = []

        def _wave_events() -> tuple:
            if not cuda or lean:
                return None, None
            return (self._get_pooled_event(), self._get_pooled_event())  # P7.12

        if self.waves == 0:
            two_waves = self._use_two_waves(
                bucket, num_tokens, len(hits), len(misses)
            )
            counter = (
                self._adaptive_waves_count if two_waves
                else self._adaptive_single_count
            )
            counter[bucket] += 1
        else:
            two_waves = self.waves == 2 and bool(hits) and bool(misses)

        if not two_waves:
            # Single-wave path: waves=1 (stall), the adaptive rule declining
            # the split, no hits (everything must be fetched, a
            # wave-0-over-hits would be empty), or no misses (everything
            # already resident, a wave-1-over-misses would publish nothing and
            # compute a redundant all-zero contribution) -- all run one kernel
            # over `needed` (== hits when misses is empty). `miss_event` is
            # always None when misses is empty (`_GlobalExpertCache.load`
            # short-circuits on no keys to load), so the wait below is already
            # a no-op in that case.
            if cuda and miss_event is not None:
                torch.cuda.current_stream().wait_event(miss_event)
            start_ev, end_ev = _wave_events()
            cache.publish(layer, needed)
            if start_ev is not None:
                start_ev.record()
            self.wave_count += 1
            if _NVTX:
                _nvtx_pop()
            yield
            if _NVTX:
                _nvtx_push("ec: post")
            if end_ev is not None:
                end_ev.record()
                compute_events.append((start_ev, end_ev))
        else:
            start_ev0, end_ev0 = _wave_events()
            cache.publish(layer, hits)
            if start_ev0 is not None:
                start_ev0.record()
            self.wave_count += 1
            if _NVTX:
                _nvtx_pop()
            yield  # wave 0 (hits) overlaps the miss copy
            if _NVTX:
                _nvtx_push("ec: publish")
            if end_ev0 is not None:
                end_ev0.record()
                compute_events.append((start_ev0, end_ev0))
            if cuda and miss_event is not None:
                torch.cuda.current_stream().wait_event(miss_event)
            start_ev1, end_ev1 = _wave_events()
            cache.publish(layer, misses)
            if start_ev1 is not None:
                start_ev1.record()
            self.wave_count += 1
            if _NVTX:
                _nvtx_pop()
            yield
            if _NVTX:
                _nvtx_push("ec: post")
            if end_ev1 is not None:
                end_ev1.record()
                compute_events.append((start_ev1, end_ev1))

        # Phase 8 (gated by `_detailed_stats`): close out `moe_forward_ms`
        # (layer-0 entry through this layer's compute end) when this is the
        # pass's last layer. Reuses `self._moe_start_ev`, set at the top of
        # this call when `cur_idx==0`.
        if (
            cuda
            and self._detailed_stats
            and cur_idx == len(self._layer_order) - 1
            and compute_events
        ):
            moe_end_ev = torch.cuda.Event(enable_timing=True)
            moe_end_ev.record()
            self._pending_moe_timing.append((btype, self._moe_start_ev, moe_end_ev))

        if compute_events:
            pending = self._pending_timing.setdefault(layer, deque())
            if pending:
                # Under the old single-slot design (a plain dict entry
                # overwritten each call) this in-flight sample would have
                # been silently discarded rather than retried next time.
                self._timing_would_have_discarded_count[bucket] += 1
            pending.append((bucket, num_tokens, compute_events))

        # Round 7 (P12e): the deferred read. Both waves' kernels are already
        # enqueued, so the predictor's replay -- issued before them and
        # therefore reached first in stream order -- has long completed; the
        # `Event.synchronize()` inside `predict()` waits only for that event,
        # never for the waves recorded after it.
        if fc_fork is not None:
            self._fc_prefetch(cur_idx, fcp, fc_fork)  # this layer's keys still pinned
        if mi_fork is not None:
            self._mi_issue_prefetch(cur_idx, btype, mi_fork, bucket)  # keys still pinned
        if lean:
            # `_issue_prefetch` with no prediction/prefetch: only this counter.
            # No step record: a trace forces detailed stats, which rules out lean.
            self.prefetch_budget_zero[bucket] += 1
            cache.unpin_step()
            self._maybe_log_stats(cur_idx)
            if _NVTX:
                _nvtx_pop()
            return
        if predicted is None:
            predicted = self._predict_upcoming(cur_idx, predict_k, bucket)
            self._stash_prediction(predicted)
        pf_result = self._issue_prefetch(
            bucket, btype, num_tokens, len(misses), predicted, cur_idx
        )
        if cuda:
            done_ev = torch.cuda.Event(enable_timing=True)
            done_ev.record()
            self._last_step_done_ev = done_ev
            self._last_step_bucket = bucket
        cache.unpin_step()
        self._maybe_log_stats(cur_idx)
        step_record = {
            "type": "step",
            "layer": layer,
            "layer_idx": cur_idx,
            "bucket": bucket,
            "btype": btype,
            "num_tokens": num_tokens,
            "hits": len(hits),
            "misses": len(misses),
            "pf_proposed": pf_result[0],
            "pf_fetchable": pf_result[1],
            "pf_issued": pf_result[2],
            "pf_budget": pf_result[3],
        }
        if self._trace_routing:
            step_record["needed"] = needed
        self._trace_write(step_record)
        if _NVTX:
            _nvtx_pop()

    def _enable_native(self, check: bool) -> None:
        """7H N1: see `_GlobalExpertCache.enable_native`. Decode layer-steps
        with a pinned routing readback then take `_iter_native`."""
        cache = self._cache
        assert cache is not None
        if not (self._lean and self.waves == 1 and self._route_bufs is not None
                and not self._fcp_post and not self._fcp_preselect):
            raise ValueError("VLLM_EC_NATIVE needs VLLM_EC_LEAN, waves=1, VLLM_EC_ROUTE_PINNED "
                             "and no FC_PREFETCH_POST / FC_PRESELECT")
        cache.enable_native()
        self._native = cache._native
        self._native_hopt = isinstance(cache.eviction, HorizonOPTEviction) and not isinstance(
            cache.eviction, MoEInfinityForecastEviction)
        if self._fcp_pf_policy:
            self._native.set_pf_victim_policy(True)
        self._native_mil = type(cache.eviction) is MoEInfinityPEAMEviction
        self._native_mi = type(cache.eviction) is MoEInfinityEviction and self._mi is not None
        self._native_fm = type(cache.eviction) is FineMoEEviction
        if self._native_fm and self._finemoe is not None:
            self._finemoe.clear_native_shield = self._fm_clear_shield
            self._fm_bind_queue(self._finemoe)
        self._native_dev = torch.cuda.current_device()
        evs = [torch.cuda.Event() for _ in range(3)]  # demand fork, demand done, prefetch fork
        for ev in evs:
            ev.record()  # creates the CUDA event
        self._nat_ev = tuple(ev.cuda_event for ev in evs) + tuple(evs)
        self._native_check = check
        if check and self._native_hopt:
            pol = cache.eviction
            ref = HorizonOPTEviction()
            ref.bind_num_experts(cache.global_num_experts)
            ref.bind_num_layers(len(self._layer_order))
            pol._shadow = ref
        logger.info("expert-cache 7H N1: native decode layer-steps (%s eviction, check %s)",
                    type(cache.eviction).__name__, check)

    def _iter_native(self, cache: "_GlobalExpertCache", layer: str, cur_idx: int,
                     topk_ids: torch.Tensor,
                     route_host: torch.Tensor | None = None) -> Generator[None, None, None]:
        """7H N1: the lean decode layer-step of `iter_expert_waves` (one
        wave) with its cache work in the native core: pending-prefetch wait,
        hit/miss split, bump, pin, demand load, forecast prefetch, map
        upload. Stats and the 7G guard/gate stay here, unchanged."""
        nat = self._native
        self._route_ev.synchronize()  # type: ignore[union-attr]
        fcp = self._fcp
        if fcp is not None:
            fcp.on_entry(cur_idx, time.perf_counter(), True)
        if _NVTX:
            _nvtx_pop()
            _nvtx_push("ec: control")
        if cache._native_dirty:
            nat.resync()
            cache._native_dirty = False
        mi_nat = self._native_mi
        if mi_nat:
            self._mi_observe(cur_idx, route_host, topk_ids)
        cur = torch._C._cuda_getCurrentRawStream(self._native_dev)
        cache._tick += 1
        tick = cache._tick
        hopt = self._native_hopt
        has_block = not hopt or cache.eviction._mask is not None
        ptr, isz = self._route_ptr[topk_ids.dtype]
        fm = self._native_fm
        fmr = self._finemoe
        if self._native_check and fm:
            self._fm_check_begin(
                cache, cur_idx, self._route_buffer(topk_ids.dtype)[: topk_ids.numel()].numpy())
        n_needed, n_hits, n_misses, used, late, fm_used = nat.begin_layer(
            cur_idx, ptr, topk_ids.numel(), isz, tick, cur,
            (mi_nat or (fcp is not None and has_block)) and not fm, hopt)
        if mi_nat:
            self._mi_stats["pf_used"] += used
        if fm and fmr is not None:
            fmr.stats["prefetch_used"] += fm_used
            if self._native_check:
                self._fm_check_after_begin(cache, cur_idx, fm_used, fcp)
        if self._native_check and hopt and cache.eviction._shadow is not None:
            cache.eviction._shadow.on_step(cur_idx, tick)
        self.hot_hits += n_hits
        self.cold_streamed += n_misses
        bstats = self.bucket_stats["decode"]
        bstats["hits"] += n_hits
        bstats["misses"] += n_misses
        fcp_ok = False
        if fcp is not None:
            st = fcp.stats
            if late:
                st["late_layer_steps"] += 1
            if has_block:  # the Python path's 7G guard
                t_guard = time.perf_counter()
                st["used"] += used
                fcp.on_layer(cur_idx, n_needed, n_misses)
                samples = cache.copy_samples
                while samples and samples[0][2].query():
                    n, t0, t1 = samples.pop(0)
                    fcp.on_copy_sample(n, t0.elapsed_time(t1))
                if n_misses and not samples and st["decode_layer_steps"] % 32 == 0:
                    cache.copy_sample_next = True
                last = self._fcp_last_ev
                inflight = last is not None and not last.query()
                if last is not None and not inflight:
                    self._fcp_last_ev = None
                fcp_ok = fcp.on_inflight(inflight, bool(n_misses))
                if fcp.gate_on:
                    fcp.on_resolved(st["used"], cache.fc_prefetch_wasted)
                    if fcp_ok:
                        fcp_ok = fcp.gate(n_misses)
                st["guard_ms"] += 1e3 * (time.perf_counter() - t_guard)
                st["decode_layer_steps"] += 1
        if _NVTX:
            _nvtx_pop()
            _nvtx_push("ec: load" if n_misses else "ec: load0")
        h_fork, h_done, h_fcfork = self._nat_ev[:3]
        cstats = cache.btype_cache_stats["unclassified"]
        miss_ev = 0
        if n_misses:
            t0 = t1 = None
            h0 = h1 = 0
            if cache.copy_sample_next:
                cache.copy_sample_next = False
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record(cache._copy_stream)  # creates them; re-recorded natively
                t1.record(cache._copy_stream)
                h0, h1 = t0.cuda_event, t1.cuda_event
            if self._native_mil and (self._native_check or cache.alg1_check):
                self._mil_check_victims(nat, cache, n_misses, cur_idx)
            if mi_nat:
                self._mi_push_table(nat, cache)
            n_free, n_vict, wasted = nat.load_misses(cur_idx, tick, cur, h_fork, h_done,
                                                     h0, h1, hopt)
            if n_vict and self._native_mil:
                self._mil_count_call(cache.eviction)
            elif n_vict and mi_nat:
                pol = cache.eviction
                pol.calls += 1
                pol.unpredicted_calls += self._mi_tab is None
            if t0 is not None:
                cache.copy_samples.append((n_misses, t0, t1))
            cstats.free_slots_at_load_sum += n_free
            cstats.free_slots_at_load_count += 1
            if n_vict:
                cstats.loads_with_eviction += 1
                cstats.evictions += n_vict
                cache.evictions_by_bucket["decode"] += n_vict
            cache.fc_prefetch_wasted += wasted
            miss_ev = h_done
        if (mi_nat and self._mi_prefetch and self._mi_armed
                and cur_idx + 1 < len(self._layer_order)):
            self._mi_prefetch_native(nat, cache, cur_idx, cur, h_fcfork, cstats)
        elif fm:
            if fcp_ok and fmr is not None and fmr.searching:
                self._finemoe_prefetch_native(nat, cache, fmr, fcp, cur_idx, tick, cur,
                                              h_fcfork, cstats, fcp.budget(cur_idx))
        elif fcp_ok and self._native_mil:
            self._mil_prefetch_native(nat, cache, fcp, cur_idx, cur, h_fcfork, cstats)
        elif fcp_ok:
            self._fc_prefetch_native(nat, cache, fcp, cur_idx, tick, cur, h_fcfork, cstats)
        if _NVTX:
            _nvtx_pop()
            _nvtx_push("ec: publish")
        if layer not in cache._bound_layers:
            cache.bind_layer(layer)
        nat.publish(cur_idx, cur, miss_ev)
        nbytes = n_misses * cache.per_expert_bytes
        self.bytes_streamed += nbytes
        self.btype_prefetch["unclassified"].bytes_demand += nbytes
        self.wave_count += 1
        if _NVTX:
            _nvtx_pop()
        yield
        if _NVTX:
            _nvtx_push("ec: post")
        nat.end_layer()
        self.prefetch_budget_zero["decode"] += 1
        self._maybe_log_stats(cur_idx)
        if _NVTX:
            _nvtx_pop()

    def _fc_prefetch_native(self, nat, cache, fcp, cur_idx: int, now: int, cur: int,
                            h_fork: int, cstats) -> None:
        """`_fc_prefetch` through the native core (same stats)."""
        st = fcp.stats
        t_host = time.perf_counter()
        n = 0
        budget = fcp.budget(cur_idx)
        if budget <= 0:
            st["zero_budget"] += 1
        else:
            max_tick = self._fcp_max_tick(fcp, cache, cur_idx, now)
            mt = -1 if max_tick is None else max_tick
            ev = self._fcp_next_done_event()
            h = ev.cuda_event
            if not h:
                ev.record(cache._copy_stream)  # creates it
                h = ev.cuda_event
            if self._native_check:
                self._native_check_layer(nat, cache, st, now, budget, max_tick)
            t_load = time.perf_counter()
            nc, n, wasted, ahead, eu, ep, stops, builds = nat.fc_prefetch(
                cur_idx, now, budget, mt, cur, h_fork, h)
            st["load_ms"] += 1e3 * (time.perf_counter() - t_load)
            st["budget_sum"] += budget
            st["budget_layer_steps"] += 1
            st["candidates"] += nc
            if nc:
                st["ahead_ticks_sum"] += ahead
                st["evict_unpredicted"] += eu
                st["evict_predicted"] += ep
                st["stop_no_victim"] += stops
                st["victim_queue_builds"] += builds
                if eu + ep:
                    cstats.evictions += eu + ep
                    cache.evictions_by_bucket["decode"] += eu + ep
                cache.fc_prefetch_wasted += wasted
                st["truncated"] += nc - n
                if n:
                    st["issued"] += n
                    self._fcp_last_ev = ev
        ms = 1e3 * (time.perf_counter() - t_host)
        st["host_ms"] += ms
        if fcp.gate_on:
            fcp.on_plan(ms, n)

    @staticmethod
    def _mil_count_call(pol) -> None:
        """The Python path's `score` counters for one victim pick."""
        pol.calls += 1
        if not pol.has_table:
            pol.unpredicted_calls += 1

    def _mil_prefetch_native(self, nat, cache, fcp, cur_idx: int, cur: int, h_fork: int,
                             cstats) -> None:
        """`_mil_prefetch_issue` through the native core (same keys, victims
        and stats; one batched copy)."""
        pol = cache.eviction
        st = fcp.stats
        t_host = time.perf_counter()
        try:
            nxt = cur_idx + 1
            if nxt >= len(self._layer_order) or not pol.has_table:
                return
            budget = fcp.budget(cur_idx)
            if budget <= 0:
                st["zero_budget"] += 1
                return
            st["budget_sum"] += budget
            st["budget_layer_steps"] += 1
            gids = pol.prefetch_candidates(nxt)
            if self._native_check or cache.alg1_check:
                self._mil_check_prefetch(nat, cache, st, cur_idx, nxt, gids, budget)
            ev = self._fcp_next_done_event()
            h = ev.cuda_event
            if not h:
                ev.record(cache._copy_stream)  # creates it
                h = ev.cuda_event
            t_load = time.perf_counter()
            nc, n, n_free, n_vict, wasted = nat.mil_prefetch(cur_idx, nxt, gids, budget, cur,
                                                            h_fork, h)
            st["candidates"] += nc
            if not n:
                return
            st["truncated"] += nc - n
            st["load_ms"] += 1e3 * (time.perf_counter() - t_load)
            st["issued"] += n
            cstats.free_slots_at_load_sum += n_free
            cstats.free_slots_at_load_count += 1
            if n_vict:
                self._mil_count_call(pol)
                cstats.loads_with_eviction += 1
                cstats.evictions += n_vict
                cache.evictions_by_bucket["decode"] += n_vict
            cache.fc_prefetch_wasted += wasted
            nbytes = n * cache.per_expert_bytes
            self.prefetch_loaded += n
            self.bucket_stats["decode"]["prefetch_loaded"] += n
            self.bytes_streamed += nbytes
            self.btype_prefetch["unclassified"].bytes_prefetch += nbytes
            self._fcp_last_ev = ev
        finally:
            st["host_ms"] += 1e3 * (time.perf_counter() - t_host)

    def _finemoe_prefetch_native(self, nat, cache, fmr, fcp, cur_idx: int, now: int,
                                 cur: int, h_fork: int, cstats, budget: int) -> None:
        """`_finemoe_prefetch` through the native core: the candidates are
        still `fmr.queue.top` (Python); evictions, admissions, the batched
        copy, the pending batch and the shield are the core's. Same stats as
        `_finemoe_prefetch_issue` + `load()`."""
        t_in = time.perf_counter()
        st = fmr.stats
        st["prefetch_layer_steps"] += 1
        try:
            if budget <= 0:
                return
            ev = self._fcp_next_done_event()
            h = ev.cuda_event
            if not h:
                ev.record(cache._copy_stream)  # creates it
                h = ev.cuda_event
            if self._fm_queue_native:
                ref = None
                if self._native_check:
                    E = cache.global_num_experts
                    resident = np.zeros(len(self._layer_order) * E, bool)
                    resident[cache._slot_key_id[cache._occ_mask]] = True
                    ref = fmr.queue.top(cur_idx, resident, budget)
                kid, n, n_free, n_vict, wasted = nat.fm_queue_prefetch(
                    cur_idx, budget, now, cur, h_fork, h)
                if ref is not None:
                    fcs = self._fcp.stats if self._fcp is not None else st
                    fcs["native_check_queue_calls"] += 1
                    if kid.tolist() != ref.tolist():
                        fcs["native_check_queue_diff"] += 1
                if not len(kid):
                    return
            else:
                E = cache.global_num_experts
                resident = self._fm_resident
                if resident is None:
                    resident = self._fm_resident = np.zeros(len(self._layer_order) * E, bool)
                resident[:] = False
                resident[cache._slot_key_id[cache._occ_mask]] = True
                kid = fmr.queue.top(cur_idx, resident, budget)
                if not len(kid):
                    return
                n, n_free, n_vict, wasted = nat.fm_prefetch(kid, now, cur, h_fork, h)
                fmr.queue.discard(kid)
            if self._native_check:
                self._fm_check_shield.update(int(k) for k in kid)
            st["prefetch_truncated"] += len(kid) - n
            if not n:
                return
            cstats.free_slots_at_load_sum += n_free
            cstats.free_slots_at_load_count += 1
            if n_vict:
                cstats.loads_with_eviction += 1
                cstats.evictions += n_vict
                cache.evictions_by_bucket["decode"] += n_vict
            cache.fc_prefetch_wasted += wasted
            st["prefetch_issued"] += n
            self._fcp_last_ev = ev
        finally:
            st["host_prefetch_ms"] += 1e3 * (time.perf_counter() - t_in)

    def _fm_bind_queue(self, runtime) -> None:
        """Phase 4e (VLLM_FINEMOE_QUEUE_NATIVE=1): the core reads the prefetch
        queue's arrays in place and picks `queue.top` itself."""
        q = getattr(runtime, "queue", None)
        if not self._fm_queue_native_env or q is None or self._native is None:
            self._fm_queue_native = False
            return
        nat: Any = self._native
        nat.set_fm_queue(q._p.reshape(-1), q._pending.reshape(-1))
        self._fm_queue_native = True

    def _fm_clear_shield(self) -> None:
        nat: Any = self._native
        nat.clear_shield()
        self._fm_check_shield.clear()

    # -- VLLM_EC_NATIVE_CHECK for FineMoE: freq upkeep per layer-step, the
    # shield and its use count against a Python shadow, and every 64th
    # layer-step the key -> slot table and the slot freq mirror.
    def _fm_check_begin(self, cache, cur_idx: int, route: np.ndarray) -> None:
        E = cache.global_num_experts
        g = np.unique(route).astype(np.int64)
        layer = self._layer_order[cur_idx]
        self._fm_chk_needed = g
        self._fm_chk_pre = [cache.freq._d.get((layer, int(x)), 0) for x in g]
        self._fm_chk_res = [cache.key_to_slot.get((layer, int(x))) is not None for x in g]
        self._fm_chk_kids = g + cur_idx * E

    def _fm_check_after_begin(self, cache, cur_idx: int, fm_used: int, fcp) -> None:
        st = fcp.stats
        st["native_check_calls"] += 1
        E = cache.global_num_experts
        layer = self._layer_order[cur_idx]
        bad_f = 0
        for x, pre in zip(self._fm_chk_needed.tolist(), self._fm_chk_pre):
            key = (layer, x)
            f = cache.freq._d.get(key)
            slot = cache.key_to_slot.get(key)
            if f != pre + 1 or (slot is not None and cache._slot_freq[slot] != f):
                bad_f += 1
        if bad_f:
            st["native_check_freq_diff"] += 1
        sh = self._fm_check_shield
        done = {k for k in sh if k // E == cur_idx}
        need_res = {int(k) for k, r in zip(self._fm_chk_kids.tolist(), self._fm_chk_res) if r}
        if len(done & need_res) != fm_used:
            st["native_check_used_diff"] += 1
        sh -= done
        if st["native_check_calls"] % 64 == 1:
            nat: Any = self._native
            if sorted(sh) != nat.shield_kids().tolist():
                st["native_check_shield_diff"] += 1
            exp = np.full(len(self._layer_order) * E, -1, np.int32)
            idx = cache._layer_idx_of
            for (lname, g), slot in cache.key_to_slot.items():
                exp[idx[lname] * E + g] = slot
            if not np.array_equal(exp, nat.key_slot()):
                st["native_check_slot_diff"] += 1
            occ = np.flatnonzero(cache._occ_mask)
            want = [cache.freq._d.get(cache.slot_to_key[s], 0) for s in occ.tolist()]
            if not np.array_equal(cache._slot_freq[occ], np.asarray(want, np.float64)):
                st["native_check_freq_mirror_diff"] += 1

    def _mi_push_table(self, nat, cache) -> None:
        """Paper MoE-Infinity on the native core: hand over the predictor's
        current Algorithm 1 table (rebuilt per layer; None = no prediction =
        least recently used), before a load that may evict."""
        mi = self._mi
        assert mi is not None
        parts = mi.score_parts()  # finalizes a pending match first
        if mi.version != self._mi_tab_ver:
            # the core scores the keys it scans from the pEAM (`set_peam`),
            # value for value `ptable`'s entries, without building the table
            if parts is None:
                nat.clear_ptab()
                self._mi_tab = None
            else:
                nat.set_peam(*parts, mi.eps)
                self._mi_tab = parts[0]
            self._mi_tab_ver = mi.version
        if self._native_check:
            st = cache.alg1_check_stats
            st["mi_native_check_calls"] += 1
            kid = cache._slot_key_id[np.flatnonzero(cache._occ_mask)]
            if not np.array_equal(nat.mil_scores(kid, 0), mi.keep_score(kid)):
                st["mi_native_score_diff"] += 1

    def _mi_prefetch_native(self, nat, cache, cur_idx: int, cur: int, h_fork: int,
                            cstats) -> None:
        """`_mi_issue_prefetch` through the native core: the same keys (each
        decode request's top-8 of the next layer, resident ones skipped, no
        budget) and Algorithm 1 victims; one batched copy."""
        mi = self._mi
        assert mi is not None
        st = self._mi_stats
        t0 = time.perf_counter()
        st["pf_layer_steps"] += 1
        gids = mi.prefetch_candidates()
        if len(gids):
            self._mi_push_table(nat, cache)
            nxt = cur_idx + 1
            if self._native_check:
                E = cache.global_num_experts
                k2s = cache.key_to_slot
                name = self._layer_order[nxt]
                ref = [nxt * E + g for g in gids.tolist() if (name, g) not in k2s]
                if nat.mil_peek_prefetch(nxt, gids, len(gids)).tolist() != ref:
                    cache.alg1_check_stats["mi_native_cand_diff"] += 1
            ev = self._fcp_next_done_event()
            h = ev.cuda_event
            if not h:
                ev.record(cache._copy_stream)  # creates it
                h = ev.cuda_event
            t1 = time.perf_counter()
            st["pf_cand_ms"] += 1e3 * (t1 - t0)
            _, n, n_free, n_vict, wasted = nat.mil_prefetch(cur_idx, nxt, gids, len(gids), cur,
                                                           h_fork, h)
            if n:
                st["pf_loads"] += 1
                st["pf_load_ms"] += 1e3 * (time.perf_counter() - t1)
                st["pf_issued"] += n
                cstats.free_slots_at_load_sum += n_free
                cstats.free_slots_at_load_count += 1
                if n_vict:
                    pol = cache.eviction
                    pol.calls += 1
                    pol.unpredicted_calls += self._mi_tab is None
                    cstats.loads_with_eviction += 1
                    cstats.evictions += n_vict
                    cache.evictions_by_bucket["decode"] += n_vict
                cache.fc_prefetch_wasted += wasted
                nbytes = n * cache.per_expert_bytes
                self.prefetch_loaded += n
                self.bytes_streamed += nbytes
                self.btype_prefetch["unclassified"].bytes_prefetch += nbytes
        st["pf_host_ms"] += 1e3 * (time.perf_counter() - t0)

    def _mil_check_victims(self, nat, cache, n_load: int, cur_idx: int) -> None:
        """Check mode (VLLM_EC_NATIVE_CHECK / VLLM_EC_MI_FC_CHECK): the
        victims the native core is about to take for `n_load` admissions,
        through the Algorithm 1 self-check (`alg1_check_stats`), and the
        native scores of every resident key bitwise against `_scores`."""
        pol = cache.eviction
        st = cache.alg1_check_stats
        sl = np.flatnonzero(cache._occ_mask)
        kid = cache._slot_key_id[sl]
        if pol.has_table and not np.array_equal(nat.mil_scores(kid, cur_idx),
                                                pol._scores(kid, cur_idx)):
            st["native_score_diff"] += 1
        need = n_load - (cache.pool_experts - int(sl.size))
        if need <= 0:
            return
        slots = nat.mil_peek_victims(need, cur_idx).tolist()
        cache._alg1_selfcheck([cache.slot_to_key[s] for s in slots], pol, False, cur_idx)

    def _mil_check_prefetch(self, nat, cache, st, cur_idx: int, nxt: int, gids: np.ndarray,
                            budget: int) -> None:
        """Check mode: the native prefetch keys against `_mil_prefetch_issue`'s
        list, then its victims (`_mil_check_victims`); every 64th call the
        native key -> slot table against `key_to_slot`."""
        E = cache.global_num_experts
        k2s = cache.key_to_slot
        name = self._layer_order[nxt]
        ref = [nxt * E + g for g in gids.tolist() if (name, g) not in k2s][:budget]
        got = nat.mil_peek_prefetch(nxt, gids, budget).tolist()
        st["native_check_calls"] += 1
        if got != ref:
            st["native_check_cand_diff"] += 1
        if st["native_check_calls"] % 64 == 1:
            exp = np.full(len(self._layer_order) * E, -1, np.int32)
            idx = cache._layer_idx_of
            for (layer, g), slot in k2s.items():
                exp[idx[layer] * E + g] = slot
            if not np.array_equal(exp, nat.key_slot()):
                st["native_check_slot_diff"] += 1
        if got:
            self._mil_check_victims(nat, cache, len(got), cur_idx)

    def _native_check_layer(self, nat, cache, st, now: int, budget: int,
                            max_tick: int | None) -> None:
        """VLLM_EC_NATIVE_CHECK: the native prefetch candidates and q1/q2
        against the Python reference (`fc_prefetch_candidates` over a shadow
        `HorizonOPTEviction` fed the same installs and layer-steps), and
        every 64th call the native key -> slot table against `key_to_slot`."""
        pol = cache.eviction
        st["native_check_calls"] += 1
        ref = getattr(pol, "_shadow", None)
        if ref is not None and ref._q1 is not None:
            if not (np.array_equal(pol._q1, ref._q1, equal_nan=True)
                    and np.array_equal(pol._q2, ref._q2, equal_nan=True)):
                st["native_check_q_diff"] += 1
        kid, tk = fc_prefetch_candidates(pol._q1, now, self._fcp_resident_mask(cache), budget,
                                         max_tick)
        k2, t2 = nat.peek_candidates(now, budget, -1 if max_tick is None else max_tick)
        if kid.tolist() != k2.tolist() or tk.tolist() != t2.tolist():
            st["native_check_cand_diff"] += 1
        if st["native_check_calls"] % 64 == 1:
            E = cache.global_num_experts
            exp = np.full(len(self._layer_order) * E, -1, np.int32)
            idx = cache._layer_idx_of
            for (layer, g), slot in cache.key_to_slot.items():
                exp[idx[layer] * E + g] = slot
            if not np.array_equal(exp, nat.key_slot()):
                st["native_check_slot_diff"] += 1

    def _issue_prefetch(
        self,
        bucket: str,
        btype: str,
        num_tokens: int,
        num_misses: int,
        predicted: list[Key],
        cur_layer_idx: int,
    ) -> tuple[int, int, int, int]:
        """Issue speculative prefetch for `predicted`, budgeted by
        `_transfer_budget`. Returns `(pf_proposed, pf_fetchable, pf_issued,
        budget)` for the caller's trace record; the same values also feed
        `btype_prefetch`'s cumulative satisfaction/usefulness stats
        (Phase 8, stats-only -- see `_BTypePrefetchStats`).
        """
        assert self._cache is not None
        pstats = self.btype_prefetch[btype]
        # `predicted` is the single per-step predictor query (priority order,
        # upcoming layers only -- current/past layers are stale by construction
        # and never enqueued; cyclic near the end of a pass, see
        # `_upcoming_layers`). Its set is the eviction-protection horizon.
        horizon = set(predicted)
        pf_proposed = len(predicted)
        # `pf_fetchable`: predicted AND not already resident -- the honest
        # denominator for "were the prefetch requests satisfied" (unlike
        # `pf_proposed`, which during prefill is a constant: P7.3 bypasses
        # the predictor and proposes every expert of the upcoming layer
        # unconditionally). Computed independent of `budget` so it reflects
        # true candidate demand, not how much of it the loop below got to.
        # Gated by `_detailed_stats` (Phase 8): the set-diff itself is cheap,
        # but it's one more thing on the decode critical path with nothing to
        # show for it when nothing is consuming these stats.
        if self._detailed_stats:
            pf_fetchable = len(horizon - self._cache.key_to_slot.keys())
            pstats.pf_proposed_sum += pf_proposed
            pstats.pf_fetchable_sum += pf_fetchable
        else:
            pf_fetchable = 0

        budget = self._transfer_budget(bucket, num_tokens, num_misses)
        pf_issued = 0
        if budget <= 0 or self.prefetch_horizon == 0:
            self.prefetch_budget_zero[bucket] += 1
        else:
            self.prefetch_budget_sum[bucket] += budget
            self.prefetch_budget_count[bucket] += 1
            pstats.pf_budget_sum += budget
            pstats.pf_budget_count += 1
            queue: deque[Key] = deque(predicted)
            batch: list[Key] = []
            while queue and len(batch) < budget:
                key = queue.popleft()
                if self._cache.is_resident(*key):  # promote-on-hit / already there
                    continue
                batch.append(key)
            # Disambiguate WHY the loop stopped: candidates ran out first (more
            # transfer budget would not have helped this step) vs the budget
            # ceiling was hit while candidates remained (more budget WOULD help).
            if queue:
                self.prefetch_budget_limited[bucket] += 1
            else:
                self.prefetch_queue_exhausted[bucket] += 1
            pf_issued = len(batch)
            if batch:
                ev = self._cache.load(
                    batch,
                    horizon,
                    cur_layer_idx,
                    bucket,
                    source="prefetch",
                    btype=btype,
                )
                self.prefetch_loaded += len(batch)
                self.bucket_stats[bucket]["prefetch_loaded"] += len(batch)
                nbytes = len(batch) * self._cache.per_expert_bytes
                self.bytes_streamed += nbytes
                pstats.bytes_prefetch += nbytes
                if ev is not None:
                    self._pending_prefetch.append((ev, frozenset(batch)))

        if self._detailed_stats:
            pstats.pf_issued_sum += pf_issued
            if pf_fetchable == 0:
                pstats.sat_na += 1
            else:
                r = pf_issued / pf_fetchable
                pstats.sat_ratio_sum += r
                pstats.sat_ratio_count += 1
                pstats.sat_histogram[min(9, int(r * 10))] += 1
                if r >= 1.0:
                    pstats.sat_full += 1
                elif r <= 0.0:
                    pstats.sat_none += 1
                if r >= 0.5:
                    pstats.sat_ge_half += 1
        return pf_proposed, pf_fetchable, pf_issued, budget

    def _fc_prefetch(
        self, cur_idx: int, fcp: _FcPrefetchState, fork: "torch.cuda.Event"
    ) -> None:
        """7G: prefetch what the in-force forecast expects (every drafted
        step, or the next `fcp.ahead` layer-steps), nearest first, up to this
        layer-step's copy budget; victims: unpredicted experts (LRU), then
        experts predicted for a later iteration than the target's, farthest
        first, else stop. Own event per batch (compute waits on it only
        through `_wait_for_pending_prefetch`, for keys it uses)."""
        cache = self._cache
        assert cache is not None
        pol = cache.eviction
        if isinstance(pol, MoEInfinityPEAMEviction):
            st = fcp.stats
            t_host = time.perf_counter()
            try:
                self._mil_prefetch_issue(cur_idx, fcp, cache, pol, st, fork)
            finally:
                st["host_ms"] += 1e3 * (time.perf_counter() - t_host)
            return
        q1 = getattr(pol, "_q1", None)
        if q1 is None:
            return
        st = fcp.stats
        t_host = time.perf_counter()
        issued0 = st["issued"]
        if _NVTX:
            _nvtx_push("ec: fc_prefetch")
        try:
            self._fc_prefetch_issue(cur_idx, fcp, cache, q1, st, fork)
        finally:
            if _NVTX:
                _nvtx_pop()
            ms = 1e3 * (time.perf_counter() - t_host)
            st["host_ms"] += ms
            if fcp.gate_on:
                fcp.on_plan(ms, int(st["issued"] - issued0))

    def _fcp_max_tick(self, fcp, cache, cur_idx: int, now: int) -> int | None:
        L = len(self._layer_order)
        max_tick = None
        if not fcp.allow_next(cache.pool_experts):
            max_tick = now - cur_idx + L - 1  # this iteration's last layer
        if fcp.ahead > 0:
            max_tick = min(now + fcp.ahead, max_tick if max_tick is not None else now + fcp.ahead)
        return max_tick

    def _fcp_resident_mask(self, cache) -> np.ndarray:
        resident = np.zeros(len(self._layer_order) * cache.global_num_experts, dtype=bool)
        resident[cache._slot_key_id[cache._occ_mask]] = True
        return resident

    _FCP_PRESELECT_SLACK = 8

    def _fc_preselect(self, cur_idx: int) -> None:
        """7H: the candidate scan of `_fc_prefetch_issue`, run before the
        routing readback wait (host idle while the GPU runs the layer's
        attention) for the tick this layer-step will have after `bump`.
        Replicates `HorizonOPTEviction.on_step`'s swap of the previous layer's
        just-passed keys; skipped when `on_step` will recompute the block
        (layer 0, or a stale block). Keys this layer's demand load makes
        resident are dropped at issue; keys its evictions make non-resident
        are not added (VLLM_EC_FC_PRESELECT_CHECK counts the difference)."""
        self._fcp_pre = None
        cache, fcp = self._cache, self._fcp
        assert cache is not None and fcp is not None
        pol = cache.eviction
        q1 = getattr(pol, "_q1", None)
        if q1 is None or cur_idx == 0:
            return
        budget = fcp.budget(cur_idx)
        if budget <= 0:
            return
        t0 = time.perf_counter()
        L, E = len(self._layer_order), cache.global_num_experts
        now = cache._tick + 1
        rec = pol._recomputed_at
        if now - rec >= L:
            return
        pl = pol._prev_layer
        q = q1
        if pl is not None and now > rec:
            sl = slice(pl * E, (pl + 1) * E)
            done = q1[sl] == HorizonOPTEviction._OFF - (now - 1)
            if done.any():
                q = q1.copy()
                np.copyto(q[sl], pol._q2[sl], where=done)
        kid, tk = fc_prefetch_candidates(
            q, now, self._fcp_resident_mask(cache), budget + self._FCP_PRESELECT_SLACK,
            self._fcp_max_tick(fcp, cache, cur_idx, now),
        )
        self._fcp_pre = (now, kid, tk, rec)
        st = fcp.stats
        st["preselect_ms"] += 1e3 * (time.perf_counter() - t0)
        st["preselect_calls"] += 1

    def _fc_prefetch_issue(self, cur_idx, fcp, cache, q1, st, fork) -> None:
        budget = fcp.budget(cur_idx)
        pre, self._fcp_pre = self._fcp_pre, None
        if budget <= 0:
            st["zero_budget"] += 1
            return
        order, E, now = self._layer_order, cache.global_num_experts, cache._tick
        if (pre is not None and pre[0] == now
                and pre[3] == cache.eviction._recomputed_at):
            k2s = cache.key_to_slot
            keep = [i for i, k in enumerate(pre[1].tolist()) if (order[k // E], k % E) not in k2s]
            kid, tk = pre[1][keep][:budget], pre[2][keep][:budget]
            st["preselect_used"] += 1
            if self._fcp_preselect_check:
                kid2, tk2 = fc_prefetch_candidates(
                    q1, now, self._fcp_resident_mask(cache), budget,
                    self._fcp_max_tick(fcp, cache, cur_idx, now))
                if kid.tolist() != kid2.tolist():
                    st["preselect_diff"] += 1
                    st["preselect_diff_keys"] += len(set(kid2.tolist()) ^ set(kid.tolist()))
        else:
            if self._fcp_preselect:
                st["preselect_fallback"] += 1
            kid, tk = fc_prefetch_candidates(
                q1, now, self._fcp_resident_mask(cache), budget,
                self._fcp_max_tick(fcp, cache, cur_idx, now))
        L = len(order)
        st["budget_sum"] += budget
        st["budget_layer_steps"] += 1
        st["candidates"] += len(kid)
        if not len(kid):
            return
        keys = [(order[k // E], k % E) for k in kid.tolist()]
        st["ahead_ticks_sum"] += int(tk.sum()) - now * len(tk)
        t_load = time.perf_counter()
        ev = self._fcp_next_done_event()
        pol = cache.eviction
        if isinstance(pol, MoEInfinityForecastEviction):
            # PLAN Phase 5 U5: lowest Algorithm 1 score first; a key may evict
            # only a victim scoring <= its own score (else the batch stops)
            if not (cache._lean_stats and not cache._stateful_policies):
                raise RuntimeError("moe_infinity_fc prefetch needs the lean path (VLLM_EC_LEAN=1)")
            loaded = cache.fc_prefetch_load(
                keys, pol.keep_score(kid).tolist(), self._fcp_next_victim_alg1, fork, ev
            )
        elif cache._lean_stats and not cache._stateful_policies:
            floor = fc_prefetch_victim_floor(tk, now, cur_idx, L).tolist()
            if (self._fcp_vq_i >= len(self._fcp_vq)
                    or cache._tick - self._fcp_vq_tick >= L):
                if self._fcp_pf_policy:
                    self._fcp_build_victims_policy()
                else:
                    self._fcp_build_victims(q1)
            nxt = (self._fcp_next_victim_policy if self._fcp_pf_policy
                   else lambda f: self._fcp_next_victim(q1, f))
            loaded = cache.fc_prefetch_load(keys, floor, nxt, fork, ev)
        else:
            floor = fc_prefetch_victim_floor(tk, now, cur_idx, L).tolist()
            got = cache.load(
                keys, _NO_HORIZON, cur_idx, "decode", source="prefetch",
                spare_until=dict(zip(keys, floor)), done_event=ev, fork_event=fork,
            )
            # non-lean `load()` records its own (timing) event: track that one
            loaded = [] if got is None else [k for k in keys if k in k2s]
            ev = got
        st["load_ms"] += 1e3 * (time.perf_counter() - t_load)
        if not loaded:
            st["truncated"] += len(keys)
            return
        st["truncated"] += len(keys) - len(loaded)
        st["issued"] += len(loaded)
        cache.fc_prefetch_unused.update(loaded)
        self._pending_prefetch.append((ev, frozenset(loaded)))
        self._fcp_last_ev = ev

    def _mil_prefetch_issue(self, cur_idx, fcp, cache, pol, st, fork) -> None:
        """MI-L (PLAN L7): the paper's prefetch -- each request's top-8 experts
        of layer l+1 by pEAM, union ordered by the summed pEAM, resident ones
        skipped, none after the last layer (O6) -- capped by the 7G budget;
        victims exactly like a demand load (Algorithm 1, O4)."""
        nxt = cur_idx + 1
        if nxt >= len(self._layer_order) or not pol.has_table:
            return
        budget = fcp.budget(cur_idx)
        if budget <= 0:
            st["zero_budget"] += 1
            return
        name = self._layer_order[nxt]
        k2s = cache.key_to_slot
        cand = [(name, g) for g in pol.prefetch_candidates(nxt).tolist() if (name, g) not in k2s]
        st["budget_sum"] += budget
        st["budget_layer_steps"] += 1
        st["candidates"] += len(cand)
        if not cand:
            return
        keys = cand[:budget]
        st["truncated"] += len(cand) - len(keys)
        t_load = time.perf_counter()
        ev = cache.load(
            keys, _NO_HORIZON, cur_idx, "decode", source="prefetch",
            done_event=self._fcp_next_done_event(), fork_event=fork,
        )
        st["load_ms"] += 1e3 * (time.perf_counter() - t_load)
        st["issued"] += len(keys)
        cache.fc_prefetch_unused.update(keys)
        nbytes = len(keys) * cache.per_expert_bytes
        self.prefetch_loaded += len(keys)
        self.bucket_stats["decode"]["prefetch_loaded"] += len(keys)
        self.bytes_streamed += nbytes
        self.btype_prefetch["unclassified"].bytes_prefetch += nbytes
        if ev is not None:
            self._pending_prefetch.append((ev, frozenset(keys)))
            self._fcp_last_ev = ev

    _FCP_VQ_LEN = 128

    def _fcp_build_victims(self, q1: np.ndarray) -> None:
        """Prefetch victim queue over unpinned residents: the `_FCP_VQ_LEN`
        least recently used unpredicted ones, oldest first, then -- only when
        that covers every unpredicted one -- the `_FCP_VQ_LEN` predicted ones
        with the farthest next tick, farthest first. `_fcp_next_victim`
        re-checks each against the live state, so a stale queue is safe."""
        c = self._cache
        assert c is not None
        t_vq = time.perf_counter()
        n = self._FCP_VQ_LEN
        slots = np.flatnonzero(c._occ_mask & ~c._pinned_mask)
        kid = c._slot_key_id[slots]
        q = q1[kid]
        un = np.isnan(q)
        us, uk = slots[un], kid[un]
        lu = c._slot_last_used[us]
        if len(lu) > n:
            part = np.argpartition(lu, n - 1)[:n]
            us, uk, lu = us[part], uk[part], lu[part]
        o = np.argsort(lu, kind="stable")
        nan = float("nan")
        vq = [(s, k, u, nan) for s, k, u in zip(us[o].tolist(), uk[o].tolist(), lu[o].tolist())]
        if un.sum() <= n:
            ps, pk, pq = slots[~un], kid[~un], q[~un]  # smaller q = farther tick
            if len(pq) > n:
                part = np.argpartition(pq, n - 1)[:n]
                ps, pk, pq = ps[part], pk[part], pq[part]
            o = np.argsort(pq, kind="stable")
            vq += [(s, k, -1.0, x) for s, k, x in zip(ps[o].tolist(), pk[o].tolist(), pq[o].tolist())]
        self._fcp_vq = vq
        self._fcp_vq_i = 0
        self._fcp_vq_tick = c._tick
        if self._fcp is not None:
            self._fcp.stats["victim_queue_builds"] += 1
            self._fcp.stats["vq_ms"] += 1e3 * (time.perf_counter() - t_vq)

    def _fcp_next_victim(self, q1: np.ndarray, floor: int) -> int:
        """Next queued slot still holding the same unpinned key, which is
        unpredicted and unused since the build, or predicted for the same
        tick >= `floor` (the 7G victim rule); -1 when the next predicted
        entry is below `floor` (so is every later one: stop) or the queue is
        spent after one rebuild at this layer-step."""
        c = self._cache
        assert c is not None
        st = self._fcp.stats if self._fcp is not None else defaultdict(float)
        off = HorizonOPTEviction._OFF
        while True:
            vq, i = self._fcp_vq, self._fcp_vq_i
            while i < len(vq):
                slot, kid, lu, q = vq[i]
                if q == q and off - q < floor:
                    self._fcp_vq_i = i
                    st["stop_no_victim"] += 1
                    return -1
                i += 1
                if not (c._occ_mask[slot] and not c._pinned_mask[slot]
                        and c._slot_key_id[slot] == kid):
                    continue
                if q != q:  # unpredicted when queued
                    if c._slot_last_used[slot] == lu and q1[kid] != q1[kid]:
                        self._fcp_vq_i = i
                        st["evict_unpredicted"] += 1
                        return slot
                elif q1[kid] == q:
                    self._fcp_vq_i = i
                    st["evict_predicted"] += 1
                    return slot
            self._fcp_vq_i = i
            if self._fcp_vq_tick == c._tick:
                st["stop_no_victim"] += 1
                return -1
            self._fcp_build_victims(q1)

    def _fcp_demand_order(self, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per resident slot: `HorizonOPTEviction.score` (the demand order), the
        tier (0 unforecast, 1 soft, 2 top-8) and the predicted step (0 for
        unforecast); Python-path policy tables (the native core has its own)."""
        c = self._cache
        assert c is not None
        pol = c.eviction
        kid = c._slot_key_id[slots]
        lu = c._slot_last_used[slots].astype(np.float64)
        tier = np.zeros(len(slots), np.int64)
        tick = np.zeros(len(slots), np.int64)
        if getattr(pol, "_q1", None) is None:
            return lu, tier, tick
        off = HorizonOPTEviction._OFF
        q = pol._q1[kid]
        sc = np.fmax(q, lu)
        top = ~np.isnan(q)
        if getattr(pol, "_s1", None) is not None:
            sv = pol._s1[kid]
            with np.errstate(invalid="ignore"):
                soft = ~np.isnan(sv) & ~(q >= sv)
            sc = np.where(soft, _FC_SOFT - pol._c1[kid] * _FC_CODE_STEP + lu, sc)
            top &= ~soft
            tier[soft] = 1
            tick[soft] = (off - sv[soft]).astype(np.int64)
        tier[top] = 2
        tick[top] = (off - q[top]).astype(np.int64)
        return sc, tier, tick

    def _fcp_build_victims_policy(self) -> None:
        """Prefetch victim queue in the demand-eviction order (VLLM_EC_FC_PF_VICTIM
        =policy, native `build_victims_policy`): the 2 * `_FCP_VQ_LEN` unpinned
        residents with the lowest demand scores, lowest first, ties lower slot."""
        c = self._cache
        assert c is not None
        slots = np.flatnonzero(c._occ_mask & ~c._pinned_mask)
        sc, tier, tick = self._fcp_demand_order(slots)
        o = np.lexsort((slots, sc))[: 2 * self._FCP_VQ_LEN]
        kid = c._slot_key_id[slots]
        self._fcp_vq = [(int(slots[i]), int(kid[i]), float(sc[i]), int(tier[i]), int(tick[i]))
                        for i in o]
        self._fcp_vq_i = 0
        self._fcp_vq_tick = c._tick
        if self._fcp is not None:
            self._fcp.stats["victim_queue_builds"] += 1

    def _fcp_next_victim_policy(self, floor: int) -> int:
        """Next queued slot still holding the same unpinned key with the same
        demand score and predicted step; a top-8 entry predicted before `floor`
        stops the queue (every later one is nearer), a soft one is skipped
        (soft entries are ordered by code, not step); -1 also when the queue is
        spent after one rebuild at this layer-step."""
        c = self._cache
        assert c is not None
        st = self._fcp.stats if self._fcp is not None else defaultdict(float)
        while True:
            vq, i = self._fcp_vq, self._fcp_vq_i
            while i < len(vq):
                slot, kid, sc, tier, tick = vq[i]
                if tier == 2 and tick < floor:
                    self._fcp_vq_i = i
                    st["stop_no_victim"] += 1
                    return -1
                i += 1
                if tier == 1 and tick < floor:
                    continue
                if not (c._occ_mask[slot] and not c._pinned_mask[slot]
                        and c._slot_key_id[slot] == kid):
                    continue
                s2, _, t2 = self._fcp_demand_order(np.array([slot]))
                if s2[0] != sc or t2[0] != tick:
                    continue
                self._fcp_vq_i = i
                st["evict_unpredicted" if tier == 0 else "evict_predicted"] += 1
                st[f"pf_victims_tier{tier}"] += 1
                return slot
            self._fcp_vq_i = i
            if self._fcp_vq_tick == c._tick:
                st["stop_no_victim"] += 1
                return -1
            self._fcp_build_victims_policy()

    def _fcp_build_victims_alg1(self) -> None:
        """MI-fc prefetch victim queue: the `_FCP_VQ_LEN` unpinned residents
        with the lowest Algorithm 1 scores, ties least recently used first
        (exact order, `_smallest_lex`); rebuilt at every layer-step and table
        install, so the order is the live one at the batch's start."""
        c = self._cache
        assert c is not None
        pol = c.eviction
        assert isinstance(pol, MoEInfinityForecastEviction)
        t_vq = time.perf_counter()
        slots = np.flatnonzero(c._occ_mask & ~c._pinned_mask)
        kid = c._slot_key_id[slots]
        sc = pol.keep_score(kid)
        picks = _GlobalExpertCache._smallest_lex(
            None, sc, c._slot_last_used[slots], min(self._FCP_VQ_LEN, len(slots))
        )
        self._fcp_vq = [(int(slots[i]), int(kid[i]), float(sc[i])) for i in picks]
        self._fcp_vq_i = 0
        self._fcp_vq_tick = c._tick
        self._fcp_vq_ver = pol.version
        if self._fcp is not None:
            self._fcp.stats["victim_queue_builds"] += 1
            self._fcp.stats["vq_ms"] += 1e3 * (time.perf_counter() - t_vq)

    def _fcp_next_victim_alg1(self, floor: float) -> int:
        """Next queued slot still holding the same unpinned key if its score
        is <= `floor` (the prefetched key's score); -1 otherwise (every later
        entry scores at least as high: stop) or when the queue is spent."""
        c = self._cache
        assert c is not None
        pol = c.eviction
        assert isinstance(pol, MoEInfinityForecastEviction)
        st = self._fcp.stats if self._fcp is not None else defaultdict(float)
        if self._fcp_vq_tick != c._tick or self._fcp_vq_ver != pol.version:
            self._fcp_build_victims_alg1()
        vq, i = self._fcp_vq, self._fcp_vq_i
        while i < len(vq):
            slot, kid, sc = vq[i]
            if not (c._occ_mask[slot] and not c._pinned_mask[slot]
                    and c._slot_key_id[slot] == kid):
                i += 1
                continue
            self._fcp_vq_i = i
            if sc > floor:
                st["stop_no_victim"] += 1
                return -1
            self._fcp_vq_i = i + 1
            st["evict_alg1"] += 1
            return slot
        self._fcp_vq_i = i
        st["stop_no_victim"] += 1
        return -1

    def _fcp_next_done_event(self) -> "torch.cuda.Event":
        """Ring of completion events for prefetch batches (one per layer-step
        at most; a batch completes within about a layer, far inside the ring)."""
        ring = self._fcp_done_ring
        if len(ring) < 256:
            ring.append(torch.cuda.Event())
            return ring[-1]
        self._fcp_done_i = (self._fcp_done_i + 1) % len(ring)
        return ring[self._fcp_done_i]

    def _bucket_metrics(self, bucket: str) -> dict[str, float]:
        s = self.bucket_stats[bucket]
        needed = s["hits"] + s["misses"]
        fetches = s["misses"] + s["prefetch_loaded"]
        return {
            "hits": s["hits"],
            "misses": s["misses"],
            "prefetch_loaded": s["prefetch_loaded"],
            "hit_rate": s["hits"] / needed if needed else 0.0,
            "prefetch_ratio": s["prefetch_loaded"] / fetches if fetches else 0.0,
        }

    def _budget_diagnostics(self, bucket: str) -> dict[str, float]:
        """Why prefetch stayed low this run: `budget_zero` (no slack was ever
        computed -- more transfer budget headroom wouldn't exist to use),
        `queue_exhausted` (candidates ran out before the budget did -- more
        budget would NOT help), `budget_limited` (the budget ceiling was hit
        while candidates remained -- more budget WOULD help), and the mean
        computed `budget` (in experts) across the calls where it was positive.
        """
        zero = self.prefetch_budget_zero[bucket]
        exhausted = self.prefetch_queue_exhausted[bucket]
        limited = self.prefetch_budget_limited[bucket]
        count = self.prefetch_budget_count[bucket]
        return {
            "budget_zero": zero,
            "queue_exhausted": exhausted,
            "budget_limited": limited,
            "avg_budget": (
                self.prefetch_budget_sum[bucket] / count if count else 0.0
            ),
        }

    def _timing_diagnostics(self, bucket: str) -> dict[str, float]:
        """Accuracy diagnostics for the compute-time input to
        `_transfer_budget`: how many samples resolved and fed the EMA, how
        often the OLD single-slot design would have silently discarded an
        in-flight sample instead of retrying it (see `_consume_timing` and
        its write site), and the EMA's current value."""
        resolved = self._timing_resolved_count[bucket]
        would_discard = self._timing_would_have_discarded_count[bucket]
        return {
            "resolved": resolved,
            "would_have_discarded": would_discard,
            "would_have_discarded_rate": (
                would_discard / resolved if resolved else 0.0
            ),
            "current_ema_ms_per_token": self._layer_time_ema[bucket] or 0.0,
            "current_last_wave_ema_ms_per_token": (
                self._last_wave_time_ema[bucket] or 0.0
            ),
            "gap_resolved": self._gap_resolved_count[bucket],
            "current_gap_ema_ms": self._layer_gap_ema[bucket] or 0.0,
        }

    def _transfer_calibration_stats(self) -> dict[str, float]:
        """Accuracy diagnostics for the transfer-time input to
        `_transfer_budget`: the once-at-startup PCIe calibration, the live
        lifetime average, the P7.5 fitted fixed/marginal regression terms,
        and the value `_transfer_budget` actually uses (see
        `_effective_t_per_expert_ms`) -- these can differ since the EMA
        weights recent samples more than the lifetime average does, and the
        regression's marginal term further removes the fixed-cost bias
        `elapsed / n` folds into the plain EMA."""
        cache = self._cache
        real_count = cache.real_transfer_expert_count if cache else 0
        return {
            "startup_ms_per_expert": self._t_per_expert_ms,
            "real_avg_ms_per_expert": (
                cache.real_transfer_ms_sum / real_count if cache and real_count else 0.0
            ),
            "fitted_marginal_ms_per_expert": (
                cache._transfer_marginal_ms_ema if cache else None
            )
            or 0.0,
            "fitted_fixed_ms": (cache._transfer_fixed_ms_ema if cache else None) or 0.0,
            "effective_ms_per_expert": self._effective_t_per_expert_ms(),
            "real_sample_experts": real_count,
        }

    def _btype_metrics(self, btype: str) -> dict:
        """Phase 8: the full per-`btype` (3-way: prefill_only/mixed/
        decode_only, plus unclassified) statistics block -- hit/miss
        decomposition, prefetch provenance and satisfaction, predictor
        quality, eviction pressure, and iteration/moe_forward timing. See
        `_BTypeCacheStats`/`_BTypePrefetchStats`/`_BTypeTimingStats` for what
        each field means and where it's accumulated."""
        cache = self._cache
        cstats = (
            cache.btype_cache_stats.get(btype, _BTypeCacheStats())
            if cache is not None
            else _BTypeCacheStats()
        )
        pstats = self.btype_prefetch.get(btype, _BTypePrefetchStats())
        tstats = self.btype_timing.get(btype, _BTypeTimingStats())
        per_expert_bytes = cache.per_expert_bytes if cache is not None else 0

        hits = (
            cstats.hits_from_prefetch + cstats.hits_from_demand + cstats.hits_from_warm
        )
        misses = cstats.miss_compulsory + cstats.miss_capacity
        needed = hits + misses
        first_hits = cstats.first_hits_from_prefetch + cstats.first_hits_from_demand
        pf_used_wasted = cstats.pf_used + cstats.pf_wasted
        sat_denom = pstats.sat_ratio_count

        return {
            "passes": self._btype_counts.get(btype, 0),
            "unique_experts_touched": len(self.btype_unique_experts.get(btype, ())),
            "hits": hits,
            "misses": misses,
            "hit_rate": hits / needed if needed else 0.0,
            "miss_compulsory": cstats.miss_compulsory,
            "miss_capacity": cstats.miss_capacity,
            "miss_capacity_share": cstats.miss_capacity / misses if misses else 0.0,
            "hits_from_prefetch": cstats.hits_from_prefetch,
            "hits_from_demand": cstats.hits_from_demand,
            "hits_from_warm": cstats.hits_from_warm,
            "hit_prefetch_ratio": (
                cstats.hits_from_prefetch / hits if hits else 0.0
            ),
            "first_hits_from_prefetch": cstats.first_hits_from_prefetch,
            "first_hits_from_demand": cstats.first_hits_from_demand,
            "first_hit_prefetch_ratio": (
                cstats.first_hits_from_prefetch / first_hits if first_hits else 0.0
            ),
            "pf_proposed_sum": pstats.pf_proposed_sum,
            "pf_fetchable_sum": pstats.pf_fetchable_sum,
            "pf_issued_sum": pstats.pf_issued_sum,
            "avg_pf_budget": (
                pstats.pf_budget_sum / pstats.pf_budget_count
                if pstats.pf_budget_count
                else 0.0
            ),
            "sat_full": pstats.sat_full,
            "sat_none": pstats.sat_none,
            "sat_ge_half": pstats.sat_ge_half,
            "sat_na": pstats.sat_na,
            "sat_full_rate": pstats.sat_full / sat_denom if sat_denom else 0.0,
            "sat_none_rate": pstats.sat_none / sat_denom if sat_denom else 0.0,
            "sat_ge_half_rate": pstats.sat_ge_half / sat_denom if sat_denom else 0.0,
            "sat_mean_ratio": pstats.sat_ratio_sum / sat_denom if sat_denom else 0.0,
            "sat_histogram": list(pstats.sat_histogram),
            "pf_used": cstats.pf_used,
            "pf_wasted": cstats.pf_wasted,
            "pf_precision": (
                cstats.pf_used / pf_used_wasted if pf_used_wasted else 0.0
            ),
            "pf_avg_lead_ticks": (
                cstats.pf_lead_ticks_sum / cstats.pf_lead_ticks_count
                if cstats.pf_lead_ticks_count
                else 0.0
            ),
            "pred_recall": (
                pstats.pred_recall_sum / pstats.pred_count
                if pstats.pred_count
                else 0.0
            ),
            "pred_precision": (
                pstats.pred_precision_sum / pstats.pred_count
                if pstats.pred_count
                else 0.0
            ),
            "pred_count": pstats.pred_count,
            "evictions": cstats.evictions,
            "evictions_of_horizon": cstats.evictions_of_horizon,
            "evictions_of_prefetched_unused": cstats.evictions_of_prefetched_unused,
            "refetch_within_pass": cstats.refetch_within_pass,
            "loads_with_eviction": cstats.loads_with_eviction,
            "avg_free_slots_at_load": (
                cstats.free_slots_at_load_sum / cstats.free_slots_at_load_count
                if cstats.free_slots_at_load_count
                else 0.0
            ),
            "bytes_demand": pstats.bytes_demand,
            "bytes_prefetch": pstats.bytes_prefetch,
            "bytes_wasted": cstats.pf_wasted * per_expert_bytes,
            "iteration_ms": {
                "count": tstats.iter_count,
                "mean": (
                    tstats.iter_sum_ms / tstats.iter_count if tstats.iter_count else 0.0
                ),
                "min": tstats.iter_min_ms if tstats.iter_count else 0.0,
                "max": tstats.iter_max_ms,
                "histogram": list(tstats.iter_hist),
            },
            "moe_forward_ms": {
                "count": tstats.moe_count,
                "mean": (
                    tstats.moe_sum_ms / tstats.moe_count if tstats.moe_count else 0.0
                ),
                "min": tstats.moe_min_ms if tstats.moe_count else 0.0,
                "max": tstats.moe_max_ms,
                "histogram": list(tstats.moe_hist),
            },
        }

    def get_stats(self) -> dict:
        return {
            "hot_hits": self.hot_hits,
            "cold_streamed": self.cold_streamed,
            "prefetch_loaded": self.prefetch_loaded,
            "waves": self.wave_count,
            "predictor_prof": dict(getattr(self.predictor, "prof", {})),
            "horizon_protect": {
                "enabled": self.horizon_protect,
                "saves": getattr(self._cache, "horizon_saves", 0),
                "calls": getattr(self._cache, "horizon_save_calls", 0),
            },
            "adaptive_waves": {
                "mode": self.waves,
                "split_ms": self._wave_split_ms,
                "chose_two": dict(self._adaptive_waves_count),
                "chose_one": dict(self._adaptive_single_count),
            },
            "bytes_streamed": self.bytes_streamed,
            "hit_rate": (
                self.hot_hits / (self.hot_hits + self.cold_streamed)
                if (self.hot_hits + self.cold_streamed)
                else 0.0
            ),
            "prefill": {
                **self._bucket_metrics("prefill"),
                **self._budget_diagnostics("prefill"),
                **self._timing_diagnostics("prefill"),
            },
            "decode": {
                **self._bucket_metrics("decode"),
                **self._budget_diagnostics("decode"),
                **self._timing_diagnostics("decode"),
            },
            "transfer_calibration": self._transfer_calibration_stats(),
            "btype_counts": dict(self._btype_counts),
            "btype": {bt: self._btype_metrics(bt) for bt in BTYPES},
        }

    # -- agents_horizon_opt_MTP --------------------------------------------
    def attach_forecast(self, runtime) -> None:
        """Hook a `mtp_forecast.ForecastRuntime` into the layer-step path.
        Its forecast events go into the routing trace stream (PLAN D11)."""
        self._forecast_rt = runtime
        if self._trace_path:
            runtime.manager.write_event = self._trace_write

    def attach_finemoe(self, runtime) -> None:
        """agents/paper_mlsys/finemoe: hook a `FineMoERuntime` in; its `p`
        goes into the decode eviction policy, which must be `finemoe`."""
        ev = self._cache.eviction if self._cache is not None else self.eviction
        if not isinstance(ev, FineMoEEviction):
            raise ValueError(
                "VLLM_FINEMOE_STORE needs --expert-cache-eviction-policy finemoe"
            )
        if self._cache is None or self._cache.freq_decay != 1.0:
            raise ValueError("FineMoE's freq is a lifetime count (C1): freq_decay=1")
        if not isinstance(self._fcp, _FineMoEPrefetchBudget):
            raise ValueError("FineMoE prefetch budget not set up (needs CUDA)")
        runtime.policy = ev
        self._finemoe = runtime
        if self._native_fm:
            runtime.clear_native_shield = self._fm_clear_shield
            self._fm_bind_queue(runtime)

    def finemoe_begin_prefetch(self) -> None:
        """D7 + D13 at step start (semantic predictions, layers 0..d-1): as
        many copies as the measured step-start -> layer-0 window fits."""
        fmr, fcp = self._finemoe, self._fcp
        self._fm_t_begin = time.perf_counter()
        if fmr is None or fcp is None or not fmr.searching or self._fm_w0 is None:
            return
        if self._fcp_last_ev is not None and not self._fcp_last_ev.query():
            fmr.stats["prefetch_skipped_inflight"] += 1
            return
        budget = max(0, int(self._fm_w0 / max(fcp.ms_per_expert, 1e-6)))
        fmr.stats["begin0_budget_sum"] += budget
        if self._native_fm:
            cache, nat = self._cache, self._native
            assert cache is not None
            if cache._native_dirty:
                nat.resync()
                cache._native_dirty = False
            self._finemoe_prefetch_native(
                nat, cache, fmr, fcp, -1, cache._tick,
                torch._C._cuda_getCurrentRawStream(self._native_dev), self._nat_ev[2],
                cache.btype_cache_stats["unclassified"], budget)
        else:
            fork = torch.cuda.Event()
            fork.record()
            self._finemoe_prefetch(-1, budget, fork)
        self._fm_t_begin = time.perf_counter()

    def _finemoe_prefetch(self, cur_idx: int, budget: int, fork) -> None:
        """Issue up to `budget` queued FineMoE prefetches for layers after
        `cur_idx`, highest `p / (l - l_now)` first. Victims: the decode
        policy's lowest `p * freq`, never this step's pinned keys; shielded
        keys only as the last resort (C3)."""
        fmr = self._finemoe
        assert fmr is not None
        t_in = time.perf_counter()
        try:
            self._finemoe_prefetch_issue(cur_idx, budget, fork)
        finally:
            fmr.stats["host_prefetch_ms"] += 1e3 * (time.perf_counter() - t_in)

    def _finemoe_prefetch_issue(self, cur_idx: int, budget: int, fork) -> None:
        cache, fmr = self._cache, self._finemoe
        assert cache is not None and fmr is not None
        fmr.stats["prefetch_layer_steps"] += 1
        if budget <= 0:
            return
        E = cache.global_num_experts
        resident = self._fm_resident
        if resident is None:
            resident = self._fm_resident = np.zeros(len(self._layer_order) * E, bool)
        resident[:] = False
        resident[cache._slot_key_id[cache._occ_mask]] = True
        kid = fmr.queue.top(cur_idx, resident, budget)
        if not len(kid):
            return
        order = self._layer_order
        keys = [(order[k // E], k % E) for k in kid.tolist()]
        ev = self._fcp_next_done_event()
        # one `_foreach_copy_` launch, as V4p's `fc_prefetch_load`
        got = cache.load(
            keys, fmr.shield, max(cur_idx, 0), "decode", source="prefetch",
            done_event=ev, fork_event=fork, foreach=True,
        )
        k2s = cache.key_to_slot
        loaded = [k for k in keys if k in k2s]
        fmr.queue.discard(kid)
        fmr.stats["prefetch_truncated"] += len(keys) - len(loaded)
        if not loaded or got is None:
            return
        fmr.stats["prefetch_issued"] += len(loaded)
        fmr.shield.update(loaded)
        self._pending_prefetch.append((got, frozenset(loaded)))
        self._fcp_last_ev = got

    def attach_finemoe_capture(self, capture) -> None:
        capture.bind(len(self._layer_index))
        self._finemoe_capture = capture

    def forecast_sink(self):
        """The decode policy, if it consumes forecasts (`on_forecast`)."""
        ev = self._cache.eviction if self._cache is not None else self.eviction
        return ev if hasattr(ev, "on_forecast") else None

    def forecast_tick(self) -> int:
        return self._cache._tick if self._cache is not None else 0

    def resident_key_mask(self) -> np.ndarray:
        """Phase 7B gate: bool per key id (`layer * E + expert`, the forecast
        key layout) -- True iff the expert is resident in the GPU pool now."""
        c = self._cache
        assert c is not None
        m = np.zeros(len(c._layer_idx_of) * c.global_num_experts, dtype=bool)
        m[c._slot_key_id[c._occ_mask]] = True
        return m

    def set_step_has_prefill(self, has_prefill: bool) -> None:
        """Phase 7: with verified drafts every decode request runs 1 + K
        rows, so `max_query_len > 1` no longer marks a prefill; the runner
        sets the real split before each forward."""
        self._runner_has_prefill = has_prefill

    @property
    def moe_infinity_active(self) -> bool:
        return self._mi is not None

    def mi_begin_step(
        self, layout: list[tuple[str, int, bool]], finished: list[str]
    ) -> None:
        """MoE-Infinity: this forward's batch layout in row order (request id,
        rows, is decode) and the requests finished since the last forward
        (their decode rEAMs enter the EAMC). Prompt-including steps use the
        prefill policy and only trace (PLAN Q6)."""
        assert self._mi is not None
        self._mi.begin_step(layout, finished)
        self._mi_rows = sum(n for _, n, _ in layout)
        self._mi_next_layer = 0
        self._mi_armed = bool(layout)
        if layout:
            self._runner_has_prefill = not self._mi.decode_only
        self._mi_stats["steps"] += 1

    def _mi_observe(
        self, cur_idx: int, route_host: torch.Tensor | None, topk_ids: torch.Tensor
    ) -> None:
        """Feed this layer's routing (already on the host, B2) to the
        predictor. A forward the runner did not announce (warm-up, profiling)
        or a layer out of order disarms it and clears the prediction."""
        mi = self._mi
        assert mi is not None
        num_tokens = topk_ids.shape[0]
        if not (self._mi_armed and cur_idx == self._mi_next_layer
                and num_tokens >= self._mi_rows):
            if self._mi_armed or mi.layout:
                self._mi_stats["desync"] += self._mi_armed
                mi.begin_step([])
                self._mi_armed = False
            return
        t0 = time.perf_counter()
        host = route_host.numpy() if route_host is not None else topk_ids.cpu().numpy()
        obs = mi.observe_layer_eager if self._mi_eager else mi.observe_layer
        obs(cur_idx, host.reshape(num_tokens, -1)[: self._mi_rows])
        self._mi_next_layer += 1
        if self._mi_next_layer == len(self._layer_order):
            self._mi_armed = False
        self._mi_stats["observe_ms"] += 1e3 * (time.perf_counter() - t0)
        self._mi_stats["layer_steps"] += 1

    def _mi_issue_prefetch(
        self, cur_idx: int, btype: str, fork: "torch.cuda.Event", bucket: str = "decode"
    ) -> None:
        """PLAN Q4/O4: each decode request's top-8 experts of the next layer by
        pEAM, no copy budget, victims by Algorithm 1 like a demand load. Issued
        after this layer's compute launch, ordered by `fork` (recorded before
        it), so the copies overlap this layer's compute."""
        cache, mi = self._cache, self._mi
        assert cache is not None and mi is not None
        t0 = time.perf_counter()
        st = self._mi_stats
        nxt = self._layer_order[cur_idx + 1]
        k2s = cache.key_to_slot
        keys = [(nxt, g) for g in mi.prefetch_candidates().tolist() if (nxt, g) not in k2s]
        st["pf_layer_steps"] += 1
        if keys:
            t1 = time.perf_counter()
            st["pf_cand_ms"] += 1e3 * (t1 - t0)
            st["pf_loads"] += 1
            ev = cache.load(
                keys, set(), cur_idx, bucket, source="prefetch", btype=btype,
                done_event=self._fcp_next_done_event(), fork_event=fork,
            )
            st["pf_load_ms"] += 1e3 * (time.perf_counter() - t1)
            if ev is not None:
                self._pending_prefetch.append((ev, frozenset(keys)))
            cache.fc_prefetch_unused.update(keys)
            st["pf_issued"] += len(keys)
            nbytes = len(keys) * cache.per_expert_bytes
            self.prefetch_loaded += len(keys)
            self.bytes_streamed += nbytes
            self.btype_prefetch[btype].bytes_prefetch += nbytes
        st["pf_host_ms"] += 1e3 * (time.perf_counter() - t0)

    def note_batch(self, num_decode: int, num_prefill: int) -> None:
        """Per-iteration batch composition from the runner (PLAN D10)."""
        if num_prefill == 0:
            self._step_kinds["decode"] += 1
            self._decode_batch_hist[num_decode] += 1
        elif num_decode == 0:
            self._step_kinds["prefill"] += 1
        else:
            self._step_kinds["mixed"] += 1
        self._basic_dirty = True

    def basic_stats(self) -> dict:
        cache = self._cache
        out = {
            "hot_hits": self.hot_hits,
            "cold_streamed": self.cold_streamed,
            "prefetch_loaded": self.prefetch_loaded,
            "bucket": {b: dict(v) for b, v in self.bucket_stats.items()},
            "tick": cache._tick if cache is not None else 0,
            "passes": self._pass_count,
            "evictions_by_bucket": dict(cache.evictions_by_bucket) if cache else {},
            "evictions_of_forecast": cache.evictions_of_forecast if cache else 0,
            "decode_batch_hist": dict(sorted(self._decode_batch_hist.items())),
            "step_kinds": dict(self._step_kinds),
        }
        if self._fcp is not None and cache is not None:
            out["fc_prefetch"] = {
                **self._fcp.summary(),
                "wasted": cache.fc_prefetch_wasted,
                "copy_ms": cache.fc_prefetch_copy_ms,
                "unused_resident": len(cache.fc_prefetch_unused),
            }
        if self._finemoe is not None:
            out["finemoe"] = {**self._finemoe.summary(), "w0_ms": self._fm_w0}
        ev = cache.eviction if cache is not None else None
        if getattr(ev, "soft_installs", 0):
            out["soft_tier"] = {"installs": ev.soft_installs}
            if self._native is not None:
                pool, soft, top8 = self._native.tier_victims()
                out["soft_tier"]["demand_victims"] = {
                    "unpredicted": pool, "soft": soft, "top8": top8}
                pool, soft, top8 = self._native.pf_tier_victims()
                out["soft_tier"]["prefetch_victims_policy_queue"] = {
                    "unpredicted": pool, "soft": soft, "top8": top8}
        if hasattr(ev, "shadow_calls"):
            out["shadow_calls"] = ev.shadow_calls
        if self._mi is not None and cache is not None:
            out["moe_infinity"] = {
                **self._mi_stats,
                "predictor": dict(self._mi.stats),
                "eamc_size": self._mi.eamc.size,
                "eamc_replacements": self._mi.eamc.replacements,
                "policy_calls": getattr(ev, "calls", 0),
                "policy_unpredicted_calls": getattr(ev, "unpredicted_calls", 0),
                "pf_wasted": cache.fc_prefetch_wasted,
                "pf_unused_resident": len(cache.fc_prefetch_unused),
                "self_check": dict(cache.alg1_check_stats),
            }
        if isinstance(ev, MoEInfinityForecastEviction) and cache is not None:
            out["moe_infinity_fc"] = {
                "table_installs": ev.installs,
                "bad_row_sums": ev.bad_row_sums,
                "policy_calls": ev.calls,
                "policy_unpredicted_calls": ev.unpredicted_calls,
                "self_check": dict(cache.alg1_check_stats),
            }
        rt = self._forecast_rt
        if rt is not None:
            rt.drain_stall_timers()
            out["forecast"] = rt.manager.summary()
        return out

    def _dump_basic_stats(self) -> None:
        path = self._basic_stats_path
        try:
            # the dumper thread and flush_outputs (engine thread) both write
            tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
            with open(tmp, "w") as f:
                json.dump(self.basic_stats(), f, indent=2, default=str)
            os.replace(tmp, path)
        except Exception:
            logger.exception("[ExpertCacheOffloader] failed to dump basic stats")

    def _start_basic_stats_thread(self) -> None:
        import threading

        def loop() -> None:
            while True:
                time.sleep(0.25)
                if self._basic_dirty:
                    self._basic_dirty = False
                    self._dump_basic_stats()

        threading.Thread(target=loop, name="expert-cache-basic-stats", daemon=True).start()

    def _dump_stats_json(self) -> None:
        """Atomically (write-then-rename) rewrite `get_stats()` to
        `VLLM_EXPERT_CACHE_STATS_JSON` (PLAN §4). Unlike the atexit-only
        final log line, this survives a SIGTERM-killed server: it is
        rewritten periodically from `_maybe_log_stats`, not only at exit."""
        if not self._stats_json_path:
            return
        try:
            tmp_path = f"{self._stats_json_path}.tmp.{os.getpid()}"
            with open(tmp_path, "w") as f:
                json.dump(self.get_stats(), f, indent=2, default=str)
            os.replace(tmp_path, self._stats_json_path)
        except Exception:
            logger.exception("[ExpertCacheOffloader] failed to dump stats JSON")

    def _trace_write(self, record: dict) -> None:
        """Append one JSONL record to `VLLM_EXPERT_CACHE_TRACE` (PLAN §4),
        buffered and flushed every `_TRACE_FLUSH_EVERY` records. No-op (zero
        overhead beyond the env lookup already cached in `__init__`) unless
        the env var is set."""
        if not self._trace_path:
            return
        record.setdefault("pass", self._pass_count)
        self._trace_buffer.append(json.dumps(record, default=str))
        if len(self._trace_buffer) >= self._TRACE_FLUSH_EVERY:
            self._flush_trace()

    def _flush_trace(self) -> None:
        if not self._trace_path or not self._trace_buffer:
            return
        try:
            with open(self._trace_path, "a") as f:
                f.write("\n".join(self._trace_buffer) + "\n")
            self._trace_buffer.clear()
        except Exception:
            logger.exception("[ExpertCacheOffloader] failed to flush trace")

    def _maybe_log_stats(self, cur_idx: int) -> None:
        """Emit a periodic stats line once per forward pass (layer 0 marks a new
        pass), so a long benchmark run's log has a running trail of bucketed
        hit-rate / prefetch-ratio without waiting for shutdown. Also
        (Phase 8) periodically rewrites the JSON stats snapshot, on the same
        cadence -- see `_dump_stats_json`."""
        if cur_idx != 0:
            return
        self._pass_count += 1
        if self._pass_count % self._STATS_LOG_INTERVAL == 0:
            self._log_stats_line()
            self._dump_stats_json()

    def _log_stats_line(self) -> None:
        pf, dc = self._bucket_metrics("prefill"), self._bucket_metrics("decode")
        logger.info(
            "[ExpertCacheOffloader] stats (pass=%d) "
            "prefill+decode: hits=%d misses=%d prefetch=%d hit_rate=%.3f "
            "prefetch_ratio=%.3f | decode: hits=%d misses=%d prefetch=%d "
            "hit_rate=%.3f prefetch_ratio=%.3f",
            self._pass_count,
            pf["hits"], pf["misses"], pf["prefetch_loaded"],
            pf["hit_rate"], pf["prefetch_ratio"],
            dc["hits"], dc["misses"], dc["prefetch_loaded"],
            dc["hit_rate"], dc["prefetch_ratio"],
        )
        dbg = self._budget_diagnostics("decode")
        logger.info(
            "[ExpertCacheOffloader] prefetch budget (pass=%d) decode: "
            "budget_zero=%d queue_exhausted=%d budget_limited=%d avg_budget=%.2f",
            self._pass_count,
            dbg["budget_zero"], dbg["queue_exhausted"], dbg["budget_limited"],
            dbg["avg_budget"],
        )
        td = self._timing_diagnostics("decode")
        xfer = self._transfer_calibration_stats()
        logger.info(
            "[ExpertCacheOffloader] timing accuracy (pass=%d) decode: "
            "resolved=%d would_have_discarded=%d (rate=%.3f) "
            "ema_ms_per_tok=%.4f last_wave_ms_per_tok=%.4f "
            "gap_ema_ms=%.4f (gap_resolved=%d) | "
            "transfer: startup_ms_per_expert=%.4f "
            "real_avg_ms_per_expert=%.4f fitted_marginal_ms_per_expert=%.4f "
            "fitted_fixed_ms=%.4f effective_ms_per_expert=%.4f (n=%d)",
            self._pass_count,
            td["resolved"], td["would_have_discarded"],
            td["would_have_discarded_rate"], td["current_ema_ms_per_token"],
            td["current_last_wave_ema_ms_per_token"],
            td["current_gap_ema_ms"], td["gap_resolved"],
            xfer["startup_ms_per_expert"], xfer["real_avg_ms_per_expert"],
            xfer["fitted_marginal_ms_per_expert"], xfer["fitted_fixed_ms"],
            xfer["effective_ms_per_expert"], xfer["real_sample_experts"],
        )
        for bt in BTYPES:
            bm = self._btype_metrics(bt)
            if bm["passes"] == 0 and bm["hits"] == 0 and bm["misses"] == 0:
                continue
            logger.info(
                "[ExpertCacheOffloader] btype=%s (pass=%d) passes=%d "
                "unique_experts_touched=%d "
                "hits=%d misses=%d hit_rate=%.3f miss_compulsory=%d "
                "miss_capacity=%d hit_prefetch_ratio=%.3f "
                "pf_precision=%.3f sat_full_rate=%.3f sat_none_rate=%.3f "
                "sat_na=%d pred_recall=%.3f pred_precision=%.3f "
                "evictions=%d evictions_of_horizon=%d "
                "iteration_ms_mean=%.3f (n=%d) moe_forward_ms_mean=%.3f (n=%d)",
                bt, self._pass_count, bm["passes"], bm["unique_experts_touched"],
                bm["hits"], bm["misses"], bm["hit_rate"], bm["miss_compulsory"],
                bm["miss_capacity"], bm["hit_prefetch_ratio"],
                bm["pf_precision"], bm["sat_full_rate"], bm["sat_none_rate"],
                bm["sat_na"], bm["pred_recall"], bm["pred_precision"],
                bm["evictions"], bm["evictions_of_horizon"],
                bm["iteration_ms"]["mean"], bm["iteration_ms"]["count"],
                bm["moe_forward_ms"]["mean"], bm["moe_forward_ms"]["count"],
            )

    def flush_outputs(self) -> None:
        """Flush the trace, mask sidecar and stats JSON. Called by the runner
        on token-less steps (the engine went idle): a SIGTERM-stopped server
        never reaches the atexit handler below."""
        rt = self._forecast_rt
        if rt is not None:
            rt.flush_dump()
            if rt.manager.sidecar is not None:
                rt.manager.sidecar.flush()
        self._flush_trace()
        self._dump_stats_json()
        if self._basic_stats_path:
            # the dumper thread may have written mid-pass (dirty is set at
            # layer 0); idle is the only point the final counters are exact
            self._dump_basic_stats()

    def _log_final_stats(self) -> None:
        # Registered via atexit; never let shutdown-time logging raise.
        if self._finemoe_capture is not None:
            try:
                self._finemoe_capture.close()
            except Exception:
                logger.exception("finemoe capture: close failed")
        try:
            logger.info("[ExpertCacheOffloader] final stats:")
            self._log_stats_line()
            self._dump_stats_json()
            if self._basic_stats_path:
                self._dump_basic_stats()
            rt = self._forecast_rt
            if rt is not None and rt.manager.sidecar is not None:
                rt.manager.sidecar.flush()
            if rt is not None:
                rt.write_checksum()
            self._flush_trace()
        except Exception:
            pass

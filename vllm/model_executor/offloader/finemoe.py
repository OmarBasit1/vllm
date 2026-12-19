# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FineMoE (arXiv:2502.05370 v2) expert-map store, searches and prefetch
selection. Pure numpy, shared by the live engine and offline replay.

Contract: `agents/paper_mlsys/finemoe/PLAN.md`. Layers and experts are
0-indexed here: the paper's layer `l` is index `l - 1`, so the semantic search
predicts layers `0..d-1` and the trajectory search, after observing layers
`0..m`, predicts layer `m + d`.

* `ExpertMapStore`: (embedding, 40 x 256 gate distributions) per past
  iteration; when full, a new entry replaces the most redundant one (RDY,
  section 4.4).
* `ExpertMapStore.semantic_search` (Eq. 4) and `TrajectorySearch` (Eq. 5,
  exact and incremental over layers).
* `select_prefetch` (Eqs. 6-8) and `combine_requests` (batch > 1, PLAN C5).
* `FineMoEPredictor`: one iteration's searches and selections.
* `PrefetchQueue`: pending prefetches ordered by `p / (l - l_now)`.

The eviction keep-score `p * freq` is `FineMoEEviction` in `expert_cache.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

NUM_LAYERS = 40
NUM_EXPERTS = 256
EMBED_DIM = 2048
TOP_K = 8
PREFETCH_DISTANCE = 6
STORE_CAPACITY = 1000

_EPS = 1e-12
# fp32 softmax rows sum to 1 within ~1e-6; this only rejects non-distributions.
_SUM_ATOL = 1e-4


def _unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), _EPS)


class ExpertMapStore:
    """Bounded store of (semantic embedding, expert map) pairs.

    Embeddings are kept unit-normalized (only cosines are ever needed);
    `_prefix_norm[c, m]` is the L2 norm of entry `c`'s layers `0..m` laid end
    to end, the trajectory-cosine denominator after observing layer `m`.
    `version` increases on every insert.
    """

    def __init__(
        self,
        capacity: int = STORE_CAPACITY,
        num_layers: int = NUM_LAYERS,
        num_experts: int = NUM_EXPERTS,
        embed_dim: int = EMBED_DIM,
        distance: int = PREFETCH_DISTANCE,
    ) -> None:
        if min(capacity, num_layers, num_experts, embed_dim) < 1:
            raise ValueError("store dimensions and capacity must be positive")
        if not 1 <= distance < num_layers:
            raise ValueError(f"distance must be in [1, {num_layers}), got {distance}")
        self.capacity = capacity
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.embed_dim = embed_dim
        self.distance = distance
        self.size = 0
        self.version = 0
        self._emb: np.ndarray = np.zeros((capacity, embed_dim), np.float32)
        self._maps: np.ndarray = np.zeros(
            (capacity, num_layers, num_experts), np.float32
        )
        self._prefix_norm: np.ndarray = np.zeros((capacity, num_layers), np.float64)

    @property
    def semantic_weight(self) -> float:
        """`d / L`, the semantic share of RDY (the trajectory share is
        `(L - d) / L`)."""
        return self.distance / self.num_layers

    @property
    def embeddings(self) -> np.ndarray:
        return self._emb[: self.size]

    @property
    def maps(self) -> np.ndarray:
        return self._maps[: self.size]

    @property
    def prefix_norms(self) -> np.ndarray:
        return self._prefix_norm[: self.size]

    def check_maps(self, maps: np.ndarray) -> np.ndarray:
        """`maps` as float32 `(..., L, J)` probability rows, or ValueError."""
        m = np.asarray(maps, dtype=np.float32)
        if m.shape[-2:] != (self.num_layers, self.num_experts):
            raise ValueError(
                f"expected (..., {self.num_layers}, {self.num_experts}) maps, "
                f"got {m.shape}"
            )
        if not np.isfinite(m).all() or (m < 0).any():
            raise ValueError("expert maps must be finite and nonnegative")
        if not np.allclose(m.sum(-1, dtype=np.float64), 1.0, atol=_SUM_ATOL):
            raise ValueError("every expert-map row must sum to 1")
        return m

    def _check_embeds(self, embeds: np.ndarray) -> np.ndarray:
        e = np.asarray(embeds)
        if e.shape[-1] != self.embed_dim or not np.isfinite(e).all():
            raise ValueError(
                f"expected finite (..., {self.embed_dim}) embeddings, got {e.shape}"
            )
        return e

    def semantic_search(self, embeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Eq. 4: best entry by embedding cosine for each of `B` embeddings.

        Returns `(scores (B,) in [-1, 1], indices (B,))`; ties go to the lowest
        index (PLAN C6). The store must not be empty.
        """
        if self.size == 0:
            raise ValueError("semantic search on an empty store")
        e = _unit_rows(self._check_embeds(embeds).reshape(-1, self.embed_dim))
        sims = e.astype(np.float32) @ self.embeddings.T
        idx = sims.argmax(-1)
        scores = sims[np.arange(len(idx)), idx].astype(np.float64)
        return np.clip(scores, -1.0, 1.0), idx

    def redundancy(self, embed: np.ndarray, emap: np.ndarray) -> np.ndarray:
        """RDY of one new (embedding, map) against every stored entry:
        `(d/L) * semantic cosine + ((L-d)/L) * cosine of the full flattened
        maps` (section 4.4)."""
        n = self.size
        e = _unit_rows(self._check_embeds(embed).reshape(self.embed_dim))
        sem = self._emb[:n] @ e.astype(np.float32)
        flat = self.check_maps(emap).reshape(-1)
        traj = (self._maps[:n].reshape(n, -1) @ flat).astype(np.float64)
        traj /= np.maximum(np.linalg.norm(flat) * self._prefix_norm[:n, -1], _EPS)
        w = self.semantic_weight
        return w * sem.astype(np.float64) + (1.0 - w) * traj

    def insert(self, embed: np.ndarray, emap: np.ndarray) -> int:
        """Append, or replace the most redundant entry when full (ties: lowest
        index). Returns the row written."""
        m = self.check_maps(emap)
        if self.size < self.capacity:
            idx = self.size
            self.size += 1
        else:
            idx = int(self.redundancy(embed, m).argmax())
        e = self._check_embeds(embed).reshape(self.embed_dim)
        self._emb[idx] = _unit_rows(e)
        self._maps[idx] = m
        self._prefix_norm[idx] = np.sqrt(
            np.cumsum(np.square(m, dtype=np.float64).sum(-1))
        )
        self.version += 1
        return idx

    def insert_batch(self, embeds: np.ndarray, maps: np.ndarray) -> list[int]:
        """Insert `B` entries one after another, each seeing the previous ones
        (released code's order; PLAN C8)."""
        embeds = self._check_embeds(embeds).reshape(-1, self.embed_dim)
        maps = self.check_maps(maps).reshape(-1, self.num_layers, self.num_experts)
        if len(embeds) != len(maps):
            raise ValueError("embeddings and maps must have the same batch size")
        return [self.insert(e, m) for e, m in zip(embeds, maps)]

    def save(self, path: str) -> None:
        np.savez(
            path,
            version=np.array(1),
            distance=np.array(self.distance),
            embeds=self.embeddings,
            maps=self.maps,
        )

    @classmethod
    def load(cls, path: str, capacity: int = STORE_CAPACITY) -> ExpertMapStore:
        """Load a saved store; rows are restored in order without RDY (they
        were already deduplicated when built)."""
        with np.load(path, allow_pickle=False) as z:
            if int(z["version"]) != 1:
                raise ValueError(f"unsupported expert-map store format in {path}")
            embeds, maps = z["embeds"], z["maps"]
            distance = int(z["distance"])
        if len(embeds) > capacity:
            raise ValueError(f"{path}: {len(embeds)} entries > capacity {capacity}")
        store = cls(capacity, maps.shape[1], maps.shape[2], embeds.shape[1], distance)
        store.insert_batch(embeds, maps)
        return store


class TrajectorySearch:
    """Eq. 5 for one iteration of `B` requests, exact and incremental.

    `observe(rows)` takes layer `m`'s gate distributions (`m` = number of
    layers observed so far) and returns, for each request, the stored entry
    whose layers `0..m`, laid end to end, have the highest cosine with the
    request's. The running dot products grow by one 256-wide product per
    stored entry per layer. If the store changes mid-iteration (it should
    not: PLAN D9 inserts between steps) the dots are rebuilt from the kept
    rows, so the result stays exact.
    """

    def __init__(self, store: ExpertMapStore, batch: int) -> None:
        if store.size == 0:
            raise ValueError("trajectory search on an empty store")
        self.store = store
        self.batch = batch
        self.observed = 0
        self._rows: np.ndarray = np.zeros(
            (batch, store.num_layers, store.num_experts), np.float32
        )
        self._dots: np.ndarray = np.zeros((batch, store.size), np.float64)
        self._sq: np.ndarray = np.zeros(batch, np.float64)
        self._version = store.version

    def _rebuild(self) -> None:
        s, m = self.store, self.observed
        prefix = self._rows[:, :m].reshape(self.batch, -1)
        self._dots = (prefix @ s.maps[:, :m].reshape(s.size, -1).T).astype(np.float64)
        self._version = s.version

    def observe(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s, m = self.store, self.observed
        if m >= s.num_layers:
            raise ValueError("all layers already observed")
        r = np.asarray(rows, dtype=np.float32).reshape(self.batch, s.num_experts)
        if s.version != self._version:
            self._rebuild()
        self._rows[:, m] = r
        self._dots += (r @ s.maps[:, m].T).astype(np.float64)
        self._sq += np.square(r, dtype=np.float64).sum(-1)
        self.observed = m + 1
        sims = self._dots / np.maximum(
            np.sqrt(self._sq)[:, None] * s._prefix_norm[None, : s.size, m], _EPS
        )
        idx = sims.argmax(-1)
        return np.clip(sims[np.arange(self.batch), idx], -1.0, 1.0), idx


def prefetch_threshold(score: ArrayLike) -> np.ndarray:
    """`delta = clip(1 - score, 0, 1)` (section 4.3)."""
    return np.clip(1.0 - np.asarray(score, dtype=np.float64), 0.0, 1.0)


def select_prefetch(
    probs: ArrayLike, score: ArrayLike, top_k: int = TOP_K
) -> np.ndarray:
    """Eqs. 6-8: the fewest highest-probability experts whose probabilities
    sum to at least `delta = clip(1 - score, 0, 1)`, and at least `top_k`.

    `probs` is `(..., J)`; `score` broadcasts to `probs.shape[:-1]`. Returns a
    bool mask shaped like `probs`. Equal probabilities are taken lower expert
    id first (PLAN C6).
    """
    p = np.asarray(probs, dtype=np.float32)
    j = p.shape[-1]
    if not 1 <= top_k <= j:
        raise ValueError(f"top_k must be in [1, {j}], got {top_k}")
    delta = np.broadcast_to(prefetch_threshold(score), p.shape[:-1])[..., None]
    order = np.argsort(-p, axis=-1, kind="stable")
    mass = np.cumsum(np.take_along_axis(p, order, -1), axis=-1, dtype=np.float64)
    count = np.clip((mass < delta).sum(-1) + 1, top_k, j)
    mask = np.zeros(p.shape, dtype=bool)
    np.put_along_axis(mask, order, np.arange(j) < count[..., None], axis=-1)
    return mask


def combine_requests(
    probs: ArrayLike, masks: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Batch > 1 (PLAN C5): `p` = maximum over requests (axis 0), prefetch
    set = union over requests."""
    return np.asarray(probs).max(0), np.asarray(masks).any(0)


@dataclass
class LayerPrediction:
    """Prediction for one target layer, already combined over the batch."""

    layer: int
    p: np.ndarray  # (J,) float32, maximum over requests
    mask: np.ndarray  # (J,) bool, union of the per-request prefetch sets
    scores: np.ndarray  # (B,) similarity score per request
    entries: np.ndarray  # (B,) store index per request


class FineMoEPredictor:
    """One decode iteration's searches and prefetch-set selections.

    `begin(embeds)` runs the semantic search (PLAN D7: at iteration start,
    layers `0..d-1`, layer 0 included) and starts a trajectory search;
    `observe(layer, rows)` feeds the routed layer's gate distributions and
    returns the prediction for layer `layer + d`, or None past `L - d - 1`.
    """

    def __init__(self, store: ExpertMapStore, top_k: int = TOP_K) -> None:
        self.store = store
        self.top_k = top_k
        self._search: TrajectorySearch | None = None

    def begin(self, embeds: np.ndarray) -> list[LayerPrediction]:
        s, d = self.store, self.store.distance
        scores, idx = s.semantic_search(embeds)
        self._search = TrajectorySearch(s, len(idx))
        probs = s.maps[idx, :d]  # (B, d, J)
        masks = select_prefetch(probs, scores[:, None], self.top_k)
        p, mask = combine_requests(probs, masks)
        return [LayerPrediction(l, p[l], mask[l], scores, idx) for l in range(d)]

    def observe(self, layer: int, rows: np.ndarray) -> LayerPrediction | None:
        search = self._search
        if search is None or layer != search.observed:
            raise ValueError(
                f"observe(layer={layer}) out of order; call begin() first and "
                "feed layers 0, 1, 2, ..."
            )
        scores, idx = search.observe(rows)
        target = layer + self.store.distance
        if target >= self.store.num_layers:
            return None
        probs = self.store.maps[idx, target]  # (B, J)
        masks = select_prefetch(probs, scores, self.top_k)
        p, mask = combine_requests(probs, masks)
        return LayerPrediction(target, p, mask, scores, idx)


class PrefetchQueue:
    """Pending prefetches of the current iteration (section 4.5).

    Priority `p / (l - l_now)`: likelier experts and nearer layers first; ties
    go to the lower `(layer, expert)` key (PLAN C6). Keys are flat ids
    `layer * J + expert`. `now = -1` means "before layer 0" (iteration start).
    """

    def __init__(self, num_layers: int = NUM_LAYERS, num_experts: int = NUM_EXPERTS):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self._p: np.ndarray = np.zeros((num_layers, num_experts), np.float64)
        self._pending: np.ndarray = np.zeros((num_layers, num_experts), bool)

    def reset(self) -> None:
        self._pending[:] = False

    def add(self, pred: LayerPrediction) -> None:
        self.add_row(pred.layer, pred.p, pred.mask)

    def add_row(self, layer: int, p: np.ndarray, mask: np.ndarray) -> None:
        self._pending[layer] |= mask
        np.copyto(self._p[layer], p, where=mask)

    def discard(self, keys: ArrayLike) -> None:
        self._pending.reshape(-1)[np.asarray(keys, dtype=np.int64)] = False

    def ordered(self, now: int, resident: np.ndarray | None = None) -> np.ndarray:
        """Pending keys of layers after `now`, minus `resident` (a flat bool
        mask over all keys), highest priority first."""
        pend = self._pending.copy()
        pend[: max(now + 1, 0)] = False
        flat = pend.reshape(-1)
        if resident is not None:
            flat &= ~np.asarray(resident, dtype=bool).reshape(-1)
        keys = np.flatnonzero(flat)
        if keys.size == 0:
            return keys
        layers = keys // self.num_experts
        pri = self._p.reshape(-1)[keys] / (layers - now)
        return keys[np.lexsort((keys, -pri))]

    def top(self, now: int, resident: np.ndarray | None, k: int) -> np.ndarray:
        """`ordered(now, resident)[:k]` without sorting the whole queue: only
        the keys at or above the k-th highest priority are sorted."""
        if k <= 0:
            return np.zeros(0, np.int64)
        lo = max(now + 1, 0) * self.num_experts
        flat = self._pending.reshape(-1)[lo:]
        if resident is not None:
            flat = flat & ~resident[lo:]
        keys = np.flatnonzero(flat) + lo
        if keys.size == 0:
            return keys
        pri = self._p.reshape(-1)[keys] / (keys // self.num_experts - now)
        if keys.size > k:
            sel = pri >= -np.partition(-pri, k - 1)[k - 1]
            keys, pri = keys[sel], pri[sel]
        return keys[np.lexsort((keys, -pri))][:k]

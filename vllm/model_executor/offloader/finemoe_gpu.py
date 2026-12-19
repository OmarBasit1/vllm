# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FineMoE store, searches and prefetch selection as torch tensor ops (PLAN
D12: searches on the GPU, like the released code). Same semantics as the
numpy reference `finemoe.py`, which the tests compare against; any device.

Nothing here synchronizes with the host: results stay on the device until
the caller copies them out (the engine reads them with the routing).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from vllm.model_executor.offloader import finemoe as fm
from vllm.triton_utils import tl, triton

_EPS = 1e-12


def select_prefetch(
    probs: torch.Tensor, score: torch.Tensor, top_k: int
) -> torch.Tensor:
    """Eqs. 6-8 (`finemoe.select_prefetch`): bool mask shaped like `probs`
    (..., J); `score` broadcasts to `probs.shape[:-1]`."""
    j = probs.shape[-1]
    delta = (1.0 - score).clamp(0.0, 1.0).to(torch.float64).unsqueeze(-1)
    # stable: equal probabilities are taken lower expert id first (C6)
    vals, order = torch.sort(probs, dim=-1, descending=True, stable=True)
    mass = torch.cumsum(vals.to(torch.float64), dim=-1)
    count = ((mass < delta).sum(-1, keepdim=True) + 1).clamp(top_k, j)
    take = torch.arange(j, device=probs.device) < count
    return torch.zeros_like(probs, dtype=torch.bool).scatter(-1, order, take)


@triton.jit
def _select_pack_kernel(
    maps_ptr,  # (C, J) f32: the target layer's stored maps (layer-major view)
    idx_ptr,  # (B,) i64: matched store entry per request
    score_ptr,  # (B,) f32: similarity per request
    out_ptr,  # (2J + 1,) f32: [max p, union mask (0/1), mean score]
    B,
    top_k,
    J: tl.constexpr,
):
    """`select_prefetch` + `combine` for one target layer in one program.
    Sort key = float bits (monotone for p >= 0) << 9 | (511 - expert):
    unique, descending p, equal p -> lower expert first (C6)."""
    offs = tl.arange(0, J)
    pmax = tl.zeros([J], tl.float32)
    union = tl.zeros([J], tl.int32)
    ssum = 0.0
    for b in range(B):
        e = tl.load(idx_ptr + b)
        p = tl.load(maps_ptr + e * J + offs)
        s = tl.load(score_ptr + b)
        ssum += s
        delta = tl.minimum(tl.maximum(1.0 - s, 0.0), 1.0).to(tl.float64)
        key = (p.to(tl.int32, bitcast=True).to(tl.int64) << 9) | (511 - offs).to(
            tl.int64
        )
        sk = tl.sort(key, descending=True)
        sp = (sk >> 9).to(tl.int32).to(tl.float32, bitcast=True)
        mass = tl.cumsum(sp.to(tl.float64), 0)
        cnt = tl.sum((mass < delta).to(tl.int32), 0) + 1
        cnt = tl.minimum(tl.maximum(cnt, top_k), J)
        kth = tl.sum(tl.where(offs == cnt - 1, sk, 0), 0)
        pmax = tl.maximum(pmax, p)
        union = union | (key >= kth).to(tl.int32)
    tl.store(out_ptr + offs, pmax)
    tl.store(out_ptr + J + offs, union.to(tl.float32))
    tl.store(out_ptr + 2 * J, ssum / B)


@dataclass
class GpuPrediction:
    """One target layer's prediction, combined over the batch (C5)."""

    layer: int
    p: torch.Tensor  # (J,) f32, maximum over requests
    mask: torch.Tensor  # (J,) bool, union of the per-request prefetch sets
    scores: torch.Tensor  # (B,) similarity per request
    entries: torch.Tensor  # (B,) store index per request


class GpuExpertMapStore:
    """`finemoe.ExpertMapStore` + `FineMoEPredictor` on one device.

    Maps are kept twice: entry-major `(C, L, J)` (flattened for RDY) and
    layer-major `(L, C, J)` (one contiguous GEMM per trajectory layer).
    """

    def __init__(
        self,
        store: fm.ExpertMapStore,
        device: torch.device | str,
        top_k: int = fm.TOP_K,
        max_batch: int = 8,
    ) -> None:
        if store.size != store.capacity:
            raise ValueError("the GPU store expects a full (pre-filled) store")
        self.device = torch.device(device)
        self.top_k = top_k
        self.num_layers, self.num_experts = store.num_layers, store.num_experts
        self.distance = store.distance
        self.capacity = store.capacity
        dev = self.device
        self.emb = torch.from_numpy(np.ascontiguousarray(store.embeddings)).to(dev)
        self.maps = torch.from_numpy(np.ascontiguousarray(store.maps)).to(dev)
        self.maps_lm = self.maps.transpose(0, 1).contiguous()
        self.pnorm = torch.from_numpy(store.prefix_norms).to(dev, torch.float32)
        # fixed buffers (CUDA-graph safe); a step uses rows [:B]
        self.max_batch = max_batch
        self._dots = torch.zeros(max_batch, self.capacity, device=dev)
        self._sq = torch.zeros(max_batch, device=dev)
        self._b = 0
        self._observed = -1

    @property
    def semantic_weight(self) -> float:
        return self.distance / self.num_layers

    def to_numpy_store(self) -> fm.ExpertMapStore:
        """Copy back (tests, and saving the store at the end of a run)."""
        s = fm.ExpertMapStore(self.capacity, self.num_layers, self.num_experts,
                              self.emb.shape[1], self.distance)
        s.insert_batch(self.emb.cpu().numpy(), self.maps.cpu().numpy())
        return s

    # -- searches -----------------------------------------------------------
    def _combine(
        self, layer: int, probs: torch.Tensor, scores: torch.Tensor, idx: torch.Tensor
    ) -> GpuPrediction:
        mask = select_prefetch(probs, scores, self.top_k)
        return GpuPrediction(layer, probs.amax(0), mask.any(0), scores, idx)

    def begin(self, embeds: torch.Tensor) -> list[GpuPrediction]:
        """Semantic search (Eq. 4) for `B` input-token embeddings; returns the
        predictions of layers `0..d-1` (D7) and starts a trajectory search."""
        e = embeds.to(torch.float32)
        e = e / e.norm(dim=-1, keepdim=True).clamp_min(_EPS)
        scores, idx = (e @ self.emb.T).max(-1)
        scores = scores.clamp(-1.0, 1.0)
        b = e.shape[0]
        if b > self.max_batch:
            raise ValueError(f"batch {b} > max_batch {self.max_batch}")
        self._dots[:b].zero_()
        self._sq[:b].zero_()
        self._b, self._observed = b, 0
        probs = self.maps[idx, : self.distance]  # (B, d, J)
        masks = select_prefetch(probs, scores[:, None], self.top_k)
        p, mask = probs.amax(0), masks.any(0)
        return [
            GpuPrediction(l, p[l], mask[l], scores, idx) for l in range(self.distance)
        ]

    def observe(self, layer: int, rows: torch.Tensor) -> GpuPrediction | None:
        """Trajectory search (Eq. 5) after `layer`'s gate distributions
        `rows` (B, J); the prediction for `layer + d`, or None."""
        b = self._b
        if layer != self._observed or rows.shape[0] != b:
            raise ValueError(f"observe(layer={layer}) out of order or wrong batch")
        r = rows.to(torch.float32)
        dots, sq = self._dots[:b], self._sq[:b]
        dots.addmm_(r, self.maps_lm[layer].T)
        sq.add_(r.square().sum(-1))
        self._observed = layer + 1
        denom = sq.sqrt()[:, None] * self.pnorm[:, layer]
        sims = dots / denom.clamp_min(_EPS)
        scores, idx = sims.max(-1)
        target = layer + self.distance
        if target >= self.num_layers:
            return None
        probs = self.maps_lm[target][idx]
        return self._combine(target, probs, scores.clamp(-1.0, 1.0), idx)

    def observe_packed(self, layer: int, rows: torch.Tensor, out: torch.Tensor) -> bool:
        """`observe`, writing the combined prediction for `layer + d` packed
        into `out` (2J + 1) with one Triton program; False past `L - d - 1`."""
        b = self._b
        if layer != self._observed or rows.shape[0] != b:
            raise ValueError(f"observe(layer={layer}) out of order or wrong batch")
        dots, sq = self._dots[:b], self._sq[:b]
        dots.addmm_(rows, self.maps_lm[layer].T)
        sq.add_(rows.square().sum(-1))
        self._observed = layer + 1
        denom = sq.sqrt()[:, None] * self.pnorm[:, layer]
        scores, idx = (dots / denom.clamp_min(_EPS)).max(-1)
        target = layer + self.distance
        if target >= self.num_layers:
            return False
        if self.num_experts > 512:
            raise ValueError("the packed sort key holds expert ids < 512")
        _select_pack_kernel[(1,)](
            self.maps_lm[target], idx, scores.clamp(-1.0, 1.0), out, b, self.top_k,
            J=self.num_experts,
        )
        return True

    # -- store update (D9: on the device, between steps) --------------------
    def redundancy(self, embed: torch.Tensor, emap: torch.Tensor) -> torch.Tensor:
        e = embed.to(torch.float32)
        e = e / e.norm().clamp_min(_EPS)
        flat = emap.to(torch.float32).reshape(-1)
        traj = self.maps.reshape(self.capacity, -1) @ flat
        traj = traj / (flat.norm() * self.pnorm[:, -1]).clamp_min(_EPS)
        w = self.semantic_weight
        return w * (self.emb @ e) + (1.0 - w) * traj

    def insert(self, embed: torch.Tensor, emap: torch.Tensor) -> torch.Tensor:
        """Replace the most redundant entry (ties: lowest index); returns its
        index as a 0-d device tensor (no host sync)."""
        idx = self.redundancy(embed, emap).argmax()
        m = emap.to(torch.float32)
        e = embed.to(torch.float32)
        self.emb.index_copy_(0, idx[None], (e / e.norm().clamp_min(_EPS))[None])
        self.maps.index_copy_(0, idx[None], m[None])
        self.maps_lm.index_copy_(1, idx[None], m[:, None])
        pn = m.square().sum(-1).cumsum(0).sqrt()
        self.pnorm.index_copy_(0, idx[None], pn[None])
        return idx

    def insert_batch(
        self, embeds: torch.Tensor, maps: torch.Tensor
    ) -> list[torch.Tensor]:
        """One after another, each seeing the previous ones (C8)."""
        return [self.insert(e, m) for e, m in zip(embeds, maps)]


class GraphedSearch:
    """CUDA graphs over `GpuExpertMapStore` (the eager path spends ~0.45 ms
    per layer launching ~25 small kernels; a replay is one launch).

    Inputs are written into fixed buffers before a replay: `emb_in[:B]`
    (input-token embeddings) for `begin(B)`, `logits_in[m, :B]` (layer `m`'s
    router logits; the replay writes their fp32 softmax to `rows_in[m, :B]`)
    for `observe(B, m)`, `ins_emb` / `ins_map` for `insert()`. Outputs land
    in `out_p[t]`, `out_mask[t]`, `out_score[t]`, `out_idx[t]`, and packed in
    `out_pack[t] = [p (J), mask (J, 0/1), mean score]` (one host copy), for
    every target layer `t` a replay predicts. Graphs are built per batch size
    (`capture(B)`), on the caller's stream.
    """

    def __init__(
        self,
        store: GpuExpertMapStore,
        logits_dtype: torch.dtype = torch.float32,
        host_pack: torch.Tensor | None = None,
    ) -> None:
        g = self.g = store
        dev, B, L, J = g.device, g.max_batch, g.num_layers, g.num_experts
        self.emb_in = torch.zeros(B, g.emb.shape[1], device=dev)
        self.logits_in = torch.zeros(L, B, J, dtype=logits_dtype, device=dev)
        self.rows_in = torch.zeros(L, B, J, device=dev)
        self.out_pack = torch.zeros(L, 2 * J + 1, device=dev)
        # pinned (L, 2J + 1): the graphs also copy their packed rows here
        self.host_pack = host_pack
        self.out_p = torch.zeros(L, J, device=dev)
        self.out_mask = torch.zeros(L, J, dtype=torch.bool, device=dev)
        self.out_score = torch.zeros(L, B, device=dev)
        self.out_idx = torch.zeros(L, B, dtype=torch.long, device=dev)
        self.ins_emb = torch.zeros(g.emb.shape[1], device=dev)
        self.ins_map = torch.zeros(L, J, device=dev)
        self.ins_idx = torch.zeros((), dtype=torch.long, device=dev)
        self._begin: dict[int, torch.cuda.CUDAGraph] = {}
        self._obs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._ins: torch.cuda.CUDAGraph | None = None
        self._pool = None

    def _write(self, pred: GpuPrediction | None) -> None:
        if pred is None:
            return
        t, b = pred.layer, pred.scores.shape[0]
        self.out_p[t].copy_(pred.p)
        self.out_mask[t].copy_(pred.mask)
        self.out_score[t, :b].copy_(pred.scores)
        self.out_idx[t, :b].copy_(pred.entries)
        j = pred.p.shape[0]
        self.out_pack[t, :j].copy_(pred.p)
        self.out_pack[t, j : 2 * j].copy_(pred.mask)
        self.out_pack[t, 2 * j].copy_(pred.scores.mean())

    def _run_begin(self, b: int) -> None:
        for pred in self.g.begin(self.emb_in[:b]):
            self._write(pred)
        if self.host_pack is not None:
            d = self.g.distance
            self.host_pack[:d].copy_(self.out_pack[:d], non_blocking=True)

    def _run_observe(self, b: int, m: int) -> None:
        self.g._b, self.g._observed = b, m
        rows = self.rows_in[m, :b]
        rows.copy_(torch.softmax(self.logits_in[m, :b], dim=-1, dtype=torch.float32))
        t = m + self.g.distance
        if self.g.observe_packed(m, rows, self.out_pack[min(t, self.g.num_layers - 1)]):
            if self.host_pack is not None:
                self.host_pack[t].copy_(self.out_pack[t], non_blocking=True)

    def _run_insert(self) -> None:
        self.ins_idx.copy_(self.g.insert(self.ins_emb, self.ins_map))

    def _graph(self, fn) -> torch.cuda.CUDAGraph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            fn()
        if self._pool is None:
            self._pool = graph.pool()
        return graph

    def capture(self, b: int) -> None:
        """Build the graphs for batch `b` (and the insert graph). Warm-up runs
        on a side stream change only scratch state: `begin` zeroes the
        trajectory state and outputs are rewritten by every real replay; the
        insert graph is captured, never run, here."""
        if b in self._begin:
            return
        side = torch.cuda.Stream(self.g.device)
        side.wait_stream(torch.cuda.current_stream(self.g.device))
        with torch.cuda.stream(side):
            self._run_begin(b)
            for m in range(self.g.num_layers):
                self._run_observe(b, m)
        torch.cuda.current_stream(self.g.device).wait_stream(side)
        self._begin[b] = self._graph(lambda: self._run_begin(b))
        for m in range(self.g.num_layers):
            self._obs[(b, m)] = self._graph(lambda m=m: self._run_observe(b, m))
        if self._ins is None:
            self._ins = self._graph(self._run_insert)

    def begin(self, b: int) -> None:
        self.capture(b)
        self._begin[b].replay()

    def observe(self, b: int, m: int) -> None:
        self._obs[(b, m)].replay()

    def graph_observe(self, b: int, m: int) -> torch.cuda.CUDAGraph:
        self.capture(b)
        return self._obs[(b, m)]

    def insert(self) -> None:
        assert self._ins is not None, "capture() first"
        self._ins.replay()

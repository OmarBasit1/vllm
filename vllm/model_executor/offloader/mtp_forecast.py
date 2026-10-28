# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live MTP routing forecasts for horizon-OPT expert eviction.

Contract: `agents/agents_horizon_opt_MTP/PLAN.md` (D3-D8, D11). In draft-only
(DO) mode the target decodes autoregressively and the MTP drafter runs
`K = H_model` steps per iteration only to feed a trained routing predictor.
At the end of iteration `s` each decode request contributes a per-request
forecast: bit `d` of key `(l, e)` = expert `e` of layer `l` predicted for the
token processed in iteration `s + 1 + d`. The host ORs the still-valid
contributors into one block and hands it to the decode eviction policy
(`HorizonOPTEviction.on_forecast`).

Layout:

* pure functions (`reduce_router_rows`, `HistoryRing.push`,
  `assemble_inputs`, `depth_masks`, `or_masks`) are shared by the live path,
  the offline gate scripts and the tests;
* `SlotPool` / `ForecastManager` are host-only bookkeeping (slots with
  quarantine and generations, pending/in-force blocks, lifecycle, D11 event
  log), testable with fake events;
* `ForecastRuntime` owns the device state, the side stream and the events.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

# NVTX ranges for nsys attribution (Phase 5d O0); vLLM's own switch, off by
# default so L runs pay nothing.
_NVTX = os.environ.get("VLLM_NVTX_SCOPES_FOR_PROFILING", "0") == "1"
_S3_BEACONS = os.environ.get("VLLM_S3_BEACONS", "0") == "1"
_RT_ROWS = 16384


def nvtx_scope(name: str) -> contextlib.AbstractContextManager:
    return torch.cuda.nvtx.range(name) if _NVTX else contextlib.nullcontext()

NUM_LAYERS = 40
NUM_EXPERTS = 256
NUM_KEYS = NUM_LAYERS * NUM_EXPERTS
TOPK = 8
TOP_M = 32
OFFSET_CAP = 15  # stage9.build_history.OFFSET_CAP
MAX_DEPTHS = 16  # uint16 masks
ROLE_PROMPT, ROLE_SAMPLED, ROLE_ACCEPTED = 0, 1, 2
# Ring iteration of a token whose offset must saturate at OFFSET_CAP (a
# generated token re-seen by a recompute prefill after preemption, D8).
CAPPED_ITER = -(1 << 40)


# --------------------------------------------------------------------------
# model card (D4)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ForecastCard:
    """Constants derived once from the exported predictor; never hard-coded.

    Attributes:
        model_dir: Folder holding `model_card.json`, `model.pt`,
            `token_predictor.py`.
        h_model: Draft depth the predictor was trained with.
        n_hist: History slots before the ctx token (0 = no history input).
        h_use: Depths kept in the masks, `0 .. h_use-1` (`1 <= h_use <= T`).
        top_m: Experts per (token, layer) taken from the logits.
        peam: The model has a MoE-Infinity pEAM head (`forward_peam`; card
            key `peam_head`): its pEAM is the probability table (Phase 6).
    """

    model_dir: str
    h_model: int
    n_hist: int
    h_use: int
    top_m: int = 8
    peam: bool = False

    @property
    def T(self) -> int:
        return 1 + self.h_model

    @property
    def k_draft(self) -> int:
        return self.h_model

    @property
    def ring_len(self) -> int:
        return self.n_hist + 1

    def __post_init__(self) -> None:
        if self.T > MAX_DEPTHS:
            raise ValueError(f"T={self.T} does not fit a uint16 depth mask")
        if not 1 <= self.h_use <= self.T:
            raise ValueError(f"H_use={self.h_use} must be in [1, {self.T}]")
        if not 1 <= self.top_m <= NUM_EXPERTS:
            raise ValueError(f"top_m={self.top_m} out of range")

    @classmethod
    def load(
        cls, model_dir: str | Path, h_use: int | None = None, top_m: int = 8
    ) -> "ForecastCard":
        card = json.loads((Path(model_dir) / "model_card.json").read_text())
        h_model = int(card["H"])
        n_hist = int(card.get("arch", {}).get("n_hist", 0))
        return cls(
            model_dir=str(model_dir),
            h_model=h_model,
            n_hist=n_hist,
            h_use=1 + h_model if h_use is None else int(h_use),
            top_m=top_m,
            peam=bool(card.get("peam_head")),
        )


def load_predictor_for(card: ForecastCard, device: str | torch.device = "cpu"):
    """Import the exported `token_predictor.py` next to the checkpoint and
    load it; asserts the checkpoint agrees with the card."""
    import importlib.util

    path = Path(card.model_dir) / "token_predictor.py"
    spec = importlib.util.spec_from_file_location(f"_fc_tp_{abs(hash(path))}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.load_predictor(str(Path(card.model_dir) / "model.pt"))
    if model.H != card.h_model or getattr(model, "n_hist", 0) != card.n_hist:
        raise ValueError(
            f"model.pt (H={model.H}, n_hist={getattr(model, 'n_hist', 0)}) "
            f"disagrees with model_card.json (H={card.h_model}, n_hist={card.n_hist})"
        )
    return model.to(device).eval()


# --------------------------------------------------------------------------
# pure functions (D6)
# --------------------------------------------------------------------------
def reduce_router_rows(
    router_logits: torch.Tensor, topk_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(..., E) router logits + (..., 8) real top-8 -> (prob_ids uint8,
    probs fp16), both (..., 32).

    Same math as the Stage 9 trace logger (`prob_mode=topm_ids`): softmax in
    the logits' own dtype, ranks 0-7 = the real `topk_ids` (spliced, not
    re-derived), ranks 8-31 = the top-24 of the rest.
    """
    p = torch.softmax(router_logits, dim=-1)
    real = topk_ids.long()
    real_vals = p.gather(-1, real)
    tail = p.scatter(-1, real, float("-inf")).topk(TOP_M - real.shape[-1], dim=-1)
    probs = torch.cat([real_vals, tail.values], dim=-1).to(torch.float16)
    ids = torch.cat([real, tail.indices], dim=-1).to(torch.uint8)
    return ids, probs


class HistoryRing:
    """Per-slot ring of the last `ring_len` real tokens, most recent first.

    Row 0 is the ctx token, rows `1..n_hist` the history (D6). `count` is the
    number of valid rows; a reset only zeroes it (stale rows are never read,
    `assemble_inputs` masks by `count`).
    """

    def __init__(self, n_slots: int, ring_len: int, device: torch.device | str):
        self.n_slots, self.ring_len = n_slots, ring_len
        R = ring_len
        self.ids = torch.zeros(n_slots, R, NUM_LAYERS, TOP_M, dtype=torch.uint8, device=device)
        self.probs = torch.zeros(n_slots, R, NUM_LAYERS, TOP_M, dtype=torch.float16, device=device)
        self.tok = torch.zeros(n_slots, R, dtype=torch.int64, device=device)
        self.role = torch.zeros(n_slots, R, dtype=torch.int8, device=device)
        self.it = torch.zeros(n_slots, R, dtype=torch.int64, device=device)
        self.count = torch.zeros(n_slots, dtype=torch.int64, device=device)

    def reset(self, slots: torch.Tensor) -> None:
        self.count.index_fill_(0, slots, 0)

    def push(
        self,
        slots: torch.Tensor,
        new_ids: torch.Tensor,
        new_probs: torch.Tensor,
        new_tok: torch.Tensor,
        new_role: torch.Tensor,
        new_it: torch.Tensor,
        n_new: torch.Tensor,
    ) -> None:
        """Push `n_new[b]` rows (chronological, left-aligned in dim 1 of
        `new_*`, padded to any width P) into slot `slots[b]`. Slots must be
        distinct; `n_new == 0` leaves a slot unchanged. No host sync."""
        R = self.ring_len
        B, P = new_tok.shape
        j = torch.arange(R, device=slots.device)[None, :]
        nn_ = n_new[:, None]
        from_new = j < nn_
        new_idx = (nn_ - 1 - j).clamp(0, P - 1)
        old_idx = (j - nn_).clamp(0, R - 1)

        def merge(old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
            extra = (1,) * (old.dim() - 2)
            ni = new_idx.view(B, R, *extra).expand(B, R, *new.shape[2:])
            oi = old_idx.view(B, R, *extra).expand(B, R, *old.shape[2:])
            f = from_new.view(B, R, *extra)
            return torch.where(f, new.gather(1, ni), old.gather(1, oi))

        for name, new in (
            ("ids", new_ids),
            ("probs", new_probs),
            ("tok", new_tok),
            ("role", new_role),
            ("it", new_it),
        ):
            buf = getattr(self, name)
            buf.index_copy_(0, slots, merge(buf.index_select(0, slots), new.to(buf.dtype)))
        self.count.index_copy_(
            0, slots, (self.count.index_select(0, slots) + n_new).clamp(max=R)
        )


def assemble_inputs(
    ring: HistoryRing,
    slots: torch.Tensor,
    it_self: int | torch.Tensor,
    n_hist: int,
    embed_weight: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Predictor inputs other than `drafter_hidden` / `draft_token_ids` for
    the requests in `slots` (D6). `it_self` = the iteration the forecast's
    depth 0 targets (`s + 1`). Padding follows the training loader: zeros for
    ids/probs/token/role/offset where `hist_valid` is False."""
    cnt = ring.count.index_select(0, slots)
    out = {
        "ctx_prob_ids": ring.ids.index_select(0, slots)[:, 0],
        "ctx_probs": ring.probs.index_select(0, slots)[:, 0],
    }
    if n_hist == 0:
        return out
    h = slice(1, 1 + n_hist)
    valid = (torch.arange(1, 1 + n_hist, device=slots.device)[None, :] < cnt[:, None])
    v4 = valid[:, :, None, None]
    ids = ring.ids.index_select(0, slots)[:, h]
    probs = ring.probs.index_select(0, slots)[:, h]
    tok = torch.where(valid, ring.tok.index_select(0, slots)[:, h], 0)
    role = torch.where(valid, ring.role.index_select(0, slots)[:, h], 0)
    it = ring.it.index_select(0, slots)[:, h]
    off = (it_self - 1 - it).clamp(0, OFFSET_CAP)
    off = torch.where(role == ROLE_PROMPT, OFFSET_CAP, off)
    off = torch.where(valid, off, 0)
    out.update(
        hist_prob_ids=torch.where(v4, ids, 0),
        hist_probs=torch.where(v4, probs, 0),
        hist_role=role.to(torch.int8),
        hist_offset=off.to(torch.int8),
        hist_valid=valid,
        hist_tok=tok,
    )
    if embed_weight is not None:
        out["hist_token_emb"] = embed_weight[tok]
    return out


def predictor_kwargs(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """`assemble_inputs` output -> the predictor's history keyword args."""
    return {k: v for k, v in inputs.items() if k.startswith("hist_") and k != "hist_tok"}


def depth_masks(logits: torch.Tensor, top_m: int, h_use: int) -> torch.Tensor:
    """(B, T, 40, 256) logits -> (B, NUM_KEYS) int32: bit `d` of key
    `l*256 + e` set iff `e` is in the top-`top_m` of token `d`, layer `l`,
    for `d < h_use`. Cast with `.to(torch.int16)` for the D2H copy (keeps the
    low 16 bits); the host reads it as uint16."""
    B = logits.shape[0]
    idx = logits[:, :h_use].topk(top_m, dim=-1).indices
    idx = idx + (torch.arange(NUM_LAYERS, device=logits.device) * NUM_EXPERTS).view(
        1, 1, NUM_LAYERS, 1
    )
    sel = torch.zeros(B, h_use, NUM_KEYS, dtype=torch.int32, device=logits.device)
    sel.scatter_(2, idx.flatten(2), 1)
    shifts = torch.arange(h_use, device=logits.device, dtype=torch.int32).view(1, -1, 1)
    return (sel << shifts).sum(1, dtype=torch.int32)


def soft_rank_codes(top_m: int, soft_top: int) -> torch.Tensor:
    """Simulator `rank_codes` for 0-based ranks `top_m .. soft_top-1`:
    `8 + ceil(24 (rank + 1 - 8) / (soft_top - 8))`, the rank itself at 32."""
    r = torch.arange(top_m + 1, soft_top + 1)
    return (8 + torch.div(24 * (r - 8) + soft_top - 9, soft_top - 8,
                          rounding_mode="floor")).to(torch.uint8)


def soft_steps(h_use: int, verify: bool, verify_k: int | None) -> int:
    """Steps a block's depths map to (`verify_step_masks`)."""
    if not verify:
        return h_use
    return 1 if verify_k is None else -(-h_use // (verify_k + 1))


def depth_masks_and_codes(
    logits: torch.Tensor, top_m: int, soft_top: int, h_use: int, codes: torch.Tensor,
    verify: bool = False, verify_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`depth_masks` plus the soft tier from one top-`soft_top`: (B, steps,
    NUM_KEYS) uint8, per step (`soft_steps`) the best (lowest) of its depths'
    codes, `codes[rank - top_m]` for experts at 0-based rank
    `top_m .. soft_top-1` of token `d`, layer `l`; 0 if none."""
    B = logits.shape[0]
    idx = logits[:, :h_use].topk(soft_top, dim=-1).indices
    idx = idx + (torch.arange(NUM_LAYERS, device=logits.device) * NUM_EXPERTS).view(
        1, 1, NUM_LAYERS, 1
    )
    sel = torch.zeros(B, h_use, NUM_KEYS, dtype=torch.int32, device=logits.device)
    sel.scatter_(2, idx[..., :top_m].flatten(2), 1)
    shifts = torch.arange(h_use, device=logits.device, dtype=torch.int32).view(1, -1, 1)
    deep = idx[..., top_m:]
    out = torch.full((B, h_use, NUM_KEYS), 255, dtype=torch.uint8, device=logits.device)
    out.scatter_(2, deep.flatten(2), codes.view(1, 1, 1, -1).expand_as(deep).flatten(2))
    S = soft_steps(h_use, verify, verify_k)
    if verify:
        g = -(-h_use // S)
        if S * g > h_use:
            out = torch.cat([out, out.new_full((B, S * g - h_use, NUM_KEYS), 255)], 1)
        out = out.view(B, S, g, NUM_KEYS).amin(2)
    return (sel << shifts).sum(1, dtype=torch.int32), torch.where(out == 255, 0, out)


def soft_step_codes(codes: np.ndarray, keep: np.ndarray, top8: np.ndarray) -> np.ndarray:
    """Per-request step codes (n, steps, NUM_KEYS) -> the block's soft tier
    (steps, NUM_KEYS) uint8: the kept requests' best (lowest) code; 0 where
    none or where the step is in the block's top-8 mask `top8`."""
    rows = np.flatnonzero(keep)
    if len(rows) == 1:
        out = codes[rows[0]].copy()
    elif len(rows):
        # uint8 wrap: 0 -> 255 before the min, back to 0 after
        out = codes[rows[0]] - np.uint8(1)
        for r in rows[1:]:
            np.minimum(out, codes[r] - np.uint8(1), out=out)
        out += np.uint8(1)
    else:
        out = np.zeros(codes.shape[1:], np.uint8)
    for j in range(out.shape[0]):
        out[j][(top8 >> j) & 1 == 1] = 0
    return out


def depth_probs(logits: torch.Tensor, h_use: int) -> torch.Tensor:
    """(B, T, 40, 256) logits -> (B, NUM_KEYS) float32: per request, the
    sigmoid probabilities of depths `0 .. h_use-1` summed, each layer row
    normalized to sum 1 (MoE-Infinity Phase 5 U1: the pEAM that Algorithm 1
    reads, `agents/paper_mlsys/moe-infinty/PLAN.md`)."""
    p = torch.sigmoid(logits[:, :h_use].float()).sum(1)
    return (p / p.sum(-1, keepdim=True)).reshape(p.shape[0], NUM_KEYS)


def sum_probs(probs: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Sum the kept contributors' row-normalized tables (Phase 5 U1: the
    batch's pEAM, float64 (NUM_KEYS,))."""
    return probs[keep].sum(axis=0, dtype=np.float64)


def verify_step_masks(masks: np.ndarray, verify_k: int | None) -> np.ndarray:
    """Verified drafts: depth bits (one per forecast token) -> step bits (one
    per upcoming verify step). With `verify_k` = k, step j runs depths
    j(k+1) .. j(k+1)+k (its base token + k drafts, if the chain is accepted);
    None puts every depth in the next step."""
    if verify_k is None:
        return (masks != 0).astype(np.uint16)
    out = np.zeros_like(masks, dtype=np.uint16)
    for d in range(MAX_DEPTHS):
        out |= (((masks >> d) & 1) << (d // (verify_k + 1))).astype(np.uint16)
    return out


def or_masks(masks: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """OR the per-request uint16 masks of the kept contributors."""
    if not keep.any():
        return np.zeros(masks.shape[1], dtype=np.uint16)
    return np.bitwise_or.reduce(masks[keep], axis=0).astype(np.uint16, copy=False)


def truth_mask(
    routing_by_depth: Sequence[np.ndarray | None], h_use: int
) -> np.ndarray:
    """Per-request truth mask from real routing: entry `d` is the (40, k)
    top-k expert ids of the token processed `d` iterations after the source
    iteration's successor, or None past the request's end (clip)."""
    m = np.zeros(NUM_KEYS, dtype=np.uint16)
    for d, top in enumerate(routing_by_depth[:h_use]):
        if top is None:
            continue
        keys = (np.arange(NUM_LAYERS)[:, None] * NUM_EXPERTS + top.astype(np.int64)).ravel()
        m[keys] |= np.uint16(1 << d)
    return m


def depth0_usable_fraction(mask: np.ndarray, lag_layers: int) -> float:
    """Of a block's depth-0 entries, the fraction whose layer has not run
    yet when it installs `lag_layers` layer-steps into its target iteration."""
    d0 = (mask & 1).reshape(NUM_LAYERS, NUM_EXPERTS).sum(1)
    tot = int(d0.sum())
    if tot == 0:
        return 1.0
    return float(d0[min(max(lag_layers, 0), NUM_LAYERS):].sum()) / tot


# --------------------------------------------------------------------------
# host bookkeeping (D7, D8)
# --------------------------------------------------------------------------
class EventLike(Protocol):
    def query(self) -> bool: ...


Contributor = tuple[str, int, int]  # (req_id, slot, generation)


class SlotPool:
    """History-ring slots keyed by request id. A released slot waits in
    quarantine until the side stream has passed the release point (its
    `EventLike`), so no pending graph can read a reallocated slot. Every
    (re)allocation or reset bumps the slot's generation."""

    def __init__(self, n_slots: int):
        self.n_slots = n_slots
        self.free: deque[int] = deque(range(n_slots))
        self.quarantine: deque[tuple[int, EventLike]] = deque()
        self.gen = np.zeros(n_slots, dtype=np.int64)
        self.owner: dict[str, int] = {}
        self.quarantine_waits = 0  # allocations that found quarantine non-empty

    def slot_of(self, req_id: str) -> int | None:
        return self.owner.get(req_id)

    def identity(self, req_id: str) -> Contributor | None:
        slot = self.owner.get(req_id)
        return None if slot is None else (req_id, slot, int(self.gen[slot]))

    def is_current(self, c: Contributor) -> bool:
        req_id, slot, gen = c
        return self.owner.get(req_id) == slot and int(self.gen[slot]) == gen

    def _drain(self) -> None:
        while self.quarantine and self.quarantine[0][1].query():
            self.free.append(self.quarantine.popleft()[0])

    def alloc(self, req_id: str) -> int:
        if req_id in self.owner:
            raise RuntimeError(f"request {req_id!r} already owns a history slot")
        self._drain()
        if not self.free:
            raise RuntimeError(
                "history slot pool exhausted (raise the quarantine headroom Q): "
                f"{len(self.owner)} owned, {len(self.quarantine)} quarantined"
            )
        if self.quarantine:
            self.quarantine_waits += 1
        slot = self.free.popleft()
        self.gen[slot] += 1
        self.owner[req_id] = slot
        return slot

    def release(self, req_id: str, done: EventLike) -> int | None:
        slot = self.owner.pop(req_id, None)
        if slot is not None:
            self.quarantine.append((slot, done))
        return slot

    def reset(self, req_id: str) -> int | None:
        slot = self.owner.get(req_id)
        if slot is not None:
            self.gen[slot] += 1
        return slot


@dataclass
class _Block:
    seq: int
    src_iter: int
    t0: int
    contributors: list[Contributor]
    bucket: int
    done: EventLike | None = None
    d2h_slot: int | None = None
    host_masks: np.ndarray | None = None  # view into the pinned slot
    masks: np.ndarray | None = None  # private copy once installed
    keep: np.ndarray | None = None
    mask_id: int = -1
    host_probs: np.ndarray | None = None  # Phase 5: pinned view, float32
    probs: np.ndarray | None = None  # private copy once installed
    host_soft: np.ndarray | None = None  # soft tier: pinned view, uint8 codes
    soft: np.ndarray | None = None  # private copy once installed
    drafts: int | None = None  # 7H: drafts behind the forecast (None = all)


class MaskSidecar:
    """Sparse store of forecast masks for replay (D11): each entry is the
    nonzero key ids (uint16) and their bit masks (uint16). Flushed to
    `<path>.partNNNN.npz` every `flush_every` entries and at close."""

    def __init__(self, path: str, flush_every: int = 4096):
        self.path = path
        self.flush_every = flush_every
        self._buf: dict[str, np.ndarray] = {}
        self._part = 0
        self.n = 0

    def add(self, name: str, mask: np.ndarray) -> None:
        nz = np.flatnonzero(mask)
        self._buf[f"{name}.k"] = nz.astype(np.uint16)
        self._buf[f"{name}.v"] = mask[nz].astype(np.uint16)
        self.n += 1
        if len(self._buf) >= 2 * self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        np.savez_compressed(f"{self.path}.part{self._part:04d}.npz", **self._buf)
        self._part += 1
        self._buf = {}


def load_mask_sidecar(path: str) -> dict[str, np.ndarray]:
    """All masks written by `MaskSidecar(path)`, dense uint16 (NUM_KEYS,)."""
    import glob

    out: dict[str, np.ndarray] = {}
    for part in sorted(glob.glob(f"{glob.escape(path)}.part*.npz")):
        with np.load(part) as z:
            names = {k[:-2] for k in z.files}
            for n in names:
                m = np.zeros(NUM_KEYS, dtype=np.uint16)
                m[z[f"{n}.k"].astype(np.int64)] = z[f"{n}.v"]
                out[n] = m
    return out


class ForecastSink(Protocol):
    def on_forecast(self, mask: np.ndarray, t0: int, now_tick: int) -> None: ...


def wants_probs(sink: Any) -> bool:
    """Phase 5: a sink with `on_forecast_probs` also gets the summed
    probability table after each `on_forecast`."""
    return callable(getattr(sink, "on_forecast_probs", None))


class ForecastManager:
    """Host-side lifecycle of forecast blocks (D7, D8, D11).

    `publish` registers a block whose GPU work is in flight (`done` event,
    pinned `host_masks` view); `poll` installs the newest completed block
    (superseding older completed ones) at an `iter_expert_waves` entry, never
    waiting; `invalidate` removes a request from the in-force block (rebuilt
    by host OR) -- pending blocks are filtered at install through the slot
    pool's (slot, generation) identity, so a removal needs no GPU access.
    """

    def __init__(
        self,
        card: ForecastCard,
        sink: ForecastSink,
        pool: SlotPool,
        n_d2h: int = 2,
        write_event: Callable[[dict], None] | None = None,
        sidecar: MaskSidecar | None = None,
        num_layers: int = NUM_LAYERS,
    ):
        self.card = card
        self.sink = sink
        self.pool = pool
        self.num_layers = num_layers
        # Phase 7B V1 (verified drafts): the forecast covers the next step's
        # bonus + K draft rows, which all run in ONE forward, so every depth
        # bit maps to depth 0 (the next iteration) at install, and a live
        # contributor may be scheduled with any token count (1 + drafts).
        self.verify = False
        # 7B V4: only the first `verify_k` drafts are verified per step, so
        # depths 0..k (base + verified drafts) are the next step, the next
        # k+1 depths the step after, ... (None: every depth is the next step)
        self.verify_k: int | None = None
        self.write_event = write_event
        self.sidecar = sidecar
        self._free_d2h: deque[int] = deque(range(n_d2h))
        self.pending: deque[_Block] = deque()
        self.in_force: _Block | None = None
        # Phase 5d O12: the previous iteration's block, which the next layer-0
        # poll waits for (set by the runtime's begin_step), so an install that
        # the host no longer waits for in bookkeeping still lands at layer 0.
        self.wait_ev: Any = None
        self._seq = 0
        self._mask_id = 0
        self.stats: dict[str, Any] = {
            "published": 0,
            "dropped": 0,
            "installed": 0,
            "superseded": 0,
            "rebuilds": 0,
            "schedule_violations": 0,
            "contributors_dropped_at_install": 0,
            "install_lag_hist": {},
            "depth0_usable_sum": 0.0,
            "depth0_usable_count": 0,
            "buffer_stalls": 0,
            "buffer_stall_ms": 0.0,
            "forecast_steps": 0,
            "l0_waits": 0,
            "l0_wait_ms": 0.0,
        }

    # -- events -------------------------------------------------------------
    def _emit(self, rec: dict) -> None:
        if self.write_event is not None:
            self.write_event(rec)

    def _new_mask_id(self, mask: np.ndarray) -> int:
        mid = self._mask_id
        self._mask_id += 1
        if self.sidecar is not None:
            self.sidecar.add(f"m{mid}", mask)
        return mid

    # -- publication ---------------------------------------------------------
    def next_seq(self) -> int:
        seq = self._seq
        self._seq += 1
        return seq

    def acquire_d2h(self) -> int | None:
        return self._free_d2h.popleft() if self._free_d2h else None

    def _release_d2h(self, b: _Block) -> None:
        if b.d2h_slot is not None:
            self._free_d2h.append(b.d2h_slot)
            b.d2h_slot = None
            b.host_masks = None
            b.host_probs = None

    def publish(
        self,
        seq: int,
        src_iter: int,
        t0: int,
        contributors: list[Contributor],
        bucket: int,
        d2h_slot: int,
        host_masks: np.ndarray,
        done: EventLike,
        host_probs: np.ndarray | None = None,
        drafts: int | None = None,
        host_soft: np.ndarray | None = None,
    ) -> None:
        self.stats["published"] += 1
        self.pending.append(
            _Block(seq, src_iter, t0, list(contributors), bucket, done, d2h_slot, host_masks,
                   host_probs=host_probs, drafts=drafts, host_soft=host_soft)
        )
        self._emit({
            "type": "fc_publish",
            "seq": seq,
            "src_iter": src_iter,
            "t0": t0,
            "contributors": [list(c) for c in contributors],
            "bucket": bucket,
        })

    def drop(self, seq: int, src_iter: int) -> None:
        self.stats["dropped"] += 1
        self._emit({"type": "fc_drop", "seq": seq, "src_iter": src_iter})

    # -- install -------------------------------------------------------------
    def poll(self, now_tick: int, layer_idx: int) -> bool:
        """Install the newest completed pending block; returns True if one
        was installed. Called before the layer-step's `bump`/eviction."""
        w = self.wait_ev
        if w is not None and layer_idx == 0:
            self.wait_ev = None
            if not w.query():
                t = time.perf_counter()
                with nvtx_scope("fc: l0_wait"):
                    w.synchronize()
                self.stats["l0_waits"] += 1
                self.stats["l0_wait_ms"] += 1e3 * (time.perf_counter() - t)
        done: list[_Block] = []
        while self.pending and self.pending[0].done is not None and self.pending[0].done.query():
            done.append(self.pending.popleft())
        if not done:
            return False
        with nvtx_scope("fc: install"):
            return self._install(done, now_tick, layer_idx)

    def _install(self, done: list[_Block], now_tick: int, layer_idx: int) -> bool:
        for old in done[:-1]:
            self._release_d2h(old)
            self.stats["superseded"] += 1
            self._emit({"type": "fc_supersede", "seq": old.seq})
        b = done[-1]
        assert b.host_masks is not None
        b.masks = np.array(b.host_masks[: len(b.contributors)], dtype=np.uint16)
        if b.host_probs is not None:
            b.probs = np.array(b.host_probs[: len(b.contributors)], dtype=np.float32)
        if b.host_soft is not None:
            b.soft = np.array(b.host_soft[: len(b.contributors)], dtype=np.uint8)
        if b.drafts is not None:
            # 7H: depths past the drafted ones came from zero rows
            b.masks &= np.uint16((1 << (b.drafts + 1)) - 1)
            if b.soft is not None:
                raise ValueError("soft tier: blocks with a draft count are not supported")
        if self.verify:
            b.masks = verify_step_masks(b.masks, self.verify_k)
        self._release_d2h(b)
        b.keep = np.fromiter(
            (self.pool.is_current(c) for c in b.contributors), bool, len(b.contributors)
        )
        self.stats["contributors_dropped_at_install"] += int((~b.keep).sum())
        mask = or_masks(b.masks, b.keep)
        if self.sidecar is not None:
            self.sidecar.add(f"r{b.seq}", b.masks.reshape(-1))
        b.mask_id = self._new_mask_id(mask)
        self.sink.on_forecast(mask, b.t0, now_tick)
        if b.probs is not None:
            self.sink.on_forecast_probs(  # type: ignore[attr-defined]
                sum_probs(b.probs, b.keep), b.probs[b.keep])
        self._install_soft(b, mask)
        self.in_force = b
        lag = now_tick - b.t0
        h = self.stats["install_lag_hist"]
        h[lag] = h.get(lag, 0) + 1
        self.stats["installed"] += 1
        self.stats["depth0_usable_sum"] += depth0_usable_fraction(mask, lag)
        self.stats["depth0_usable_count"] += 1
        self._emit({
            "type": "fc_install",
            "seq": b.seq,
            "tick": now_tick,
            "layer_idx": layer_idx,
            "t0": b.t0,
            "kept": [list(c) for c, k in zip(b.contributors, b.keep) if k],
            "mask_id": b.mask_id,
        })
        return True

    def _install_soft(self, b: _Block, mask: np.ndarray) -> None:
        if b.soft is None or b.keep is None:
            return
        self.sink.on_forecast_soft(  # type: ignore[attr-defined]
            soft_step_codes(b.soft, b.keep, mask))
        self.stats["soft_installs"] = self.stats.get("soft_installs", 0) + 1

    def retire(self) -> None:
        """7H: forecasting paused (depth controller "off" mode): drop the
        in-force block; the policy falls back to its unpredicted order (LRU).
        Blocks still pending install later and are retired again."""
        if self.in_force is not None:
            self.in_force = None
            clear = getattr(self.sink, "on_forecast_cleared", None)
            if clear is not None:
                clear()
            self.stats["retired"] = self.stats.get("retired", 0) + 1

    # -- lifecycle -------------------------------------------------------------
    def invalidate(self, req_ids: Sequence[str], reason: str, now_tick: int) -> None:
        """Remove requests from the in-force block (rebuild). Pending blocks
        drop them at install via `SlotPool.is_current`, so callers must
        release or reset the request's slot too."""
        b = self.in_force
        if b is None or b.keep is None or b.masks is None or not req_ids:
            return
        gone = set(req_ids)
        removed = [
            i for i, c in enumerate(b.contributors) if b.keep[i] and c[0] in gone
        ]
        if not removed:
            return
        b.keep[removed] = False
        mask = or_masks(b.masks, b.keep)
        b.mask_id = self._new_mask_id(mask)
        self.sink.on_forecast(mask, b.t0, now_tick)
        if b.probs is not None:
            self.sink.on_forecast_probs(  # type: ignore[attr-defined]
                sum_probs(b.probs, b.keep), b.probs[b.keep])
        self._install_soft(b, mask)
        self.stats["rebuilds"] += 1
        self._emit({
            "type": "fc_rebuild",
            "seq": b.seq,
            "removed": [list(b.contributors[i]) for i in removed],
            "reason": reason,
            "tick": now_tick,
            "mask_id": b.mask_id,
        })

    def live_contributors(self) -> set[str]:
        """Requests the in-force or a pending block still counts on."""
        out: set[str] = set()
        b = self.in_force
        if b is not None and b.keep is not None:
            out.update(c[0] for c, k in zip(b.contributors, b.keep) if k)
        for p in self.pending:
            out.update(c[0] for c in p.contributors if self.pool.is_current(c))
        return out

    def find_violations(
        self, scheduled: dict[str, int], finished: set[str]
    ) -> list[str]:
        """D8 depth-to-tick check: every live contributor must be scheduled
        with exactly one token this iteration (verify mode: scheduled at all),
        or have finished."""
        return sorted(
            r
            for r in self.live_contributors()
            if r not in finished
            and (r not in scheduled if self.verify else scheduled.get(r) != 1)
        )

    def summary(self) -> dict[str, Any]:
        s = dict(self.stats)
        s["install_lag_hist"] = dict(sorted(s["install_lag_hist"].items()))
        n = s["depth0_usable_count"]
        s["depth0_usable_mean"] = s["depth0_usable_sum"] / n if n else None
        tot = s["published"] + s["dropped"]
        s["drop_rate"] = s["dropped"] / tot if tot else 0.0
        lags = s["install_lag_hist"]
        if lags:
            tot_i = sum(lags.values())
            acc, med = 0, None
            for lag, c in lags.items():
                acc += c
                if acc * 2 >= tot_i:
                    med = lag
                    break
            s["install_lag_median"] = med
        extra = getattr(self, "extra_stats", None)
        if extra is not None:
            s.update(extra())
        return s


# --------------------------------------------------------------------------
# events: CUDA or fake
# --------------------------------------------------------------------------
class _DoneEvent:
    def query(self) -> bool:
        return True


class FakeSideStream:
    """CPU stand-in for the side stream (Gate 1d): work runs inline, but each
    recorded event completes only when the test advances `completed` past its
    ticket, so pending-graph and quarantine states can be simulated."""

    def __init__(self, auto_complete: bool = True):
        self.auto = auto_complete
        self.issued = 0
        self.completed = 0

    def record(self) -> EventLike:
        self.issued += 1
        ticket = self.issued
        if self.auto:
            self.completed = self.issued

        class _Ev:
            def query(_self) -> bool:  # noqa: N805
                return self.completed >= ticket

            def synchronize(_self) -> None:  # noqa: N805
                self.completed = max(self.completed, ticket)

        return _Ev()

    def complete_all(self) -> None:
        self.completed = self.issued


# --------------------------------------------------------------------------
# per-step plan (built by the runner, or by tests)
# --------------------------------------------------------------------------
@dataclass
class ReqStep:
    """One request's share of an iteration, in input-batch order.

    Attributes:
        req_id: Request id.
        num_tokens: Tokens scheduled this iteration.
        is_decode: True if this is a decode step (one sampled token), False
            for a prefill chunk (including the recompute prefill of a resumed
            request).
        tail_tok: Ids of the last `<= ring_len` processed tokens, oldest first.
        tail_role: Their roles (ROLE_PROMPT / ROLE_SAMPLED).
        tail_capped: True where the offset must saturate (re-seen generated
            tokens of a recompute prefill).
        pos: Absolute position of the last processed token (-1 = unknown);
            used by `fc_route` records and the A4 truth source.
        tail_offset: Rows after the tail in this step (verify: the K draft
            rows, whose ids are not known tokens yet); the tail's capture rows
            end that many rows before the request's last row.
    """

    req_id: str
    num_tokens: int
    is_decode: bool
    tail_tok: list[int]
    tail_role: list[int]
    tail_capped: list[bool] = field(default_factory=list)
    pos: int = -1
    tail_offset: int = 0


@dataclass
class StepPlan:
    iteration: int
    reqs: list[ReqStep]
    finished: list[str] = field(default_factory=list)
    preempted: list[str] = field(default_factory=list)
    resumed: list[str] = field(default_factory=list)


def apply_lifecycle(
    mgr: ForecastManager, pool: SlotPool, plan: StepPlan, now_tick: int, last_done: EventLike
) -> list[int]:
    """D8 at an iteration start: the violation check against this schedule
    (before removals change the contributor set), finish/preempt removal
    (block rebuild; slot released into quarantine behind `last_done`, the
    side stream's last use), violation rebuild + slot reset, and slots for
    new requests. Returns the ring slots that need a reset."""
    resets: list[int] = []
    gone = list(plan.finished) + list(plan.preempted)
    scheduled = {r.req_id: r.num_tokens for r in plan.reqs if r.is_decode}
    violations = mgr.find_violations(scheduled, set(gone))
    if gone:
        mgr.invalidate(plan.finished, "finish", now_tick)
        mgr.invalidate(plan.preempted, "preempt", now_tick)
        for r in gone:
            pool.release(r, last_done)
    if violations:
        mgr.stats["schedule_violations"] += len(violations)
        mgr.invalidate(violations, "violation", now_tick)
        for r in violations:
            s = pool.reset(r)
            if s is not None:
                resets.append(s)
    for r in plan.reqs:
        if pool.slot_of(r.req_id) is None:
            resets.append(pool.alloc(r.req_id))
    return resets


# --------------------------------------------------------------------------
# runtime (device state + side stream)
# --------------------------------------------------------------------------
class ForecastRuntime:
    """Owns the history ring, capture/drafter buffer sets, pinned D2H slots,
    the side stream and the predictor (D7). The runner calls `begin_step`
    before the forward and `end_step` after drafting; the expert-cache
    offloader calls `capture_layer` per MoE layer and `manager.poll` at every
    `iter_expert_waves` entry.

    On CPU (tests) pass `fake=FakeSideStream(...)`: side work runs inline and
    event completion is test-controlled.
    """

    def __init__(
        self,
        card: ForecastCard,
        manager: ForecastManager,
        predictor: Callable[..., torch.Tensor],
        embed_weight: torch.Tensor | None,
        max_num_seqs: int,
        quarantine: int,
        device: torch.device | str,
        n_buf: int = 2,
        drafter_dim: int = 2048,
        hidden_dtype: torch.dtype = torch.bfloat16,
        logits_dtype: torch.dtype = torch.bfloat16,
        fake: FakeSideStream | None = None,
        timing: bool = False,
        autocast_dtype: torch.dtype | None = None,
        use_graphs: bool = False,
        dump_path: str = "",
        dump_iters: int = 0,
        hist_active_rows: bool = False,
        wait_l0: bool = False,
        capture_staged: bool = False,
        side_stream: torch.cuda.Stream | None = None,
        stage_max_tokens: int | None = None,
        emit_probs: bool = False,
        soft_top: int = 0,
    ):
        self.card = card
        self.manager = manager
        self.pool = manager.pool
        self.predictor = predictor
        self.embed_weight = embed_weight
        self.device = torch.device(device)
        self.max_num_seqs = max_num_seqs
        self.n_buf = n_buf
        self.fake = fake
        self.timing = timing
        self.autocast_dtype = autocast_dtype
        self.cuda = self.device.type == "cuda" and fake is None
        self.use_graphs = use_graphs and self.cuda
        # Phase 5d O2: when a step's capture rows fit in its hist bucket
        # (every pure-decode step), reduce only the first `b` capture rows
        # instead of the whole prefill-sized buffer (`max_rows`).
        self.hist_active_rows = hist_active_rows
        self.wait_l0 = wait_l0
        # Phase 5e S1: in small steps (<= max_rows tokens) `capture_layer` only
        # keeps each layer's router logits / top-k tensors (fresh per layer,
        # stream-ordered); `end_step` stacks all layers into the capture
        # buffers with a few launches instead of ~6 host-side torch calls per
        # layer on the host-bound forward.
        self.capture_staged = capture_staged
        # Phase 7B: verify steps run B(1+K) tokens with one capture row per
        # request, chosen only after sampling (`set_ctx_rows`), so they must
        # take the staged path although they exceed `max_rows`.
        self.stage_max_tokens = stage_max_tokens
        # Phase 5e (S3 validation): sync-free per-iteration checksums of the
        # drafter outputs and forecast bits, accumulated on the side stream and
        # read once at exit (`write_checksum`). Equal across two runs of a
        # deterministic schedule iff every forecast was computed identically.
        self.checksum_path = os.environ.get("VLLM_MTP_FORECAST_CHECKSUM", "")
        self._chk: torch.Tensor | None = None
        self._chk_w: torch.Tensor | None = None
        # Phase 5e race hunt: per-iteration sums (no syncs) of the drafter's
        # inputs/outputs on its stream and of what the forecast reads on the
        # side stream; `<path>.npy`, rows = iteration % _RT_ROWS.
        self.race_path = os.environ.get("VLLM_MTP_RACE_TRACE", "")
        self._rt_dev: torch.Tensor | None = None
        self._rt_host: torch.Tensor | None = None
        self._staged = False
        self._stage_lg: list[torch.Tensor | None] = [None] * NUM_LAYERS
        self._stage_tk: list[torch.Tensor | None] = [None] * NUM_LAYERS
        self._rows_identity = False
        R = card.ring_len
        n_slots = max_num_seqs + quarantine
        # One extra ring slot that no request ever owns: bucket padding rows
        # point at it (pushing 0 rows), so no real slot is written twice.
        self.scratch_slot = n_slots
        self.ring = HistoryRing(n_slots + 1, R, self.device)
        self.max_rows = max_num_seqs * R
        self.buckets = _buckets(max_num_seqs)
        dev, L = self.device, NUM_LAYERS
        z = functools.partial(torch.zeros, device=dev)
        self.cap_rows = [z(self.max_rows, dtype=torch.int64) for _ in range(n_buf)]
        self.cap_logits = [z(L, self.max_rows, NUM_EXPERTS, dtype=logits_dtype) for _ in range(n_buf)]
        self.cap_topk = [z(L, self.max_rows, TOPK, dtype=torch.int64) for _ in range(n_buf)]
        self.drafter_hidden = [
            z(max_num_seqs, card.k_draft, drafter_dim, dtype=hidden_dtype) for _ in range(n_buf)
        ]
        self.draft_ids = [z(max_num_seqs, card.k_draft, dtype=torch.int64) for _ in range(n_buf)]
        # Static per-(buffer set, bucket) inputs/outputs of the two side-stream
        # programs, so the same code runs eagerly or as a CUDA graph replay.
        #   hist meta (b, 2 + 4R): slot, n_new, tok[R], role[R], iter[R], row[R]
        #   forecast meta (2b + 1,): input-batch index[b], slot[b], it_self
        self._hmeta = {(k, b): z(b, 2 + 4 * R, dtype=torch.int64)
                       for k in range(n_buf) for b in self.buckets}
        self._fmeta = {(k, b): z(2 * b + 1, dtype=torch.int64)
                       for k in range(n_buf) for b in self.buckets}
        self._bits = {(k, b): z(b, NUM_KEYS, dtype=torch.int16)
                      for k in range(n_buf) for b in self.buckets}
        # Phase 5 (MoE-Infinity on the V4p stack): per-request probability
        # tables (`depth_probs`) for a sink with `on_forecast_probs`.
        self.emit_probs = emit_probs
        self._probs = {(k, b): z(b, NUM_KEYS, dtype=torch.float32)
                       for k in range(n_buf) for b in self.buckets} if emit_probs else {}
        # Soft tier (simulator hopt_w_rank): ranks top_m+1..soft_top as codes
        self.soft_top = soft_top
        if soft_top and not (card.top_m == TOPK and TOPK < soft_top <= NUM_EXPERTS):
            raise ValueError(f"soft_top={soft_top} needs top_m={card.top_m} == {TOPK} < it <= "
                             f"{NUM_EXPERTS}")
        self._soft_codes = soft_rank_codes(card.top_m, soft_top).to(dev) if soft_top else None
        self._soft_steps = soft_steps(card.h_use, manager.verify, manager.verify_k)
        self._soft = {(k, b): z(b, self._soft_steps, NUM_KEYS, dtype=torch.uint8)
                      for k in range(n_buf) for b in self.buckets} if soft_top else {}
        self._graphs: dict[tuple[str, int, int], Any] = {}
        n_d2h = len(manager._free_d2h)
        self.d2h = [
            torch.zeros(max_num_seqs, NUM_KEYS, dtype=torch.int16, pin_memory=self.cuda)
            for _ in range(n_d2h)
        ]
        self.d2h_np = [t.numpy().view(np.uint16) for t in self.d2h]
        self.d2h_probs = [
            torch.zeros(max_num_seqs, NUM_KEYS, dtype=torch.float32, pin_memory=self.cuda)
            for _ in range(n_d2h)
        ] if emit_probs else []
        self.d2h_probs_np = [t.numpy() for t in self.d2h_probs]
        self.d2h_soft = [
            torch.zeros(max_num_seqs, self._soft_steps, NUM_KEYS, dtype=torch.uint8,
                        pin_memory=self.cuda)
            for _ in range(n_d2h)
        ] if soft_top else []
        self.d2h_soft_np = [t.numpy() for t in self.d2h_soft]
        # S3 passes a unique stream: the side programs' graphs (captured on it)
        # then run concurrently with the target without sharing its cuBLAS
        # workspace, which a pooled stream could.
        self.side_stream = (
            side_stream if side_stream is not None
            else torch.cuda.Stream(device=dev) if self.cuda else None
        )
        self.ev_side_done: dict[int, EventLike] = {}
        self._step: StepPlan | None = None
        self._set = 0
        self._n_rows = 0
        self._hbucket = 0
        # 7H: drafts last written per buffer set (zero-init = all columns 0);
        # VLLM_MTP_BG_DEPTH / _DEPTH_CTRL set -> blocks carry their draft count
        self._buf_drafts = [0] * self.n_buf
        self._dyn_drafts = bool(
            int(os.environ.get("VLLM_MTP_BG_DEPTH", "0") or 0)
            or os.environ.get("VLLM_MTP_DEPTH_CTRL", "")
        )
        if soft_top and self._dyn_drafts:
            raise ValueError("soft tier: VLLM_MTP_BG_DEPTH / VLLM_MTP_DEPTH_CTRL not supported")
        self._pending_resets: list[int] = []
        self._decode_idx: list[int] = []  # input-batch indices of decode reqs
        self._gate_src: tuple[int, list[int]] | None = None  # (iteration, dec)
        self._stall_timers: list[tuple[Any, Any]] = []
        # T runs (PLAN D9/D11): log each decode request's real top-8 per
        # iteration (`fc_route`) so replay can build truth blocks for the
        # same contributors. Costs a host sync per iteration.
        self.log_routes = False
        self._route_rows: list[tuple[str, int, int, int]] = []  # req, row, pos, token
        # Gates 3-pre/3b (debug, host sync per iteration): the first
        # `dump_iters` iterations' raw captures, live predictor inputs, graph
        # and eager logits. Static logits outputs exist only when dumping.
        self.dump_path, self.dump_iters = dump_path, dump_iters if dump_path else 0
        self._dump_recs: list[dict] = []
        self._dump_n = self._dump_part = 0
        self._logits_out = {
            (k, b): z(b, card.T, L, NUM_EXPERTS, dtype=torch.float32)
            for k in range(n_buf) for b in self.buckets
        } if self.dump_iters else {}

    # -- events ---------------------------------------------------------------
    def _record_side(self) -> EventLike:
        if self.fake is not None:
            return self.fake.record()
        if not self.cuda:
            return _DoneEvent()
        ev = torch.cuda.Event()
        ev.record(self.side_stream)
        return ev

    def _stall_wait(self, it: int) -> None:
        """Main stream must not overwrite buffer set `it % n_buf` before the
        side stream's last reader of it (iteration `it - n_buf`) is done."""
        prev = self.ev_side_done.pop(it - self.n_buf, None)
        if prev is None:
            return
        if not prev.query():
            self.manager.stats["buffer_stalls"] += 1
            if self.cuda and self.timing:
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
                torch.cuda.current_stream().wait_event(prev)  # type: ignore[arg-type]
                t1.record()
                self._stall_timers.append((t0, t1))
                return
        if self.cuda:
            torch.cuda.current_stream().wait_event(prev)  # type: ignore[arg-type]

    def drain_stall_timers(self) -> None:
        keep = []
        for t0, t1 in self._stall_timers:
            if t1.query():
                self.manager.stats["buffer_stall_ms"] += t0.elapsed_time(t1)
            else:
                keep.append((t0, t1))
        self._stall_timers = keep

    def _h2d(self, dst: torch.Tensor, rows: list[list[int]] | list[int]) -> None:
        src = torch.tensor(rows, dtype=torch.int64)
        if self.cuda:
            src = src.pin_memory()
        dst.copy_(src, non_blocking=self.cuda)

    # -- step start ---------------------------------------------------------------
    def begin_step(self, plan: StepPlan, now_tick: int) -> torch.Tensor | None:
        """Lifecycle (D8) and capture staging. Returns the device tensor of
        forward-token row indices to capture (`None` if nothing to capture)."""
        pool = self.pool
        it = plan.iteration
        last = self.ev_side_done.get(it - 1) or _DoneEvent()
        self._pending_resets += apply_lifecycle(self.manager, pool, plan, now_tick, last)
        self._step = plan
        self._stage_lg = [None] * NUM_LAYERS
        self._stage_tk = [None] * NUM_LAYERS
        if self.wait_l0:
            prev = [b for b in self.manager.pending if b.src_iter == it - 1]
            self.manager.wait_ev = prev[-1].done if prev else None
        k = self._set = it % self.n_buf
        self._stall_wait(it)
        # capture rows: each request's last <= ring_len processed tokens
        R = self.card.ring_len
        rows: list[int] = []
        meta: list[list[int]] = []
        start = 0
        self._decode_idx = []
        self._route_rows = []
        for i, r in enumerate(plan.reqs):
            n = min(r.num_tokens, R, len(r.tail_tok))
            first = len(rows)
            end = start + r.num_tokens - r.tail_offset
            rows.extend(range(end - n, end))
            start += r.num_tokens
            slot = pool.slot_of(r.req_id)
            assert slot is not None
            capped = (r.tail_capped or [False] * len(r.tail_tok))[len(r.tail_tok) - n:]
            pad = [0] * (R - n)
            tail = slice(len(r.tail_tok) - n, None)
            meta.append(
                [slot, n]
                + list(r.tail_tok[tail]) + pad
                + list(r.tail_role[tail]) + pad
                + [CAPPED_ITER if c else it for c in capped] + pad
                + list(range(first, first + n)) + pad
            )
            if r.is_decode:
                self._decode_idx.append(i)
                if n:
                    self._route_rows.append((r.req_id, first + n - 1, r.pos, r.tail_tok[-1]))
        if len(rows) > self.max_rows:
            raise RuntimeError(f"{len(rows)} capture rows > {self.max_rows}")
        self._n_rows = len(rows)
        self._staged = self.capture_staged and bool(rows) and start <= (
            self.stage_max_tokens or self.max_rows
        )
        self._rows_identity = rows == list(range(start))
        b = self._hbucket = _bucket_of(len(meta), self.buckets) if meta else 0
        if b:
            meta += [[self.scratch_slot] + [0] * (1 + 4 * R)] * (b - len(meta))
            self._h2d(self._hmeta[(k, b)], meta)
        if not rows:
            return None
        cap = self.cap_rows[k]
        self._h2d(cap[: len(rows)], rows)
        return cap[: len(rows)]

    # -- forward-time capture (called from iter_expert_waves) ----------------------
    def capture_layer(
        self, layer_idx: int, router_logits: torch.Tensor, topk_ids: torch.Tensor
    ) -> None:
        if self._step is None or self._n_rows == 0:
            return
        if self._staged:
            self._stage_lg[layer_idx] = router_logits
            self._stage_tk[layer_idx] = topk_ids
            return
        k, n = self._set, self._n_rows
        rows = self.cap_rows[k][:n]
        torch.index_select(router_logits, 0, rows, out=self.cap_logits[k][layer_idx, :n])
        torch.index_select(topk_ids.long(), 0, rows, out=self.cap_topk[k][layer_idx, :n])

    def drafter_buffer(self) -> torch.Tensor:
        """The proposer writes `(B, K, drafter_dim)` step hiddens here (D6)."""
        return self.drafter_hidden[self._set]

    def set_ctx_rows(self, rows: torch.Tensor | None) -> None:
        """Phase 7B (verified drafts, ring_len 1): the ctx row of each request
        is its last ACCEPTED token (`token_indices_to_sample`, input-batch
        order, one per request), known only after sampling. Overwrites this
        step's capture rows on the main stream before the staged flush."""
        if rows is None or self._step is None or self._n_rows == 0:
            return
        if self.card.ring_len != 1:
            raise RuntimeError("set_ctx_rows needs ring_len 1")
        if not self._staged:
            # captured per layer during the forward (a mixed step over
            # `stage_max_tokens`): ctx stays the bonus row (`tail_offset`)
            self.manager.stats["ctx_rows_unstaged"] = (
                self.manager.stats.get("ctx_rows_unstaged", 0) + 1
            )
            return
        n = self._n_rows
        if rows.shape[0] < n:
            raise RuntimeError(f"{rows.shape[0]} ctx rows < {n} capture rows")
        self.cap_rows[self._set][:n].copy_(rows[:n])
        self._rows_identity = False

    # -- step end (side stream) -----------------------------------------------------
    def end_step_paused(self) -> None:
        """7H depth controller "off": close the step without capture flush,
        history/forecast work or publish (lifecycle resets stay pending until
        the next real `end_step`; no side-stream work, so nothing for a later
        step or slot reuse to wait for)."""
        if self._step is None:
            return
        self._stage_lg = [None] * NUM_LAYERS
        self._stage_tk = [None] * NUM_LAYERS
        self._staged = False
        self._gate_src = None
        self._step = None

    # -- step end (side stream) -----------------------------------------------------
    def end_step(
        self,
        draft_token_ids: torch.Tensor | None,
        now_tick: int,
        drafted: bool,
    ) -> None:
        """Enqueue hist_update (always) and the forecast (decode requests and a
        free D2H slot) on the side stream, gated on the main stream's work so
        far. `now_tick` is the engine tick after the iteration's last layer
        (the published block's `T0`)."""
        plan = self._step
        if plan is None:
            return
        k = self._set
        it = plan.iteration
        mgr = self.manager
        if self._staged:
            self._flush_staged(k)
        if self.log_routes and self._route_rows and mgr.write_event is not None:
            top = self.cap_topk[k][:, : self._n_rows].to(torch.uint8).cpu()
            for req_id, row, pos, tok in self._route_rows:
                mgr.write_event({
                    "type": "fc_route", "iter": it, "req": req_id, "pos": pos, "tok": tok,
                    "top8": top[:, row].tolist(),
                })
        n_drafts = None
        if drafted and draft_token_ids is not None and len(plan.reqs):
            # verify mode may run K < H_model drafts: later columns stay 0
            n_drafts = draft_token_ids.shape[1]
            self.draft_ids[k][: draft_token_ids.shape[0], :n_drafts].copy_(draft_token_ids)
            if n_drafts < self._buf_drafts[k]:
                # 7H: fewer drafts than this buffer set last held (the drafter
                # wrote hidden rows < n_drafts only): zero the rest
                self.draft_ids[k][:, n_drafts:].zero_()
                self.drafter_hidden[k][:, n_drafts:].zero_()
            self._buf_drafts[k] = n_drafts
        resets = list(self._pending_resets)
        dec = list(self._decode_idx) if drafted else []
        seq = d2h = None
        if dec:
            seq = mgr.next_seq()
            d2h = mgr.acquire_d2h()
            if d2h is None:
                mgr.drop(seq, it)
        run_forecast = bool(dec) and d2h is not None
        contributors: list[Contributor] = []
        fb = 0
        if run_forecast:
            contributors = [
                self.pool.identity(plan.reqs[i].req_id) for i in dec  # type: ignore[misc]
            ]
            fb = _bucket_of(len(dec), self.buckets)
            pad = fb - len(dec)
            self._h2d(
                self._fmeta[(k, fb)],
                dec + [0] * pad + [c[1] for c in contributors] + [self.scratch_slot] * pad
                + [it + 1],
            )
        if self.cuda:
            assert self.side_stream is not None
            main_done = torch.cuda.Event()
            main_done.record()
            self.side_stream.wait_event(main_done)
            ctx: Any = torch.cuda.stream(self.side_stream)
        else:
            ctx = contextlib.nullcontext()
        with ctx, nvtx_scope("fc: side_enqueue"):
            self._apply_resets()
            if self._hbucket:
                self._run(self._hist_kind(), k, self._hbucket)
            done = None
            if run_forecast:
                assert d2h is not None
                self._run("forecast", k, fb)
                self.d2h[d2h][: len(dec)].copy_(
                    self._bits[(k, fb)][: len(dec)], non_blocking=self.cuda
                )
                if self.emit_probs:
                    self.d2h_probs[d2h][: len(dec)].copy_(
                        self._probs[(k, fb)][: len(dec)], non_blocking=self.cuda
                    )
                if self.soft_top:
                    self.d2h_soft[d2h][: len(dec)].copy_(
                        self._soft[(k, fb)][: len(dec)], non_blocking=self.cuda
                    )
                if self.checksum_path and self.cuda:
                    self._accumulate_checksum(k, fb, len(dec), len(plan.reqs), it)
                if self.race_path and self.cuda:
                    self._race_forecast(k, fb, len(dec), len(plan.reqs), it)
                done = self._record_side()
            self.ev_side_done[it] = self._record_side()
            if self.cuda and _S3_BEACONS:
                from vllm.model_executor.offloader import s3_beacons

                s3_beacons.name_stream(self.side_stream, "fc_side")
                s3_beacons.beacon("fc.done")
        if self._dump_n < self.dump_iters:
            self._dump_step(plan, k, resets, dec if run_forecast else [], fb, drafted)
        self._gate_src = (it, dec) if run_forecast else None
        if run_forecast:
            assert seq is not None and d2h is not None and done is not None
            mgr.stats["forecast_steps"] += 1
            with nvtx_scope("fc: publish"):
                mgr.publish(
                    seq, it, now_tick, contributors, fb, d2h, self.d2h_np[d2h], done,
                    host_probs=self.d2h_probs_np[d2h] if self.emit_probs else None,
                    drafts=n_drafts if self._dyn_drafts else None,
                    host_soft=self.d2h_soft_np[d2h] if self.soft_top else None,
                )
        self._step = None

    def gate_drafts(
        self, resident: np.ndarray, threshold: float | Sequence[float],
        count_base: bool = False,
    ) -> list[tuple[int, int]]:
        """Phase 7B gate (verify mode): after `end_step`, wait for the forecast
        just published and, per decode request, keep drafts 1..i-1 where i is
        the first draft whose predicted experts (depth-i bits) are less than
        `threshold` available (a sequence gives one threshold per draft depth
        1, 2, ...; its last value covers deeper drafts). Available = resident
        now, plus (`count_base`)
        the experts predicted for every decode request's base token (depth 0),
        which the next step loads anyway. Clears the dropped depths in the
        block's masks (they will not run). Returns (input-batch index, drafts
        kept)."""
        src = self._gate_src
        self._gate_src = None
        mgr = self.manager
        if src is None or not mgr.pending or mgr.pending[-1].src_iter != src[0]:
            return []
        b = mgr.pending[-1]
        assert b.done is not None and b.host_masks is not None
        sync = getattr(b.done, "synchronize", None)
        if sync is not None:
            sync()
        else:
            while not b.done.query():
                pass
        dec = src[1]
        K = self.card.h_use - 1
        masks = b.host_masks[: len(dec)]
        depth = np.arange(1, K + 1, dtype=np.uint16)[None, :, None]
        pred = ((masks[:, None, :] >> depth) & 1).astype(bool)  # (nd, K, keys)
        n_pred = pred.sum(-1)
        avail = resident
        if count_base:
            avail = resident | np.bitwise_or.reduce(masks & 1, axis=0).astype(bool)
        frac = (pred & avail[None, None, :]).sum(-1) / np.maximum(n_pred, 1)
        thr = np.atleast_1d(np.asarray(threshold, dtype=np.float64))
        thr = np.concatenate([thr, np.repeat(thr[-1:], max(K - len(thr), 0))])[:K]
        low = frac < thr[None, :]
        keep = np.where(low.any(1), low.argmax(1), K)
        masks &= ((1 << (keep + 1)) - 1).astype(np.uint16)[:, None]
        st = mgr.stats
        st["gate_steps"] = st.get("gate_steps", 0) + 1
        hist = st.setdefault("gate_kept_hist", {})
        for n in keep.tolist():
            hist[n] = hist.get(n, 0) + 1
        fs = st.setdefault("gate_frac_sum", [0.0] * K)
        for d in range(K):
            fs[d] += float(frac[:, d].sum())
        st["gate_frac_n"] = st.get("gate_frac_n", 0) + len(dec)
        return list(zip(dec, keep.tolist()))

    def _accumulate_checksum(self, k: int, fb: int, nd: int, B: int, it: int) -> None:
        if self._chk is None:
            g = torch.Generator().manual_seed(0)
            self._chk = torch.zeros(4, dtype=torch.float64, device=self.device)
            self._chk_w = torch.rand(NUM_KEYS, generator=g, dtype=torch.float64).to(self.device)
            self._chk_host = torch.zeros(4, dtype=torch.float64, pin_memory=True)
            names = ("chk_bits", "chk_drafter_hidden", "chk_draft_ids", "chk_n")
            self.manager.extra_stats = lambda: dict(zip(names, self._chk_host.tolist()))
        assert self._chk_w is not None
        w = float(it % 1009 + 1)
        c = self._chk
        c[0] += (self._bits[(k, fb)][:nd].to(torch.float64) * self._chk_w).sum() * w
        c[1] += self.drafter_hidden[k][:B].to(torch.float64).sum() * w
        c[2] += self.draft_ids[k][:B].to(torch.float64).sum() * w
        c[3] += 1
        # read by the basic-stats writer (survives the harness's SIGTERM)
        self._chk_host.copy_(c, non_blocking=True)

    def _race_rows(self) -> torch.Tensor:
        if self._rt_dev is None:
            self._rt_dev = torch.zeros(_RT_ROWS, 10, dtype=torch.float64, device=self.device)
            self._rt_host = torch.zeros(_RT_ROWS, 10, dtype=torch.float64, pin_memory=True)
        return self._rt_dev

    def race_drafter(self, col: int, tensors: Sequence[torch.Tensor]) -> None:
        """On the drafter's stream: sums of `tensors` into columns `col..` of
        this iteration's row (4-7 inputs before the drafter, 8-9 outputs
        right after it)."""
        if not self.race_path or self._step is None:
            return
        row = self._race_rows()[self._step.iteration % _RT_ROWS]
        for i, t in enumerate(tensors):
            row[col + i] = t.to(torch.float64).sum()

    def _race_forecast(self, k: int, fb: int, nd: int, B: int, it: int) -> None:
        """On the side stream after the forecast: what it read and produced
        (columns 0-3); every 256 iterations the table goes to disk."""
        if self._chk_w is None:
            g = torch.Generator().manual_seed(0)
            self._chk_w = torch.rand(NUM_KEYS, generator=g, dtype=torch.float64).to(self.device)
        row = self._race_rows()[it % _RT_ROWS]
        n = self._n_rows
        row[0] = (self._bits[(k, fb)][:nd].to(torch.float64) * self._chk_w).sum()
        row[1] = self.drafter_hidden[k][:B].to(torch.float64).sum()
        row[2] = self.draft_ids[k][:B].to(torch.float64).sum()
        row[3] = (self.cap_logits[k][:, :n].to(torch.float64).sum()
                  + self.cap_topk[k][:, :n].sum())
        if it % 256 == 0:
            assert self._rt_host is not None
            # the previous copy (256 iterations old) has completed
            np.save(self.race_path + ".tmp.npy", self._rt_host.numpy())
            os.replace(self.race_path + ".tmp.npy", self.race_path + ".npy")
            self._rt_host.copy_(self._race_rows(), non_blocking=True)

    def write_checksum(self) -> None:
        if not self.checksum_path or self._chk is None:
            return
        if self.cuda:
            torch.cuda.synchronize(self.device)
        with open(self.checksum_path, "w") as f:
            json.dump(dict(zip(("bits", "drafter_hidden", "draft_ids", "n"), self._chk.tolist())), f)

    def flush_capture(self) -> None:
        """S3: move staged captures into the capture buffers now (main
        stream, before the side-stream drafter waits on it)."""
        if self._staged:
            self._flush_staged(self._set)

    def _flush_staged(self, k: int) -> None:
        """S1: move this step's staged per-layer captures into buffer set `k`
        (main stream, before the side stream is released). Same values and
        row selection as the per-layer `index_select` path."""
        lg, tk = self._stage_lg, self._stage_tk
        missing = [i for i, t in enumerate(lg) if t is None]
        if missing:
            raise RuntimeError(f"S1 staged capture: layers {missing[:4]} not captured")
        n = self._n_rows
        with nvtx_scope("fc: capture_flush"):
            lgs = torch.stack(lg)  # type: ignore[arg-type]
            tks = torch.stack(tk)  # type: ignore[arg-type]
            if self._rows_identity and lgs.shape[1] == n:
                self.cap_logits[k][:, :n].copy_(lgs)
                self.cap_topk[k][:, :n].copy_(tks)
            else:
                rows = self.cap_rows[k][:n]
                self.cap_logits[k][:, :n].copy_(lgs.index_select(1, rows))
                self.cap_topk[k][:, :n].copy_(tks.index_select(1, rows))
        self._stage_lg = [None] * NUM_LAYERS
        self._stage_tk = [None] * NUM_LAYERS
        self._staged = False

    def _apply_resets(self) -> None:
        if self._pending_resets:
            s = torch.tensor(self._pending_resets, dtype=torch.int64)
            self.ring.reset(s.to(self.device, non_blocking=self.cuda))
            self._pending_resets = []

    # -- side-stream programs (eager or CUDA graph) ---------------------------------
    def _hist_kind(self) -> str:
        """`hist_b` reduces capture rows `[0, b)` only; valid when every row
        index in the hist meta is below the bucket size."""
        if self.hist_active_rows and self._n_rows <= self._hbucket:
            return "hist_b"
        return "hist"

    def _run(self, kind: str, k: int, b: int) -> None:
        g = self._graphs.get((kind, k, b))
        if g is not None:
            g.replay()
        elif kind == "forecast":
            self._forecast_impl(k, b)
        else:
            self._hist_impl(k, b, b if kind == "hist_b" else self.max_rows)

    def _hist_impl(self, k: int, b: int, rows: int | None = None) -> None:
        R = self.card.ring_len
        m = self._hmeta[(k, b)]
        n = self.max_rows if rows is None else rows
        ids, probs = reduce_router_rows(self.cap_logits[k][:, :n], self.cap_topk[k][:, :n])
        ids, probs = ids.transpose(0, 1), probs.transpose(0, 1)  # (rows, L, 32)
        ri = m[:, 2 + 3 * R : 2 + 4 * R]
        self.ring.push(
            m[:, 0], ids[ri], probs[ri], m[:, 2 : 2 + R], m[:, 2 + R : 2 + 2 * R],
            m[:, 2 + 2 * R : 2 + 3 * R], m[:, 1],
        )

    def _forecast_impl(self, k: int, b: int) -> None:
        card = self.card
        m = self._fmeta[(k, b)]
        dec, slots, it_self = m[:b], m[b : 2 * b], m[2 * b]
        inp = assemble_inputs(self.ring, slots, it_self, card.n_hist, self.embed_weight)
        hid = self.drafter_hidden[k].index_select(0, dec)
        dids = self.draft_ids[k].index_select(0, dec)
        kw = predictor_kwargs(inp)
        peam_out = self.emit_probs and card.peam
        fn = self.predictor.forward_peam if peam_out else self.predictor  # type: ignore[attr-defined]
        ctx = (torch.autocast(self.device.type, dtype=self.autocast_dtype, cache_enabled=False)
               if self.autocast_dtype is not None else contextlib.nullcontext())
        with ctx:
            res = fn(hid, inp["ctx_prob_ids"], inp["ctx_probs"], dids, **kw)
        logits = res[0] if peam_out else res
        if self.soft_top:
            assert self._soft_codes is not None
            bits, codes = depth_masks_and_codes(
                logits.float(), card.top_m, self.soft_top, card.h_use, self._soft_codes,
                self.manager.verify, self.manager.verify_k)
            self._bits[(k, b)].copy_(bits)
            self._soft[(k, b)].copy_(codes)
        else:
            self._bits[(k, b)].copy_(depth_masks(logits.float(), card.top_m, card.h_use))
        if peam_out:
            # Phase 6: the learned pEAM (softmax per layer) is the table
            self._probs[(k, b)].copy_(res[1].reshape(b, NUM_KEYS))
        elif self.emit_probs:
            self._probs[(k, b)].copy_(depth_probs(logits, card.h_use))
        out = self._logits_out.get((k, b))
        if out is not None:
            out.copy_(logits.float())

    # -- debug dump (Gates 3-pre / 3b) -----------------------------------------------
    def _dump_step(
        self, plan: StepPlan, k: int, resets: list[int], dec: list[int], fb: int,
        drafted: bool,
    ) -> None:
        """Record iteration `plan.iteration` after its side-stream work: what
        an offline re-assembly needs (raw captures, schedule, slots, resets)
        and what it is compared with (live inputs, graph + eager logits)."""
        if self.cuda:
            torch.cuda.synchronize(self.device)
        n, B = self._n_rows, len(plan.reqs)
        rec: dict[str, Any] = {
            "it": plan.iteration,
            "finished": list(plan.finished), "preempted": list(plan.preempted),
            "resumed": list(plan.resumed),
            "reqs": [
                (r.req_id, r.num_tokens, r.is_decode, list(r.tail_tok), list(r.tail_role),
                 list(r.tail_capped or []))
                for r in plan.reqs
            ],
            "slots": [self.pool.slot_of(r.req_id) for r in plan.reqs],
            "resets": resets,
            "hbucket": self._hbucket,
            "hist_kind": self._hist_kind() if self._hbucket else None,
            "hmeta": self._hmeta[(k, self._hbucket)].to("cpu", copy=True) if self._hbucket else None,
            "cap_logits": self.cap_logits[k][:, :n].to("cpu", copy=True),
            "cap_topk": self.cap_topk[k][:, :n].to(torch.uint8).to("cpu", copy=True),
            "drafted": drafted,
            "drafter_hidden": self.drafter_hidden[k][:B].to("cpu", copy=True),
            "draft_ids": self.draft_ids[k][:B].to("cpu", copy=True),
        }
        if dec:
            m = self._fmeta[(k, fb)]
            nd = len(dec)
            # the ring is unchanged since the forecast read it
            inp = assemble_inputs(self.ring, m[fb : 2 * fb], m[2 * fb], self.card.n_hist, None)
            rec.update(
                dec=list(dec), fmeta=m.to("cpu", copy=True),
                inputs={name: v[:nd].to("cpu", copy=True) for name, v in inp.items()},
                logits_live=self._logits_out[(k, fb)][:nd].to("cpu", copy=True),
                bits_live=self._bits[(k, fb)][:nd].to("cpu", copy=True),
            )
            if self.emit_probs:
                rec["probs_live"] = self._probs[(k, fb)][:nd].to("cpu", copy=True)
            ctx: Any = (torch.cuda.stream(self.side_stream) if self.cuda
                        else contextlib.nullcontext())
            with ctx:
                self._forecast_impl(k, fb)  # eager, same static buffers
            if self.cuda:
                torch.cuda.synchronize(self.device)
            eager = self._logits_out[(k, fb)][:nd]
            rec["graph_vs_eager_max_abs"] = float((eager - rec["logits_live"].to(eager.device)).abs().max())
        self._dump_recs.append(rec)
        self._dump_n += 1
        if len(self._dump_recs) >= 256 or self._dump_n >= self.dump_iters:
            self.flush_dump()

    def flush_dump(self) -> None:
        if not self._dump_recs:
            return
        torch.save(self._dump_recs, f"{self.dump_path}.part{self._dump_part:04d}.pt")
        self._dump_part += 1
        self._dump_recs = []

    def capture_graphs(self) -> None:
        """Capture `hist` and `forecast` for every (buffer set, bucket), once,
        before serving (Gate 3-pre checks replay == eager). The static inputs
        hold padding only, so warm-up/capture never touch a real slot."""
        if not self.use_graphs:
            return
        pool = torch.cuda.graph_pool_handle()
        stream = self.side_stream
        assert stream is not None
        for k in range(self.n_buf):
            for b in self.buckets:
                self._hmeta[(k, b)].zero_()
                self._hmeta[(k, b)][:, 0] = self.scratch_slot
                f = self._fmeta[(k, b)]
                f.zero_()
                f[b : 2 * b] = self.scratch_slot
                progs: list[tuple[str, Callable[[int, int], None]]] = [
                    ("hist", self._hist_impl), ("forecast", self._forecast_impl)]
                if self.hist_active_rows:
                    progs.append(("hist_b", lambda k, b: self._hist_impl(k, b, b)))
                for kind, fn in progs:
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(2):
                            fn(k, b)
                    torch.cuda.current_stream().wait_stream(stream)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=stream):
                        fn(k, b)
                    self._graphs[(kind, k, b)] = g
        torch.cuda.synchronize()


# --------------------------------------------------------------------------
# A4: truth blocks from a truth-capture run (PLAN D9)
# --------------------------------------------------------------------------
_TAG_RE = re.compile(r"(hoptw?-\d+)")


def request_tag(req_id: str) -> str | None:
    """The client tag (`hopt-<i>` / `hoptw-<i>`, sent as `X-Request-Id`)
    inside an engine request id; it keys a request across runs."""
    m = _TAG_RE.search(req_id)
    return m.group(1) if m else None


class TruthTable:
    """Per request tag, the token id and real top-8 routing (40, 8) at every
    decode position of a truth-capture run (`build_truth_table.py`)."""

    def __init__(self, path: str):
        z = np.load(path)
        self.rows: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
        for tag, start, n, off in zip(z["tags"], z["start"], z["count"], z["offset"]):
            sl = slice(int(off), int(off) + int(n))
            self.rows[str(tag)] = (int(start), z["tok"][sl], z["top8"][sl])

    def lookup(self, tag: str, pos: int) -> tuple[int, np.ndarray] | None:
        r = self.rows.get(tag)
        if r is None or not 0 <= pos - r[0] < len(r[1]):
            return None
        return int(r[1][pos - r[0]]), r[2][pos - r[0]]


class TruthRuntime:
    """A4 (PLAN D9): each decode request at position `p` contributes depth
    `d` = the logged real top-8 of position `p + 1 + d`, through the same
    contributor / OR / install / rebuild path as predicted blocks. Masks are
    built on the host and published complete (no drafter, predictor or side
    stream). A request whose processed token differs from the capture's has
    diverged: it contributes nothing from then on (counted)."""

    def __init__(
        self, card: ForecastCard, manager: ForecastManager, table: TruthTable, max_num_seqs: int
    ):
        self.card, self.manager, self.pool, self.table = card, manager, manager.pool, table
        self.log_routes = False
        self._step: StepPlan | None = None
        self.d2h = [np.zeros((max_num_seqs, NUM_KEYS), np.uint16)
                    for _ in range(len(manager._free_d2h))]
        self.diverged: set[str] = set()
        manager.stats.update(truth_contributions=0, truth_diverged=0, truth_untracked=0)

    def begin_step(self, plan: StepPlan, now_tick: int) -> None:
        apply_lifecycle(self.manager, self.pool, plan, now_tick, _DoneEvent())
        for r in list(plan.finished) + list(plan.preempted):
            self.diverged.discard(r)
        self._step = plan

    def capture_layer(self, *args: Any) -> None:
        pass

    def flush_capture(self) -> None:
        pass

    def write_checksum(self) -> None:
        pass

    def drafter_buffer(self) -> None:
        return None

    def capture_graphs(self) -> None:
        pass

    def drain_stall_timers(self) -> None:
        pass

    def flush_dump(self) -> None:
        pass

    def _mask(self, r: ReqStep) -> np.ndarray:
        st = self.manager.stats
        tag = request_tag(r.req_id)
        got = self.table.lookup(tag, r.pos) if tag is not None else None
        if got is None:
            st["truth_untracked"] += 1
            return np.zeros(NUM_KEYS, np.uint16)
        if r.req_id in self.diverged or got[0] != r.tail_tok[-1]:
            if r.req_id not in self.diverged:
                self.diverged.add(r.req_id)
                st["truth_diverged"] += 1
            return np.zeros(NUM_KEYS, np.uint16)
        st["truth_contributions"] += 1
        rows = []
        for d in range(self.card.h_use):
            nxt = self.table.lookup(tag, r.pos + 1 + d)  # type: ignore[arg-type]
            rows.append(None if nxt is None else nxt[1])  # None past the end: clip
        return truth_mask(rows, self.card.h_use)

    def end_step(self, draft_token_ids: Any, now_tick: int, drafted: bool) -> None:
        plan, self._step = self._step, None
        if plan is None:
            return
        mgr = self.manager
        dec = [r for r in plan.reqs if r.is_decode and r.tail_tok]
        if not dec:
            return
        seq = mgr.next_seq()
        d2h = mgr.acquire_d2h()
        if d2h is None:
            mgr.drop(seq, plan.iteration)
            return
        buf = self.d2h[d2h]
        for j, r in enumerate(dec):
            buf[j] = self._mask(r)
        contributors = [self.pool.identity(r.req_id) for r in dec]
        mgr.stats["forecast_steps"] += 1
        mgr.publish(seq, plan.iteration, now_tick, contributors,  # type: ignore[arg-type]
                    len(dec), d2h, buf, _DoneEvent())


def _buckets(max_num_seqs: int) -> list[int]:
    out, n = [], 1
    while n < max_num_seqs:
        out.append(n)
        n *= 2
    return out + [max_num_seqs]


def _bucket_of(n: int, buckets: list[int]) -> int:
    for b in buckets:
        if b >= n:
            return b
    raise ValueError(f"batch {n} exceeds max_num_seqs {buckets[-1]}")


def forecast_env() -> dict[str, str]:
    """The env knobs this module reads (documented in PLAN D4/D7)."""
    keys = (
        "VLLM_MTP_DRAFT_ONLY",
        "VLLM_MTP_FORECAST_MODEL",
        "VLLM_MTP_FORECAST_H_USE",
        "VLLM_MTP_FORECAST_TOP_M",
        "VLLM_MTP_FORECAST_NBUF",
        "VLLM_MTP_FORECAST_QUARANTINE",
        "VLLM_MTP_FORECAST_GRAPHS",
        "VLLM_MTP_FORECAST_MASKS",
        "VLLM_MTP_FORECAST_DUMP",
        "VLLM_MTP_FORECAST_DUMP_ITERS",
        "VLLM_MTP_FORECAST_HIST_ACTIVE_ROWS",
        "VLLM_MTP_DO_SKIP_DRAFT_D2H",
        "VLLM_MTP_DO_EARLY_SAMPLED_D2H",
        "VLLM_MTP_FORECAST_WAIT_L0",
        "VLLM_MTP_CAPTURE_STAGED",
        "VLLM_MTP_DRAFTER_SIDE_STREAM",
        "VLLM_MTP_DRAFTER_LOOP_GRAPH",
        "VLLM_MTP_STREAM_PRIORITY",
        "VLLM_MTP_RACE_TRACE",
        "VLLM_MTP_FORECAST_CHECKSUM",
        "VLLM_MTP_DRAFTER_GRAPHS",
    )
    return {k: os.environ[k] for k in keys if k in os.environ}

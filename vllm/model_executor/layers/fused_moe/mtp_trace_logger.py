# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative-decoding-aware MoE expert trace logger.

This is an additive, worker-side logger built for the MTP expert-prediction
study. It exists alongside ``RoutedExpertsCapturer`` rather than replacing it,
because that capturer is indexed by *KV slot* and therefore cannot represent
speculative decoding:

* rejected draft tokens are written into KV slots that are later reused, so
  their routing is overwritten before the request finishes;
* the MTP drafter has its own KV address space, and its ``FusedMoE.layer_id``
  (derived from ``extract_layer_index``) is ``0``, colliding with target
  layer 0;
* there is no per-iteration / per-draft-position attribution.

Here the unit of logging is one **engine iteration**. Everything needed is
visible inside ``GPUModelRunner.execute_model``, so the scheduler is untouched.

Arrays are stored as raw little-endian buffers plus dtype/shape, never as
nested Python lists -- the pre-existing per-request logger calls ``.tolist()``,
which promotes fp16 to float64 msgpack and produces 150-200 MB per request.

Gemma-4 port (branch ``gemma4``). Differences from the Qwen3.5 traces:

* The drafter (``Gemma4MTP``, the ``-assistant`` checkpoint) is dense, so
  ``draft_layer_names`` is empty and the draft steps carry no routing.
* Its forward returns ``(draft_hidden, backbone_hidden)``: ``output_hidden``
  is the draft-dim state that produces the draft token (via lm_head), and
  ``output_backbone_hidden`` is ``post_projection(output_hidden)``, the
  backbone-dim state fed to the next step as ``input_hidden``.
* ``probs`` are ``softmax(router_logits)`` over all experts in fp32 (Gemma's
  router emits fp32 logits); ``topk_weights`` are what the model uses:
  renormalised top-k probabilities times a learned per-expert scale. The
  scales are written once per server to ``router_meta_pid*.npz``.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import torch
import zstandard

logger = logging.getLogger(__name__)

# Token role codes stored in the ``token_role`` array.
ROLE_PREFILL = 0
ROLE_DECODE = 1  # the always-correct token carried into this iteration
ROLE_DRAFT_BASE = 2  # ROLE_DRAFT_BASE + j == j-th MTP draft token

GATE_INPUT_MODES = ("none", "all", "every_n", "first_last")
PROB_MODES = ("none", "topm", "topm_ids", "full")

TRACE_FORMAT_VERSION = 1


def _pack(array: np.ndarray | None) -> dict[str, Any] | None:
    """Pack a numpy array as {dtype, shape, raw bytes}."""
    if array is None:
        return None
    contiguous = np.ascontiguousarray(array)
    return {
        "dtype": contiguous.dtype.str,
        "shape": list(contiguous.shape),
        "data": contiguous.tobytes(),
    }


def unpack(packed: dict[str, Any] | None) -> np.ndarray | None:
    """Inverse of :func:`_pack`; used by the offline trace readers."""
    if packed is None:
        return None
    return np.frombuffer(packed["data"], dtype=np.dtype(packed["dtype"])).reshape(
        packed["shape"]
    )


def next_iter_no(out_dir: str | Path) -> int:
    """First free ``iter_no`` in ``out_dir``: one past the largest ``iter_end``
    in its ``index_pid*.jsonl`` sidecars (0 for a new dir). A server restarted
    into the same dir (resumed collection) continues the numbering, so
    iterations stay strictly increasing across sessions and readers that sort
    chunks by ``iter_start`` never interleave two sessions."""
    last = -1
    for path in Path(out_dir).glob("index_pid*.jsonl"):
        with path.open() as fp:
            for line in fp:
                try:
                    last = max(last, int(json.loads(line)["iter_end"]))
                except (ValueError, KeyError, TypeError):
                    continue
    return last + 1


def prompt_tail_keep_mask(
    token_positions: np.ndarray,
    token_req_index: np.ndarray,
    req_num_prompt_tokens: np.ndarray,
    prompt_tail: int,
) -> np.ndarray | None:
    """Rows to keep under ``prompt_tail=N``, or ``None`` if all are kept.

    A row is dropped iff its absolute position is below ``P - N`` (``P`` = its
    request's prompt length), i.e. it is a prompt token older than the last
    ``N``. Every non-prompt row (bonus, drafts, recomputed outputs) has
    position ``>= P`` and is always kept; so is the last prompt row, whose
    hidden state seeds the first draft chain. ``P < 0`` (unknown) keeps all.
    """
    if prompt_tail <= 0 or len(token_positions) == 0:
        return None
    prompt = np.asarray(req_num_prompt_tokens, dtype=np.int64)[
        np.asarray(token_req_index, dtype=np.int64)
    ]
    drop = (prompt >= 0) & (
        np.asarray(token_positions, dtype=np.int64) < prompt - prompt_tail
    )
    if not drop.any():
        return None
    return ~drop


@dataclass
class MTPTraceConfig:
    """Knobs for what the tracer records and how much it is allowed to write."""

    out_dir: str
    gate_input_mode: str = "every_n"
    gate_input_every_n: int = 4
    prob_mode: str = "topm"
    prob_top_m: int = 32
    iters_per_chunk: int = 64
    # Keep the drafter's second output (Gemma4MTP backbone state). Redundant:
    # its carried row is the next step's input_hidden, the rest is
    # post_projection(output_hidden).
    draft_backbone: bool = True
    # Hard cap on bytes written; tracing self-disables past this. 0 == no cap.
    max_bytes: int = 0
    compression_level: int = 3
    # Keep only the last N prompt rows per request (target routing and the
    # drafter's step-0 rows); 0 keeps all. See prompt_tail_keep_mask().
    prompt_tail: int = 0
    # Also write each target layer's raw router logits over all experts
    # (target.router_logits, the router's fp32 output).
    router_logits: bool = False

    def __post_init__(self) -> None:
        if self.gate_input_mode not in GATE_INPUT_MODES:
            raise ValueError(
                f"gate_input_mode must be one of {GATE_INPUT_MODES}, "
                f"got {self.gate_input_mode!r}"
            )
        if self.prob_mode not in PROB_MODES:
            raise ValueError(
                f"prob_mode must be one of {PROB_MODES}, got {self.prob_mode!r}"
            )
        if self.gate_input_every_n < 1:
            raise ValueError("gate_input_every_n must be >= 1")
        if self.prob_top_m < 1:
            raise ValueError("prob_top_m must be >= 1")
        if self.iters_per_chunk < 1:
            raise ValueError("iters_per_chunk must be >= 1")
        if self.prompt_tail < 0:
            raise ValueError("prompt_tail must be >= 0")

    def gate_input_layers(self, num_layers: int) -> list[int]:
        """Which target layers keep their full gate-input hidden state."""
        if self.gate_input_mode == "none":
            return []
        if self.gate_input_mode == "all":
            return list(range(num_layers))
        if self.gate_input_mode == "first_last":
            return sorted({0, num_layers - 1})
        return list(range(0, num_layers, self.gate_input_every_n))


class _ChunkWriter:
    """Background zstd chunk writer plus a request -> chunk index sidecar."""

    def __init__(self, out_dir: Path, compression_level: int) -> None:
        self._out_dir = out_dir
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._compression_level = compression_level
        self._session = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        self._pid = os.getpid()
        self._chunk_index = 0
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=8)
        self._lock = threading.Lock()
        self._bytes_written = 0
        self._error: Exception | None = None
        self._index_path = self._out_dir / f"index_pid{self._pid}_{self._session}.jsonl"
        self._index_fp = self._index_path.open("a")
        self._thread = threading.Thread(
            target=self._loop, name="mtp-trace-writer", daemon=True
        )
        self._thread.start()

    @property
    def bytes_written(self) -> int:
        with self._lock:
            return self._bytes_written

    def raise_if_failed(self) -> None:
        with self._lock:
            error = self._error
        if error is not None:
            raise RuntimeError("MTP trace writer thread failed") from error

    def submit(self, chunk: dict[str, Any]) -> None:
        self.raise_if_failed()
        # Block rather than drop: a dropped chunk would silently punch a hole in
        # the iteration sequence, which the offline joiner cannot detect.
        self._queue.put(chunk)

    def _loop(self) -> None:
        encoder = msgspec.msgpack.Encoder()
        compressor = zstandard.ZstdCompressor(level=self._compression_level)
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._write(item, encoder, compressor)
            except Exception as exc:  # noqa: BLE001 - surfaced via raise_if_failed
                with self._lock:
                    if self._error is None:
                        self._error = exc
                logger.exception("MTP trace writer failed")
            finally:
                self._queue.task_done()

    def _write(
        self,
        chunk: dict[str, Any],
        encoder: msgspec.msgpack.Encoder,
        compressor: zstandard.ZstdCompressor,
    ) -> None:
        with self._lock:
            index = self._chunk_index
            self._chunk_index += 1

        name = f"mtp_trace_pid{self._pid}_{self._session}_chunk{index:08d}.msgpack.zst"
        target = self._out_dir / name
        temp = self._out_dir / f".{name}.tmp"
        payload = compressor.compress(encoder.encode(chunk))
        with temp.open("wb") as fp:
            fp.write(payload)
        os.replace(temp, target)

        entry = {
            "chunk": name,
            "iter_start": chunk["iter_start"],
            "iter_end": chunk["iter_end"],
            "request_ids": sorted(
                {
                    req_id
                    for iteration in chunk["iterations"]
                    for req_id in iteration["req_ids"]
                }
            ),
        }
        with self._lock:
            self._bytes_written += len(payload)
            self._index_fp.write(json.dumps(entry) + "\n")
            self._index_fp.flush()

    def close(self) -> None:
        self._queue.put(None)
        self._queue.join()
        self._thread.join(timeout=10.0)
        with self._lock:
            if not self._index_fp.closed:
                self._index_fp.close()


@dataclass
class _DraftStep:
    """One drafter forward pass within an iteration (real rows only)."""

    input_ids: torch.Tensor | None = None
    input_hidden: torch.Tensor | None = None
    output_hidden: torch.Tensor | None = None
    # Second forward output when the drafter returns a tuple (Gemma4MTP).
    output_backbone_hidden: torch.Tensor | None = None


@dataclass
class _IterationState:
    iter_no: int
    t_start_ns: int
    draft_steps: list[_DraftStep] = field(default_factory=list)


@dataclass
class _TargetBuffers:
    """Fixed device buffers the routers write every forward, CUDA-graph safe."""

    topk_ids: torch.Tensor  # int16 [T, L, k]
    topk_weights: torch.Tensor  # fp16 [T, L, k]
    probs: torch.Tensor  # fp16 [T, L, m]
    prob_ids: torch.Tensor  # uint8 [T, L, m]
    router_logits: torch.Tensor | None = None  # router dtype (fp32) [T, L, E]


class MTPTraceCapturer:
    """Collects per-iteration MoE routing for the target model and the drafter's
    per-step states, compatible with CUDA graphs and torch.compile.

    Target routing: each MoE layer's router calls the function from
    :meth:`make_target_trace_fn` inside the MoE op, which writes the step's
    routing into fixed device buffers with tensor ops only, so graph replays
    fill them too. :meth:`end_iteration` copies rows ``[:num_tokens]`` (the
    real, unpadded tokens) to the host. ``prob_ids[..., :k]`` are the router's
    real top-k ids; ranks k..m-1 are the next experts by probability.

    Drafter: the proposer calls :meth:`draft_step` after each drafter forward,
    outside any graph, with the real row count.

    Only tensor-parallel rank 0 records: the router is replicated across TP
    ranks and ``topk_ids`` are global expert IDs.
    """

    def __init__(
        self,
        cfg: MTPTraceConfig,
        num_experts: int,
        hidden_size: int,
        tp_rank: int = 0,
    ) -> None:
        if cfg.prob_mode != "topm_ids":
            raise ValueError("graph-mode MTP trace supports prob_mode=topm_ids only")
        if cfg.gate_input_mode != "none":
            raise ValueError("graph-mode MTP trace supports gate_input_mode=none only")
        self.cfg = cfg
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.enabled = tp_rank == 0
        self.disabled_reason: str | None = None

        self._target_layer_names: list[str] = []
        self._buf: _TargetBuffers | None = None
        self._state: _IterationState | None = None
        self._pending: list[dict[str, Any]] = []
        # Extra chunk-level metadata (e.g. model name, how probs were made).
        self.chunk_extra: dict[str, Any] = {}
        self._writer: _ChunkWriter | None = None
        # Offset added to the runner's iteration counter (see next_iter_no).
        self._iter_base = 0
        # Prefill iterations dropped whole by prompt_tail since the last
        # written record; stored on the next record.
        self._tail_skipped_iters = 0
        if self.enabled:
            self._iter_base = next_iter_no(cfg.out_dir)
            self._writer = _ChunkWriter(Path(cfg.out_dir), cfg.compression_level)

    # ------------------------------------------------------------------
    # binding
    # ------------------------------------------------------------------
    def configure_target_layers(
        self,
        layer_names: list[str],
        top_k: int,
        max_tokens: int,
        device: torch.device,
    ) -> None:
        """Register the target's MoE layer names (in layer order) and allocate
        the routing buffers for up to ``max_tokens`` tokens per forward."""
        self._target_layer_names = list(layer_names)
        num_layers = len(layer_names)
        m = min(self.cfg.prob_top_m, self.num_experts)
        if m < top_k:
            raise ValueError(f"prob_top_m={m} < top_k={top_k}")
        shape_k = (max_tokens, num_layers, top_k)
        shape_m = (max_tokens, num_layers, m)
        id_dtype = torch.uint8 if self.num_experts <= 256 else torch.int16
        self._buf = _TargetBuffers(
            topk_ids=torch.zeros(shape_k, dtype=torch.int16, device=device),
            topk_weights=torch.zeros(shape_k, dtype=torch.float16, device=device),
            probs=torch.zeros(shape_m, dtype=torch.float16, device=device),
            prob_ids=torch.zeros(shape_m, dtype=id_dtype, device=device),
            router_logits=(
                torch.zeros(
                    (max_tokens, num_layers, self.num_experts),
                    dtype=torch.float32,
                    device=device,
                )
                if self.cfg.router_logits
                else None
            ),
        )

    def make_target_trace_fn(self, layer_index: int):
        """Router trace callback for one layer: graph-safe buffer writes."""
        buf = self._buf
        assert buf is not None, "configure_target_layers() first"
        k = buf.topk_ids.shape[-1]
        m = buf.probs.shape[-1]

        def _trace(
            topk_ids: torch.Tensor,
            topk_weights: torch.Tensor | None,
            router_logits: torch.Tensor,
            hidden_states: torch.Tensor,
        ) -> None:
            n = topk_ids.shape[0]
            ids = topk_ids.long()
            probs = torch.softmax(router_logits, dim=-1, dtype=torch.float32)
            buf.topk_ids[:n, layer_index].copy_(topk_ids)
            if topk_weights is not None:
                buf.topk_weights[:n, layer_index].copy_(topk_weights)
            buf.probs[:n, layer_index, :k].copy_(probs.gather(-1, ids))
            buf.prob_ids[:n, layer_index, :k].copy_(topk_ids)
            if m > k:
                tail = probs.scatter(-1, ids, float("-inf")).topk(m - k, dim=-1)
                buf.probs[:n, layer_index, k:].copy_(tail.values)
                buf.prob_ids[:n, layer_index, k:].copy_(tail.indices)
            if buf.router_logits is not None:
                buf.router_logits[:n, layer_index].copy_(router_logits)

        return _trace

    def draft_step(
        self,
        input_ids: torch.Tensor | None,
        input_hidden: torch.Tensor | None,
        output: Any,
        num_rows: int,
    ) -> None:
        """Record one drafter forward; called by the proposer right after it.
        Inputs and outputs may be graph-owned buffers, so the real rows are
        copied before the next step reuses them."""
        state = self._state
        if state is None:
            return
        n = num_rows
        step = _DraftStep()
        if isinstance(input_ids, torch.Tensor):
            step.input_ids = input_ids[:n].clone()
        if isinstance(input_hidden, torch.Tensor):
            step.input_hidden = input_hidden[:n].to(torch.float16, copy=True)
        out = output[0] if isinstance(output, tuple) else output
        if isinstance(out, torch.Tensor):
            step.output_hidden = out[:n].to(torch.float16, copy=True)
        if self.cfg.draft_backbone and isinstance(output, tuple) and len(output) > 1:
            if isinstance(output[1], torch.Tensor):
                step.output_backbone_hidden = output[1][:n].to(torch.float16, copy=True)
        state.draft_steps.append(step)

    # ------------------------------------------------------------------
    # iteration lifecycle
    # ------------------------------------------------------------------
    def should_trace(self) -> bool:
        if not self.enabled or self._writer is None:
            return False
        if self.cfg.max_bytes and self._writer.bytes_written >= self.cfg.max_bytes:
            if self.disabled_reason is None:
                self.disabled_reason = "max_bytes reached"
                logger.warning(
                    "MTP tracing stopped: wrote %.1f GiB (max_bytes=%d)",
                    self._writer.bytes_written / (1 << 30),
                    self.cfg.max_bytes,
                )
            return False
        return True

    def begin_iteration(self, iter_no: int) -> None:
        if not self.should_trace():
            self._state = None
            return
        if self._state is not None:
            # Requires --no-async-scheduling (one open iteration at a time).
            logger.error(
                "MTPTraceCapturer.begin_iteration(%d) called while iteration "
                "%d's state was still open -- dropping it. Iterations are "
                "overlapping; run with --no-async-scheduling.",
                iter_no,
                self._state.iter_no,
            )
        self._state = _IterationState(
            iter_no=iter_no + self._iter_base, t_start_ns=time.time_ns()
        )

    def end_iteration(self, meta: dict[str, Any], num_tokens: int = 0) -> None:
        """Materialise the iteration (target rows ``[:num_tokens]``) and hand it
        to the writer."""
        state = self._state
        self._state = None
        if state is None or self._writer is None or num_tokens <= 0:
            return
        keep_idx = None
        if self.cfg.prompt_tail > 0 and meta:
            meta, keep_idx, _ = self._apply_prompt_tail(meta)
            if meta is None:
                self._tail_skipped_iters += 1
                return
        self._pending.append(self._build_record(state, meta, num_tokens, keep_idx))
        if len(self._pending) >= self.cfg.iters_per_chunk:
            self.flush()

    def _apply_prompt_tail(
        self, meta: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, np.ndarray | None, int]:
        """Drop prompt rows older than the last ``prompt_tail`` per request.

        Returns ``(meta, keep_idx, num_rows)``: the filtered metadata (``None``
        if the whole iteration is dropped), the kept row indices (``None`` if
        every row is kept) and the iteration's row count before filtering.
        Every written record gains ``req_num_tail_dropped`` (rows dropped per
        request in this iteration; ``req_num_scheduled - req_num_tail_dropped
        == rows``) and ``prompt_tail_skipped_iters_before`` (engine iterations
        dropped whole right before this one, so ``iter_no`` gaps are exact).
        """
        positions = unpack(meta["token_positions"])
        req_index = unpack(meta["token_req_index"])
        num_req = len(meta["req_ids"])
        prompt_len = meta.get("req_num_prompt_tokens")
        keep = None
        if prompt_len is not None:
            keep = prompt_tail_keep_mask(
                positions, req_index, unpack(prompt_len), self.cfg.prompt_tail
            )
        num_rows = len(positions)
        dropped = np.zeros(num_req, dtype=np.int32)
        if keep is not None:
            dropped = np.bincount(
                np.asarray(req_index, dtype=np.int64)[~keep], minlength=num_req
            ).astype(np.int32)
            if not keep.any() and not any(meta["req_sampled_token_ids"]):
                return None, None, num_rows
        meta = dict(meta)
        meta["req_num_tail_dropped"] = _pack(dropped)
        meta["prompt_tail_skipped_iters_before"] = self._tail_skipped_iters
        self._tail_skipped_iters = 0
        if keep is None:
            return meta, None, num_rows
        for key in ("token_ids", "token_positions", "token_req_index", "token_role"):
            meta[key] = _pack(unpack(meta[key])[keep])
        return meta, np.nonzero(keep)[0], num_rows

    def _build_record(
        self,
        state: _IterationState,
        meta: dict[str, Any],
        num_tokens: int,
        keep_idx: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """``keep_idx``: rows (of ``num_tokens``) kept by prompt_tail, applied
        to the target rows and to drafter steps with exactly ``num_tokens``
        rows (step 0, which runs over every row of the iteration)."""
        buf = self._buf
        assert buf is not None
        n = num_tokens
        index_cache: dict[torch.device, torch.Tensor] = {}

        def _np(
            tensor: torch.Tensor | None, dtype=None, filter_rows: bool = True
        ) -> np.ndarray | None:
            if tensor is None:
                return None
            if filter_rows and keep_idx is not None and tensor.shape[0] == n:
                index = index_cache.get(tensor.device)
                if index is None:
                    index = torch.from_numpy(keep_idx).to(tensor.device)
                    index_cache[tensor.device] = index
                tensor = tensor.index_select(0, index)
            host = tensor.cpu()
            if dtype is not None:
                host = host.to(dtype)
            return host.numpy()

        target_block = {
            "layer_names": self._target_layer_names,
            "topk_ids": _pack(_np(buf.topk_ids[:n])),
            "topk_weights": _pack(_np(buf.topk_weights[:n])),
            "probs": _pack(_np(buf.probs[:n])),
            "prob_ids": _pack(_np(buf.prob_ids[:n])),
            "gate_input_layers": _pack(np.asarray([], dtype=np.int32)),
            "gate_input": None,
        }
        if buf.router_logits is not None:
            target_block["router_logits"] = _pack(_np(buf.router_logits[:n]))
        draft_block = []
        for spec_step_idx, step in enumerate(state.draft_steps):
            # Only step 0 is row-aligned with the target rows; later steps
            # hold one row per request.
            rows = spec_step_idx == 0
            draft_block.append(
                {
                    "spec_step_idx": spec_step_idx,
                    "input_ids": _pack(_np(step.input_ids, torch.int32, rows)),
                    "input_hidden": _pack(_np(step.input_hidden, None, rows)),
                    "output_hidden": _pack(_np(step.output_hidden, None, rows)),
                    "output_backbone_hidden": _pack(
                        _np(step.output_backbone_hidden, None, rows)
                    ),
                    "topk_ids": None,
                    "topk_weights": None,
                    "probs": None,
                    "prob_ids": None,
                    "gate_input": None,
                }
            )
        record: dict[str, Any] = {
            "iter_no": state.iter_no,
            "t_start_ns": state.t_start_ns,
            "t_end_ns": time.time_ns(),
            "target": target_block,
            "draft": draft_block,
        }
        record.update(meta)
        return record

    def flush(self) -> None:
        if self._writer is None or not self._pending:
            return
        chunk = {
            "format_version": TRACE_FORMAT_VERSION,
            "iter_start": self._pending[0]["iter_no"],
            "iter_end": self._pending[-1]["iter_no"],
            "num_experts": self.num_experts,
            "hidden_size": self.hidden_size,
            "prob_mode": self.cfg.prob_mode,
            "prob_top_m": self.cfg.prob_top_m,
            "gate_input_mode": self.cfg.gate_input_mode,
            "draft_backbone": self.cfg.draft_backbone,
            # 0 = every prompt row kept; N = only the last N prompt rows per
            # request (see MTPTraceCapturer._apply_prompt_tail).
            "prompt_tail": self.cfg.prompt_tail,
            "target_layer_names": self._target_layer_names,
            "draft_layer_names": [],
            "iterations": self._pending,
        }
        if self.cfg.router_logits:
            chunk["router_logits_dtype"] = "float32"
            chunk["router_logits_note"] = (
                "target.router_logits [rows, layers, num_experts]: the router's "
                "raw fp32 logits (exact input of the routing softmax/top-k). "
                "probs = softmax(router_logits, -1) over all experts; topk_ids = "
                "their top-k; topk_weights = probs[topk_ids] / probs[topk_ids]."
                "sum() * per_expert_scale[layer, topk_ids] (router_meta_pid*.npz)"
                "; the scale never enters the softmax or the top-k."
            )
        chunk.update(self.chunk_extra)
        self._pending = []
        self._writer.submit(chunk)

    def close(self) -> None:
        self.flush()
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def build_iteration_meta(
    req_ids: list[str],
    num_scheduled_tokens: dict[str, int],
    num_computed_before: dict[str, int],
    spec_decode_tokens: dict[str, list[int]],
    sampled_token_ids: list[list[int]] | None,
    token_ids: np.ndarray,
    token_positions: np.ndarray,
    token_req_index: np.ndarray,
    num_prompt_tokens: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Assemble the per-iteration metadata block.

    ``num_accepted`` is derived as ``len(sampled) - 1``: the rejection sampler
    always emits the bonus token plus every accepted draft, so the accepted
    prefix length of ``spec_decode_tokens[req_id]`` follows directly.

    ``num_prompt_tokens`` (when given) is stored as ``req_num_prompt_tokens``
    (-1 = unknown) and decides roles of draft-free iterations: a request whose
    scheduled rows start inside its prompt is prefill. Without it, a final
    prompt chunk of exactly one token was labelled ROLE_DECODE.
    """
    scheduled = np.asarray(
        [num_scheduled_tokens.get(r, 0) for r in req_ids], dtype=np.int32
    )
    computed = np.asarray(
        [num_computed_before.get(r, 0) for r in req_ids], dtype=np.int32
    )
    drafts = [list(spec_decode_tokens.get(r, ())) for r in req_ids]
    num_draft = np.asarray([len(d) for d in drafts], dtype=np.int32)

    sampled: list[list[int]] = []
    num_accepted = np.zeros(len(req_ids), dtype=np.int32)
    for i, _ in enumerate(req_ids):
        emitted = (
            list(sampled_token_ids[i])
            if sampled_token_ids is not None and i < len(sampled_token_ids)
            else []
        )
        sampled.append(emitted)
        if num_draft[i] > 0 and emitted:
            num_accepted[i] = min(len(emitted) - 1, int(num_draft[i]))

    prompt_len = np.asarray(
        [(num_prompt_tokens or {}).get(r, -1) for r in req_ids], dtype=np.int32
    )

    # Token roles: prefill tokens, then for a spec-decode request the first
    # scheduled token is the carried-over correct token and the rest are drafts.
    roles = np.full(token_ids.shape[0], ROLE_PREFILL, dtype=np.uint8)
    offset = 0
    for i, req_id in enumerate(req_ids):
        count = int(scheduled[i])
        if count == 0:
            continue
        if num_draft[i] > 0:
            roles[offset] = ROLE_DECODE
            for j in range(1, count):
                roles[offset + j] = ROLE_DRAFT_BASE + (j - 1)
        elif count == 1 and computed[i] > 0:
            if prompt_len[i] < 0 or computed[i] >= prompt_len[i]:
                roles[offset] = ROLE_DECODE
        offset += count

    meta = {
        "req_ids": list(req_ids),
        "req_num_scheduled": _pack(scheduled),
        "req_num_computed_before": _pack(computed),
        "req_num_draft": _pack(num_draft),
        "req_num_accepted": _pack(num_accepted),
        "req_draft_token_ids": drafts,
        "req_sampled_token_ids": sampled,
        "token_ids": _pack(np.asarray(token_ids, dtype=np.int32)),
        "token_positions": _pack(np.asarray(token_positions, dtype=np.int32)),
        "token_req_index": _pack(np.asarray(token_req_index, dtype=np.int32)),
        "token_role": _pack(roles),
    }
    if num_prompt_tokens is not None:
        meta["req_num_prompt_tokens"] = _pack(prompt_len)
    return meta

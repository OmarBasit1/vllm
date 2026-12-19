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
PROB_MODES = ("none", "topm", "topm_ids", "full", "topm_ids_full")
# Modes that write the top-m probabilities with their expert ids. "topm_ids_full"
# additionally writes each target layer's raw router logits over ALL experts
# (``target.router_logits``, the exact input of the routing softmax/top-k, in
# the router's own dtype; bf16 is stored as its raw 16-bit pattern).
TOPM_IDS_MODES = ("topm_ids", "topm_ids_full")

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
    # Hard cap on bytes written; tracing self-disables past this. 0 == no cap.
    max_bytes: int = 0
    compression_level: int = 3
    # Keep only the last N prompt rows per request (target routing and the
    # drafter's step-0 rows); 0 keeps all. See prompt_tail_keep_mask().
    prompt_tail: int = 0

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


class _ForwardPatchHandle:
    """``.remove()``-compatible handle for the ``forward`` monkey-patch in
    ``bind_drafter()``, so ``MTPTraceCapturer.close()`` can restore the
    original bound method the same way it removes real hook handles."""

    def __init__(self, module: torch.nn.Module, original_forward: Any) -> None:
        self._module = module
        self._original_forward = original_forward

    def remove(self) -> None:
        try:
            del self._module.forward  # type: ignore[union-attr]
        except AttributeError:
            self._module.forward = self._original_forward  # type: ignore[method-assign]


@dataclass
class _DraftStep:
    """One MTP drafter forward pass within an iteration."""

    input_ids: torch.Tensor | None = None
    input_hidden: torch.Tensor | None = None
    output_hidden: torch.Tensor | None = None
    topk_ids: torch.Tensor | None = None
    topk_weights: torch.Tensor | None = None
    probs: torch.Tensor | None = None
    prob_ids: torch.Tensor | None = None
    gate_input: torch.Tensor | None = None


@dataclass
class _IterationState:
    iter_no: int
    t_start_ns: int
    target: dict[str, tuple[torch.Tensor, ...]] = field(default_factory=dict)
    draft_steps: list[_DraftStep] = field(default_factory=list)


class MTPTraceCapturer:
    """Collects per-iteration MoE routing for the target model and MTP drafter.

    Only tensor-parallel rank 0 records: the router is replicated across TP
    ranks and ``topk_ids`` are global expert IDs, so rank 0 already sees the
    complete routing decision.
    """

    def __init__(
        self,
        cfg: MTPTraceConfig,
        num_experts: int,
        hidden_size: int,
        tp_rank: int = 0,
    ) -> None:
        self.cfg = cfg
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.enabled = tp_rank == 0
        self.disabled_reason: str | None = None

        self._target_layer_names: list[str] = []
        self._draft_layer_names: list[str] = []
        self._gate_input_layers: set[int] = set()
        self._hook_handles: list[Any] = []

        self._state: _IterationState | None = None
        self._in_draft_pass = False
        self._pending: list[dict[str, Any]] = []
        self._writer: _ChunkWriter | None = None
        # Offset added to the runner's iteration counter (see next_iter_no).
        self._iter_base = 0
        # Prefill iterations dropped whole by prompt_tail since the last
        # written record; stored on the next record.
        self._tail_skipped_iters = 0
        self._router_logits_dtype: str | None = None
        # Extra chunk-header fields set by the runner (model, K, ...).
        self.chunk_extra: dict[str, Any] = {}
        if self.enabled:
            self._iter_base = next_iter_no(cfg.out_dir)
            self._writer = _ChunkWriter(Path(cfg.out_dir), cfg.compression_level)

    # ------------------------------------------------------------------
    # binding
    # ------------------------------------------------------------------
    def configure_target_layers(self, layer_names: list[str]) -> None:
        """Register the target model's MoE layer names, in layer order.

        This does *not* install any router capture callback -- the target
        model's routers are already driven by the shared capture closure in
        ``GPUModelRunner._bind_moe_capture_hooks`` (which also serves the
        legacy ``RoutedExpertsCapturer`` / ``MoEProfiler``), so a second,
        independent ``set_capture_fn`` here would silently clobber theirs.
        Call :meth:`capture_target` from that shared closure instead.
        """
        self._target_layer_names = list(layer_names)
        self._gate_input_layers = set(
            self.cfg.gate_input_layers(len(self._target_layer_names))
        )

    @property
    def wants_router_logits(self) -> bool:
        return self.cfg.prob_mode == "topm_ids_full"

    def capture_target(
        self,
        layer_name: str,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor | None,
        hidden_states: torch.Tensor,
        expert_probabilities: torch.Tensor | None,
        router_logits: torch.Tensor | None = None,
    ) -> None:
        """Record one target-model MoE layer's routing for the current
        iteration. Called from the shared capture closure."""
        state = self._state
        if state is None:
            return
        if layer_name not in self._target_layer_names:
            # Defensive: the shared capture closure in
            # GPUModelRunner._bind_moe_capture_hooks walks the same
            # static_forward_context dict this capturer's target-layer set
            # was built from, so if that dict ever again ends up containing
            # a non-target module (e.g. the MTP drafter's own MoE layer --
            # see the runner's exclusion of self._mtp_drafter_module_ids),
            # skip it here rather than corrupt state.target.
            return
        layer_index = self._target_layer_index(layer_name)
        gate_input = None
        if layer_index in self._gate_input_layers:
            gate_input = hidden_states.detach().to(torch.float16)
        probs, prob_ids = self._reduce_probs(expert_probabilities, topk_ids)
        state.target[layer_name] = (
            topk_ids.detach(),
            topk_weights.detach() if topk_weights is not None else None,
            probs,
            prob_ids,
            gate_input,
            router_logits.detach().clone()
            if self.wants_router_logits and router_logits is not None
            else None,
        )

    def bind_drafter(self, drafter_model: torch.nn.Module) -> None:
        """Install router capture callbacks and a forward wrapper on the MTP
        drafter model. Fully self-contained: nothing else drives the
        drafter's router capture_fn or forward wrapper, so no closure sharing
        is needed here (unlike the target model).

        NOTE: this does NOT use ``register_forward_pre_hook``/
        ``register_forward_hook``. Confirmed via live debugging (a router-
        level capture_fn fired correctly while these hooks never fired even
        once): drafter model classes are decorated with
        ``@support_torch_compile`` (``vllm/compilation/decorators.py``),
        which replaces the class's ``__call__`` outright
        (``cls.__call__ = __call__``). Under ``--enforce-eager`` that
        replacement's first branch is ``return self.forward(*args,
        **kwargs)`` -- a direct call to ``forward``, bypassing
        ``nn.Module._call_impl`` entirely, which is what normally runs
        registered forward hooks. The router capture worked because it's a
        plain function call inside the router's own ``forward()``, not a
        PyTorch hook. Fixed by monkey-patching ``drafter_model.forward``
        itself (an instance-level attribute shadows the class method, and
        the decorator's eager path calls exactly ``self.forward(...)``, so
        this is reached regardless of the ``__call__`` override).
        """
        from vllm.model_executor.layers.fused_moe.layer import FusedMoE
        from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

        draft_moes: list[tuple[str, Any]] = []
        for name, module in drafter_model.named_modules():
            if isinstance(module, FusedMoE) and isinstance(module.router, BaseRouter):
                draft_moes.append((name, module))
        draft_moes.sort(key=lambda item: item[0])
        self._draft_layer_names = [name for name, _ in draft_moes]
        for _name, module in draft_moes:
            module.router.set_capture_fn(self._make_draft_capture_fn())

        original_forward = drafter_model.forward

        def _wrapped_forward(*args: Any, **kwargs: Any) -> Any:
            self._drafter_pre_hook(drafter_model, args, kwargs)
            output = original_forward(*args, **kwargs)
            self._drafter_post_hook(drafter_model, args, kwargs, output)
            return output

        drafter_model.forward = _wrapped_forward  # type: ignore[method-assign]
        self._hook_handles.append(_ForwardPatchHandle(drafter_model, original_forward))

        logger.info(
            "MTP trace capturer bound: %d target MoE layers, %d drafter MoE "
            "layers, gate_input_mode=%s (%d layers kept), prob_mode=%s",
            len(self._target_layer_names),
            len(self._draft_layer_names),
            self.cfg.gate_input_mode,
            len(self._gate_input_layers),
            self.cfg.prob_mode,
        )

    def _make_draft_capture_fn(self):
        def _capture(
            topk_ids: torch.Tensor,
            topk_weights: torch.Tensor | None,
            hidden_states: torch.Tensor,
            expert_probabilities: torch.Tensor | None,
        ) -> None:
            state = self._state
            if state is None or not state.draft_steps:
                return
            step = state.draft_steps[-1]
            step.topk_ids = topk_ids.detach()
            step.topk_weights = (
                topk_weights.detach() if topk_weights is not None else None
            )
            step.probs, step.prob_ids = self._reduce_probs(expert_probabilities, topk_ids)
            if self.cfg.gate_input_mode != "none":
                step.gate_input = hidden_states.detach().to(torch.float16)

        return _capture

    def _target_layer_index(self, layer_name: str) -> int:
        return self._target_layer_names.index(layer_name)

    def _reduce_probs(
        self,
        probs: torch.Tensor | None,
        topk_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Apply the configured probability-retention mode.

        Returns ``(values, ids)``. ``ids`` is only populated for
        ``prob_mode="topm_ids"`` -- every other mode returns ``None`` there,
        matching the pre-existing on-disk shape for old readers.

        ``topk_ids`` (the router's REAL, already-selected top-k, k=8 here)
        is spliced into ranks 0..7 verbatim when given, rather than
        recomputed by independently top-k'ing ``probs``. This model has no
        ``e_score_correction_bias`` (confirmed live: routing is plain
        softmax-of-router_logits, no aux-loss-free bias term), so naively
        ``probs.topk(m)`` was expected to reproduce ``topk_ids`` exactly --
        it measured only ~71-75% row-level set overlap on a pilot corpus.
        Root cause: ``probs`` here comes from a SEPARATE, independent
        ``torch.softmax(router_logits)`` call (BaseRouter's
        ``_compute_expert_probability_map``), not the fused CUDA/Triton
        kernel's own internal top-k selection -- two computations of the
        same math via different code paths are not guaranteed bit-identical,
        and with 256 experts (many near-tied in probability, per the
        existing tail-mass measurements) that's enough drift to reorder the
        boundary. Splicing the real ``topk_ids``/their probs in guarantees
        ranks 0..7 always match what the model actually selected, which is
        what "whatever the actual model uses" means when there's no bias
        term to align to instead.
        """
        if probs is None or self.cfg.prob_mode == "none":
            return None, None
        detached = probs.detach()
        if self.cfg.prob_mode == "full":
            return detached.to(torch.float16), None
        # "topm"/"topm_ids": keep the m largest probabilities. Plain "topm"
        # keeps values only -- the IDs are recoverable from topk_ids for the
        # first k, and the tail mass is what matters for near-miss analysis.
        # "topm_ids" additionally keeps which expert each rank belongs to,
        # since ranks 9..m are otherwise anonymous. Expert ids are <256, so
        # uint8 is exactly wide enough (32 bytes/layer/token for m=32).
        m = min(self.cfg.prob_top_m, detached.shape[-1])
        with_ids = self.cfg.prob_mode in TOPM_IDS_MODES
        if not with_ids or topk_ids is None:
            top = detached.topk(m, dim=-1)
            ids = top.indices.to(torch.uint8) if with_ids else None
            return top.values.to(torch.float16), ids

        k = topk_ids.shape[-1]
        real_ids = topk_ids.long()
        real_vals = detached.gather(-1, real_ids)
        tail_m = max(m - k, 0)
        if tail_m == 0:
            return real_vals[..., :m].to(torch.float16), real_ids[..., :m].to(torch.uint8)
        # Mask out the real top-k so the tail can't re-list the same experts.
        masked = detached.scatter(-1, real_ids, float("-inf"))
        tail = masked.topk(tail_m, dim=-1)
        values = torch.cat([real_vals, tail.values], dim=-1).to(torch.float16)
        ids = torch.cat([topk_ids, tail.indices], dim=-1).to(torch.uint8)
        return values, ids

    # ------------------------------------------------------------------
    # drafter hooks
    # ------------------------------------------------------------------
    def _drafter_pre_hook(self, module, args, kwargs):
        state = self._state
        if state is None:
            return None
        step = _DraftStep()
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if isinstance(input_ids, torch.Tensor):
            step.input_ids = input_ids.detach()
        hidden = kwargs.get("hidden_states")
        if isinstance(hidden, torch.Tensor):
            step.input_hidden = hidden.detach().to(torch.float16)
        state.draft_steps.append(step)
        self._in_draft_pass = True
        return None

    def _drafter_post_hook(self, module, args, kwargs, output):
        state = self._state
        if state is None or not state.draft_steps:
            return None
        tensor = output[0] if isinstance(output, tuple) else output
        if isinstance(tensor, torch.Tensor):
            state.draft_steps[-1].output_hidden = tensor.detach().to(torch.float16)
        return None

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
            # Requires --no-async-scheduling: with async scheduling on,
            # execute_model() for this iteration can start before
            # end_iteration() for the previous one ran, so a still-in-flight
            # forward pass would keep writing into the state we're about to
            # replace here and silently corrupt the new iteration with a mix
            # of two batches' token counts (confirmed via a live crash in
            # _build_record's torch.stack). Drop the stale state loudly
            # instead of letting that happen again.
            logger.error(
                "MTPTraceCapturer.begin_iteration(%d) called while iteration "
                "%d's state was still open -- dropping it. This means "
                "iterations are overlapping, which corrupts captures; run "
                "with --no-async-scheduling.",
                iter_no,
                self._state.iter_no,
            )
        self._state = _IterationState(
            iter_no=iter_no + self._iter_base, t_start_ns=time.time_ns()
        )
        self._in_draft_pass = False

    def end_iteration(self, meta: dict[str, Any]) -> None:
        """Materialise the iteration record and hand it to the writer."""
        state = self._state
        self._state = None
        if state is None or self._writer is None:
            return
        if not state.target:
            return

        keep_idx, num_rows = None, 0
        if self.cfg.prompt_tail > 0 and meta:
            meta, keep_idx, num_rows = self._apply_prompt_tail(meta)
            if meta is None:
                self._tail_skipped_iters += 1
                return
        record = self._build_record(state, meta, keep_idx, num_rows)
        self._pending.append(record)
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
        keep_idx: np.ndarray | None = None,
        num_rows: int = 0,
    ) -> dict[str, Any]:
        """``keep_idx``: rows (of ``num_rows``) kept by prompt_tail, applied to
        the target block and to drafter steps with exactly ``num_rows`` rows
        (step 0, which runs over every row of the iteration)."""
        layer_names = [n for n in self._target_layer_names if n in state.target]

        def _stack(slot: int) -> torch.Tensor | None:
            parts = [state.target[name][slot] for name in layer_names]
            if any(p is None for p in parts):
                return None
            return torch.stack(parts, dim=1)

        topk_ids = _stack(0)
        topk_weights = _stack(1)
        probs = _stack(2)
        prob_ids = _stack(3)
        router_logits = _stack(5)
        if router_logits is not None:
            self._router_logits_dtype = str(router_logits.dtype).removeprefix("torch.")

        # Gate inputs are only kept for a subset of layers, so they are stacked
        # separately along with the layer indices they belong to.
        gate_layers = [
            i for i, name in enumerate(layer_names) if state.target[name][4] is not None
        ]
        gate_input = None
        if gate_layers:
            gate_input = torch.stack(
                [state.target[layer_names[i]][4] for i in gate_layers], dim=1
            )

        index_cache: dict[torch.device, torch.Tensor] = {}

        def _np(
            tensor: torch.Tensor | None, dtype=None, filter_rows: bool = True
        ) -> np.ndarray | None:
            if tensor is None:
                return None
            if filter_rows and keep_idx is not None and tensor.shape[0] == num_rows:
                index = index_cache.get(tensor.device)
                if index is None:
                    index = torch.from_numpy(keep_idx).to(tensor.device)
                    index_cache[tensor.device] = index
                tensor = tensor.index_select(0, index)
            host = tensor.cpu()
            if dtype is not None:
                host = host.to(dtype)
            if host.dtype == torch.bfloat16:
                # numpy has no bfloat16: keep the raw bit pattern (lossless)
                host = host.view(torch.int16)
            return host.numpy()

        target_block = {
            "layer_names": layer_names,
            "topk_ids": _pack(_np(topk_ids, torch.int16)),
            "topk_weights": _pack(_np(topk_weights, torch.float16)),
            "probs": _pack(_np(probs)),
            "prob_ids": _pack(_np(prob_ids, torch.uint8)),
            "gate_input_layers": _pack(np.asarray(gate_layers, dtype=np.int32)),
            "gate_input": _pack(_np(gate_input)),
        }
        if router_logits is not None:
            target_block["router_logits"] = _pack(_np(router_logits))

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
                    "topk_ids": _pack(_np(step.topk_ids, torch.int16, rows)),
                    "topk_weights": _pack(
                        _np(step.topk_weights, torch.float16, rows)
                    ),
                    "probs": _pack(_np(step.probs, None, rows)),
                    "prob_ids": _pack(_np(step.prob_ids, torch.uint8, rows)),
                    "gate_input": _pack(_np(step.gate_input, None, rows)),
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
            # 0 = every prompt row kept; N = only the last N prompt rows per
            # request (see MTPTraceCapturer._apply_prompt_tail).
            "prompt_tail": self.cfg.prompt_tail,
            "target_layer_names": self._target_layer_names,
            "draft_layer_names": self._draft_layer_names,
            "iterations": self._pending,
        }
        if self.wants_router_logits:
            chunk["router_logits_dtype"] = self._router_logits_dtype
            chunk["router_logits_note"] = (
                "target.router_logits [rows, layers, num_experts]: raw router "
                "logits; bfloat16 is stored as its int16 bit pattern. Router "
                "probabilities = softmax(router_logits.float(), -1); topk_ids "
                "are their top-k. probs/prob_ids are unchanged (top-m, from the "
                "router's own-dtype softmax)."
            )
        chunk.update(self.chunk_extra)
        self._pending = []
        self._writer.submit(chunk)

    def close(self) -> None:
        self.flush()
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles = []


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

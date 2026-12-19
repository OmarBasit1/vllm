# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FineMoE live-engine pieces (agents/paper_mlsys/finemoe PLAN).

`FineMoECapture` (PLAN D8, M2): records, per decode iteration and request,
the input token id and the fp32 softmax of every MoE layer's router logits
(the full gate distribution, S1), plus the routed top-k ids for the M2 check.
A prompt's last-token row (C7) is recorded too, marked `kind = 1`.

The model runner calls `begin_step` before each forward with the rows to
record and `end_step` after sampling; the offloader calls `capture_layer` at
every MoE layer. `end_step` appends the step to raw files with plain writes,
so the data survives the server being killed (run_cell stops it with
SIGTERM; `atexit` does not run):

    <dir>/meta.json   {"num_layers", "num_experts", "top_k"}
    <dir>/probs.f32   (n, L, J) float32, appended per step
    <dir>/topk.u8     (n, L, k) uint8
    <dir>/rows.jsonl  one [req_id, kind, position, token_id] per row; written
                      after the data, so a reader trusts min(lines, records)

Read with `load_capture`.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numba import njit

KIND_DECODE = 0
KIND_PROMPT_END = 1


@dataclass(frozen=True)
class CaptureRow:
    req_id: str
    kind: int
    row: int  # index into this forward's flattened token rows
    position: int
    token_id: int


class FineMoECapture:
    def __init__(self, out_dir: str) -> None:
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self._num_layers = 0
        self._probs: torch.Tensor | None = None  # (L, cap, J) f32, GPU
        self._topk: torch.Tensor | None = None  # (L, cap, k) u8, GPU
        self._rows_dev: torch.Tensor | None = None
        self._idx_host = torch.empty(0, dtype=torch.long)
        self._step: list[CaptureRow] = []
        self._seen = 0  # layers captured in the current step
        self._files: tuple | None = None
        self.stats = {"steps": 0, "rows": 0, "incomplete_steps": 0}

    def bind(self, num_layers: int) -> None:
        self._num_layers = num_layers

    def begin_step(self, rows: list[CaptureRow]) -> None:
        self.end_step()
        self._step = rows
        self._seen = 0
        if rows:
            self._idx_host = torch.tensor([r.row for r in rows], dtype=torch.long)

    def capture_layer(
        self, layer_idx: int, router_logits: torch.Tensor, topk_ids: torch.Tensor
    ) -> None:
        n = len(self._step)
        if n == 0:
            return
        dev = router_logits.device
        if self._probs is None or self._probs.shape[1] < n:
            cap = max(n, 8)
            L, J, k = self._num_layers, router_logits.shape[-1], topk_ids.shape[-1]
            self._probs = torch.empty((L, cap, J), dtype=torch.float32, device=dev)
            self._topk = torch.empty((L, cap, k), dtype=torch.uint8, device=dev)
            self._rows_dev = torch.empty(cap, dtype=torch.long, device=dev)
        assert self._topk is not None and self._rows_dev is not None
        rows = self._rows_dev[:n]
        if self._seen == 0:
            rows.copy_(self._idx_host)
        sel = router_logits.index_select(0, rows)
        self._probs[layer_idx, :n] = torch.softmax(sel, dim=-1, dtype=torch.float32)
        self._topk[layer_idx, :n] = topk_ids.index_select(0, rows).to(torch.uint8)
        self._seen += 1

    def _open(self, top_k: int, num_experts: int):
        if self._files is None:
            meta = {"num_layers": self._num_layers, "num_experts": num_experts,
                    "top_k": top_k}
            (self.out / "meta.json").write_text(json.dumps(meta))
            self._files = tuple(
                open(self.out / name, "ab")
                for name in ("probs.f32", "topk.u8", "rows.jsonl")
            )
        return self._files

    def end_step(self) -> None:
        rows, n = self._step, len(self._step)
        self._step = []
        if n == 0:
            return
        if self._seen != self._num_layers:
            self.stats["incomplete_steps"] += 1
            return
        assert self._probs is not None and self._topk is not None
        probs = self._probs[:, :n].transpose(0, 1).to("cpu", copy=True).numpy()
        topk = self._topk[:, :n].transpose(0, 1).to("cpu", copy=True).numpy()
        f_probs, f_topk, f_rows = self._open(topk.shape[-1], probs.shape[-1])
        f_probs.write(np.ascontiguousarray(probs).tobytes())
        f_topk.write(np.ascontiguousarray(topk).tobytes())
        f_probs.flush()
        f_topk.flush()
        lines = "".join(
            json.dumps([r.req_id, r.kind, r.position, r.token_id]) + "\n" for r in rows
        )
        f_rows.write(lines.encode())
        f_rows.flush()
        self.stats["steps"] += 1
        self.stats["rows"] += n

    def close(self) -> None:
        self.end_step()
        if self._files is not None:
            for f in self._files:
                f.close()
            self._files = None
        (self.out / "capture_stats.json").write_text(json.dumps(self.stats, indent=2))


@dataclass
class Capture:
    req_id: np.ndarray  # (n,) str
    kind: np.ndarray  # (n,) u1
    position: np.ndarray  # (n,) i4
    token_id: np.ndarray  # (n,) i8
    probs: np.ndarray  # (n, L, J) f4, memory-mapped
    topk: np.ndarray  # (n, L, k) u1, memory-mapped


@njit(cache=True)
def _nb_apply(row, J, layer, pol_p, has_pol, q_p, q_pend, mask):  # pragma: no cover
    """`FineMoERuntime._apply` in one call (fair-baselines Phase 4e): mask =
    row[J:2J] > 0.5; policy p row = row[:J]; queue pending |= mask and queue p
    = row[:J] where mask. Returns the mask's size."""
    n = 0
    o = layer * J
    for e in range(J):
        v = row[e]
        m = row[J + e] > 0.5
        mask[e] = m
        if has_pol:
            pol_p[o + e] = v
        if m:
            q_pend[layer, e] = True
            q_p[layer, e] = v
            n += 1
    return n


def load_capture(path: str | Path) -> Capture:
    d = Path(path)
    meta = json.loads((d / "meta.json").read_text())
    L, J, k = meta["num_layers"], meta["num_experts"], meta["top_k"]
    rows = [json.loads(x) for x in open(d / "rows.jsonl") if x.endswith("\n")]
    n = min(
        len(rows),
        (d / "probs.f32").stat().st_size // (4 * L * J),
        (d / "topk.u8").stat().st_size // (L * k),
    )
    rows = rows[:n]
    return Capture(
        req_id=np.array([r[0] for r in rows]),
        kind=np.array([r[1] for r in rows], np.uint8),
        position=np.array([r[2] for r in rows], np.int32),
        token_id=np.array([r[3] for r in rows], np.int64),
        probs=np.memmap(d / "probs.f32", np.float32, "r", shape=(n, L, J)),
        topk=np.memmap(d / "topk.u8", np.uint8, "r", shape=(n, L, k)),
    )


def capture_rows(
    req_ids: list[str],
    num_scheduled: list[int],
    requests: dict,
) -> list[CaptureRow]:
    """Rows to record for one forward (input-batch order; each request's
    tokens are contiguous): a decode request's single row, and the row of a
    prompt's last token in the chunk that completes the prompt (C7)."""
    out: list[CaptureRow] = []
    off = 0
    for req_id, n in zip(req_ids, num_scheduled):
        st = requests[req_id]
        done = st.num_computed_tokens
        n_prompt = st.num_prompt_tokens
        if n == 1 and done >= n_prompt:
            j = done - n_prompt
            out_ids = st.output_token_ids
            tok = int(out_ids[j]) if j < len(out_ids) else -1
            out.append(CaptureRow(req_id, KIND_DECODE, off, done, tok))
        elif done < n_prompt <= done + n and st.prompt_token_ids:
            out.append(
                CaptureRow(
                    req_id,
                    KIND_PROMPT_END,
                    off + n_prompt - 1 - done,
                    n_prompt - 1,
                    int(st.prompt_token_ids[n_prompt - 1]),
                )
            )
        off += n
    return out


class FineMoERuntime:
    """Live FineMoE (PLAN D3-D13, C1-C8, M1-M4) next to the expert cache.

    GPU work (embedding normalisation aside) runs on a side stream, in
    program order, so it is deterministic: the semantic search at step start
    (D7), one trajectory search per MoE layer, and the store inserts after the
    step (D9, C7, C8, M1). The host consumes each layer's prediction at the
    next layer's entry (waiting on its event; the search is far shorter than
    a layer), writes `p` into the eviction policy (C2) and queues the
    prefetch set (`finemoe.PrefetchQueue`, priority `p / (l - l_now)`). The
    offloader issues prefetches at decode layer boundaries (D13) and passes
    the shielded keys (prefetched, layer not yet run; C3) as the last-resort
    eviction tier of a prefetch load. Steps with prompt tokens run no search
    and no prefetch (D6) but their rows are still inserted (C7, M1).
    """

    def __init__(
        self,
        store_path: str,
        device: torch.device,
        max_batch: int,
        embed_fn,
        top_k: int,
        logits_dtype: torch.dtype = torch.float32,
    ) -> None:
        from vllm.model_executor.offloader import finemoe as fm
        from vllm.model_executor.offloader import finemoe_gpu as fg

        self.fm = fm
        store = fm.ExpertMapStore.load(store_path)
        self.L, self.J, self.d = store.num_layers, store.num_experts, store.distance
        self.device = device
        self.max_batch = max_batch
        self.embed_fn = embed_fn
        L, J = self.L, self.J
        # [p (J), mask (J), score] per target layer, written by the graphs;
        # numpy view for the host
        self.host_pack = torch.zeros(L, 2 * J + 1, dtype=torch.float32, pin_memory=True)
        self._hp = self.host_pack.numpy()
        self.search = fg.GraphedSearch(
            fg.GpuExpertMapStore(store, device, top_k=top_k, max_batch=max_batch),
            logits_dtype,
            self.host_pack,
        )
        self.stream = torch.cuda.Stream(device)
        with torch.cuda.stream(self.stream):
            for b in range(1, max_batch + 1):
                self.search.capture(b)
        torch.cuda.current_stream(device).wait_stream(self.stream)
        self._ev = [torch.cuda.Event() for _ in range(L + 1)]  # L = semantic
        self._main_ev = torch.cuda.Event()
        self._main = torch.cuda.current_stream(device)
        # per batch size b: views and bound replays, built once (host cost)
        s = self.search
        self._lin = [[s.logits_in[m, :b] for m in range(L)] for b in range(max_batch + 1)]
        self._obs = [
            [s.graph_observe(b, m).replay for m in range(L)] if b else []
            for b in range(max_batch + 1)
        ]
        self._mask: np.ndarray = np.zeros(J, bool)
        # fair-baselines Phase 4e: `_apply` in one numba call
        self._fast = os.environ.get("VLLM_FINEMOE_FAST", "0") == "1"
        self._nop = np.zeros(0, np.float64)
        if self._fast:  # compile before serving
            _nb_apply(np.zeros(2 * J + 1, np.float32), J, 0, np.zeros(L * J), True,
                      np.zeros((L, J)), np.zeros((L, J), bool), np.zeros(J, bool))
        self.queue = fm.PrefetchQueue(L, J)
        self.shield: set[tuple[str, int]] = set()
        # set by the offloader when the native cache core holds the shield
        self.clear_native_shield: Callable[[], None] | None = None
        self.policy = None  # FineMoEEviction, bound by the offloader
        self._rows_dev = torch.zeros(max_batch, dtype=torch.long, device=device)
        self._rows_idx = [self._rows_dev[:b] for b in range(max_batch + 1)]
        self._rows: list[CaptureRow] = []
        self._rows_identity = False
        self._search_on = False
        self._pending = -1  # layer whose search result is not yet consumed
        self.inserted = 0
        self.stats: dict[str, float] = {
            "steps_search": 0, "steps_no_search": 0, "rows_inserted": 0,
            "consume_wait_ms": 0.0, "begin_wait_ms": 0.0, "predictions": 0,
            "pred_set_size_sum": 0, "score_sum": 0.0, "p_resets": 0,
            "prefetch_issued": 0, "prefetch_used": 0, "prefetch_layer_steps": 0,
            "prefetch_skipped_inflight": 0, "prefetch_truncated": 0,
            "begin0_budget_sum": 0,
            # Gate 3b: host time inside each hook (perf_counter, ms)
            "host_begin_ms": 0.0, "host_end_ms": 0.0, "host_capture_ms": 0.0,
            "host_consume_ms": 0.0, "host_prefetch_ms": 0.0, "layer_calls": 0,
        }

    # -- step start / end (model runner) -------------------------------------
    def begin_step(
        self, rows: list[CaptureRow], has_prompt: bool, new_prompt: bool
    ) -> None:
        t_in = time.perf_counter()
        try:
            self._begin_step(rows, has_prompt, new_prompt)
        finally:
            self.stats["host_begin_ms"] += 1e3 * (time.perf_counter() - t_in)

    def _begin_step(
        self, rows: list[CaptureRow], has_prompt: bool, new_prompt: bool
    ) -> None:
        main = torch.cuda.current_stream(self.device)
        # last step's inserts read rows_in / emb_in on the side stream
        main.wait_stream(self.stream)
        self.shield.clear()
        if self.clear_native_shield is not None:
            self.clear_native_shield()
        self.queue.reset()
        self._pending = -1
        if len(rows) > self.max_batch:
            raise RuntimeError(f"{len(rows)} FineMoE rows > max_batch {self.max_batch}")
        self._rows = rows
        if new_prompt and self.policy is not None:
            self.policy.reset_p(1.0 / self.J)  # C2
            self.stats["p_resets"] += 1
        self._search_on = bool(rows) and not has_prompt
        if not rows:
            return
        r = len(rows)
        self._rows_identity = all(x.row == i for i, x in enumerate(rows))
        self._rows_dev[:r].copy_(
            torch.tensor([x.row for x in rows], dtype=torch.long), non_blocking=True
        )
        ids = torch.tensor([x.token_id for x in rows], dtype=torch.long).to(
            self.device, non_blocking=True
        )
        self.search.emb_in[:r].copy_(self.embed_fn(ids).to(torch.float32))
        if not self._search_on:
            self.stats["steps_no_search"] += 1
            return
        self.stats["steps_search"] += 1
        self._main_ev.record(main)
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self._main_ev)
            self.search.begin(r)  # also copies layers 0..d-1 to host_pack
            self._ev[self.L].record(self.stream)
        t0 = time.perf_counter()
        self._ev[self.L].synchronize()
        self.stats["begin_wait_ms"] += 1e3 * (time.perf_counter() - t0)
        for t in range(self.d):
            self._apply(t)

    def _apply(self, t: int) -> None:
        if self._fast:
            pol = self.policy
            q = self.queue
            row = self._hp[t]
            n = _nb_apply(row, self.J, t, pol.p if pol is not None else self._nop,
                          pol is not None, q._p, q._pending, self._mask)
            st = self.stats
            st["predictions"] += 1
            st["pred_set_size_sum"] += n
            st["score_sum"] += float(row[2 * self.J])
            return
        row, J = self._hp[t], self.J
        p = row[:J]
        mask = np.greater(row[J : 2 * J], 0.5, out=self._mask)
        if self.policy is not None:
            self.policy.set_layer_p(t, p)
        self.queue.add_row(t, p, mask)
        st = self.stats
        st["predictions"] += 1
        st["pred_set_size_sum"] += np.count_nonzero(mask)
        st["score_sum"] += float(row[2 * J])

    def end_step(self) -> None:
        t_in = time.perf_counter()
        self._end_step()
        self.stats["host_end_ms"] += 1e3 * (time.perf_counter() - t_in)

    def _end_step(self) -> None:
        r = len(self._rows)
        self._rows = []
        if r == 0:
            return
        self._main_ev.record(torch.cuda.current_stream(self.device))
        s = self.search
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self._main_ev)
            if not self._search_on:
                # no search graph wrote the softmax rows this step
                s.rows_in[:, :r] = torch.softmax(
                    s.logits_in[:, :r], dim=-1, dtype=torch.float32
                )
            for i in range(r):
                s.ins_emb.copy_(s.emb_in[i])
                s.ins_map.copy_(s.rows_in[:, i])
                s.insert()
        self.stats["rows_inserted"] += r

    # -- per MoE layer (offloader) -------------------------------------------
    def capture_layer(self, layer: int, router_logits: torch.Tensor) -> None:
        r = len(self._rows)
        if r == 0 or torch.cuda.is_current_stream_capturing():
            return
        t_in = time.perf_counter()
        self._capture_layer(layer, router_logits, r)
        self.stats["host_capture_ms"] += 1e3 * (time.perf_counter() - t_in)
        self.stats["layer_calls"] += 1

    def _capture_layer(self, layer: int, router_logits: torch.Tensor, r: int) -> None:
        dst = self._lin[r][layer]
        if self._rows_identity and router_logits.shape[0] == r:
            dst.copy_(router_logits)  # decode-only step: rows are 0..r-1
        elif router_logits.dtype == dst.dtype:
            torch.index_select(router_logits, 0, self._rows_idx[r], out=dst)
        else:
            dst.copy_(router_logits.index_select(0, self._rows_idx[r]))
        if not self._search_on:
            return
        if layer == 0:
            self._main = torch.cuda.current_stream(self.device)
        main, side = self._main, self.stream
        main.record_event(self._main_ev)
        # set_stream, not `with torch.cuda.stream()`: ~10 us less per layer
        torch.cuda.set_stream(side)
        try:
            side.wait_event(self._main_ev)
            self._obs[r][layer]()  # also copies row layer + d to host_pack
            if layer + self.d < self.L:
                side.record_event(self._ev[layer])
                self._pending = layer
        finally:
            torch.cuda.set_stream(main)

    def consume(self, layer: int) -> None:
        """At `layer`'s entry: apply the prediction made after `layer - 1`."""
        j = self._pending
        if not self._search_on or j < 0 or j >= layer:
            return
        t0 = time.perf_counter()
        self._ev[j].synchronize()
        self.stats["consume_wait_ms"] += 1e3 * (time.perf_counter() - t0)
        self._pending = -1
        self._apply(j + self.d)
        self.stats["host_consume_ms"] += 1e3 * (time.perf_counter() - t0)

    @property
    def searching(self) -> bool:
        return self._search_on

    def summary(self) -> dict:
        st = dict(self.stats)
        n = max(1, st["predictions"])
        st["pred_set_size_mean"] = st["pred_set_size_sum"] / n
        st["score_mean"] = st["score_sum"] / n
        return st

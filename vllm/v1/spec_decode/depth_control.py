# SPDX-License-Identifier: Apache-2.0
"""agents_horizon_opt_MTP Phase 7H: choose how many MTP tokens to draft per
step (or to pause forecasting, depth 0) from measured engine-step time.

In background-verify mode (VLLM_MTP_VERIFY_BG_K) the first K drafts are
verified and the rest only feed the expert forecast. Drafts 1..K are the same
tokens whatever the depth, so tokens per step do not depend on it, and the
wall time of a decode step measures what a depth costs net of what its
forecast saves (fewer expert loads).

Paired design (step time drifts with the requests in flight, so epochs at
different times are not comparable on their own): the controller runs epochs
of `epoch` consecutive decode steps, per batch-size bucket. Most epochs use
the current best depth; every `probe_every`-th epoch (every 2nd while some
challenger has fewer than `min_pairs` samples) runs a challenger, round-robin.
A challenger epoch is scored against the mean of the best-depth epochs just
before and just after it, which cancels linear drift. When a challenger's mean
difference over its last `recent` samples is negative by more than half its
standard error (and it has `min_pairs` samples), it becomes the best; the other
challengers' samples are re-based on it (not discarded), so exploration does not
restart. The first `warm` steps of an epoch are not measured (the
forecast in force still came from the previous depth).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence


def _bucket(batch: int) -> int:
    if batch <= 4:
        return batch
    b = 8
    while b < batch:
        b *= 2
    return b


@dataclass
class _BucketState:
    n_modes: int
    recent: int
    best: int = 0
    cur: int = 0
    left: int = 0
    pos: int = 0
    epochs: int = 0
    probes: int = 0
    acc_ms: float = 0.0
    acc_n: int = 0
    last_best_ms: float | None = None  # mean of the last finished best-depth epoch
    open_probe: tuple[int, float, float] | None = None  # (mode, its ms, best ms before)
    diffs: list[deque] = field(default_factory=list)
    used: list[int] = field(default_factory=list)
    switches: int = 0

    def __post_init__(self) -> None:
        self.diffs = [deque(maxlen=self.recent) for _ in range(self.n_modes)]
        self.used = [0] * self.n_modes


class DepthController:
    def __init__(
        self,
        depths: Sequence[int],
        epoch: int = 32,
        warm: int = 2,
        recent: int = 6,
        probe_every: int = 8,
        min_pairs: int = 3,
    ) -> None:
        if not depths:
            raise ValueError("no depths")
        self.depths = list(depths)
        self.epoch = epoch
        self.warm = warm
        self.recent = recent
        self.probe_every = max(2, probe_every)
        self.min_pairs = min_pairs
        self._b: dict[int, _BucketState] = {}
        self._last: tuple[int, int, float, int] | None = None  # step, bucket, t, pos

    def _state(self, b: int) -> _BucketState:
        st = self._b.get(b)
        if st is None:
            st = self._b[b] = _BucketState(len(self.depths), self.recent)
        return st

    @staticmethod
    def _stat(d: deque) -> tuple[float, float]:
        n = len(d)
        if n == 0:
            return 0.0, math.inf
        m = sum(d) / n
        if n < 2:
            return m, math.inf
        var = sum((x - m) ** 2 for x in d) / (n - 1)
        return m, math.sqrt(var / n)

    def _close_epoch(self, st: _BucketState) -> None:
        if not st.acc_n:
            return
        ms = st.acc_ms / st.acc_n
        if st.cur == st.best:
            if st.open_probe is not None:
                m, p_ms, before = st.open_probe
                st.diffs[m].append(p_ms - (before + ms) / 2)
                st.open_probe = None
                self._maybe_switch(st, m)
            st.last_best_ms = ms
        elif st.last_best_ms is not None:
            st.open_probe = (st.cur, ms, st.last_best_ms)

    def _maybe_switch(self, st: _BucketState, m: int) -> None:
        d = st.diffs[m]
        if len(d) < self.min_pairs:
            return
        mean, se = self._stat(d)
        if mean + 0.5 * se < 0:
            # re-base the other challengers on the new best (diff vs old best
            # minus the new best's), so a switch does not restart exploration;
            # the old best gets the new best's samples, negated
            old = st.best
            for q in range(len(st.diffs)):
                if q != m and q != old:
                    st.diffs[q] = deque((x - mean for x in st.diffs[q]), maxlen=self.recent)
            st.diffs[old] = deque((-x for x in d), maxlen=self.recent)
            st.diffs[m] = deque(maxlen=self.recent)
            st.best = m
            st.switches += 1
            st.last_best_ms = None

    def _next_mode(self, st: _BucketState) -> int:
        n = len(self.depths)
        if n == 1 or st.open_probe is not None or st.last_best_ms is None:
            return st.best  # a probe needs a best-depth epoch on both sides
        others = [m for m in range(n) if m != st.best]
        sparse = any(len(st.diffs[m]) < self.min_pairs for m in others)
        every = 2 if sparse else self.probe_every
        if st.epochs % every:
            return st.best
        st.probes += 1
        return others[st.probes % len(others)]

    def step(self, step_id: int, batch: int, now: float) -> int:
        """Called at each decode step's proposal with a monotonic engine-step
        counter, the decode batch size and `time.perf_counter()`; returns the
        depth to draft. The interval since the previous call is that step's
        time if it was the previous engine step in the same bucket."""
        b = _bucket(batch)
        st = self._state(b)
        last = self._last
        if last is not None and last[0] == step_id - 1 and last[1] == b and last[3] > self.warm:
            st.acc_ms += 1e3 * (now - last[2])
            st.acc_n += 1
        if st.left <= 0:
            self._close_epoch(st)
            st.acc_ms, st.acc_n = 0.0, 0
            st.epochs += 1
            st.cur = self._next_mode(st)
            st.left, st.pos = self.epoch, 0
        st.left -= 1
        st.pos += 1
        st.used[st.cur] += 1
        self._last = (step_id, b, now, st.pos)
        return self.depths[st.cur]

    def summary(self) -> dict:
        out = {}
        for b, st in sorted(self._b.items()):
            out[str(b)] = {
                "best": self.depths[st.best],
                "steps_by_depth": {str(d): st.used[m] for m, d in enumerate(self.depths)},
                "diff_ms_vs_best": {
                    str(d): round(self._stat(st.diffs[m])[0], 3)
                    for m, d in enumerate(self.depths) if st.diffs[m]
                },
                "epochs": st.epochs,
                "switches": st.switches,
            }
        return out

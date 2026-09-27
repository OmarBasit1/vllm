# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""agents_horizon_opt_MTP 5e S3 hang diagnosis (`VLLM_S3_BEACONS=1`).

`beacon(label)` records a CUDA event on the current stream and keeps the last
few per stream. A daemon thread watches for the host going quiet (the engine
thread blocked in a CUDA sync): it then queries every kept event (non-blocking)
and logs, per stream, which labels completed and which did not, bracketing the
kernel that never finishes. No-op unless enabled.
"""

from __future__ import annotations

import collections
import os
import threading
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_S3_BEACONS", "0") == "1"
_QUIET_S = float(os.environ.get("VLLM_S3_BEACONS_QUIET_S", "45"))
_KEEP = 48

_rings: dict[int, collections.deque] = {}
_names: dict[int, str] = {}
_step = 0
_last_host = time.monotonic()
_lock = threading.Lock()
_thread: threading.Thread | None = None


def name_stream(stream: torch.cuda.Stream, name: str) -> None:
    if ENABLED:
        _names[stream.cuda_stream] = name


def next_step() -> None:
    global _step
    if ENABLED:
        _step += 1


def beacon(label: str) -> None:
    global _last_host
    if not ENABLED or torch.cuda.is_current_stream_capturing():
        return  # an event recorded during capture is a graph node, not queryable
    _start()
    s = torch.cuda.current_stream()
    ev = torch.cuda.Event()
    ev.record(s)
    with _lock:
        ring = _rings.get(s.cuda_stream)
        if ring is None:
            ring = _rings[s.cuda_stream] = collections.deque(maxlen=_KEEP)
        ring.append((_step, label, ev))
        _last_host = time.monotonic()


def _query(ev: torch.cuda.Event) -> bool | None:
    try:
        return ev.query()
    except Exception:
        return None


def _report() -> bool:
    with _lock:
        rings = {k: list(v) for k, v in _rings.items()}
    pending = False
    lines = []
    for sid, ring in rings.items():
        done = [_query(ev) for _, _, ev in ring]
        if all(d is not False for d in done):
            last = ring[-1] if ring else None
            lines.append(f"  {_names.get(sid, hex(sid))}: all done (last {last[:2] if last else None})")
            continue
        pending = True
        i = done.index(False)  # first event that ran but has not completed
        before = [f"{st}:{lb}" for st, lb, _ in ring[max(0, i - 4):i]]
        after = [f"{st}:{lb}{'' if d else '(pending)'}"
                 for (st, lb, _), d in zip(ring[i:i + 6], done[i:i + 6])]
        lines.append(f"  {_names.get(sid, hex(sid))}: last done {before} | first NOT done -> {after}")
    if pending:
        logger.warning("S3 beacons: host quiet %.0fs, GPU progress per stream:\n%s",
                       time.monotonic() - _last_host, "\n".join(lines))
    return pending


def _watch() -> None:
    reported_at = 0.0
    while True:
        time.sleep(5)
        quiet = time.monotonic() - _last_host
        if quiet > _QUIET_S and _last_host != reported_at:
            try:
                if _report():
                    reported_at = _last_host
            except Exception:
                logger.exception("S3 beacons: report failed")


def _start() -> None:
    global _thread
    if _thread is None:
        _thread = threading.Thread(target=_watch, name="s3-beacons", daemon=True)
        _thread.start()

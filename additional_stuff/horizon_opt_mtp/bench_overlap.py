#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 5e X3: how much does a side-stream drafter
slow a host-driven target step, and vice versa (synthetic, one GPU).

Drafter proxy: `--draft-steps` x (full-vocabulary head GEMV `vocab x hidden`
BF16 + argmax), sequential, on a side stream (the measured drafter is ~80%
head reads). Target proxy: `--layers` host-driven layer-steps; each launches
`--layer-kernels` small GEMMs (MoE-expert-sized), copies `--misses-per-layer`
experts host->device on a copy stream (pinned, 6.29 MB each) that the next
kernel waits for, and spins the host for `--host-us` (per-layer cache
control), as in the fast A1 path. Times: target alone, drafter alone, both
together (drafter launched at the target step's start).

    python bench_overlap.py --misses-per-layer 1.2 --host-us 700

`--priority`: the target runs on a greatest-priority stream and the drafter on
a least-priority one (5e stream priority), instead of both at the default.
"""

from __future__ import annotations

import argparse
import json
import time

import torch


def spin(us: float) -> None:
    t = time.perf_counter() + us * 1e-6
    while time.perf_counter() < t:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--draft-steps", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--layer-kernels", type=int, default=6)
    ap.add_argument("--misses-per-layer", type=float, default=1.2)
    ap.add_argument("--host-us", type=float, default=700.0)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--priority", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda")
    bf = torch.bfloat16
    W = torch.randn(a.vocab, a.hidden, device=dev, dtype=bf)
    x = torch.randn(a.batch, a.hidden, device=dev, dtype=bf)
    # MoE-expert-sized GEMMs: (b x 2048) @ (2048 x 1024) then (b x 512) @ (512 x 2048)
    w1 = torch.randn(2048, 1024, device=dev, dtype=bf)
    w2 = torch.randn(512, 2048, device=dev, dtype=bf)
    h = torch.randn(a.batch, 2048, device=dev, dtype=bf)
    expert_bytes = 6_291_456
    n_src = 8
    src = [torch.empty(expert_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(n_src)]
    dst = [torch.empty(expert_bytes, dtype=torch.uint8, device=dev) for _ in range(n_src)]
    side, copy = torch.cuda.Stream(), torch.cuda.Stream()
    main = torch.cuda.current_stream()
    if a.priority:
        least, greatest = torch.cuda.Stream.priority_range()
        side, main = torch.cuda.Stream(priority=least), torch.cuda.Stream(priority=greatest)

    def drafter() -> None:
        y = x
        for _ in range(a.draft_steps):
            logits = y @ W.t()
            tok = logits.argmax(-1)
            y = x + tok.to(bf)[:, None] * 0  # dependent chain, same shapes

    def target() -> None:
        with torch.cuda.stream(main):
            target_body()

    def target_body() -> None:
        carry = 0.0
        for layer in range(a.layers):
            spin(a.host_us)
            carry += a.misses_per_layer
            n = int(carry)
            carry -= n
            if n:
                with torch.cuda.stream(copy):
                    for i in range(n):
                        dst[(layer + i) % n_src].copy_(src[(layer + i) % n_src], non_blocking=True)
                main.wait_stream(copy)
            t = h
            for _ in range(a.layer_kernels // 2):
                t = (t @ w1)[:, :512] @ w2
        torch.cuda.synchronize()

    def timed(fn) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3

    def draft_alone() -> None:
        with torch.cuda.stream(side):
            drafter()

    def both() -> None:
        with torch.cuda.stream(side):
            drafter()
        target()

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def both_draft_ms() -> tuple[float, float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.stream(side):
            ev0.record(side)
            drafter()
            ev1.record(side)
        target()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3, ev0.elapsed_time(ev1)

    for fn in (target, draft_alone, both):  # warm-up
        timed(fn)
    res: dict[str, list[float]] = {"target_alone": [], "drafter_alone": [], "both_wall": [],
                                   "both_drafter_gpu": []}
    for _ in range(a.iters):
        res["target_alone"].append(timed(target))
        res["drafter_alone"].append(timed(draft_alone))
        w, d = both_draft_ms()
        res["both_wall"].append(w)
        res["both_drafter_gpu"].append(d)
    med = {k: sorted(v)[len(v) // 2] for k, v in res.items()}
    out = {"args": vars(a), "median_ms": med,
           "target_slowdown_ms": med["both_wall"] - med["target_alone"],
           "drafter_slowdown_ms": med["both_drafter_gpu"] - med["drafter_alone"]}
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

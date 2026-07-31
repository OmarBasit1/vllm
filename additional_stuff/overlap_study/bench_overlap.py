#!/usr/bin/env python
"""Phase 2: microbenchmark answering "how much H2D expert transfer can hide
behind MoE compute?" for one layer of Qwen3-Coder-30B-A3B-shaped experts
(default: E=128, hidden=2048, moe_intermediate=768, top_k=8, bf16).

For each (N tokens, M experts-to-fetch) cell, times three things with CUDA
events, median of `--reps` after warmup:

  t_c    -- fused_experts over N tokens, all E experts already resident
            (buffer A, no dependency on the fetch below)
  t_x    -- H2D copy of M experts into a SEPARATE destination buffer
            (buffer B, representing the NEXT layer's still-CPU-resident
            experts), on its own copy stream, nothing else running
  t_both -- both issued concurrently: compute on the default stream,
            transfer on the copy stream; default stream waits on the
            transfer's completion event only at the very end (mirrors how
            a wave-based prefetcher publishes -- it never waits until the
            transferred experts are actually needed)

Derived: overlap_ms = t_c + t_x - t_both; overlap_frac = overlap_ms /
min(t_c, t_x); exposed_ms = max(0, t_both - t_c). Perfect overlap ->
t_both = max(t_c, t_x) -> overlap_frac = 1.

Buffers A and B are deliberately distinct (no data hazard between them) --
this isolates the question "does the transfer hide behind compute" from
"does this specific compute depend on this specific transfer's output",
which is what a real cross-layer prefetch achieves and what Phase 3's
simulator assumes when it looks up (N, M) -> overlap.
"""

import argparse
import csv
import statistics
import time

import torch

from vllm.model_executor.layers.fused_moe import fused_experts, fused_topk


def build_expert_bank(
    E: int, hidden: int, inter: int, dtype: torch.dtype, device, pin: bool
):
    shard_inter = 2 * inter
    w1 = torch.randn(E, shard_inter, hidden, dtype=dtype, pin_memory=pin)
    w2 = torch.randn(E, hidden, inter, dtype=dtype, pin_memory=pin)
    if device is not None:
        w1 = w1.to(device)
        w2 = w2.to(device)
    return w1, w2


def compute_only(x, gating, w1_gpu, w2_gpu, topk, E):
    topk_weights, topk_ids, _ = fused_topk(x, gating, topk, renormalize=True)
    return fused_experts(
        x, w1_gpu, w2_gpu, topk_weights, topk_ids, global_num_experts=E
    )


def transfer_only(w1_host, w2_host, w1_dst, w2_dst, m: int, stream: torch.cuda.Stream):
    if m == 0:
        return
    with torch.cuda.stream(stream):
        w1_dst[:m].copy_(w1_host[:m], non_blocking=True)
        w2_dst[:m].copy_(w2_host[:m], non_blocking=True)


def time_cuda(fn, device, reps: int, warmup: int) -> list[float]:
    """Wall-clock + full-device `synchronize`, not a CUDA-event pair recorded
    on the default stream: `fn` may issue work on a side stream (the copy
    stream), which the default stream never implicitly waits on, so a
    default-stream event pair would only time the default stream's own share
    of the work (see the identical bug caught in `calibrate.py`). A full
    device sync genuinely blocks until every stream's queued work completes.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(reps):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1e3)
    return samples


def time_overlap(
    compute_fn, transfer_fn, copy_stream, device, reps: int, warmup: int
) -> list[float]:
    def both():
        fork = torch.cuda.Event()
        torch.cuda.current_stream().record_event(fork)
        copy_stream.wait_event(fork)
        transfer_fn()
        xfer_done = torch.cuda.Event()
        copy_stream.record_event(xfer_done)
        compute_fn()
        torch.cuda.current_stream().wait_event(xfer_done)

    return time_cuda(both, device, reps, warmup)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--hidden-size", type=int, default=2048)
    ap.add_argument("--intermediate-size", type=int, default=768)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument(
        "--n-grid",
        type=str,
        required=True,
        help="comma-separated token counts, e.g. prefill: "
        "128,256,512,1024,2048,4096,8192; decode: 1,2,4,8,16,32,64,128,256",
    )
    ap.add_argument(
        "--m-grid",
        type=str,
        default="0,1,2,4,8,16,32,64,128",
        help="comma-separated expert-fetch counts",
    )
    ap.add_argument("--regime", choices=["prefill", "decode"], required=True)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", default="overlap_bench.csv")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    dtype = torch.bfloat16
    E, hidden, inter, topk = (
        args.num_experts,
        args.hidden_size,
        args.intermediate_size,
        args.top_k,
    )

    print(f"Building expert bank: E={E} hidden={hidden} inter={inter} dtype={dtype}")
    w1_gpu, w2_gpu = build_expert_bank(E, hidden, inter, dtype, device, pin=False)
    print("Building pinned host source bank for transfer (this is slow)...")
    w1_host, w2_host = build_expert_bank(E, hidden, inter, dtype, None, pin=True)

    max_m = max(int(x) for x in args.m_grid.split(","))
    shard_inter = 2 * inter
    w1_dst = torch.empty(max_m, shard_inter, hidden, dtype=dtype, device=device)
    w2_dst = torch.empty(max_m, hidden, inter, dtype=dtype, device=device)
    copy_stream = torch.cuda.Stream(device=device)

    n_grid = [int(x) for x in args.n_grid.split(",")]
    m_grid = [int(x) for x in args.m_grid.split(",")]

    rows = []
    for n in n_grid:
        x = torch.randn(n, hidden, dtype=dtype, device=device)
        gating = torch.randn(n, E, dtype=torch.float32, device=device)
        compute_fn = lambda: compute_only(x, gating, w1_gpu, w2_gpu, topk, E)

        t_c_samples = time_cuda(compute_fn, device, args.reps, args.warmup)
        t_c = statistics.median(t_c_samples)
        print(f"[N={n}] t_c={t_c:.4f} ms (compute only)")

        for m in m_grid:
            transfer_fn = lambda m=m: transfer_only(
                w1_host, w2_host, w1_dst, w2_dst, m, copy_stream
            )

            if m == 0:
                t_x = 0.0
                t_both = t_c
            else:
                t_x_samples = time_cuda(transfer_fn, device, args.reps, args.warmup)
                t_x = statistics.median(t_x_samples)
                t_both_samples = time_overlap(
                    compute_fn, transfer_fn, copy_stream, device, args.reps, args.warmup
                )
                t_both = statistics.median(t_both_samples)

            overlap_ms = t_c + t_x - t_both
            denom = min(t_c, t_x) if t_x > 0 else 1.0
            overlap_frac = overlap_ms / denom if denom > 0 else 1.0
            exposed_ms = max(0.0, t_both - t_c)
            row = {
                "regime": args.regime,
                "N": n,
                "M": m,
                "t_c_ms": t_c,
                "t_x_ms": t_x,
                "t_both_ms": t_both,
                "overlap_ms": overlap_ms,
                "overlap_frac": overlap_frac,
                "exposed_ms": exposed_ms,
            }
            rows.append(row)
            print(
                f"  M={m:4d}  t_c={t_c:8.4f}  t_x={t_x:8.4f}  t_both={t_both:8.4f}  "
                f"overlap_frac={overlap_frac:6.3f}  exposed_ms={exposed_ms:8.4f}"
            )

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()

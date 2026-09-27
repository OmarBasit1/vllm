#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 5d O7: is the drafter's full-vocabulary head
GEMV (Qwen3.5: 248,320 x 2,048 BF16, ~1.02 GB per call) below the A40's
achievable bandwidth, and would a hand-written kernel be exact?

Times, per call and as CUDA-graph replays: the current path
(`F.linear` -> BF16 logits -> argmax) and a Triton split-free GEMV (FP32
accumulation, BF16-rounded output) over a small config sweep. Reports GB/s,
and for the best Triton config: logits bit-equality and argmax agreement
with the cuBLAS path on random and real-scale inputs.

    python bench_head.py --batch 1 2 4
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

VOCAB, HID = 248_320, 2_048


@triton.jit
def _gemv(x_ptr, w_ptr, out_ptr, N, K: tl.constexpr, B: tl.constexpr,
          BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    for b in tl.static_range(B):
        acc = tl.zeros((BLOCK_N,), tl.float32)
        for k0 in range(0, K, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            w = tl.load(w_ptr + rows[:, None] * K + ks[None, :], mask=rmask[:, None], other=0.0)
            x = tl.load(x_ptr + b * K + ks)
            acc += tl.sum(w.to(tl.float32) * x[None, :].to(tl.float32), axis=1)
        tl.store(out_ptr + b * N + rows, acc.to(tl.bfloat16), mask=rmask)


def triton_head(x, w, out, block_n, block_k, warps):
    grid = (triton.cdiv(w.shape[0], block_n),)
    _gemv[grid](x, w, out, w.shape[0], K=w.shape[1], B=x.shape[0],
                BLOCK_N=block_n, BLOCK_K=block_k, num_warps=warps)
    return out


def graph_ms(fn, reps=100):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    w = (torch.randn(VOCAB, HID, device=dev) * 0.02).to(torch.bfloat16)
    gb = w.numel() * 2 / 1e9
    res = {"weight_gb": gb, "batch": {}}
    for B in a.batch:
        x = torch.randn(B, HID, device=dev).to(torch.bfloat16)
        ref_out = {}

        def cublas():
            ref_out["l"] = F.linear(x, w)
            ref_out["a"] = ref_out["l"].argmax(-1)

        row = {"cublas_linear+argmax_ms": graph_ms(cublas),
               "cublas_linear_ms": graph_ms(lambda: F.linear(x, w))}
        out = torch.empty(B, VOCAB, device=dev, dtype=torch.bfloat16)
        best = None
        for bn in (8, 16, 32, 64):
            for bk in (128, 256, 512):
                for nw in (2, 4, 8):
                    try:
                        ms = graph_ms(lambda: triton_head(x, w, out, bn, bk, nw), reps=30)
                    except Exception:  # noqa: BLE001 (resource limits for large tiles)
                        continue
                    if best is None or ms < best[0]:
                        best = (ms, bn, bk, nw)
        ms, bn, bk, nw = best
        row["triton_best"] = {"ms": graph_ms(lambda: triton_head(x, w, out, bn, bk, nw)),
                              "block_n": bn, "block_k": bk, "warps": nw}
        # exactness vs cuBLAS over random inputs at real-hidden scale
        n_eq = n_arg = tot = 0
        for _ in range(50):
            xx = torch.randn(B, HID, device=dev).to(torch.bfloat16) * 3
            lr = F.linear(xx, w)
            lt = triton_head(xx, w, torch.empty_like(out), bn, bk, nw)
            n_eq += int(torch.equal(lr, lt))
            n_arg += int((lr.argmax(-1) == lt.argmax(-1)).sum())
            tot += B
        row["triton_logits_bit_equal_frac"] = n_eq / 50
        row["triton_argmax_agree_frac"] = n_arg / tot
        for k in ("cublas_linear_ms",):
            row[k.replace("_ms", "_gbps")] = gb / (row[k] / 1e3)
        row["triton_best"]["gbps"] = gb / (row["triton_best"]["ms"] / 1e3)
        res["batch"][B] = row
        print(json.dumps({B: row}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

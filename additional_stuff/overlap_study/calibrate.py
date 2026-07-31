#!/usr/bin/env python
"""Phase 0: machine calibration for the prefetch-vs-cache overlap study.

Standalone (no vLLM import) so it can run before anything else is trusted.
Checks, in order:

  1. PCIe link actually trains up to its max gen/width under sustained H2D
     load (idle `nvidia-smi` reports gen1 on this box; every crossover in
     the study shifts by ~8x if that's still true under load).
  2. Achieved pinned H2D bandwidth for an expert-shaped (9.0 MiB) copy, at
     1/2/4 concurrent copy streams (A40 has multiple copy engines; one
     stream may not saturate the link).
  3. Pinned allocation succeeds at the sizes the microbenchmark needs.

Usage: CUDA_VISIBLE_DEVICES=0 python calibrate.py [--out calib.json]
"""

import argparse
import json
import subprocess
import sys
import time

import torch

EXPERT_BYTES = 9 * 1024 * 1024  # w13 + w2, bf16, Qwen3-Coder-30B-A3B shape
# Per-lane usable GB/s (PCIe encodes overhead into the line rate; these are
# the standard post-encoding per-lane throughput figures), x16 link -> *16.
GEN_GBPS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938}


def query_pcie(device_index: int) -> dict:
    fields = "pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,pcie.link.width.current"
    out = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={device_index}",
            f"--query-gpu={fields}",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    gen_max, width_max, gen_cur, width_cur = (int(x) for x in out.split(","))
    return {
        "gen_max": gen_max,
        "width_max": width_max,
        "gen_current": gen_cur,
        "width_current": width_cur,
    }


def theoretical_gbps(gen: int, width: int) -> float:
    return GEN_GBPS.get(gen, 0.0) * width


def bench_h2d(device: torch.device, num_streams: int, reps: int = 200) -> float:
    """Return achieved GB/s copying EXPERT_BYTES-sized pinned host buffers to
    GPU, round-robin across `num_streams` concurrent copy streams."""
    host = [
        torch.empty(EXPERT_BYTES, dtype=torch.uint8, pin_memory=True)
        for _ in range(num_streams)
    ]
    dev = [
        torch.empty(EXPERT_BYTES, dtype=torch.uint8, device=device)
        for _ in range(num_streams)
    ]
    streams = [torch.cuda.Stream(device=device) for _ in range(num_streams)]

    # Warmup (also forces the link to train up before the timed region).
    for _ in range(20):
        for i in range(num_streams):
            with torch.cuda.stream(streams[i]):
                dev[i].copy_(host[i], non_blocking=True)
    torch.cuda.synchronize(device)

    # Wall-clock + a full-device synchronize, not a start/end CUDA-event pair
    # recorded on the default stream: the copies run on `streams[i]`, which
    # the default stream never waits on, so a default-stream event pair only
    # measures enqueue time (observed: a nonsensical ~490 GB/s, far above any
    # PCIe link). `torch.cuda.synchronize(device)` waits for every stream on
    # the device, so it genuinely blocks until all copies complete.
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(reps):
        for i in range(num_streams):
            with torch.cuda.stream(streams[i]):
                dev[i].copy_(host[i], non_blocking=True)
    torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - start

    total_bytes = EXPERT_BYTES * num_streams * reps
    return (total_bytes / elapsed_s) / 1e9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="calib.json")
    ap.add_argument("--device-index", type=int, default=0)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available; aborting calibration.", file=sys.stderr)
        sys.exit(1)

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    print("== pinned allocation check ==")
    try:
        big = torch.empty(2 * 1024 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
        del big
        pin_ok = True
        print("OK: 2 GiB pinned allocation succeeded.")
    except RuntimeError as e:
        pin_ok = False
        print(f"FAILED: pinned allocation error: {e}", file=sys.stderr)

    print("\n== PCIe link state (idle, before load) ==")
    pcie_idle = query_pcie(args.device_index)
    print(pcie_idle)

    print("\n== bandwidth sweep (forces link training) ==")
    results = {}
    for n in (1, 2, 4):
        gbps = bench_h2d(device, n)
        results[f"streams_{n}"] = gbps
        print(f"streams={n}: {gbps:.2f} GB/s")

    print("\n== PCIe link state (after sustained load) ==")
    pcie_loaded = query_pcie(args.device_index)
    print(pcie_loaded)

    theo = theoretical_gbps(pcie_loaded["gen_current"], pcie_loaded["width_current"])
    best = max(results.values())
    print(f"\nTheoretical bound @ trained link: {theo:.1f} GB/s")
    print(f"Best achieved: {best:.2f} GB/s ({100 * best / theo:.0f}% of theoretical)")

    if pcie_loaded["gen_current"] < pcie_loaded["gen_max"]:
        print(
            f"\nWARNING: link trained to gen{pcie_loaded['gen_current']} under load, "
            f"max is gen{pcie_loaded['gen_max']}. Bandwidth-derived crossover "
            f"estimates below this point are NOT trustworthy until this is resolved "
            f"(check BIOS ASPM settings / a competing idle process on the other GPU).",
            file=sys.stderr,
        )

    per_expert_ms = (EXPERT_BYTES / 1e6) / best
    print(f"\nDerived: {per_expert_ms:.4f} ms/expert @ {best:.2f} GB/s best-observed.")

    payload = {
        "pin_memory_ok": pin_ok,
        "pcie_idle": pcie_idle,
        "pcie_loaded": pcie_loaded,
        "bandwidth_gbps": results,
        "theoretical_gbps": theo,
        "best_achieved_gbps": best,
        "ms_per_expert_9mib": per_expert_ms,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

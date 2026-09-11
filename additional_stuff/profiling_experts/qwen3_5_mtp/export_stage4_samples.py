"""Dump every Stage 4 sample extracted from the Stage 3 trace corpus into a
single compact .npz, BEFORE the raw traces (100 GB) are deleted.

This preserves exactly the signal Stage 4's published result
(stage4_results_full.json, 162,180 samples) was computed from -- drafter
hidden states, labels, and metadata -- at ~900 MB instead of 100 GB, so that
result stays auditable after traces/stage3/ is gone.

Usage:
  python export_stage4_samples.py --traces-root DIR --out FILE.npz
      [--max-per-workload N]

Run this to completion and verify the printed sample count against
stage4_results_full.json's n_samples (162180) BEFORE deleting any trace
directory.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage4.dataset import Sample, stream_samples  # noqa: E402


def collect_all_samples(traces_root: str, max_per_workload: int | None) -> list[Sample]:
    samples: list[Sample] = []
    for wl_dir in sorted(glob.glob(os.path.join(traces_root, "*"))):
        if not os.path.isdir(wl_dir):
            continue
        workload = os.path.basename(wl_dir)
        t0 = time.time()
        n_before = len(samples)
        for s in stream_samples(wl_dir, workload, max_samples=max_per_workload):
            samples.append(s)
        print(
            f"[{workload}] collected {len(samples) - n_before} samples in {time.time() - t0:.1f}s",
            flush=True,
        )
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-workload", type=int, default=None)
    args = ap.parse_args()

    print("=== collecting samples ===", flush=True)
    samples = collect_all_samples(args.traces_root, args.max_per_workload)
    n = len(samples)
    print(f"total samples: {n}", flush=True)
    if n == 0:
        print("No samples found -- refusing to write an empty export.", flush=True)
        sys.exit(1)

    workload = np.array([s.workload for s in samples])
    request_id = np.array([s.request_id for s in samples])
    horizon = np.array([s.horizon for s in samples], dtype=np.int64)
    accepted = np.array([s.accepted for s in samples], dtype=bool)
    position = np.array([s.position for s in samples], dtype=np.int64)
    true_topk = np.stack([s.true_topk.astype(np.int16) for s in samples])
    current_topk = np.stack([s.current_topk.astype(np.int16) for s in samples])

    has_drafter_hidden = np.array([s.drafter_hidden is not None for s in samples], dtype=bool)
    hidden_dim = next((s.drafter_hidden.shape[-1] for s in samples if s.drafter_hidden is not None), 0)
    drafter_hidden = np.stack(
        [
            s.drafter_hidden.astype(np.float16)
            if s.drafter_hidden is not None
            else np.zeros(hidden_dim, dtype=np.float16)
            for s in samples
        ]
    )
    drafter_topk = np.stack(
        [
            s.drafter_topk.astype(np.int16)
            if s.drafter_topk is not None
            else np.full(true_topk.shape[-1], -1, dtype=np.int16)
            for s in samples
        ]
    )

    out_path = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    np.savez_compressed(
        out_path,
        workload=workload,
        request_id=request_id,
        horizon=horizon,
        accepted=accepted,
        position=position,
        true_topk=true_topk,
        current_topk=current_topk,
        drafter_hidden=drafter_hidden,
        has_drafter_hidden=has_drafter_hidden,
        drafter_topk=drafter_topk,
    )
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"wrote {n} samples -> {out_path} ({size_mb:.1f} MB)", flush=True)
    print("workload counts:", {w: int((workload == w).sum()) for w in sorted(set(workload.tolist()))})


if __name__ == "__main__":
    main()

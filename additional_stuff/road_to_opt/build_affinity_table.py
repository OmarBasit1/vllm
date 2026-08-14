#!/usr/bin/env python
"""agents_road_to_OPT/PLAN.md Phase 3a, REVISED design (see PROGRESS.md):
PLAN.md originally sketched a 3a feature "was candidate expert `e` routed at
layers `L-1..L-4` this pass" -- i.e. same-RAW-INDEX recency across layers.
Measured directly on the real trace before building anything: `P(e needed
at L+1 | e needed at L)` = 0.2029 vs the marginal baseline 0.2004 -- a 1.01x
lift, i.e. NO signal. This is expected once you recall experts are
LAYER-LOCAL: layer L's "expert 5" and layer L+1's "expert 5" are unrelated
weight matrices, so raw-index recurrence across layers is coincidence, not
structure.

This script instead builds a proper cross-layer AFFINITY table --
`C[L, j, src_e, tgt_e]` = number of (decode-shaped) passes in which
`src_e` was needed at layer `L` AND `tgt_e` was needed at layer `L+j`, for
offsets `j` in 1..8 -- the "Inter-Layer Statistical Affinity Graph"
technique (a real, if coincidentally named, structural signal: which
SPECIFIC experts at a downstream layer tend to co-fire with which SPECIFIC
experts upstream, not a same-index coincidence). Restricting to `j <= 8`
(PLAN.md's stated Phase-3 lookahead range) keeps this to `47*8 = 376`
128x128 count matrices (~28 MB as int64) rather than the full `48*48`
pairing PLAN.md explicitly ruled out as too large/sparse (37.7M cells).

Vectorized via per-chunk matrix multiplication (`chunk[:,L,:].T @
chunk[:,L+j,:]`, BLAS-backed) rather than a per-pass nested Python loop over
`needed[L] x needed[L+j]` pairs -- the naive version was estimated at
~4.7B scalar operations across both fit traces and would not finish in
reasonable time; this version finishes in well under a minute per trace.

Usage:
    python build_affinity_table.py trace1.jsonl [trace2.jsonl ...] \\
        --num-layers 48 --num-experts 128 --max-offset 8 --out affinity.npz
"""

import argparse
import json

import numpy as np

_DECODE_MAX_NEEDED = 35
_CHUNK = 4000


def _iter_decode_passes(trace_path: str, num_layers: int, num_experts: int):
    """Yields (num_layers, num_experts) bool arrays, one per decode-shaped
    complete pass (mixed/prefill-shaped passes -- any step with
    len(needed) > _DECODE_MAX_NEEDED -- and the final ragged partial pass
    are dropped, matching this study's convention elsewhere)."""
    cur = np.zeros((num_layers, num_experts), dtype=bool)
    cur_ok = True
    seen_any = False
    prev_layer_idx = -1
    with open(trace_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") != "step" or "needed" not in rec:
                continue
            layer_idx = rec["layer_idx"]
            if layer_idx <= prev_layer_idx and seen_any:
                if cur_ok:
                    yield cur
                cur = np.zeros((num_layers, num_experts), dtype=bool)
                cur_ok = True
            prev_layer_idx = layer_idx
            seen_any = True
            needed = rec["needed"]
            if len(needed) > _DECODE_MAX_NEEDED:
                cur_ok = False
                continue
            if layer_idx < num_layers:
                idx = np.fromiter(needed, dtype=np.int64, count=len(needed))
                cur[layer_idx, idx] = True
    # Ragged final pass intentionally dropped (no trailing yield).


def build(
    trace_paths: list[str], num_layers: int, num_experts: int, max_offset: int
) -> dict[str, np.ndarray]:
    C = np.zeros((num_layers, max_offset, num_experts, num_experts), dtype=np.int64)
    M = np.zeros((num_layers, num_experts), dtype=np.int64)
    num_passes = 0

    for trace_path in trace_paths:
        chunk: list[np.ndarray] = []

        def flush(chunk_list: list[np.ndarray]) -> None:
            nonlocal num_passes
            if not chunk_list:
                return
            arr = np.stack(chunk_list).astype(np.int32)  # (P, num_layers, num_experts)
            num_passes += arr.shape[0]
            M[:] += arr.sum(axis=0, dtype=np.int64)
            for ly in range(num_layers):
                src = arr[:, ly, :]  # (P, num_experts)
                for j in range(1, max_offset + 1):
                    tgt_layer = ly + j
                    if tgt_layer >= num_layers:
                        break
                    tgt = arr[:, tgt_layer, :]
                    C[ly, j - 1] += src.T.astype(np.int64) @ tgt.astype(np.int64)

        for pass_arr in _iter_decode_passes(trace_path, num_layers, num_experts):
            chunk.append(pass_arr)
            if len(chunk) >= _CHUNK:
                flush(chunk)
                chunk = []
        flush(chunk)
        print(f"  processed {trace_path}: cumulative passes={num_passes}")

    return {
        "C": C,
        "M": M,
        "num_passes": np.array(num_passes, dtype=np.int64),
        "num_layers": np.array(num_layers, dtype=np.int64),
        "num_experts": np.array(num_experts, dtype=np.int64),
        "max_offset": np.array(max_offset, dtype=np.int64),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--max-offset", type=int, default=8)
    ap.add_argument("--out", default="affinity.npz")
    args = ap.parse_args()

    table = build(args.traces, args.num_layers, args.num_experts, args.max_offset)
    np.savez(args.out, **table)
    print(f"num_passes={int(table['num_passes'])} -> {args.out}")


if __name__ == "__main__":
    main()

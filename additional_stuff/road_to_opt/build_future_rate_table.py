#!/usr/bin/env python
"""agents_road_to_OPT/PLAN.md Phase 1: precompute, per PASS, per key, the
number of the NEXT W passes in which that key is referenced at least once --
the non-causal ("oracle") counterpart of Phase 2's `WindowRateEviction`,
which computes the same statistic causally over the TRAILING W passes via an
online ring buffer. Building this once as a table (rather than scoring it
on the fly) keeps `OracleLocalRateEviction`'s per-step cost to a single
array lookup, matching every other oracle-backed policy in this study.

`future_count_w{W}[pass_idx, key_id]` = number of passes in
`[pass_idx, pass_idx+W)` in which `key_id` (`layer_idx*num_experts+gid`) was
referenced. `global_count[key_id]` = number of passes (over the WHOLE trace)
in which `key_id` was referenced at least once -- the "perfect stationary
popularity" ceiling.

Pass boundaries are detected the same way `WindowRateEviction` does online
(`layer_idx <= prev_layer_idx`), not by dividing the step index by
`num_layers` -- robust to the same ragged tail `build_oracle_table.py`
tolerates (this study's trace is 260,929 = 48*5,436 + 1 steps).

Usage:
    python build_future_rate_table.py trace.jsonl --num-experts 128 \\
        --windows 2,4,8,16,32 --out future_rate.npz
"""

import argparse
import json

import numpy as np


def build(trace_path: str, num_experts: int, windows: list[int]) -> dict[str, np.ndarray]:
    passes: list[set[int]] = []
    cur_pass: set[int] = set()
    prev_layer_idx = -1
    max_layer_idx = -1

    with open(trace_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") != "step" or "needed" not in rec:
                continue
            layer_idx = rec["layer_idx"]
            max_layer_idx = max(max_layer_idx, layer_idx)
            if layer_idx <= prev_layer_idx and cur_pass is not None:
                passes.append(cur_pass)
                cur_pass = set()
            prev_layer_idx = layer_idx
            for gid in rec["needed"]:
                cur_pass.add(layer_idx * num_experts + gid)
    # Drop a ragged final partial pass (mirrors build_oracle_table.py's
    # tolerance of a ragged tail -- the incomplete pass is simply excluded
    # from future-window bookkeeping, matching the "no future info past the
    # end of the recorded trace" fallback used elsewhere in this study).

    num_keys = (max_layer_idx + 1) * num_experts
    num_passes = len(passes)
    presence = np.zeros((num_passes, num_keys), dtype=bool)
    for p, keys in enumerate(passes):
        idx = np.fromiter(keys, dtype=np.int64, count=len(keys))
        presence[p, idx] = True

    out: dict[str, np.ndarray] = {
        "num_passes": np.array(num_passes, dtype=np.int64),
        "num_keys": np.array(num_keys, dtype=np.int64),
        "num_experts": np.array(num_experts, dtype=np.int64),
        "windows": np.array(sorted(windows), dtype=np.int64),
        "global_count": presence.sum(axis=0).astype(np.int32),
    }
    presence_i = presence.astype(np.int32)
    for w in windows:
        # future_count[p] = sum of presence[p : p+w] -- a trailing cumsum
        # trick run in reverse: cumsum from the end, then a shifted
        # difference recovers each window sum in O(num_passes) per window.
        cum = np.concatenate([presence_i, np.zeros((w, num_keys), dtype=np.int32)])
        cum = np.cumsum(cum[::-1], axis=0)[::-1]
        # cum[p] = sum(presence_i[p:]) over the padded array; window sum is
        # cum[p] - cum[p+w].
        future = cum[:num_passes] - cum[w : num_passes + w]
        out[f"future_count_w{w}"] = future.astype(np.int16)

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--windows", default="2,4,8,16,32")
    ap.add_argument("--out", default="future_rate.npz")
    args = ap.parse_args()

    windows = [int(w) for w in args.windows.split(",")]
    table = build(args.trace, args.num_experts, windows)
    np.savez(args.out, **table)
    print(
        f"passes={int(table['num_passes'])} keys={int(table['num_keys'])} "
        f"windows={windows} -> {args.out}"
    )


if __name__ == "__main__":
    main()

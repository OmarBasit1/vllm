#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 6 B0: attribute EngineCore Python samples
from `run_cell.py --pyspy-rate N` (`pyspy.txt`, py-spy raw format).

Only samples of the engine loop's `execute_model` are kept (startup, weight
loading and idle polling drop out). Buckets are inclusive, matched on frame
text from the innermost frame outwards, first rule wins, so each sample lands
in exactly one bucket. With `--idle`, spin-waits inside CUDA syncs show up
under the Python frame that issued them (e.g. `tolist`).

    python profile_pyspy.py cells/A1base_pyspy_b1/pyspy.txt [--out py.json]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ENGINE = "execute_model"
# (bucket, regex on one frame); innermost match wins
RULES = [
    ("ec: route readback", r"^(tolist|unique|_unique_impl|_return_output|synchronize) \("),
    ("ec: publish", r"^publish \(.*expert_cache"),
    ("ec: copy submit", r"^_copy_into \(.*expert_cache"),
    ("ec: victims", r"^_pick_victims"),
    ("ec: load (other)", r"^load \(.*expert_cache"),
    ("ec: bump", r"^bump \(.*expert_cache"),
    ("ec: pin/unpin", r"^(pin_step|unpin_step|_clear_pinned_mask) \(.*expert_cache"),
    ("ec: timing/events", r"^(_consume_\w+|drain_transfer_timing|_get_pooled_event|record|query|elapsed_time) \("),
    ("ec: other", r"\(.*offloader/expert_cache.py"),
    ("moe: fused kernels", r"^(forward_modular|fused_experts|invoke_fused_moe|apply) \(.*fused_moe"),
    ("moe: other", r"\(.*layers/fused_moe/"),
    ("attn: gdn", r"\(.*(gdn|mamba|fla/ops|linear_attn|qwen3_next.py:.*gdn)"),
    ("attn: full", r"\(.*(attention/|flash_attn|attention\.py)"),
    ("layers: linear", r"\(.*layers/linear.py"),
    ("layers: norm/act/rotary", r"\(.*layers/(layernorm|activation|rotary_embedding)"),
    ("model: dispatch", r"\(.*(models/qwen3|torch/nn/modules/module.py|custom_op.py)"),
    ("runner: sample", r"^(sample|_sample|compute_logits)"),
    ("runner: prepare/update", r"^(_prepare_inputs|_update_states|_prepare_\w+|build|_build_\w+) "),
    ("runner: bookkeeping", r"^(_bookkeeping_sync|_to_list|bookkeeping)"),
]
RX = [(b, re.compile(r)) for b, r in RULES]


def parse(path: Path):
    for line in path.read_text().splitlines():
        stack, _, n = line.rpartition(" ")
        if not n.isdigit():
            continue
        frames = [f for f in stack.split(";") if not f.startswith("process ")]
        yield frames, int(n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    buckets, selfs, total = Counter(), Counter(), 0
    for frames, n in parse(a.raw):
        if not any(f.startswith(ENGINE + " ") for f in frames):
            continue
        total += n
        selfs[frames[-1]] += n
        for f in reversed(frames):
            b = next((b for b, rx in RX if rx.search(f)), None)
            if b:
                buckets[b] += n
                break
        else:
            buckets["(unmatched)"] += n
    res = {"engine_samples": total,
           "buckets": {b: n / total for b, n in buckets.most_common()},
           "top_self": [[f, n / total] for f, n in selfs.most_common(40)]}
    print(f"execute_model samples: {total}")
    for b, x in res["buckets"].items():
        print(f"  {b:28s} {100 * x:6.1f}%")
    print("top self frames:")
    for f, x in res["top_self"][:30]:
        print(f"  {100 * x:5.1f}%  {f[:120]}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

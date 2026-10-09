#!/usr/bin/env python3
"""Live next-step union recall of verify-mode forecasts, from a T-run trace.

In verify mode an installed block's bit j of key `layer * E + expert` means
"predicted for the j-th upcoming verify step" (`verify_step_masks`). For every
decode layer-step after an install, this compares bit 0 of the block in force
with the experts the step really needed (`needed`, the union over the step's
rows), and reports micro union recall, mean predicted and needed set sizes.
Offline counterpart: the same quantity on held-out cache samples
(`gemma4_traces/offline_union_recall.py` for Gemma).

    python live_union_recall.py CELL/trace.jsonl [--num-layers 30 --num-experts 128]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vllm.model_executor.offloader import mtp_forecast as mf  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--masks", default="", help="MaskSidecar path (default: <trace>.fc_masks)")
    ap.add_argument("--num-layers", type=int, default=40)
    ap.add_argument("--num-experts", type=int, default=256)
    a = ap.parse_args()
    mf.configure_shapes(a.num_layers, a.num_experts)
    L, E = a.num_layers, a.num_experts
    masks = mf.load_mask_sidecar(a.masks or f"{a.trace}.fc_masks")
    cur = None
    hit = need = pred = n_steps = n_no_block = 0
    per_layer = np.zeros((L, 2), np.int64)
    with open(a.trace) as f:
        for line in f:
            rec = json.loads(line)
            typ = rec.get("type")
            if typ in ("fc_install", "fc_rebuild"):
                cur = (masks[f"m{rec['mask_id']}"].reshape(L, E) & 1).astype(bool)
            elif typ == "step" and rec.get("bucket") == "decode" and "needed" in rec:
                if cur is None:
                    n_no_block += 1
                    continue
                layer = rec["layer_idx"]
                nd = np.asarray(rec["needed"], np.int64)
                h = int(cur[layer, nd].sum())
                hit += h
                need += len(nd)
                pred += int(cur[layer].sum())
                n_steps += 1
                per_layer[layer] += (h, len(nd))
    out = {"trace": a.trace, "decode_layer_steps": n_steps, "layer_steps_without_block": n_no_block,
           "union_recall": hit / max(need, 1), "mean_needed": need / max(n_steps, 1),
           "mean_predicted": pred / max(n_steps, 1),
           "recall_by_layer": [round(h / max(n, 1), 4) for h, n in per_layer]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

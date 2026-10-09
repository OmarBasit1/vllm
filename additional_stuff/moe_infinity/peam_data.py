#!/usr/bin/env python3
"""MoE-Infinity PLAN Phase 6 (L3/L4): the S9 cache arrays the pEAM head needs,
with the drafter inputs cut to the deployed draft depth (rows 0..K-1; the
runtime leaves the rest zero). Small arrays are copied as they are.

    python peam_data.py --out /export3/obasit/ClusterMoE/moe_infinity/peam_cache --k 2
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

S9 = Path("/export3/obasit/ClusterMoE/mtp_pred/horizon_cache_s9")
COPY = ("last_accepted_prob_ids", "last_accepted_probs", "bonus_topk", "draft_topk", "position",
        "label_num_accepted", "request_id")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=8192)
    a = ap.parse_args()
    for wl in ("codegen", "sharegpt", "wildchat"):
        src, dst = S9 / wl, a.out / wl
        dst.mkdir(parents=True, exist_ok=True)
        hid = np.load(src / "drafter_hidden.npy", mmap_mode="r")
        out = np.lib.format.open_memmap(dst / f"drafter_hidden_k{a.k}.npy", "w+", hid.dtype,
                                        (hid.shape[0], a.k, hid.shape[2]))
        for s in range(0, hid.shape[0], a.chunk):
            out[s:s + a.chunk] = hid[s:s + a.chunk, : a.k]
        out.flush()
        ids = np.load(src / "draft_token_ids.npy")
        np.save(dst / f"draft_token_ids_k{a.k}.npy", np.ascontiguousarray(ids[:, : a.k]))
        for f in COPY:
            shutil.copyfile(src / f"{f}.npy", dst / f"{f}.npy")
        (dst / "meta.json").write_text(json.dumps(
            {"source": str(src), "k": a.k, "rows": int(hid.shape[0]),
             "note": "drafter_hidden / draft_token_ids cut to rows 0..k-1"}, indent=1))
        print(wl, hid.shape[0], "rows", flush=True)


if __name__ == "__main__":
    main()

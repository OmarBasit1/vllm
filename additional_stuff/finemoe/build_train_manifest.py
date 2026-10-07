#!/usr/bin/env python3
"""FineMoE PLAN D8: the capture manifest, 50 training-split requests per
workload (150), for building the pre-filled Expert Map Store.

The split is `horizon_opt_mtp/build_manifests.py`'s rule re-derived here:
`request_grouped_split` over the S9 request ids, seed 0 (70/15/15); the
training split is ordered like the other manifests (sorted by (workload,
line), then `random.Random(0).shuffle`), and the first 50 of each workload
are taken. Checks: no request id and no prompt text shared with
validation.jsonl, test.jsonl or warmup.jsonl.

    python build_train_manifest.py --out additional_stuff/finemoe/manifests
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HOPT = HERE.parent / "horizon_opt_mtp"
sys.path.insert(0, str(HOPT))
from build_manifests import QWEN_MTP, S9, WL_DIR, WORKLOADS, first_appearance  # noqa: E402

PER_WORKLOAD = 50


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "manifests")
    ap.add_argument("--per-workload", type=int, default=PER_WORKLOAD)
    a = ap.parse_args()
    sys.path.insert(0, str(QWEN_MTP))
    from stage9.training_utils import request_grouped_split

    rows: dict[str, dict] = {}
    all_ids = []
    for wl in WORKLOADS:
        ids = np.load(S9 / wl / "request_id.npy")
        all_ids.append(ids)
        lines = [json.loads(x) for x in open(WL_DIR / f"{wl}_verify.jsonl")]
        order = first_appearance(ids)
        if len(order) != len(lines):
            raise SystemExit(f"[{wl}] {len(order)} cache requests vs {len(lines)} lines")
        for n, (rid, line) in enumerate(zip(order, lines)):
            rows[rid] = {"s9_request_id": rid, "workload": wl, "verify_line": n,
                         "prompt": line["prompt"], "max_tokens": 2048}
    ids = np.concatenate(all_ids)
    tr, _, _ = request_grouped_split(ids, seed=0)
    train = set(map(str, ids[tr].tolist()))
    sel = sorted((r for r in rows.values() if r["s9_request_id"] in train),
                 key=lambda r: (r["workload"], r["verify_line"]))
    random.Random(0).shuffle(sel)

    held_ids, held_prompts = set(), set()
    for name in ("validation.jsonl", "test.jsonl", "warmup.jsonl"):
        for x in open(HOPT / "manifests" / name):
            r = json.loads(x)
            held_ids.add(r["s9_request_id"])
            held_prompts.add(r["prompt"])
    out, dropped = [], 0
    for wl in WORKLOADS:
        pool = [r for r in sel if r["workload"] == wl]
        clean = [r for r in pool if r["prompt"] not in held_prompts]
        dropped += len(pool) - len(clean)
        out += clean[: a.per_workload]
    if any(r["s9_request_id"] in held_ids for r in out):
        raise SystemExit("a training request id is in a held-out manifest")
    random.Random(0).shuffle(out)  # mix workloads across the capture run

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "train_capture.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    meta = {
        "rule": "request_grouped_split(S9 ids, seed=0) train; sorted (workload, line); "
                "Random(0).shuffle; first N per workload; Random(0).shuffle again",
        "per_workload": a.per_workload,
        "train_requests": len(train),
        "dropped_train_prompts_equal_to_held_out": dropped,
        "held_out_id_overlap": 0,
        "counts": {wl: sum(r["workload"] == wl for r in out) for wl in WORKLOADS},
    }
    (a.out / "train_capture_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

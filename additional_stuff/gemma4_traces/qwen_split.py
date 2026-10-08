"""Export the Qwen forecaster's train/val/test split by prompt (workload line),
so the Gemma corpus holds out exactly the same prompts.

Qwen's train_k8 splits each cache generation on its own request ids with
`request_grouped_split(sorted ids, seed=0)` (70/15/15). Requests were sent one
at a time in workload-file order, so the n-th distinct request id of a
workload's cache is line n of its workload file (checked for Stage 9 by the
horizon_opt_mtp manifest builder; for Stage 10 the raw-trace request counts
equal the cache's). Stage 10 wildchat stopped at line 1518 for Qwen; lines it
never reached are marked "train".

Output JSON: {"s9-codegen": ["train", "test", ...], ...} indexed by line, plus
the check against horizon_opt_mtp/manifests/test.jsonl.

    python qwen_split.py --out /export3/.../horizon_cache_g4/split_by_line.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

MTP = Path("/export3/obasit/ClusterMoE/mtp_pred")
STAGES = {"s9": ("horizon_cache_s9", "stage9_capped"), "s10": ("horizon_cache_s10", "stage10")}
WORKLOADS = ("codegen", "sharegpt", "wildchat")
MANIFESTS = Path(__file__).resolve().parents[1] / "horizon_opt_mtp" / "manifests"


def request_grouped_split(ids: list[str], seed: int = 0) -> dict[str, str]:
    """Same rule as stage9/training_utils.request_grouped_split, on request ids."""
    uniq = sorted(set(ids))
    random.Random(seed).shuffle(uniq)
    n = len(uniq)
    n_tr, n_va = int(n * 0.7), int(n * 0.15)
    return {r: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test")
            for i, r in enumerate(uniq)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out, counts = {}, {}
    for st, (cache, wl_dir) in STAGES.items():
        order = {}
        for w in WORKLOADS:
            rid = np.load(MTP / cache / w / "request_id.npy", mmap_mode="r")
            _, first = np.unique(rid, return_index=True)
            order[w] = [str(rid[i]) for i in sorted(first)]   # first-appearance order == line
        split = request_grouped_split([r for w in WORKLOADS for r in order[w]])
        for w in WORKLOADS:
            n_lines = sum(1 for line in open(MTP / "workloads" / wl_dir / f"{w}_verify.jsonl") if line.strip())
            labels = [split[r] for r in order[w]] + ["train"] * (n_lines - len(order[w]))
            out[f"{st}-{w}"] = labels
            counts[f"{st}-{w}"] = {s: labels.count(s) for s in ("train", "val", "test")}
    # check: Stage 9 test lines == the live study's held-out test manifest
    man = {(r["workload"], int(r["verify_line"])) for r in map(json.loads, open(MANIFESTS / "test.jsonl"))}
    mine = {(w, i) for w in WORKLOADS for i, s in enumerate(out[f"s9-{w}"]) if s == "test"}
    check = {"manifest_test": len(man), "s9_test": len(mine), "equal": man == mine}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"split": out, "counts": counts, "check_s9_test_vs_manifest": check}))
    print(json.dumps({"counts": counts, "check_s9_test_vs_manifest": check}, indent=1))
    if not check["equal"]:
        raise SystemExit("Stage 9 test split does not match manifests/test.jsonl")


if __name__ == "__main__":
    main()

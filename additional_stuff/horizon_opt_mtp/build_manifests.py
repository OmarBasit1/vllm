#!/usr/bin/env python3
"""agents_horizon_opt_MTP PLAN D10: request manifests for the live study.

Stage 9 was collected one request at a time in workload-file order, so the
n-th distinct request id (first-appearance order) of a workload's verify
cache is line n of `stage9_capped/<wl>_verify.jsonl`; the draft-only twins
are that file's first 200 lines (checked here). The mapping is verified by
tokenizing every prompt with the chat template (thinking off) and comparing
its length with the cache's prompt length (the bonus position of the
request's from-prefill sample).

Splits re-derive `train_k8`'s rule: `request_grouped_split` over the sorted
S9 request-id set, seed 0 (70/15/15). Outputs (JSONL, one request per line,
in a fixed seed-0 shuffled order):

  validation.jsonl  S9 validation requests (bring-up, Phase 3 gates, tuning)
  test.jsonl        S9 test requests (final Phase 4 runs only, after the lock)
  warmup.jsonl      16 validation requests used only for cell warm-up; they
                    are removed from validation.jsonl
  do_twins_validation.jsonl  validation requests with a draft-only twin
                    (Gate 1c); the test twins are written only with --test-twins
  meta.json         counts, checks, sources

    python build_manifests.py --out additional_stuff/horizon_opt_mtp/manifests
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

S9 = Path("/export3/obasit/ClusterMoE/mtp_pred/horizon_cache_s9")
WL_DIR = Path("/export3/obasit/ClusterMoE/mtp_pred/workloads/stage9_capped")
SNAP_GLOB = "/export3/obasit/hf_home/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/*"
QWEN_MTP = Path(
    "/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/"
    "profiling_experts/qwen3_5_mtp"
)
WORKLOADS = ("codegen", "sharegpt", "wildchat")
N_WARMUP = 16


def first_appearance(ids: np.ndarray) -> list[str]:
    _, first = np.unique(ids, return_index=True)
    return [str(ids[i]) for i in np.sort(first)]


def prompt_lengths(d: Path) -> dict[str, int]:
    rid = np.load(d / "request_id.npy")
    frm = np.load(d / "from_prefill.npy").astype(bool)
    pos = np.load(d / "position.npy")
    return {str(r): int(p) for r, p in zip(rid[frm], pos[frm])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-twins", action="store_true",
                    help="also write do_twins_test.jsonl (only after the best-A3 lock)")
    ap.add_argument("--skip-tokenizer-check", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(QWEN_MTP))
    from stage9.training_utils import request_grouped_split

    rows: dict[str, dict] = {}
    all_ids = []
    checks: dict[str, object] = {}
    for wl in WORKLOADS:
        ids = np.load(S9 / wl / "request_id.npy")
        all_ids.append(ids)
        order = first_appearance(ids)
        lines = [json.loads(x) for x in open(WL_DIR / f"{wl}_verify.jsonl")]
        twins = [json.loads(x) for x in open(WL_DIR / f"{wl}_draft_only.jsonl")]
        if len(order) != len(lines):
            raise SystemExit(f"[{wl}] {len(order)} cache requests vs {len(lines)} workload lines")
        if [t["prompt"] for t in twins] != [x["prompt"] for x in lines[: len(twins)]]:
            raise SystemExit(f"[{wl}] draft-only twins are not the verify file's prefix")
        plen = prompt_lengths(S9 / wl)
        for n, (rid, line) in enumerate(zip(order, lines)):
            rows[rid] = {
                "s9_request_id": rid,
                "workload": wl,
                "verify_line": n,
                "do_twin_line": n if n < len(twins) else None,
                "prompt": line["prompt"],
                "max_tokens": 2048,
                "s9_prompt_tokens": plen.get(rid),
            }
        checks[f"{wl}_requests"] = len(order)
        checks[f"{wl}_do_twins"] = len(twins)

    if not a.skip_tokenizer_check:
        import glob

        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(glob.glob(SNAP_GLOB)[0])
        bad = []
        for r in rows.values():
            ids = tok.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
            )
            n = len(ids["input_ids"] if hasattr(ids, "keys") else ids)
            r["prompt_tokens"] = n
            if r["s9_prompt_tokens"] is not None and n != r["s9_prompt_tokens"]:
                bad.append((r["workload"], r["verify_line"], n, r["s9_prompt_tokens"]))
        with_len = sum(r["s9_prompt_tokens"] is not None for r in rows.values())
        checks["tokenizer_length_match"] = f"{with_len - len(bad)}/{with_len}"
        if bad:
            print("first mismatches:", bad[:10])
            raise SystemExit(f"{len(bad)} prompt lengths disagree: order mapping is wrong")

    ids = np.concatenate(all_ids)
    tr, va, te = request_grouped_split(ids, seed=0)
    split = {}
    for name, idx in (("train", tr), ("validation", va), ("test", te)):
        for r in set(ids[idx].tolist()):
            split[str(r)] = name
    checks["split_requests"] = {k: sum(v == k for v in split.values()) for k in ("train", "validation", "test")}

    def ordered(name: str) -> list[dict]:
        sel = sorted((r for r in rows.values() if split[r["s9_request_id"]] == name),
                     key=lambda r: (r["workload"], r["verify_line"]))
        random.Random(0).shuffle(sel)
        return sel

    val, test = ordered("validation"), ordered("test")
    warm, val = val[:N_WARMUP], val[N_WARMUP:]
    a.out.mkdir(parents=True, exist_ok=True)

    def write(name: str, items: list[dict]) -> None:
        with open(a.out / name, "w") as f:
            for r in items:
                f.write(json.dumps(r) + "\n")
        checks[name] = len(items)

    write("validation.jsonl", val)
    write("test.jsonl", test)
    write("warmup.jsonl", warm)
    write("do_twins_validation.jsonl", [r for r in val if r["do_twin_line"] is not None])
    if a.test_twins:
        write("do_twins_test.jsonl", [r for r in test if r["do_twin_line"] is not None])
    meta = {"sources": {"cache": str(S9), "workloads": str(WL_DIR)},
            "split_rule": "stage9.training_utils.request_grouped_split(sorted S9 ids, seed=0)",
            "order": "random.Random(0).shuffle after sorting by (workload, line)",
            "warmup": f"first {N_WARMUP} of the shuffled validation split",
            "checks": checks}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()

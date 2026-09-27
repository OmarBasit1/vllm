#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 6: execution parity with deterministic batching.

Live closed-loop cells at bs>1 let arrival timing change batch composition,
so a faster engine can legitimately produce different (batch-variant) text.
Here every request is submitted before the first engine step (`LLM.chat` on
the whole list); admission under `max_num_seqs` then depends only on step
counts, so two configurations see identical batches iff their numerics are
identical. Writes token ids, texts and the basic cache counters.

    python offline_parity.py --variant base --batch 4 --out base.json
    python offline_parity.py --variant fast --batch 4 --out fast.json
    python offline_parity.py --compare base.json fast.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAST_ENV = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1",
            "VLLM_EC_MOE_GRAPHS": "1", "VLLM_EC_TARGET_GRAPHS": "1",
            "VLLM_DISABLE_COMPILE_CACHE": "1"}


def run(a) -> None:
    if a.variant == "fast":
        os.environ.update(FAST_ENV)
    stats = Path(tempfile.mkdtemp()) / "basic.json"
    os.environ["VLLM_EXPERT_CACHE_BASIC_STATS_JSON"] = str(stats)
    os.environ.setdefault("HF_HOME", "/export3/obasit/hf_home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from vllm import LLM, SamplingParams

    kw = {}
    if a.variant == "fast":
        kw["compilation_config"] = {
            "mode": 3, "backend": "eager", "cudagraph_mode": "PIECEWISE",
            "cudagraph_capture_sizes": list(range(1, a.batch + 1)),
            "max_cudagraph_capture_size": a.batch, "compile_sizes": []}
    else:
        kw["enforce_eager"] = True
    llm = LLM(
        model="Qwen/Qwen3.5-35B-A3B", dtype="bfloat16", max_model_len=8192,
        max_num_seqs=a.batch, gpu_memory_utilization=0.90,
        enable_prefix_caching=False, async_scheduling=False,
        offload_backend="expert_cache", expert_cache_capacity=a.cap,
        expert_cache_budget_gb=round(a.cap * 6.29e6 / 1e9 * 1.02, 3),
        expert_cache_params={"w13_weight", "w2_weight"}, expert_cache_waves=1,
        expert_cache_predict_k=0, expert_cache_prefetch_horizon=0,
        expert_cache_predictor="first_k", expert_cache_eviction_policy="lru",
        expert_cache_eviction_policy_prefill="mru", **kw,
    )
    rows = [json.loads(x) for x in open(a.manifest)][: a.n]
    convs = [[{"role": "user", "content": r["prompt"]}] for r in rows]
    sp = SamplingParams(temperature=0, max_tokens=a.max_tokens)
    outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False})
    res = {"variant": a.variant, "batch": a.batch, "cap": a.cap, "n": len(rows),
           "token_ids": [list(o.outputs[0].token_ids) for o in outs],
           "texts": [o.outputs[0].text for o in outs]}
    res["counters"] = json.loads(stats.read_text()) if stats.exists() else None
    Path(a.out).write_text(json.dumps(res))
    print(f"[parity] {a.variant}: {sum(map(len, res['token_ids']))} tokens -> {a.out}")


def compare(pa: str, pb: str) -> None:
    ra, rb = (json.loads(Path(p).read_text()) for p in (pa, pb))
    same = [x == y for x, y in zip(ra["token_ids"], rb["token_ids"])]
    first_diff = []
    for x, y in zip(ra["token_ids"], rb["token_ids"]):
        d = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
        first_diff.append(d if d is not None else (None if len(x) == len(y) else min(len(x), len(y))))
    ca, cb = ra.get("counters") or {}, rb.get("counters") or {}
    out = {"identical_requests": f"{sum(same)}/{len(same)}", "first_diff_token": first_diff,
           "counters_equal": {k: ca.get(k) == cb.get(k) for k in ("bucket", "tick", "passes",
                                                                  "decode_batch_hist", "step_kinds",
                                                                  "evictions_by_bucket")}}
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["base", "fast"])
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--cap", type=int, default=3072)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--manifest", default=str(HERE / "manifests/validation.jsonl"))
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    else:
        run(a)


if __name__ == "__main__":
    sys.exit(main())

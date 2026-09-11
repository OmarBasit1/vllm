"""Build the four Stage 3 workload files for the MTP expert-prediction study.

Each output is a JSONL file under /export3/obasit/ClusterMoE/mtp_pred/workloads/
with one request per line: {"prompt": str, "max_tokens": int,
"arrival_offset_s": float | null}. arrival_offset_s is only populated for the
mooncake workload (used to drive the open-loop/batched arrival phase); for
the other three workloads arrival timing is decided at collection time
instead (bs=1: strictly sequential; batched: fixed concurrency pool).

Run once: `python prepare_workloads.py`.
"""
from __future__ import annotations

import json
import os
import random

os.environ.setdefault("HF_HOME", "/export3/obasit/hf_home")

from transformers import AutoTokenizer  # noqa: E402

SEED = 0
OUT_DIR = "/export3/obasit/ClusterMoE/mtp_pred/workloads"
MODEL = "Qwen/Qwen3.5-35B-A3B"

SHAREGPT_PATH = "/export3/obasit/ClusterMoE/qwen3_coder/traffic_raw/ShareGPT_V3_unfiltered_cleaned_split.json"
WILDCHAT_PATH = "/export3/obasit/ClusterMoE/experiments/exp1_chunk_interference/dataset/wildchat_1k.jsonl"
MOONCAKE_PATH = "/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/mooncake_trace.jsonl"

N_SHAREGPT = 700
N_WILDCHAT = 700
N_CODEGEN = 700
N_MOONCAKE = 500

MAX_PROMPT_TOKENS = 3000  # leaves headroom under max-model-len=8192 w/ K=4 draft slots
DEFAULT_MAX_TOKENS = 220


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows -> {path}")


def build_sharegpt(tok, n: int) -> list[dict]:
    data = json.load(open(SHAREGPT_PATH))
    rng = random.Random(SEED)
    idx = list(range(len(data)))
    rng.shuffle(idx)
    rows = []
    for i in idx:
        conv = data[i].get("conversations") or []
        if not conv or conv[0].get("from") != "human":
            continue
        prompt = (conv[0].get("value") or "").strip()
        if not (20 <= len(prompt) <= 4000):
            continue
        n_toks = len(tok(prompt).input_ids)
        if n_toks > MAX_PROMPT_TOKENS or n_toks < 4:
            continue
        rows.append({"prompt": prompt, "max_tokens": DEFAULT_MAX_TOKENS, "arrival_offset_s": None})
        if len(rows) >= n:
            break
    return rows


def build_wildchat(n: int) -> list[dict]:
    rows = []
    with open(WILDCHAT_PATH) as f:
        for line in f:
            d = json.loads(line)
            prompt = (d.get("prompt") or "").strip()
            if not prompt:
                continue
            out_toks = int(d.get("output_tokens") or DEFAULT_MAX_TOKENS)
            rows.append(
                {
                    "prompt": prompt,
                    "max_tokens": max(16, min(out_toks, 300)),
                    "arrival_offset_s": None,
                }
            )
            if len(rows) >= n:
                break
    return rows


def build_codegen(n: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    rng = random.Random(SEED)
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    rows = []
    for i in idx:
        row = ds[i]
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        if not instr:
            continue
        prompt = instr if not inp else f"{instr}\n\n{inp}"
        rows.append({"prompt": prompt, "max_tokens": DEFAULT_MAX_TOKENS, "arrival_offset_s": None})
        if len(rows) >= n:
            break
    return rows


def build_mooncake(tok, text_pool: list[str], n: int) -> list[dict]:
    """Realistic arrival + length mix from a real trace; prompt *text* is
    filled in from a pool of real chat prompts, length-matched (bucketed) to
    the trace's target input_length since the trace itself only records
    lengths/hash_ids, not literal text.
    """
    entries = []
    with open(MOONCAKE_PATH) as f:
        for line in f:
            d = json.loads(line)
            if d["input_length"] <= MAX_PROMPT_TOKENS and d["output_length"] >= 5:
                entries.append(d)
    rng = random.Random(SEED)
    rng.shuffle(entries)
    entries = entries[: n * 3]  # oversample, we'll filter more below
    entries.sort(key=lambda d: d["timestamp"])

    # Length-match: tokenize the text pool once, bucket by token count.
    pool_lens = [(p, len(tok(p).input_ids)) for p in text_pool]
    pool_lens.sort(key=lambda x: x[1])
    lens_only = [x[1] for x in pool_lens]

    import bisect

    def closest_prompt(target_len: int) -> str:
        i = bisect.bisect_left(lens_only, target_len)
        candidates = []
        if i < len(pool_lens):
            candidates.append(pool_lens[i])
        if i > 0:
            candidates.append(pool_lens[i - 1])
        best = min(candidates, key=lambda x: abs(x[1] - target_len))
        return best[0]

    rows = []
    t0 = entries[0]["timestamp"] if entries else 0
    for d in entries:
        prompt = closest_prompt(d["input_length"])
        rows.append(
            {
                "prompt": prompt,
                "max_tokens": max(16, min(d["output_length"], 300)),
                "arrival_offset_s": (d["timestamp"] - t0) / 1000.0,
            }
        )
        if len(rows) >= n:
            break
    return rows


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)

    sharegpt = build_sharegpt(tok, N_SHAREGPT)
    write_jsonl(os.path.join(OUT_DIR, "sharegpt.jsonl"), sharegpt)

    wildchat = build_wildchat(N_WILDCHAT)
    write_jsonl(os.path.join(OUT_DIR, "wildchat.jsonl"), wildchat)

    codegen = build_codegen(N_CODEGEN)
    write_jsonl(os.path.join(OUT_DIR, "codegen.jsonl"), codegen)

    text_pool = [r["prompt"] for r in sharegpt] + [r["prompt"] for r in wildchat]
    mooncake = build_mooncake(tok, text_pool, N_MOONCAKE)
    write_jsonl(os.path.join(OUT_DIR, "mooncake.jsonl"), mooncake)

    print("done")


if __name__ == "__main__":
    main()

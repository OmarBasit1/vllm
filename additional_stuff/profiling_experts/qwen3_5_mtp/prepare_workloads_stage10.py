"""Stage 10: draw 2000 EXTRA verify-mode requests per dataset on top of
Stage 9's 1000/dataset corpus, to give the K=8 predictor more training data
(training had not saturated at 1000/dataset per user, 2026-09-19).

Two changes from Stage 9's draw:
  1. Only `verify` mode is collected -- draft_only is not being extended
     (per user instruction, more decode-heavy verify data is what's useful).
  2. Candidates are PRIORITIZED BY PROMPT LENGTH (ascending, in target-model
     tokens): prefill is expensive and not informative for this predictor,
     so among all eligible never-before-used prompts, the 2000 SHORTEST per
     dataset are kept, not a random/sequential draw.

Same eligibility filters as Stage 5/9 (20-4000 chars, 4-3000 tokens), and
strict text-level exclusion of every prompt already used anywhere in the
Stage 9 corpus (stage9_capped/{wl}_verify.jsonl, which is a superset of
draft_only). Source pools:
  - sharegpt: continue the SAME seed=0 shuffle over the full 94,145-row
    ShareGPT file used by prepare_workloads_stage5.py, just don't stop at
    1500 -- keep going (skipping already-used prompts) until N_CANDIDATES
    fresh ones are found.
  - codegen: iamtarun/python_code_instructions_18k_alpaca has only 18,612
    rows total; scan the whole thing (shuffled, same seed) once.
  - wildchat: the local 1000-row file is already fully consumed by Stage 9
    (700 reissued + ~300 fresh); pull further from the gated
    allenai/WildChat-1M stream (confirmed accessible during Stage 5 prep).

Usage: python prepare_workloads_stage10.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", "/export3/obasit/hf_home")

from transformers import AutoTokenizer  # noqa: E402

MODEL = "Qwen/Qwen3.5-35B-A3B"
SHAREGPT_PATH = "/export3/obasit/ClusterMoE/qwen3_coder/traffic_raw/ShareGPT_V3_unfiltered_cleaned_split.json"

USED_DIR = Path("/export3/obasit/ClusterMoE/mtp_pred/workloads/stage9_capped")
OUT_DIR = Path("/export3/obasit/ClusterMoE/mtp_pred/workloads/stage10")

WORKLOADS = ("codegen", "sharegpt", "wildchat")
N_EXTRA = 2000
# How many never-before-used candidates to gather before sorting by length
# and truncating to N_EXTRA -- a larger pool means the "shortest 2000" are
# actually the shortest available, not just the shortest of a small sample.
N_CANDIDATES = 8000
MIN_CHARS, MAX_CHARS = 20, 4000
MIN_TOKS, MAX_TOKS = 4, 3000
SAFETY_MAX_TOKENS = 2048


def load_used_prompts(wl: str) -> set[str]:
    path = USED_DIR / f"{wl}_verify.jsonl"
    return {json.loads(line)["prompt"] for line in path.open()}


def write_rows(rows: list[dict], path: Path) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def finalize(rows: list[dict], wl: str) -> list[dict]:
    rows = sorted(rows, key=lambda r: r["n_tokens"])[:N_EXTRA]
    out = []
    for r in rows:
        out.append(
            {
                "prompt": r["prompt"],
                "source": r["source"],
                "source_index": r["source_index"],
                "n_tokens": r["n_tokens"],
                "phase": "extra_short",
                "max_tokens": SAFETY_MAX_TOKENS,
                "arrival_offset_s": None,
            }
        )
    return out


def build_sharegpt(tok, exclude: set[str]) -> list[dict]:
    import random

    data = json.load(open(SHAREGPT_PATH))
    rng = random.Random(0)
    idx = list(range(len(data)))
    rng.shuffle(idx)
    rows = []
    for i in idx:
        conv = data[i].get("conversations") or []
        if not conv or conv[0].get("from") != "human":
            continue
        prompt = (conv[0].get("value") or "").strip()
        if not (MIN_CHARS <= len(prompt) <= MAX_CHARS):
            continue
        if prompt in exclude:
            continue
        n_toks = len(tok(prompt).input_ids)
        if not (MIN_TOKS <= n_toks <= MAX_TOKS):
            continue
        exclude.add(prompt)
        rows.append({"prompt": prompt, "source": "sharegpt", "source_index": i, "n_tokens": n_toks})
        if len(rows) >= N_CANDIDATES:
            break
    return rows


def build_codegen(tok, exclude: set[str]) -> list[dict]:
    import random

    from datasets import load_dataset

    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    rng = random.Random(0)
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    prompts, metas = [], []
    for i in idx:
        row = ds[i]
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        if not instr:
            continue
        prompt = instr if not inp else f"{instr}\n\n{inp}"
        if not (MIN_CHARS <= len(prompt) <= MAX_CHARS):
            continue
        if prompt in exclude:
            continue
        prompts.append(prompt)
        metas.append(i)
    # batch-tokenize for speed (18,612-row dataset, most rows survive filter)
    lens = [len(x) for x in tok(prompts).input_ids]
    rows = []
    seen = set()
    for prompt, i, n_toks in zip(prompts, metas, lens):
        if not (MIN_TOKS <= n_toks <= MAX_TOKS):
            continue
        if prompt in seen:
            continue
        seen.add(prompt)
        rows.append({"prompt": prompt, "source": "codegen", "source_index": i, "n_tokens": n_toks})
    return rows


def build_wildchat(tok, exclude: set[str]) -> list[dict]:
    """Local 1000-row file is fully consumed by Stage 9; pull the rest from
    the gated allenai/WildChat-1M stream (works -- confirmed in Stage 5)."""
    from datasets import load_dataset

    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
    rows = []
    seen = 0
    for row in ds:
        seen += 1
        conv = row.get("conversation") or []
        if not conv or conv[0].get("role") != "user":
            continue
        prompt = (conv[0].get("content") or "").strip()
        if not (MIN_CHARS <= len(prompt) <= MAX_CHARS):
            continue
        if prompt in exclude:
            continue
        n_toks = len(tok(prompt).input_ids)
        if not (MIN_TOKS <= n_toks <= MAX_TOKS):
            continue
        exclude.add(prompt)
        rows.append({"prompt": prompt, "source": "wildchat_hf", "source_index": seen - 1, "n_tokens": n_toks})
        if len(rows) >= N_CANDIDATES:
            break
        if seen >= 300_000:
            print(f"[wildchat] bailing after scanning {seen} rows, only {len(rows)} candidates found")
            break
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)

    for wl, builder in (
        ("sharegpt", build_sharegpt),
        ("codegen", build_codegen),
        ("wildchat", build_wildchat),
    ):
        exclude = load_used_prompts(wl)
        candidates = builder(tok, exclude)
        rows = finalize(candidates, wl)
        write_rows(rows, OUT_DIR / f"{wl}_verify.jsonl")
        toks = [r["n_tokens"] for r in rows]
        print(
            f"{wl}: already_used={len(exclude) if wl != 'sharegpt' else '-'} "
            f"candidates_found={len(candidates)} kept={len(rows)} "
            f"token_range=[{min(toks) if toks else '-'}, {max(toks) if toks else '-'}] "
            f"median={sorted(toks)[len(toks)//2] if toks else '-'}"
        )
        if len(rows) < N_EXTRA:
            print(f"  !! SHORTFALL: wanted {N_EXTRA}, only found {len(rows)} eligible candidates")


if __name__ == "__main__":
    main()

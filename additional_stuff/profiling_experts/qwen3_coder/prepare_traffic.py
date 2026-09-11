"""Build coding + reasoning-mix traffic jsonl files for Qwen3-Coder gate-input
data collection. Output format matches wildchat_1k.jsonl: one JSON object per
line with a "prompt" string field, consumable by `vllm bench serve
--dataset-name custom --dataset-path <file>`.
"""
import argparse
import json
import os
import random

os.environ.setdefault("HF_HOME", "/export3/obasit/hf_home")

from datasets import load_dataset  # noqa: E402

SEED = 0


def write_jsonl(path, prompts):
    with open(path, "w") as f:
        for p in prompts:
            p = p.strip()
            if p:
                f.write(json.dumps({"prompt": p}) + "\n")
    print(f"wrote {len(prompts)} prompts -> {path}")


def build_coding(n):
    ds = load_dataset(
        "iamtarun/python_code_instructions_18k_alpaca", split="train"
    )
    rng = random.Random(SEED)
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    prompts = []
    for i in idx:
        row = ds[i]
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        if not instr:
            continue
        prompt = instr if not inp else f"{instr}\n\n{inp}"
        prompts.append(prompt)
        if len(prompts) >= n:
            break
    return prompts


def build_reasoning(n):
    rng = random.Random(SEED)
    prompts = []

    gsm8k = load_dataset("gsm8k", "main", split="test")
    for row in gsm8k:
        prompts.append(row["question"])

    mmlu = load_dataset("cais/mmlu", "all", split="test")
    for row in mmlu:
        choices = "\n".join(
            f"{chr(65+j)}. {c}" for j, c in enumerate(row["choices"])
        )
        prompts.append(f"{row['question']}\n{choices}")

    cqa = load_dataset("commonsense_qa", split="validation")
    for row in cqa:
        choices = "\n".join(
            f"{lbl}. {txt}"
            for lbl, txt in zip(row["choices"]["label"], row["choices"]["text"])
        )
        prompts.append(f"{row['question']}\n{choices}")

    rng.shuffle(prompts)
    return prompts[:n]


LONGBENCH_DATA_DIR = "/export3/obasit/ClusterMoE/qwen3_coder/traffic_raw/longbench"


def build_longbench(n, max_chars=10000, data_dir=LONGBENCH_DATA_DIR):
    # Long-context QA/summarization prompts (English configs), spread evenly
    # across tasks for variety. Prompt = context + question, matching the
    # standard LongBench single-doc-QA template. LongBench contexts routinely
    # exceed our serving --max-model-len (32768, set in Phase 1) and would
    # reproduce the known gate-input-logger host-RAM-OOM bug (see PROGRESS.md
    # gotcha) -- measured empirically at ~10GB host RSS per 1K prompt tokens
    # logged (a single ~5.5K-token smoke-test request alone produced a 1.3GB
    # disk record and pushed RSS to 115GB/251GB). max_chars=10000 (~2.5K
    # tokens) keeps this in a safe range for restart-batched collection.
    #
    # THUDM/LongBench ships only a loading script + data.zip on the Hub (no
    # parquet mirror), which current `datasets` refuses to execute
    # ("Dataset scripts are no longer supported"). Read the per-task jsonl
    # files directly instead (extracted once from data.zip into data_dir).
    configs = [
        "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa",
        "2wikimqa", "musique", "gov_report", "qmsum",
    ]
    rng = random.Random(SEED)
    per_config = -(-n // len(configs))  # ceil
    prompts = []
    for cfg in configs:
        rows = []
        with open(os.path.join(data_dir, f"{cfg}.jsonl")) as f:
            for line in f:
                rows.append(json.loads(line))
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        for i in idx[:per_config]:
            row = rows[i]
            context = (row.get("context") or "").strip()[:max_chars]
            question = (row.get("input") or "").strip()
            if not context:
                continue
            prompt = f"{context}\n\nQuestion: {question}" if question else context
            prompts.append(prompt)
    rng.shuffle(prompts)
    return prompts[:n]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/export3/obasit/ClusterMoE/qwen3_coder/traffic")
    ap.add_argument("--n-coding", type=int, default=500)
    ap.add_argument("--n-reasoning", type=int, default=500)
    ap.add_argument("--n-longbench", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.n_coding:
        write_jsonl(os.path.join(args.out_dir, "coding_500.jsonl"), build_coding(args.n_coding))
    if args.n_reasoning:
        write_jsonl(os.path.join(args.out_dir, "reasoning_mix_500.jsonl"), build_reasoning(args.n_reasoning))
    if args.n_longbench:
        write_jsonl(os.path.join(args.out_dir, f"longbench_{args.n_longbench}.jsonl"), build_longbench(args.n_longbench))

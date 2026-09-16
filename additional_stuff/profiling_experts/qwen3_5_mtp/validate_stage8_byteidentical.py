#!/usr/bin/env python3
"""Send a small fixed set of prompts to a running vLLM server and save the
full response text for each. Used by validate_stage8.sh to byte-compare a
plain K=0 server against a K=4 + force_zero_accept server before committing
to the full Stage 8 collection -- collect_traces.py itself doesn't capture
response text (only token counts/finish_reason), so it can't be reused here.

    python validate_stage8_byteidentical.py --base-url http://127.0.0.1:9010 --out k0.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import aiohttp

WORKLOAD_DIR = Path("/export3/obasit/ClusterMoE/mtp_pred/workloads/stage5")
WORKLOADS = ("codegen", "sharegpt", "wildchat")


def load_prompts() -> list[str]:
    prompts = []
    for wl in WORKLOADS:
        with (WORKLOAD_DIR / f"{wl}_fresh.jsonl").open() as fp:
            lines = [json.loads(next(fp)) for _ in range(2)]
        prompts += [row["prompt"] for row in lines]
        with (WORKLOAD_DIR / f"{wl}_reissued.jsonl").open() as fp:
            row = json.loads(next(fp))
        prompts.append(row["prompt"])
    return prompts


async def fetch(session: aiohttp.ClientSession, base_url: str, prompt: str, max_tokens: int) -> str:
    payload = {
        "model": "Qwen/Qwen3.5-35B-A3B",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    async with session.post(f"{base_url}/v1/chat/completions", json=payload) as r:
        data = await r.json()
        return data["choices"][0]["message"]["content"]


async def main(args: argparse.Namespace) -> None:
    prompts = load_prompts()
    results = []
    async with aiohttp.ClientSession() as session:
        for i, prompt in enumerate(prompts):
            text = await fetch(session, args.base_url, prompt, args.max_tokens)
            print(f"[{i + 1}/{len(prompts)}] {len(text)} chars <- {prompt[:60]!r}", flush=True)
            results.append({"prompt": prompt, "text": text})
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"wrote {len(results)} responses -> {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:9010")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    asyncio.run(main(ap.parse_args()))

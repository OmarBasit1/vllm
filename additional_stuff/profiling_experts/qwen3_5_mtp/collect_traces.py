"""Async traffic driver for MTP expert-trace collection.

Drives a workload jsonl file (lines: {"prompt", "max_tokens",
"arrival_offset_s"}) against a running vLLM server, in one of three modes:

  bs1      - strictly sequential, one request in flight at a time (clean
             causal signal, PLAN.md's "batch size 1" regime).
  batched  - closed-loop: a fixed-size pool of concurrent workers pulls
             requests as fast as the server can serve them.
  openloop - requests are dispatched at their pre-computed arrival_offset_s
             (relative to campaign start), independent of server load --
             the mooncake workload's "realistic arrival" regime.

Endpoint (--endpoint, default "completions", Stage 3's original behaviour):

  completions - POSTs to /v1/completions with the prompt as raw continuation
                text. No chat template is applied, so the model has no
                learned reason to emit EOS -- generation runs to whatever
                max_tokens each row specifies.
  chat        - POSTs to /v1/chat/completions with the prompt as a single
                user message, so the server applies the chat template and
                the model can terminate naturally on its EOS token
                (<|im_end|>). Stage 5 uses this with max_tokens set to a
                large safety ceiling (not a length target) plus --no-thinking,
                and relies on the recorded finish_reason to confirm requests
                actually stopped at EOS rather than at the ceiling.

--no-thinking (chat endpoint only) sends
chat_template_kwargs: {"enable_thinking": false} -- Qwen3.5's chat template
prefills <think>\n by default, which turns every reply into a multi-thousand-
token reasoning trace unless this is set.

Usage:
  collect_traces.py --workload FILE --mode {bs1,batched,openloop}
                     [--endpoint {completions,chat}] [--no-thinking]
                     [--base-url URL] [--concurrency N] [--limit N]
                     [--summary-path PATH]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import aiohttp


async def send_one(
    session: aiohttp.ClientSession,
    base_url: str,
    row: dict,
    timeout_s: float,
    endpoint: str = "completions",
    no_thinking: bool = False,
) -> dict:
    if endpoint == "chat":
        url = f"{base_url}/v1/chat/completions"
        payload = {
            "model": "Qwen/Qwen3.5-35B-A3B",
            "messages": [{"role": "user", "content": row["prompt"]}],
            "max_tokens": row["max_tokens"],
            "temperature": 0.0,
        }
        if no_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        url = f"{base_url}/v1/completions"
        payload = {
            "model": "Qwen/Qwen3.5-35B-A3B",
            "prompt": row["prompt"],
            "max_tokens": row["max_tokens"],
            "temperature": 0.0,
        }
    t0 = time.monotonic()
    try:
        async with session.post(
            url,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            data = await resp.json()
            elapsed = time.monotonic() - t0
            if resp.status != 200:
                return {"ok": False, "status": resp.status, "elapsed": elapsed, "error": str(data)[:300]}
            usage = data.get("usage", {})
            choices = data.get("choices") or [{}]
            finish_reason = choices[0].get("finish_reason")
            return {
                "ok": True,
                "elapsed": elapsed,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "finish_reason": finish_reason,
            }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "status": None, "elapsed": time.monotonic() - t0, "error": str(e)[:300]}


async def run_bs1(
    rows: list[dict], base_url: str, timeout_s: float, endpoint: str = "completions", no_thinking: bool = False
) -> list[dict]:
    results = []
    async with aiohttp.ClientSession() as session:
        for i, row in enumerate(rows):
            r = await send_one(session, base_url, row, timeout_s, endpoint=endpoint, no_thinking=no_thinking)
            results.append(r)
            if (i + 1) % 25 == 0:
                ok = sum(1 for x in results if x["ok"])
                toks = sum(x.get("completion_tokens", 0) for x in results if x["ok"])
                print(f"[bs1] {i + 1}/{len(rows)} done, ok={ok}, completion_tokens={toks}", flush=True)
    return results


async def run_batched(
    rows: list[dict],
    base_url: str,
    concurrency: int,
    timeout_s: float,
    endpoint: str = "completions",
    no_thinking: bool = False,
) -> list[dict]:
    results: list[dict | None] = [None] * len(rows)
    sem = asyncio.Semaphore(concurrency)
    progress = {"done": 0}

    async def worker(i: int, row: dict, session: aiohttp.ClientSession):
        async with sem:
            r = await send_one(session, base_url, row, timeout_s, endpoint=endpoint, no_thinking=no_thinking)
            results[i] = r
            progress["done"] += 1
            if progress["done"] % 25 == 0:
                ok = sum(1 for x in results if x and x["ok"])
                toks = sum(x.get("completion_tokens", 0) for x in results if x and x["ok"])
                print(
                    f"[batched] {progress['done']}/{len(rows)} done, ok={ok}, completion_tokens={toks}",
                    flush=True,
                )

    async with aiohttp.ClientSession() as session:
        await asyncio.gather(*(worker(i, row, session) for i, row in enumerate(rows)))
    return results  # type: ignore[return-value]


async def run_openloop(
    rows: list[dict], base_url: str, timeout_s: float, endpoint: str = "completions", no_thinking: bool = False
) -> list[dict]:
    results: list[dict | None] = [None] * len(rows)
    progress = {"done": 0}
    t_start = time.monotonic()

    async def dispatch(i: int, row: dict, session: aiohttp.ClientSession):
        target = t_start + (row.get("arrival_offset_s") or 0.0)
        delay = target - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        r = await send_one(session, base_url, row, timeout_s, endpoint=endpoint, no_thinking=no_thinking)
        results[i] = r
        progress["done"] += 1
        if progress["done"] % 25 == 0:
            ok = sum(1 for x in results if x and x["ok"])
            toks = sum(x.get("completion_tokens", 0) for x in results if x and x["ok"])
            print(
                f"[openloop] {progress['done']}/{len(rows)} done, ok={ok}, completion_tokens={toks}",
                flush=True,
            )

    async with aiohttp.ClientSession() as session:
        await asyncio.gather(*(dispatch(i, row, session) for i, row in enumerate(rows)))
    return results  # type: ignore[return-value]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--mode", required=True, choices=["bs1", "batched", "openloop"])
    ap.add_argument("--base-url", default="http://127.0.0.1:9010")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N rows (for resuming an interrupted phase without re-sending already-completed requests)")
    ap.add_argument("--timeout-s", type=float, default=300.0)
    ap.add_argument("--summary-path", default="")
    ap.add_argument("--endpoint", default="completions", choices=["completions", "chat"])
    ap.add_argument("--no-thinking", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.workload)]
    if args.skip:
        rows = rows[args.skip :]
    if args.limit:
        rows = rows[: args.limit]

    t0 = time.monotonic()
    if args.mode == "bs1":
        results = asyncio.run(run_bs1(rows, args.base_url, args.timeout_s, args.endpoint, args.no_thinking))
    elif args.mode == "batched":
        results = asyncio.run(
            run_batched(rows, args.base_url, args.concurrency, args.timeout_s, args.endpoint, args.no_thinking)
        )
    else:
        results = asyncio.run(run_openloop(rows, args.base_url, args.timeout_s, args.endpoint, args.no_thinking))
    wall = time.monotonic() - t0

    ok_results = [r for r in results if r and r["ok"]]
    fail_results = [r for r in results if not (r and r["ok"])]
    total_completion = sum(r.get("completion_tokens", 0) for r in ok_results)
    total_prompt = sum(r.get("prompt_tokens", 0) for r in ok_results)

    finish_reason_counts: dict[str, int] = {}
    for r in ok_results:
        fr = r.get("finish_reason") or "unknown"
        finish_reason_counts[fr] = finish_reason_counts.get(fr, 0) + 1
    n_stop = finish_reason_counts.get("stop", 0)

    summary = {
        "workload": args.workload,
        "mode": args.mode,
        "endpoint": args.endpoint,
        "no_thinking": args.no_thinking,
        "concurrency": args.concurrency if args.mode == "batched" else None,
        "n_requests": len(rows),
        "n_ok": len(ok_results),
        "n_fail": len(fail_results),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "wall_time_s": wall,
        "tokens_per_s": total_completion / wall if wall > 0 else 0,
        "finish_reason_counts": finish_reason_counts,
        "frac_finished_stop": (n_stop / len(ok_results)) if ok_results else 0.0,
        "sample_errors": [r["error"] for r in fail_results[:5]],
    }
    print(json.dumps(summary, indent=2))
    if args.summary_path:
        with open(args.summary_path, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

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

Request ids: a row with a "uid" field is sent with header
`X-Request-Id: <uid>`, so the trace's request id is `chatcmpl-<uid>-<8 hex>`
(chat) / `cmpl-<uid>-<8 hex>` (completions); see stage9/tracefmt.py's
uid_from_req_id. Rows without a uid send no header (the server picks a random
id, as Stage 3-10 did; rows then map to traces only by send order).

--results-path FILE appends one JSON line per finished request (uid, request
id sent, response id, usage, finish_reason). --resume skips rows whose uid
already has an ok line there; the summary then covers every selected row's
latest result, not just this run's.

Usage:
  collect_traces.py --workload FILE --mode {bs1,batched,openloop}
                     [--endpoint {completions,chat}] [--no-thinking]
                     [--base-url URL] [--concurrency N] [--limit N]
                     [--summary-path PATH] [--results-path FILE [--resume]]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Callable

import aiohttp

MODEL = "Qwen/Qwen3.5-35B-A3B"


async def send_one(
    session: aiohttp.ClientSession,
    base_url: str,
    row: dict,
    timeout_s: float,
    endpoint: str = "completions",
    no_thinking: bool = False,
) -> dict:
    res = await _send_one(session, base_url, row, timeout_s, endpoint, no_thinking)
    if row.get("uid") is not None:
        res["uid"] = res["request_id"] = row["uid"]
    return res


async def _send_one(
    session: aiohttp.ClientSession,
    base_url: str,
    row: dict,
    timeout_s: float,
    endpoint: str,
    no_thinking: bool,
) -> dict:
    headers = {"X-Request-Id": row["uid"]} if row.get("uid") is not None else None
    if endpoint == "chat":
        url = f"{base_url}/v1/chat/completions"
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": row["prompt"]}],
            "max_tokens": row["max_tokens"],
            "temperature": 0.0,
        }
        if no_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        url = f"{base_url}/v1/completions"
        payload = {
            "model": MODEL,
            "prompt": row["prompt"],
            "max_tokens": row["max_tokens"],
            "temperature": 0.0,
        }
    t0 = time.monotonic()
    try:
        async with session.post(
            url,
            json=payload,
            headers=headers,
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
                "response_id": data.get("id"),
                "elapsed": elapsed,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "finish_reason": finish_reason,
            }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "status": None, "elapsed": time.monotonic() - t0, "error": str(e)[:300]}




Sink = Callable[[dict], None]


def _noop(_: dict) -> None:
    return None


async def run_bs1(
    rows: list[dict], base_url: str, timeout_s: float, endpoint: str = "completions", no_thinking: bool = False,
    sink: Sink = _noop,
) -> list[dict]:
    results = []
    async with aiohttp.ClientSession() as session:
        for i, row in enumerate(rows):
            r = await send_one(session, base_url, row, timeout_s, endpoint=endpoint, no_thinking=no_thinking)
            sink(r)
            results.append(r)
            if not r["ok"]:
                print(f"[bs1] FAIL {row.get('uid', i)}: {r.get('status')} {r.get('error')}", flush=True)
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
    sink: Sink = _noop,
) -> list[dict]:
    results: list[dict | None] = [None] * len(rows)
    sem = asyncio.Semaphore(concurrency)
    progress = {"done": 0}

    async def worker(i: int, row: dict, session: aiohttp.ClientSession):
        async with sem:
            r = await send_one(session, base_url, row, timeout_s, endpoint=endpoint, no_thinking=no_thinking)
            sink(r)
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
    rows: list[dict], base_url: str, timeout_s: float, endpoint: str = "completions", no_thinking: bool = False,
    sink: Sink = _noop,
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
        sink(r)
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


def load_results(path: Path) -> dict[str, dict]:
    """uid -> latest result line (an ok line is never replaced by a failure)."""
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for line in path.read_text().split("\n"):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # torn last line of an interrupted run
        uid = r.get("uid")
        if uid is None:
            continue
        if r.get("ok") or not out.get(uid, {}).get("ok"):
            out[uid] = r
    return out


def main() -> None:
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--mode", required=True, choices=["bs1", "batched", "openloop"])
    ap.add_argument("--base-url", default="http://127.0.0.1:9010")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N rows (for resuming an interrupted phase without re-sending already-completed requests)")
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    ap.add_argument("--flush-tag", default="",
                    help="after the run, send a 1-token request '<tag>-flush' (not a result row): "
                         "the engine writes the last request's trace only at the next step")
    ap.add_argument("--summary-path", default="")
    ap.add_argument("--results-path", default="", help="append one JSON line per finished request")
    ap.add_argument("--resume", action="store_true",
                    help="skip rows whose uid already has an ok line in --results-path")
    ap.add_argument("--endpoint", default="completions", choices=["completions", "chat"])
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    MODEL = args.model

    rows = [json.loads(line) for line in open(args.workload) if line.strip()]
    if args.skip:
        rows = rows[args.skip :]
    if args.limit:
        rows = rows[: args.limit]
    selected = rows

    results_path = Path(args.results_path) if args.results_path else None
    if args.resume and results_path is None:
        ap.error("--resume needs --results-path")
    if args.resume and any(r.get("uid") is None for r in rows):
        ap.error("--resume needs a uid on every workload row")
    uids = [r.get("uid") for r in rows if r.get("uid") is not None]
    if len(set(uids)) != len(uids):
        ap.error("workload uids are not unique")
    if args.resume:
        prior = load_results(results_path)
        rows = [r for r in rows if not prior.get(r["uid"], {}).get("ok")]
        print(f"[collect] {len(selected)} selected, {len(selected) - len(rows)} already ok, "
              f"{len(rows)} to send", flush=True)

    sink: Sink = _noop
    fp = None
    if results_path is not None:
        results_path.parent.mkdir(parents=True, exist_ok=True)
        fp = results_path.open("a")

        def sink(r: dict) -> None:  # noqa: F811
            fp.write(json.dumps(r) + "\n")
            fp.flush()

    t0 = time.monotonic()
    try:
        if args.mode == "bs1":
            results = asyncio.run(run_bs1(rows, args.base_url, args.timeout_s, args.endpoint, args.no_thinking,
                                          sink=sink))
        elif args.mode == "batched":
            results = asyncio.run(
                run_batched(rows, args.base_url, args.concurrency, args.timeout_s, args.endpoint,
                            args.no_thinking, sink=sink)
            )
        else:
            results = asyncio.run(run_openloop(rows, args.base_url, args.timeout_s, args.endpoint,
                                               args.no_thinking, sink=sink))
    finally:
        if fp is not None:
            fp.close()
    wall = time.monotonic() - t0
    if args.flush_tag:
        async def _flush() -> dict:
            async with aiohttp.ClientSession() as session:
                return await _send_one(session, args.base_url,
                                       {"uid": f"{args.flush_tag}-flush", "prompt": "Hi", "max_tokens": 1},
                                       120.0, args.endpoint, args.no_thinking)
        try:
            fr = asyncio.run(_flush())
            print(f"[collect] flush request ok={fr.get('ok')}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[collect] flush request failed: {e!r}", flush=True)
    n_sent = len(rows)

    if results_path is not None and len(uids) == len(selected):
        # every selected row's latest result, across resumed runs
        latest = load_results(results_path)
        results = [latest.get(r["uid"], {"ok": False, "uid": r["uid"], "error": "never sent"})
                   for r in selected]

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
        "n_requests": len(selected),
        "n_sent_this_run": n_sent,
        "n_ok": len(ok_results),
        "n_fail": len(fail_results),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "wall_time_s": wall,
        "tokens_per_s": total_completion / wall if wall > 0 else 0,
        "finish_reason_counts": finish_reason_counts,
        "frac_finished_stop": (n_stop / len(ok_results)) if ok_results else 0.0,
        "sample_errors": [r.get("error") for r in fail_results[:5]],
        "failed_uids": [r.get("uid") for r in fail_results if r and r.get("uid")][:50],
    }
    print(json.dumps(summary, indent=2))
    if args.summary_path:
        with open(args.summary_path, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

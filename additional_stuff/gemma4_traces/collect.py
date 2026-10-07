"""Sequential (bs=1) chat-request driver for Gemma-4 trace collection.

Sends each workload row as one user message to a running vLLM server, one
request at a time, greedy (temperature 0), thinking off, max_tokens as a
runaway guard. Every request carries `X-Request-Id: <tag>-<row>`, so the
trace's request id names its workload row.

Resumable: one JSON line per finished request goes to `<out>.results.jsonl`;
a rerun skips rows already there. A summary JSON is rewritten at the end.

    python collect.py --workload W.jsonl --tag codegen --out DIR/codegen \
        [--start 0] [--limit N] [--port 8000]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import requests

MODEL = "google/gemma-4-26B-A4B-it"


def send(base: str, row: dict, rid: str, max_tokens: int, timeout: float) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": row["prompt"]}],
        "max_tokens": int(row.get("max_tokens") or max_tokens),
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.time()
    r = requests.post(f"{base}/v1/chat/completions", json=payload,
                      headers={"X-Request-Id": rid}, timeout=timeout)
    dt = time.time() - t0
    if r.status_code != 200:
        return {"ok": False, "status": r.status_code, "error": r.text[:500], "latency_s": dt}
    j = r.json()
    ch = j["choices"][0]
    return {
        "ok": True,
        "response_id": j.get("id"),
        "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": j["usage"]["prompt_tokens"],
        "completion_tokens": j["usage"]["completion_tokens"],
        "latency_s": round(dt, 3),
        "text_head": (ch["message"].get("content") or "")[:200],
    }


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if r.get("ok")]
    ct = [r["completion_tokens"] for r in ok]
    return {
        "n_total": len(results),
        "n_ok": len(ok),
        "n_fail": len(results) - len(ok),
        "frac_finished_stop": round(sum(r["finish_reason"] == "stop" for r in ok) / max(len(ok), 1), 4),
        "total_completion_tokens": sum(ct),
        "completion_tokens_p50": statistics.median(ct) if ct else None,
        "completion_tokens_mean": round(statistics.mean(ct), 1) if ct else None,
        "wall_s_sum": round(sum(r["latency_s"] for r in results), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", type=Path, required=True)
    ap.add_argument("--tag", required=True, help="request-id prefix, e.g. the workload name")
    ap.add_argument("--out", type=Path, required=True, help="output prefix")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=1800.0)
    a = ap.parse_args()

    base = f"http://127.0.0.1:{a.port}"
    rows = [json.loads(line) for line in a.workload.read_text().splitlines() if line.strip()]
    end = len(rows) if a.limit is None else min(len(rows), a.start + a.limit)
    res_path = Path(f"{a.out}.results.jsonl")
    res_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["row"]] = r
    todo = [i for i in range(a.start, end) if i not in done]
    print(f"[collect] {a.tag}: rows {a.start}..{end - 1}, {len(done)} already done, {len(todo)} to send",
          flush=True)

    t_start = time.time()
    with res_path.open("a") as fp:
        for n, i in enumerate(todo, 1):
            rid = f"{a.tag}-{i}"
            try:
                out = send(base, rows[i], rid, a.max_tokens, a.timeout)
            except requests.RequestException as e:
                out = {"ok": False, "error": repr(e)[:500], "latency_s": 0.0}
            out.update({"row": i, "request_id": rid, "source": rows[i].get("source"),
                        "source_index": rows[i].get("source_index")})
            fp.write(json.dumps(out) + "\n")
            fp.flush()
            done[i] = out
            if not out["ok"]:
                print(f"[collect] FAIL row {i}: {out.get('status')} {out.get('error')}", flush=True)
            if n % 25 == 0 or n == len(todo):
                el = time.time() - t_start
                print(f"[collect] {n}/{len(todo)} sent, {el:.0f}s, {el / n:.1f}s/req", flush=True)

    # The trace flushes a request's iterations when the next request starts;
    # a 1-token request makes the last real request reach disk before shutdown.
    # Its own (prefill-only) iterations carry the id "<tag>-flush".
    try:
        send(base, {"prompt": "Hi", "max_tokens": 1}, f"{a.tag}-flush", 1, 120.0)
    except requests.RequestException as e:
        print(f"[collect] flush request failed: {e!r}", flush=True)

    results = [done[i] for i in sorted(done) if a.start <= i < end]
    summary = {"workload": str(a.workload), "tag": a.tag, "start": a.start, "end": end,
               **summarize(results)}
    Path(f"{a.out}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    sys.exit(1 if summary["n_fail"] else 0)


if __name__ == "__main__":
    main()

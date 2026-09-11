"""Minimal single-request smoke client for the Qwen3.5-35B-A3B MTP server.

Sends one greedy completion request and prints the request id, output text,
and output token ids -- the pieces needed to cross-check against a trace
collected with --enable-mtp-expert-trace (see mtp_trace_reader.py).
"""

from __future__ import annotations

import argparse
import json

import requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9010)
    parser.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B")
    parser.add_argument(
        "--prompt",
        default="Explain in one paragraph why mixture-of-experts models "
        "route different tokens to different experts.",
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/v1/completions"
    payload = {
        "model": args.model,
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
    }
    resp = requests.post(url, json=payload, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    print(json.dumps(data, indent=2)[:4000])


if __name__ == "__main__":
    main()

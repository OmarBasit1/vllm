#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 7A: one line per cell (verified drafts vs the
autoregressive reference of the same batch size).

Tokens per request-step = (output tokens - requests) / sum over decode steps
of the batch size (the first token comes from prefill). Misses per output
token uses decode-bucket misses. Text: equal count vs the reference and the
median length of the common prefix (characters, needs --save-text cells).

    python p7_summary.py REF_CELL CELL [CELL ...]
"""

from __future__ import annotations

import json
import statistics as st
import sys


def load(path: str) -> dict:
    return json.load(open(f"{path}/cell.json"))


def common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def line(path: str, ref: dict) -> str:
    c = load(path)
    k = c["counters"]
    dec = k["bucket"]["decode"]
    req_steps = sum(int(b) * n for b, n in k["decode_batch_hist"].items())
    out = sum(r["output_tokens"] for r in c["requests"])
    toks = (out - len(c["requests"])) / max(req_steps, 1)
    tpot = st.mean(r["tpot_s"] for r in c["requests"] if r["tpot_s"]) * 1e3
    hit = dec["hits"] / (dec["hits"] + dec["misses"])
    rt = {r["id"]: r for r in ref["requests"]}
    eq = sum(rt[r["id"]]["text_sha1"] == r["text_sha1"] for r in c["requests"] if r["id"] in rt)
    pref = [common_prefix(rt[r["id"]]["text"], r["text"]) / max(len(rt[r["id"]]["text"]), 1)
            for r in c["requests"] if r["id"] in rt and "text" in r and "text" in rt[r["id"]]]
    pref_s = f" prefix_med {st.median(pref):.2f}" if pref else ""
    return (f"{path.rstrip('/').split('/')[-1]:14s} K={c.get('k_draft') if c['arm'].startswith('V') else 0} "
            f"tpot {tpot:7.2f} hit {hit:.4f} tok/req-step {toks:.2f} "
            f"miss/token {dec['misses'] / max(out - len(c['requests']), 1):6.1f} "
            f"text_eq {eq}/{len(c['requests'])}{pref_s} errors {sum('error' in r for r in c['requests'])}")


def main() -> None:
    ref = load(sys.argv[1])
    for p in sys.argv[1:]:
        print(line(p, ref))


if __name__ == "__main__":
    main()

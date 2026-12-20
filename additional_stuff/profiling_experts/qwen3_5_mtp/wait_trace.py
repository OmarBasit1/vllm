#!/usr/bin/env python3
"""Wait until the trace index lists every request the client finished.

The engine hands a finished request's iterations to a background writer at the
next scheduler step (the collector's 1-token flush request provides it), and
writes the index line only after the chunk file is on disk. Stopping the server
before that loses the chunk (vLLM force-kills the engine soon after SIGTERM).

    wait_trace.py --trace-dir <dir> --results <bench>.results.jsonl [--timeout 600]

Exit 0 when every ok uid of the results file is in an index_*.jsonl line, 1 on
timeout (missing uids printed).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

_ENGINE_ID = re.compile(r"^(?:chatcmpl-|cmpl-)?(.+?)(?:-[0-9a-f]{8})?$")


def read_jsonl(path: Path) -> list[dict]:
    """JSON Lines split on newlines only (str.splitlines also splits on
    U+2028, U+0085 and form feeds, which occur inside JSON strings)."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().split("\n"):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line still being written
    return out


def traced_uids(trace_dir: Path) -> set[str]:
    uids = set()
    for idx in trace_dir.glob("index_*.jsonl"):
        for rec in read_jsonl(idx):
            for rid in rec.get("request_ids", []):
                m = _ENGINE_ID.match(rid)
                if m:
                    uids.add(m.group(1))
    return uids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace-dir", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args()
    want = {r["uid"] for r in read_jsonl(a.results) if r.get("ok") and "uid" in r}
    t0 = time.time()
    while True:
        missing = want - traced_uids(a.trace_dir)
        if not missing:
            print(f"[wait_trace] all {len(want)} finished requests in the index "
                  f"({time.time() - t0:.0f} s)", flush=True)
            return 0
        if time.time() - t0 > a.timeout:
            print(f"[wait_trace] TIMEOUT after {a.timeout:.0f} s: {len(missing)} of "
                  f"{len(want)} not in the index: {sorted(missing)[:20]}", flush=True)
            return 1
        time.sleep(2.0)


if __name__ == "__main__":
    sys.exit(main())

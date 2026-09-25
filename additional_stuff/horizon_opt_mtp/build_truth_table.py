#!/usr/bin/env python3
"""agents_horizon_opt_MTP PLAN D9: the A4 truth table from a truth-capture run.

The capture is a T run with the forecast runtime on and `lru` deciding
(A2f, draft-only, bs=1): its routing trace holds one `fc_route` record per
decode request per iteration -- the processed token's absolute position,
token id and real top-8 routing (40, 8). Records are keyed by the client
tag inside the engine request id (`hopt-<i>`, `hoptw-<i>`), so an A4 run
with the same manifest, order and request count finds them
(`VLLM_MTP_TRUTH_TABLE`).

Output `.npz`: `tags`, `start` (first decode position), `count`, `offset`
(into the flat arrays), `tok` (int64), `top8` (uint8, (N, 40, 8)).

    python build_truth_table.py TRACE.jsonl --out truth.npz
"""

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vllm.model_executor.offloader.mtp_forecast import request_tag  # noqa: E402


def collect(records: Iterable[dict]) -> dict[str, dict[int, tuple[int, list]]]:
    by_tag: dict[str, dict[int, tuple[int, list]]] = {}
    for r in records:
        if r.get("type") != "fc_route" or r.get("pos", -1) < 0:
            continue
        tag = request_tag(r["req"])
        if tag is None:
            continue
        rows = by_tag.setdefault(tag, {})
        if r["pos"] in rows and rows[r["pos"]][0] != r["tok"]:
            raise SystemExit(f"{tag} pos {r['pos']}: two different tokens (tag reused in one trace?)")
        rows[r["pos"]] = (r["tok"], r["top8"])
    return by_tag


def build(by_tag: dict[str, dict[int, tuple[int, list]]]) -> dict[str, np.ndarray]:
    tags, start, count, offset, toks, tops = [], [], [], [], [], []
    off = 0
    for tag in sorted(by_tag):
        rows = by_tag[tag]
        ps = sorted(rows)
        if ps != list(range(ps[0], ps[0] + len(ps))):
            raise SystemExit(f"{tag}: decode positions are not contiguous ({ps[0]}..{ps[-1]}, {len(ps)})")
        tags.append(tag)
        start.append(ps[0])
        count.append(len(ps))
        offset.append(off)
        off += len(ps)
        toks += [rows[p][0] for p in ps]
        tops += [rows[p][1] for p in ps]
    return {
        "tags": np.array(tags), "start": np.array(start, np.int64), "count": np.array(count, np.int64),
        "offset": np.array(offset, np.int64), "tok": np.array(toks, np.int64),
        "top8": np.array(tops, np.uint8).reshape(-1, 40, 8),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    def records():
        with open(a.trace) as f:
            for line in f:
                if '"fc_route"' in line:
                    yield json.loads(line)

    table = build(collect(records()))
    np.savez_compressed(a.out, **table)
    print(f"{len(table['tags'])} requests, {len(table['tok'])} decode positions -> {a.out}")


if __name__ == "__main__":
    main()

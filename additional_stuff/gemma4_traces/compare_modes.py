"""Compare target routing between two trace dirs of the same requests (e.g. an
eager-mode and a CUDA-graph-mode run), keyed by (workload row, position).

Only real tokens are compared (prefill rows and accepted chunk rows), and only
positions before a request's first token difference between the two runs, so
both runs saw identical context. Prompt (prefill) rows are reported separately.

    python -m gemma4_traces.compare_modes A_DIR B_DIR
"""
from __future__ import annotations

import sys

import numpy as np

from .tracefmt import ROLE_PREFILL, chunk_jobs, decode_chunk, row_from_uid, uid_from_req_id, unpack


def _row_of(rid: str) -> int:
    # "chatcmpl-<tag>-<row>-<suffix>" or "chatcmpl-<benchmark>-<5-digit row>-<suffix>"
    return int(row_from_uid(uid_from_req_id(rid)))


def load(trace_dir: str) -> dict[tuple[int, int], tuple[int, np.ndarray, bool]]:
    out = {}
    for _, c in chunk_jobs(trace_dir):
        for it in decode_chunk(trace_dir, c)["iterations"]:
            rid = it["req_ids"][0]
            if "-flush" in rid or "-warm" in rid:
                continue
            row = _row_of(rid)
            topk = unpack(it["target"]["topk_ids"])
            toks = unpack(it["token_ids"])
            pos = unpack(it["token_positions"])
            roles = unpack(it["token_role"])
            acc = int(unpack(it["req_num_accepted"])[0])
            prefill = bool((roles == ROLE_PREFILL).all())
            real = len(toks) if prefill else 1 + acc
            for j in range(real):
                out[(row, int(pos[j]))] = (int(toks[j]), topk[j], prefill)
    return out


def _report(name, a, b, keys) -> None:
    if not keys:
        print(f"{name}: no positions"); return
    sa = np.stack([np.sort(a[k][1], -1) for k in keys])
    sb = np.stack([np.sort(b[k][1], -1) for k in keys])
    eq = (sa == sb).all(-1)                                   # [N, L]
    ov = np.array([[len(set(x) & set(y)) for x, y in zip(ra, rb)]
                   for ra, rb in zip(sa, sb)])                # [N, L]
    print(f"{name}: {len(keys)} tokens; top-8 set identical in {eq.mean():.4f} of "
          f"(token, layer) cells; all 30 layers identical for {eq.all(-1).mean():.4f} "
          f"of tokens; mean overlap {ov.mean():.3f}/8; cells overlap<=6 {(ov <= 6).mean():.4f}")


def main() -> None:
    a, b = load(sys.argv[1]), load(sys.argv[2])
    rows = sorted({k[0] for k in a} & {k[0] for k in b})
    keep = []
    for row in rows:
        pos = sorted(p for (r, p) in a if r == row and (r, p) in b)
        for p in pos:
            if a[(row, p)][0] != b[(row, p)][0]:
                break
            keep.append((row, p))
    print(f"rows compared: {rows}")
    _report("prompt rows", a, b, [k for k in keep if a[k][2]])
    _report("generated, before divergence", a, b, [k for k in keep if not a[k][2]])


if __name__ == "__main__":
    main()

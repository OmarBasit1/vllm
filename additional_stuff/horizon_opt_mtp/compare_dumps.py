#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 5e: bit-for-bit comparison of two forecast
dumps (`VLLM_MTP_FORECAST_DUMP`) of the same deterministic workload, e.g.
S1 staged capture off vs on. Every tensor (raw captures, drafter hiddens,
draft ids, predictor inputs, live logits and mask bits) and every plain
field must be equal, iteration by iteration.

    python compare_dumps.py OFF/dump ON/dump [--out cmp.json]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch


_REQ = re.compile(r"^(chatcmpl-.+)-[0-9a-f]{8}$")


def load(prefix: str) -> list[dict]:
    parts = sorted(Path(prefix).parent.glob(Path(prefix).name + ".part*.pt"))
    recs: list[dict] = []
    for p in parts:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        recs.extend(obj if isinstance(obj, list) else obj.get("records", []))
    return recs


def diff(a, b, path: str, out: list[str]) -> None:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            out.append(f"{path}: type"); return
        if a.shape != b.shape or a.dtype != b.dtype:
            out.append(f"{path}: shape/dtype {tuple(a.shape)}/{a.dtype} vs {tuple(b.shape)}/{b.dtype}"); return
        if not torch.equal(a, b):
            out.append(f"{path}: values ({int((a != b).sum())} differ)")
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: missing")
            else:
                diff(a[k], b[k], f"{path}.{k}", out)
        return
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: len {len(a)} vs {len(b)}"); return
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
        return
    if isinstance(a, str) and isinstance(b, str):  # engine request ids carry a random suffix
        a, b = _REQ.sub(r"\1", a), _REQ.sub(r"\1", b)
    if a != b:
        out.append(f"{path}: {a!r} vs {b!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ra, rb = load(a.a), load(a.b)
    n = min(len(ra), len(rb))
    problems: list[str] = []
    for i in range(n):
        diff(ra[i], rb[i], f"it{ra[i].get('it', i)}", problems)
    res = {"iterations": [len(ra), len(rb)], "compared": n, "mismatches": len(problems),
           "first": problems[:20], "exact": not problems and len(ra) == len(rb)}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

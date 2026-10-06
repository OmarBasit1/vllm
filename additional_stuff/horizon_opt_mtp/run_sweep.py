#!/usr/bin/env python3
"""agents_horizon_opt_MTP PLAN D10: block-randomised sweep of live cells.

A plan file lists the cells of one comparison (each a set of `run_cell.py`
arguments) and the number of repeat blocks. Every block runs every cell
once, in an order drawn from `random.Random(seed + block)`; blocks run in
sequence, cells strictly one at a time (each `run_cell.py` starts and stops
its own server). The drawn orders and the seed are written to
`<out>/sweep.json` before anything runs, so an interrupted sweep resumes in
the same order (`run_cell.py` skips cells whose `cell.json` exists).

Plan file (JSON):

    {"seed": 0, "blocks": 3, "common": {"batch": 1, "n-requests": 100},
     "cells": [{"name": "A1-lru", "arm": "A1-lru"},
               {"name": "A3-h7-m8", "arm": "A3", "h-use": 7, "top-m": 8, "run-type": "T",
                "blocks": 1}]}

A cell's optional "blocks" caps how many blocks include it (e.g. the one T
run per cell). Keys are `run_cell.py` long options without the dashes.

    python run_sweep.py plan.json --out /export3/.../sweeps/<name> [--dry-run]
"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = "/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python"


def cell_args(cell: dict, common: dict, block: int, out: Path) -> list[str]:
    args = {**common, **{k: v for k, v in cell.items() if k not in ("name", "blocks")}}
    args["repeat"] = block
    argv = [PY, str(HERE / "run_cell.py"), "--out", str(out / f"b{block}" / cell["name"])]
    for k, v in args.items():
        if v is True:  # store_true flags (e.g. save-text)
            argv.append(f"--{k}")
        elif v is not False:
            argv.append(f"--{k}={v}")  # "=" form: values may start with "--"
    return argv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    out = Path(a.out)
    names = [c["name"] for c in plan["cells"]]
    if len(set(names)) != len(names):
        raise SystemExit("cell names must be unique")
    seed, n_blocks = int(plan.get("seed", 0)), int(plan["blocks"])
    order = []
    for b in range(n_blocks):
        cells = [c for c in plan["cells"] if b < int(c.get("blocks", n_blocks))]
        random.Random(seed + b).shuffle(cells)
        order.append([c["name"] for c in cells])
    by_name = {c["name"]: c for c in plan["cells"]}
    common = plan.get("common", {})
    runs = [(b, by_name[n]) for b, names_b in enumerate(order) for n in names_b]
    if a.dry_run:
        for b, c in runs:
            print(" ".join(cell_args(c, common, b, out)))
        return
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "sweep.json"
    if meta.exists():
        prev = json.loads(meta.read_text())
        if prev["order"] != order or prev["plan"] != plan:
            raise SystemExit(f"{meta} was written for a different plan/order; use a new --out")
    else:
        meta.write_text(json.dumps({"plan": plan, "seed": seed, "order": order,
                                    "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    for i, (b, c) in enumerate(runs):
        argv = cell_args(c, common, b, out)
        print(f"[sweep] {i + 1}/{len(runs)} block {b} {c['name']}", flush=True)
        rc = subprocess.call(argv)
        if rc != 0:
            raise SystemExit(f"[sweep] cell {c['name']} block {b} failed rc={rc}; rerun to resume")
    print(f"[sweep] done: {len(runs)} cells -> {out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""ROUND 8 readout: the 20% capacity point (cap1229).

Parses every cell's `replay.log` under the cap20 sweep root and prints the
comparison the round was run to answer -- best `LearnedGapEviction` vs the
`lfu/lfu` baseline -- alongside the study's standard gap-closed metric against
this capacity's OWN anchors.

A cell without a `DONE` sentinel is reported as MISSING, not silently skipped
(the round-7 `budget-safety 0` incident: a failed run logged rc=0 over an empty
output dir, so the artifact is what gets checked, never the exit code).

Usage: cap20_report.py [SWEEP_ROOT]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path(
    "/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/cap20_sweep/cap20_b4"
)

_OVERALL = re.compile(r"^replay hit_rate=([0-9.]+)", re.M)
_BTYPE = re.compile(r"^  replay (\w+) hit_rate=([0-9.]+)", re.M)


def read_cell(d: Path) -> dict | None:
    log = d / "replay.log"
    if not log.is_file():
        return None
    text = log.read_text()
    m = _OVERALL.search(text)
    if not m:
        return None
    out = {"name": d.name, "overall": float(m.group(1)), "done": (d / "DONE").is_file()}
    for btype, hr in _BTYPE.findall(text):
        out[btype] = float(hr)
    return out


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    cells = {}
    missing = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        c = read_cell(d)
        if c is None or not c["done"]:
            missing.append(d.name)
        if c is not None:
            cells[d.name] = c

    if missing:
        print(f"!! MISSING/INCOMPLETE cells: {', '.join(missing)}\n")

    lru = cells.get("lru_lfu", {}).get("decode_only")
    lfu = cells.get("lfu_lfu", {}).get("decode_only")
    opt = cells.get("opt_lfu", {}).get("decode_only")

    def gap_closed(hr: float) -> str:
        if lru is None or opt is None or opt <= lru:
            return "n/a"
        return f"{100 * (hr - lru) / (opt - lru):.1f}%"

    print(f"cap1229 (20% of 6144), decode_only -- {len(cells)} cells\n")
    header = f"{'config':<22} {'decode_only':>11} {'vs lfu':>9} {'vs lru':>9} {'gap closed':>11} {'overall':>9}"
    print(header)
    print("-" * len(header))
    rows = sorted(cells.values(), key=lambda c: -c.get("decode_only", 0.0))
    for c in rows:
        hr = c.get("decode_only")
        if hr is None:
            continue
        vs_lfu = f"{100 * (hr - lfu):+.2f}pp" if lfu is not None else "n/a"
        vs_lru = f"{100 * (hr - lru):+.2f}pp" if lru is not None else "n/a"
        print(
            f"{c['name']:<22} {hr:>11.4f} {vs_lfu:>9} {vs_lru:>9} "
            f"{gap_closed(hr):>11} {c['overall']:>9.4f}"
        )

    lgp = [c for c in rows if c["name"].startswith("lgp_") and "decode_only" in c]
    if lgp and lfu is not None:
        best = lgp[0]
        print(
            f"\nBEST LEARNED-GAP CELL: {best['name']} = {best['decode_only']:.4f} "
            f"({100 * (best['decode_only'] - lfu):+.2f}pp vs lfu/lfu, "
            f"gap closed {gap_closed(best['decode_only'])})"
        )
        by_tie = {}
        for c in lgp:
            tie = c["name"].rsplit("_", 1)[1]
            by_tie.setdefault(tie, []).append(c["decode_only"])
        for tie, vals in sorted(by_tie.items()):
            print(f"  tiebreak={tie}: best {max(vals):.4f}, mean {sum(vals) / len(vals):.4f}")


if __name__ == "__main__":
    main()

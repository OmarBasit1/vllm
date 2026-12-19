#!/usr/bin/env python3
"""MoE-Infinity PLAN Phase 4 report over `phase4_grid.sh` cells.

Per (batch, arm): mean TTFT / TPOT / E2E (`report.cell_summary`), decode hit
rate, expert bytes copied host->GPU (demand + prefetch), prefetch usefulness
(used before eviction / issued) and coverage (used / (used + decode demand
misses)), plus the paired per-request TPOT difference vs each other arm
(`report.paired_bootstrap`, 95% CI).

    python phase4_report.py /export3/obasit/ClusterMoE/moe_infinity/phase4 [--out x.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "horizon_opt_mtp"))

from report import cell_summary, paired_bootstrap, per_request  # noqa: E402
from run_cell import rederive  # noqa: E402

# Qwen3.5-35B-A3B: w13 [2 x 512, 2048] + w2 [2048, 512], bf16
EXPERT_BYTES = 3 * 512 * 2048 * 2


def prefetch(c: dict) -> tuple[int, int]:
    k = c["counters"]
    if "moe_infinity" in k:
        m = k["moe_infinity"]
        return int(m.get("pf_issued", 0)), int(m.get("pf_used", 0))
    fc = k.get("fc_prefetch") or {}
    return int(fc.get("issued", 0)), int(fc.get("used", 0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    cells = {}
    for p in sorted(a.root.glob("*/cell.json")):
        c = json.loads(p.read_text())
        c["counters"] = rederive(c["counters"])
        cells[(c["batch"], c["arm"])] = c
    rows = []
    for (b, arm), c in sorted(cells.items()):
        s = cell_summary(c)
        k = c["counters"]
        dec = k["bucket"]["decode"]
        issued, used = prefetch(c)
        toks = sum(r["output_tokens"] for r in c["requests"] if "error" not in r)
        row = {"batch": b, "arm": arm, **{x: s[x] for x in
               ("tpot_ms", "ttft_ms", "e2e_s", "decode_hit_rate", "errors")},
               "output_tokens": toks,
               "copied_gb": (k["cold_streamed"] + issued) * EXPERT_BYTES / 1e9,
               "copied_mb_per_token": (k["cold_streamed"] + issued) * EXPERT_BYTES / 1e6 / max(toks, 1),
               "decode_demand_misses": dec["misses"], "pf_issued": issued, "pf_used": used,
               "pf_usefulness": used / issued if issued else None,
               "pf_coverage": used / (used + dec["misses"]) if issued else None,
               "paired_tpot_ms": {}}
        for (b2, other), c2 in sorted(cells.items()):
            if b2 == b and other != arm:
                d = paired_bootstrap(per_request([c]), per_request([c2]))
                row["paired_tpot_ms"][f"vs {other}"] = {
                    "mean": 1e3 * d["mean"], "ci95": [1e3 * x for x in d["ci95"]],
                    "rel": d["rel_mean"], "n": d["n"]}
        rows.append(row)
    hdr = f"{'bs':>2} {'arm':8} {'TPOT':>6} {'TTFT':>6} {'E2E':>6} {'hit':>6} {'GB':>6} {'MB/tok':>6} {'pf use':>6} {'pf cov':>6}"
    print(hdr)
    for r in rows:
        f = lambda v: f"{v:6.3f}" if v is not None else f"{'-':>6}"  # noqa: E731
        print(f"{r['batch']:>2} {r['arm']:8} {r['tpot_ms']:6.1f} {r['ttft_ms']:6.0f} {r['e2e_s']:6.2f} "
              f"{r['decode_hit_rate']:6.3f} {r['copied_gb']:6.0f} {r['copied_mb_per_token']:6.0f} "
              f"{f(r['pf_usefulness'])} {f(r['pf_coverage'])}")
    print("\npaired per-request TPOT (row arm - other), ms [95% CI], relative:")
    for r in rows:
        for k, d in r["paired_tpot_ms"].items():
            print(f"  bs{r['batch']} {r['arm']:8} {k:11} {d['mean']:+6.2f} [{d['ci95'][0]:+6.2f}, {d['ci95'][1]:+6.2f}] {d['rel']:+.1%} (n={d['n']})")
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

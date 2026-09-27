#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 5d: compare two matched cells (same arm,
manifest, requests; different knobs), e.g. 5d knobs off vs on.

Exactness: per-request text SHA-1 equal; decode hits/misses and forecast
publish/install counters equal (identical eviction decisions). Speed: mean
TPOT/TTFT and the paired per-request TPOT difference (B - A) with a
bootstrap CI (`report.paired_bootstrap`).

    python compare_cells.py cells/A3g_off/cell.json cells/A3g_on/cell.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from report import cell_summary, paired_bootstrap, per_request
from run_cell import rederive

EXACT_FORECAST = ("published", "installed", "dropped", "superseded", "rebuilds",
                  "schedule_violations", "install_lag_hist")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ca, cb = (json.loads(p.read_text()) for p in (a.a, a.b))
    for c in (ca, cb):
        c["counters"] = rederive(c["counters"])
    ra = {r["id"]: r for r in ca["requests"]}
    rb = {r["id"]: r for r in cb["requests"]}
    ids = sorted(set(ra) & set(rb))
    text_equal = sum(ra[i].get("text_sha1") == rb[i].get("text_sha1") for i in ids)
    dec = [c["counters"].get("bucket", {}).get("decode", {}) for c in (ca, cb)]
    fc = [c["counters"].get("forecast") or {} for c in (ca, cb)]
    res = {
        "a": str(a.a), "b": str(a.b), "n_shared": len(ids), "text_equal": text_equal,
        "decode_hits": [d.get("hits") for d in dec], "decode_misses": [d.get("misses") for d in dec],
        "decode_equal": dec[0].get("hits") == dec[1].get("hits") and dec[0].get("misses") == dec[1].get("misses"),
        "forecast_equal": {k: fc[0].get(k) == fc[1].get(k) for k in EXACT_FORECAST if k in fc[0] or k in fc[1]},
        "l0_waits": [f.get("l0_waits") for f in fc], "l0_wait_ms": [f.get("l0_wait_ms") for f in fc],
        "summary": [cell_summary(c) for c in (ca, cb)],
    }
    d = paired_bootstrap(per_request([cb]), per_request([ca]))
    res["paired_tpot_b_minus_a_ms"] = {
        k: (v * 1e3 if k == "mean" else [x * 1e3 for x in v] if k == "ci95" else v) for k, v in d.items()
    }
    for key in ("ttft_s", "e2e_s"):
        x = [rb[i][key] - ra[i][key] for i in ids if ra[i].get(key) is not None and rb[i].get(key) is not None]
        res[f"mean_{key}_b_minus_a"] = float(np.mean(x)) if x else None
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

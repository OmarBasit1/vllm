#!/usr/bin/env python3
"""agents_horizon_opt_MTP PLAN D10 statistics over `run_cell.py` outputs.

Per (arm, cap, batch, run type): mean +/- 95% t-interval over repeats of the
per-cell mean TPOT / TTFT / E2E / decode hit rate. Primary comparison: the
paired per-request TPOT difference of each arm vs a reference arm (default
A1-lru), matched by request id within the same (cap, batch) and averaged
over repeats first, with a percentile bootstrap 95% CI (10k resamples of
requests). A difference "wins" when its whole CI is below zero.

    python report.py cells/ --ref A1-lru --run-type L
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as st

from run_cell import rederive


def t_interval(x) -> tuple[float, float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def paired_bootstrap(a: dict, b: dict, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean of a[r] - b[r] over shared request ids, percentile bootstrap CI."""
    ids = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in ids], float)
    if not len(d):
        return {"n": 0}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": len(d), "mean": float(d.mean()), "ci95": [float(lo), float(hi)],
            "rel_mean": float(d.mean() / np.mean([b[i] for i in ids]))}


def cell_summary(c: dict) -> dict:
    ok = [r for r in c["requests"] if "error" not in r]
    tp = [r["tpot_s"] for r in ok if r.get("tpot_s") is not None]
    dec = c["counters"].get("bucket", {}).get("decode", {})
    h, m = dec.get("hits", 0), dec.get("misses", 0)
    return {
        "tpot_ms": 1e3 * float(np.mean(tp)) if tp else float("nan"),
        "ttft_ms": 1e3 * float(np.mean([r["ttft_s"] for r in ok if r.get("ttft_s") is not None])),
        "e2e_s": float(np.mean([r["e2e_s"] for r in ok])),
        "decode_hit_rate": h / (h + m) if h + m else float("nan"),
        "stop_frac": float(np.mean([r["finish_reason"] == "stop" for r in ok])),
        "errors": len(c["requests"]) - len(ok),
    } | freshness(c["counters"].get("forecast"))


def freshness(fc: dict | None) -> dict:
    """Gate 3f fields from a cell's diffed forecast counters (empty if the
    arm publishes no forecasts)."""
    if not fc or not fc.get("published"):
        return {}
    n = fc.get("forecast_steps") or 0
    return {
        "drop_rate": fc.get("drop_rate"),
        "install_lag_median": fc.get("install_lag_median"),
        "depth0_usable_mean": fc.get("depth0_usable_mean"),
        "stall_frac": fc.get("buffer_stalls", 0) / n if n else None,
        "schedule_violations": fc.get("schedule_violations", 0),
    }


def per_request(cells: list[dict], key: str = "tpot_s") -> dict:
    """request id -> mean over repeats."""
    acc = defaultdict(list)
    for c in cells:
        for r in c["requests"]:
            if r.get(key) is not None:
                acc[r["id"]].append(r[key])
    return {i: float(np.mean(v)) for i, v in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--ref", default="A1-lru")
    ap.add_argument("--run-type", default="L")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cells = [json.loads(p.read_text()) for p in sorted(a.root.rglob("cell.json"))]
    for c in cells:  # cells written before run_cell.rederive() carry diffed means
        c["counters"] = rederive(c["counters"])
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for c in cells:
        if c["run_type"] == a.run_type:
            name = c["arm"] if c["arm"] not in ("A2f", "A3", "A2fg", "A3g") \
                else f"{c['arm']}-H{c['h_use']}-M{c['top_m']}"
            if c.get("label"):
                name += f"[{c['label']}]"
            groups[(c["cap"], c["batch"], name)].append(c)
    rows = []
    for (cap, batch, name), cs in sorted(groups.items()):
        s = [cell_summary(c) for c in cs]
        row = {"cap": cap, "batch": batch, "arm": name, "repeats": len(cs)}
        for k in ("tpot_ms", "ttft_ms", "e2e_s", "decode_hit_rate", "stop_frac"):
            m, h = t_interval([x[k] for x in s])
            row[k] = m
            row[f"{k}_ci95"] = h
        for k in ("drop_rate", "install_lag_median", "depth0_usable_mean", "stall_frac",
                  "schedule_violations"):
            vals = [x[k] for x in s if x.get(k) is not None]
            if vals:
                row[k] = float(np.max(vals)) if k == "install_lag_median" else float(np.mean(vals))
        ref = groups.get((cap, batch, a.ref))
        if ref and name != a.ref:
            row["paired_tpot_vs_ref_ms"] = {
                k: (v * 1e3 if k in ("mean",) else [x * 1e3 for x in v] if k == "ci95" else v)
                for k, v in paired_bootstrap(per_request(cs), per_request(ref)).items()
            }
        rows.append(row)
    txt = json.dumps(rows, indent=2)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""agents_horizon_opt_MTP Phase 6e: automatic decisions for the overnight chain.

  b6 DIR        ABBA cells b6_A1, b6_B1, b6_B2, b6_A2 (A = A1-fast, B = + B6).
                Adopt B6 iff every cell pair is exact (text + decode hits/misses)
                and both adjacent pairs (A1,B1), (A2,B2) have a paired TPOT CI
                entirely below 0 with a mean gain >= 0.5 ms. Writes
                DIR/b6_decision.json and the A1-fast lock (phase6_fast.json,
                read by `run_cell.py --phase6 fast`).
  lock DIR      run_sweep output of plans/lock_b1.json: per block, A1-fast vs
                A1-base paired TPOT and exactness. Writes DIR/lock_summary.json;
                exit 1 if any block is not exact (the chain then stops).
  baselines DIR run_sweep output of the Phase 4 baseline plan: per config,
                TPOT/TTFT/throughput/decode hit rate over repeats (mean, 95% t).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from report import cell_summary, paired_bootstrap, per_request
from run_cell import PHASE6_FAST_LOCK, rederive

BASE_FAST_ENV = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1",
                 "VLLM_EC_MOE_GRAPHS": "1"}


def load(p: Path) -> dict:
    c = json.loads((p / "cell.json").read_text())
    c["counters"] = rederive(c["counters"])
    return c


def pair(a: dict, b: dict) -> dict:
    ra = {r["id"]: r for r in a["requests"]}
    rb = {r["id"]: r for r in b["requests"]}
    ids = sorted(set(ra) & set(rb))
    da, db = (c["counters"]["bucket"]["decode"] for c in (a, b))
    d = paired_bootstrap(per_request([b]), per_request([a]))
    return {"text_equal": sum(ra[i]["text_sha1"] == rb[i]["text_sha1"] for i in ids), "n": len(ids),
            "decode_equal": (da["hits"], da["misses"]) == (db["hits"], db["misses"]),
            "tpot_a_ms": cell_summary(a)["tpot_ms"], "tpot_b_ms": cell_summary(b)["tpot_ms"],
            "paired_ms": d["mean"] * 1e3, "ci95_ms": [x * 1e3 for x in d["ci95"]]}


def exact(p: dict) -> bool:
    return p["text_equal"] == p["n"] and p["decode_equal"]


def cmd_b6(d: Path) -> int:
    A1, B1, B2, A2 = (load(d / n) for n in ("b6_A1", "b6_B1", "b6_B2", "b6_A2"))
    pairs = {"A1_B1": pair(A1, B1), "A2_B2": pair(A2, B2), "A1_A2": pair(A1, A2)}
    gains = [pairs[k] for k in ("A1_B1", "A2_B2")]
    adopt = (all(exact(p) for p in pairs.values())
             and all(p["ci95_ms"][1] < 0 for p in gains)
             and np.mean([p["paired_ms"] for p in gains]) <= -0.5)
    env = dict(BASE_FAST_ENV, **({"VLLM_EC_FOREACH_COPY": "1"} if adopt else {}))
    dec = {"adopt_b6": bool(adopt), "pairs": pairs, "rule": __doc__.split("b6 DIR")[1].split("lock DIR")[0].strip(),
           "a1_fast_env": env}
    (d / "b6_decision.json").write_text(json.dumps(dec, indent=2))
    PHASE6_FAST_LOCK.write_text(json.dumps({"env": env, "source": str(d / "b6_decision.json"),
                                            "components": "B1 B2 B3 B5 B5b" + (" B6" if adopt else "")},
                                           indent=2))
    print(json.dumps(dec, indent=2))
    return 0


def cmd_lock(d: Path) -> int:
    order = json.loads((d / "sweep.json").read_text())["order"]
    blocks, ok = [], True
    for b in range(len(order)):
        p = pair(load(d / f"b{b}" / "A1-base"), load(d / f"b{b}" / "A1-fast"))
        p["block"] = b
        p["exact"] = exact(p)
        ok &= p["exact"]
        blocks.append(p)
    tp = np.array([[p["tpot_a_ms"], p["tpot_b_ms"]] for p in blocks])
    diff = tp[:, 1] - tp[:, 0]
    from scipy import stats  # noqa: PLC0415
    half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
    res = {"all_exact": ok, "blocks": blocks, "tpot_base_ms_mean": float(tp[:, 0].mean()),
           "tpot_fast_ms_mean": float(tp[:, 1].mean()), "block_diff_ms_mean": float(diff.mean()),
           "block_diff_ms_t95": [float(diff.mean() - half), float(diff.mean() + half)],
           "rel": float(diff.mean() / tp[:, 0].mean()),
           "a1_fast": json.loads(PHASE6_FAST_LOCK.read_text()) if PHASE6_FAST_LOCK.exists() else None}
    (d / "lock_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0 if ok else 1


def cmd_baselines(d: Path) -> int:
    from scipy import stats  # noqa: PLC0415
    rows = {}
    for cell in sorted(d.glob("b*/*/cell.json")):
        c = load(cell.parent)
        s = cell_summary(c)
        dec = c["counters"]["bucket"]["decode"]
        toks = sum(r.get("output_tokens") or 0 for r in c["requests"])
        rows.setdefault(cell.parent.name, []).append({
            "block": cell.parent.parent.name, "tpot_ms": s["tpot_ms"], "ttft_ms": s["ttft_ms"],
            "tok_s": toks / c["wall_s"], "decode_hit": dec["hits"] / max(1, dec["hits"] + dec["misses"]),
            "errors": s["errors"], "batch_hist": c["counters"].get("decode_batch_hist"),
            "step_kinds": c["counters"].get("step_kinds")})
    out = {}
    for name, rs in rows.items():
        agg = {"n_repeats": len(rs), "repeats": rs}
        for k in ("tpot_ms", "ttft_ms", "tok_s", "decode_hit"):
            x = np.array([r[k] for r in rs], dtype=float)
            half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
            agg[k] = {"mean": float(x.mean()), "t95_half": float(half)}
        out[name] = agg
    (d / "baseline_summary.json").write_text(json.dumps(out, indent=2))
    print(f"{'config':24s} {'n':>2s} {'TPOT ms':>16s} {'TTFT ms':>14s} {'tok/s':>8s} {'dec hit':>8s}")
    for name, a in sorted(out.items()):
        print(f"{name:24s} {a['n_repeats']:2d} {a['tpot_ms']['mean']:8.2f} ±{a['tpot_ms']['t95_half']:6.2f} "
              f"{a['ttft_ms']['mean']:8.0f} ±{a['ttft_ms']['t95_half']:4.0f} {a['tok_s']['mean']:8.2f} "
              f"{a['decode_hit']['mean']:8.4f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["b6", "lock", "baselines"])
    ap.add_argument("dir", type=Path)
    a = ap.parse_args()
    return {"b6": cmd_b6, "lock": cmd_lock, "baselines": cmd_baselines}[a.cmd](a.dir)


if __name__ == "__main__":
    sys.exit(main())

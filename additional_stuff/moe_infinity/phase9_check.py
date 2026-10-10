#!/usr/bin/env python3
"""MoE-Infinity PLAN Phase 9 checks over `phase9_nebius.sh` cells.

Smoke (default): MI-L-b1 (native, check mode) text == l2n-b1 (LRU + 2 drafts,
native) per request; native path active (server log); check counters: Algorithm 1
self-check failures, native score / candidate / key -> slot differences, all 0.
Exit 1 otherwise.

--timing: MI-L Python path (mil-py-*) vs native (mil-n-*): ms/step (decode wall
per engine step), TPOT, prefetch host ms per planned layer-step and per step,
text identity across all cells.

    python phase9_check.py OUT/smoke [--json f]
    python phase9_check.py OUT/timing --timing [--json f]
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

NATIVE_LOG = "native decode layer-steps (MoEInfinityPEAMEviction"


def texts(cell: Path) -> dict[str, str]:
    d = json.loads((cell / "cell.json").read_text())
    return {r["id"]: r["text"] for r in d["requests"]}


def native_on(cell: Path) -> bool:
    return NATIVE_LOG in (cell / "server.log").read_text(errors="replace")


def smoke(root: Path) -> tuple[dict, bool]:
    ref, mil = root / "l2n-b1", root / "MI-L-b1"
    t0, t1 = texts(ref), texts(mil)
    same = [k for k in t0 if t1.get(k) == t0[k]]
    b = json.loads((mil / "basic_stats.json").read_text())
    sc = (b.get("moe_infinity_fc") or {}).get("self_check", {})
    pf = b.get("fc_prefetch", {})
    out = {
        "text": {"requests": len(t0), "identical": len(same)},
        "native": {"MI-L": native_on(mil), "l2n": "native decode layer-steps" in
                   (ref / "server.log").read_text(errors="replace")},
        "self_check": sc,
        "prefetch_check": {k: pf.get(k, 0) for k in ("native_check_calls", "native_check_cand_diff",
                                                     "native_check_slot_diff")},
        "evictions_by_bucket": b.get("evictions_by_bucket"),
        "prefetch_issued": pf.get("issued"),
    }
    ok = (len(same) == len(t0) and all(out["native"].values()) and sc.get("calls", 0) > 0
          and not sc.get("fail") and not sc.get("native_score_diff")
          and out["prefetch_check"]["native_check_calls"] > 0
          and not out["prefetch_check"]["native_check_cand_diff"]
          and not out["prefetch_check"]["native_check_slot_diff"])
    return out, ok


def cell_timing(cell: Path) -> dict:
    d = json.loads((cell / "cell.json").read_text())
    r = [x for x in d["requests"] if "error" not in x]
    c = d["counters"]
    steps = sum(c["step_kinds"].values())
    dec_steps = c["step_kinds"].get("decode", 0)
    toks = sum(x["output_tokens"] for x in r) - len(r)
    pf = c.get("fc_prefetch") or {}
    dec = c["bucket"]["decode"]
    return {
        "native": native_on(cell), "requests": len(r), "errors": len(d["requests"]) - len(r),
        "tpot_ms": st.mean(x["tpot_s"] for x in r) * 1e3,
        "ms_per_step": sum(x["tpot_s"] * (x["output_tokens"] - 1) for x in r) * 1e3 / max(1, dec_steps),
        "steps": steps, "tokens_per_step": toks / max(1, dec_steps),
        "pf_host_ms_per_step": pf.get("host_ms", 0) / max(1, dec_steps),
        "pf_host_ms_per_planned_layer": pf.get("host_ms", 0) / max(1, pf.get("budget_layer_steps", 0)),
        "pf_issued": pf.get("issued", 0), "decode_misses": dec["misses"],
        "hit_per_token": 1 - dec["misses"] / max(1, toks) / 320,
    }


def timing(root: Path) -> dict:
    cells = sorted(p for p in root.iterdir() if (p / "cell.json").exists())
    res: dict = {p.name: cell_timing(p) for p in cells}
    t = {p.name: texts(p) for p in cells}
    first = next(iter(t.values()))
    res["text_identical_all_cells"] = all(v == first for v in t.values())
    for arm in ("py", "n"):
        xs = [v for k, v in res.items() if k.startswith(f"mil-{arm}-")]
        if xs:
            res[f"mean_{arm}"] = {k: st.mean(x[k] for x in xs) for k in
                                  ("tpot_ms", "ms_per_step", "pf_host_ms_per_step",
                                   "pf_host_ms_per_planned_layer", "hit_per_token")}
    if "mean_py" in res and "mean_n" in res:
        a, b = res["mean_py"], res["mean_n"]
        res["native_vs_python_pct"] = {k: (b[k] / a[k] - 1) * 100 for k in ("tpot_ms", "ms_per_step")}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    if a.timing:
        out, ok = timing(a.root), True
    else:
        out, ok = smoke(a.root)
        out["ok"] = ok
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase 7H: per-step cost decomposition of p7h_runner cells.

    python p7h_report.py OUT_DIR [--base l2] [--json OUT_DIR/summary.json]

Per cell: TPOT (mean over requests), generated tokens per engine decode step, wall ms per
decode step, demand loads per step and per token, prefetch issued / used per step, prefetch
host ms per step, and the paired per-request TPOT change vs the base arm at the same cap
(cells are named <arm>-c<cap>; text identity vs the base is reported, since a paired delta
is clean only where the texts match).
"""
import argparse
import json
import math
import statistics as st
from pathlib import Path


def load(p: Path) -> dict | None:
    f = p / "cell.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    r = [x for x in d["requests"] if "error" not in x]
    c = d["counters"]
    gen = sum(x["output_tokens"] - 1 for x in r)
    steps = c["step_kinds"]["decode"]
    dec = c["bucket"]["decode"]
    fp = c.get("fc_prefetch", {})
    tpot_w = sum(x["e2e_s"] - x["ttft_s"] for x in r) / gen * 1e3
    return {
        "n": len(r),
        "tpot_ms": st.mean(x["tpot_s"] for x in r) * 1e3,
        "ttft_ms": st.mean(x["ttft_s"] for x in r) * 1e3,
        "tok_per_step": gen / steps,
        "ms_per_step": tpot_w * gen / steps,
        "demand_per_step": dec["misses"] / steps,
        "demand_per_tok": dec["misses"] / gen,
        "pf_issued_per_step": fp.get("issued", 0) / steps,
        "pf_used_per_step": fp.get("used", 0) / steps,
        "pf_host_ms_per_step": (fp.get("host_ms", 0) + fp.get("guard_ms", 0)) / steps,
        "by_tag": {x["tag"]: (x["tpot_s"] * 1e3, x.get("text_sha1")) for x in r},
    }


def paired(a: dict, b: dict) -> tuple[float, float, int, int]:
    common = sorted(set(a["by_tag"]) & set(b["by_tag"]))
    d = [a["by_tag"][t][0] - b["by_tag"][t][0] for t in common]
    same = sum(a["by_tag"][t][1] == b["by_tag"][t][1] for t in common)
    if len(d) < 2:
        return float("nan"), float("nan"), same, len(common)
    m, s = st.mean(d), st.stdev(d) / math.sqrt(len(d))
    return m, 1.96 * s, same, len(common)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--base", default="l2")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    out = Path(a.out)
    cells = {p.name: load(p) for p in sorted(out.iterdir())
             if p.is_dir() and "-c" in p.name and ".failed" not in p.name}
    cells = {k: v for k, v in cells.items() if v}
    def group(name: str) -> str:  # "<arm>-c<cap>" or "<arm>-c<cap>-b<bs>" -> "c<cap>[-b<bs>]"
        return name[name.index("-c") + 1:]

    def arm(name: str) -> str:
        return name[: name.index("-c")]

    groups = sorted({group(k) for k in cells},
                    key=lambda g: tuple(int(x[1:]) for x in g.split("-")))
    cols = ("tpot_ms", "tok_per_step", "ms_per_step", "demand_per_step", "pf_issued_per_step",
            "pf_used_per_step", "pf_host_ms_per_step")
    for g in groups:
        base = cells.get(f"{a.base}-{g}")
        print(f"\n### {g}\n")
        print("| cell | " + " | ".join(cols) + f" | TPOT vs {a.base} (paired, 95% CI) | text = base |")
        print("|---|" + "---|" * (len(cols) + 2))
        for name, x in sorted(cells.items()):
            if group(name) != g:
                continue
            vs, same = "", ""
            if base is not None and arm(name) != a.base:
                m, ci, s_, n = paired(x, base)
                vs, same = f"{m:+.2f} ± {ci:.2f} ({m / base['tpot_ms'] * 100:+.1f}%)", f"{s_}/{n}"
            print(f"| {name} | " + " | ".join(f"{x[c]:.2f}" for c in cols) + f" | {vs} | {same} |")
    ctrl = {}
    for name in sorted(cells):
        bs = out / name / "basic_stats.json"
        if bs.exists():
            dc = (json.loads(bs.read_text()).get("forecast") or {}).get("depth_ctrl")
            if dc:
                ctrl[name] = dc
    if ctrl:
        print("\n### depth controller (whole run incl. warm-up; depth 0 = forecast off)\n")
        for name, dc in ctrl.items():
            for b, v in dc.items():
                print(f"- {name} batch {b}: " + "; ".join(f"{k} {w}" for k, w in v.items()))
    if a.json:
        Path(a.json).write_text(json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk != "by_tag"} for k, v in cells.items()}, indent=1))


if __name__ == "__main__":
    main()

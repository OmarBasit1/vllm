#!/usr/bin/env python3
"""Phase 7H H5: TPOT vs LRU + 2 drafts across cache sizes (A40 bs1) and at 30% bs2/bs4.

    python p7h_sweep.py [--a1 phase7h/a1] [--h5 phase7h/h5] [--out phase7h/h5/sweep]

Cells: h5 `<arm>-c<cap>-b<bs>`; a1 `<arm>-c<cap>` (bs1; used for 30% and 50%). For each
(cap, bs) group: TPOT per arm and the paired per-request change vs `l2` (same requests;
text identity reported). Writes <out>.md, <out>.json and <out>.png (bars of % vs l2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from p7h_report import load, paired

ARMS = [("v4pk6", "V4p (6 drafts, Phase 8 setting)", "#9e9e9e"),
        ("v4pk2", "V4p (2 drafts)", "#90caf9"),
        ("v4pA", "V4pA (adaptive)", "#ef9a9a"),
        ("v4pB", "V4pB (adaptive, hybrid drafting stream)", "#d32f2f")]
# v4pk6r: rerun of the CPU-contended 50% cell; v4pA2: V4pA with the paired, re-basing controller
PREFER = {"v4pk6r": "v4pk6", "v4pA2": "v4pA"}
PCT = {1024: "10%", 2048: "20%", 3072: "30%", 4096: "40%", 5120: "50%"}


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path("/export3/obasit/ClusterMoE/horizon_opt_mtp/phase7h")
    ap.add_argument("--a1", type=Path, default=root / "a1")
    ap.add_argument("--h5", type=Path, default=root / "h5")
    ap.add_argument("--out", type=Path, default=root / "h5" / "sweep")
    a = ap.parse_args()
    cells: dict[tuple[str, int, int], dict] = {}
    for d in (a.a1, a.h5):
        for p in sorted(d.iterdir()):
            if not p.is_dir() or ".failed" in p.name or "-c" not in p.name:
                continue
            arm, rest = p.name.split("-c", 1)
            parts = rest.split("-b")
            cap, bs = int(parts[0]), int(parts[1]) if len(parts) > 1 else 1
            x = load(p)
            if x is None:
                continue
            if arm in PREFER:  # a later, cleaner run of the same arm replaces it
                cells[(PREFER[arm], cap, bs)] = x
            else:
                cells.setdefault((arm, cap, bs), x)  # a1 first; h5 repeats ignored
    groups = sorted({(c, b) for _, c, b in cells}, key=lambda g: (g[1], g[0]))
    rows, res = [], {}
    for cap, bs in groups:
        base = cells.get(("l2", cap, bs))
        if base is None:
            continue
        g = f"{PCT.get(cap, cap)} bs{bs}"
        res[g] = {"l2_tpot_ms": base["tpot_ms"]}
        line = [g, f"{base['tpot_ms']:.2f}"]
        for arm, _, _ in ARMS:
            x = cells.get((arm, cap, bs))
            if x is None:
                line.append("–")
                continue
            m, ci, same, n = paired(x, base)
            pct = m / base["tpot_ms"] * 100
            res[g][arm] = {"tpot_ms": x["tpot_ms"], "delta_ms": m, "ci_ms": ci, "pct": pct,
                           "text_same": f"{same}/{n}"}
            line.append(f"{x['tpot_ms']:.2f} ({pct:+.1f}% ± {ci / base['tpot_ms'] * 100:.1f})")
        rows.append(line)
    hdr = "| cache, batch | LRU + 2 drafts TPOT ms | " + " | ".join(n for _, n, _ in ARMS) + " |"
    md = [hdr, "|---|" + "---|" * (len(ARMS) + 1)] + ["| " + " | ".join(r) + " |" for r in rows]
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    gs = list(res)
    x = np.arange(len(gs))
    w = 0.8 / len(ARMS)
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(gs)), 4.5))
    for i, (arm, name, color) in enumerate(ARMS):
        v = [res[g].get(arm, {}).get("pct", np.nan) for g in gs]
        e = [res[g].get(arm, {}).get("ci_ms", np.nan) / res[g]["l2_tpot_ms"] * 100 for g in gs]
        bars = ax.bar(x + (i - (len(ARMS) - 1) / 2) * w, v, w, yerr=e, capsize=2, label=name,
                      color=color, edgecolor="black" if arm == "v4pB" else "none", linewidth=1)
        for b_, vv in zip(bars, v):
            if vv == vv:
                ax.text(b_.get_x() + b_.get_width() / 2, vv + (0.4 if vv >= 0 else -0.4),
                        f"{vv:+.1f}", ha="center", va="bottom" if vv >= 0 else "top", fontsize=6.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, gs)
    ax.set_ylabel("TPOT change vs LRU + 2 drafts (%)\n(negative = faster)")
    ax.set_title("Qwen3.5-35B-A3B, A40, 16 validation requests: horizon-OPT variants vs LRU + 2 drafts")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out.with_suffix(".png"), dpi=150)
    print(a.out.with_suffix(".png"))


if __name__ == "__main__":
    main()

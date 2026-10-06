#!/usr/bin/env python3
"""agents_horizon_opt_MTP 7E: share of the LRU->OPT hit-rate gap closed by
live 2-step horizon-OPT vs capacity / distinct experts per step, A40 and
A10 cells, over the offline bands (every simulated K, bs, capacity at
recall .7, 1-step and 2-step forecasts). OPT hit from the sim.

    python p7e_plot.py --cmp a40.json a10.json --sim DIR --out x.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#1f2328", "#57606a", "#d8dee4"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmp", nargs=2, required=True, help="A40 then A10 p7e_compare.py json")
    ap.add_argument("--caps", nargs=2, type=float, default=[0.30, 0.10])
    ap.add_argument("--sim", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sim = {k: json.loads((Path(a.sim) / f"k{k}.json").read_text())["rows"] for k in (1, 2, 3, 4, 6)}

    def pick(k, b, cap, pol, h=0):
        return next(r for r in sim[k] if r["batch"] == b and abs(r["cap"] - cap) < 1e-9 and r["policy"] == pol
                    and (pol != "horizon_opt" or (r["horizon"] == h and abs(r["recall"] - 0.7) < 1e-9)))

    band = {1: [], 2: []}
    for k, rows in sim.items():
        for b in (1, 2, 4):
            for cap in sorted({r["cap"] for r in rows}):
                lru, opt = pick(k, b, cap, "lru"), pick(k, b, cap, "opt")
                if opt["decode_hit_rate"] - lru["decode_hit_rate"] < 0.02:
                    continue
                for h in (1, 2):
                    hz = pick(k, b, cap, "horizon_opt", h)
                    band[h].append((lru["slots"] / lru["refs_per_step"],
                                    (hz["decode_hit_rate"] - lru["decode_hit_rate"])
                                    / (opt["decode_hit_rate"] - lru["decode_hit_rate"])))
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    for h, col, lab in ((2, MUTED, "sim, 2-step forecast (recall .7)"), (1, GRID, "sim, 1-step forecast (recall .7)")):
        xs, ys = zip(*band[h])
        ax.scatter(xs, ys, s=10, color=col, alpha=0.8, label=lab, zorder=1, linewidths=0)
    for path, cap, col, mk, lab in ((a.cmp[0], a.caps[0], BLUE, "o", "live A40, 30% cache"),
                                    (a.cmp[1], a.caps[1], ORANGE, "s", "live A10, 10% cache")):
        xs, ys = [], []
        for r in json.loads(Path(path).read_text())["rows"]:
            if r.get("live_gain") is None:
                continue
            o = pick(r["k"], r["batch"], cap, "opt")["decode_hit_rate"]
            xs.append(r["live_ratio"])
            ys.append(r["live_gain"] / (o - r["live_lru"]["hit"]))
        ax.scatter(xs, ys, s=46, marker=mk, color=col, edgecolors="white", linewidths=1.5, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 1, 2, 3, 4, 6])
    ax.set_xticklabels(["0.3", "0.5", "1", "2", "3", "4", "6"])
    ax.set_xlim(0.27, 7)
    ax.set_ylim(0, 1)
    ax.set_xlabel("cache holds X steps of demand  (slots / distinct experts per step)", color=INK)
    ax.set_ylabel("share of LRU→OPT hit gap closed", color=INK)
    ax.set_title("Horizon-OPT gain vs cache size per step: live cells on both GPUs", color=INK, fontsize=11, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(a.out)


if __name__ == "__main__":
    main()

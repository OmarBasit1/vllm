#!/usr/bin/env python3
"""Plot p7d_lru_hold.py output: iterations LRU keeps an expert after its last
use (decode-step evictions), 30% histogram + 15/30/50% comparison.

    python p7d_lru_hold_plot.py lru_hold.npz out.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C = {"c15": "#2a78d6", "c30": "#eb6834", "c50": "#1baf7a"}
z = np.load(sys.argv[1])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 8.2), facecolor=SURF)
for ax in (a1, a2):
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def dist(tag, hi):
    x = z[f"{tag}_idle"][z[f"{tag}_decode"] == 1]
    h = np.bincount(np.minimum(x, hi + 1), minlength=hi + 2) / len(x) * 100
    return x, h


# panel 1: 30% histogram
x, h = dist("c30", 80)
xs = np.arange(81)
a1.bar(xs, h[:81], width=0.8, color=C["c30"], edgecolor=SURF, linewidth=0)
med, p5, p95 = np.percentile(x, [50, 5, 95])
a1.axvline(med, color=INK2, lw=1, ls="--")
a1.text(med + 1, h.max() * 0.97, f"median {med:.0f}, mean {x.mean():.1f}", color=INK, va="top")
a1.axvspan(p5, p95, color=C["c30"], alpha=0.08, lw=0)
a1.text(p95 + 1, h.max() * 0.55, f"90% of evictions:\n{p5:.0f} to {p95:.0f} iterations", color=INK2, va="top")
a1.set_xlim(-1, 81)
a1.set_xlabel("Iterations since the expert's last use, at eviction")
a1.set_ylabel("Share of evictions (%)")
a1.set_title(f"30% capacity: how long LRU keeps an expert after its last use\n"
             f"{len(x)/1e6:.2f}M decode-step evictions, 164 draft-only requests, batch size 1"
             f"  ({(x > 80).mean()*100:.2f}% beyond 80 not shown)", loc="left", color=INK, fontsize=11)

# panel 2: capacity comparison
for tag, lab in (("c15", "15%"), ("c30", "30%"), ("c50", "50%")):
    x, h = dist(tag, 250)
    a2.plot(np.arange(251), h[:251], color=C[tag], lw=2)
    pk = int(np.argmax(h[:251]))
    a2.text(pk + 4, h[pk] + 0.4, f"{lab}  (median {np.median(x):.0f})", color=INK, va="bottom")
a2.set_xlim(0, 250)
a2.set_xlabel("Iterations since the expert's last use, at eviction")
a2.set_ylabel("Share of evictions (%)")
a2.set_title("Same measure at three cache capacities", loc="left", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=150, facecolor=SURF)

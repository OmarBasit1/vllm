#!/usr/bin/env python3
"""MoE-Infinity PLAN Phase 8 report: TPOT / TTFT / hit rate per generated token per system x
cache x batch.

Hit rate per generated token = 1 - demand loads / (320 x tokens): of the 320 expert uses one token
needs (8 experts x 40 layers), the share that did not wait for a CPU->GPU load. Demand loads =
decode-step misses; tokens = output tokens after each request's first. The engine's own counter
(hits / (hits + misses) per step) counts each distinct expert once per layer-step, whatever the
number of tokens in the step, so with drafting (3 tokens per request per step) it is not
comparable with plain decoding; it is kept in the table as "per-step hit".

Writes GRID/summary.json, prints report.md to stdout, and draws two bar charts:
GRID/bars_30pct.png (30% cache, batch 1/2/4) and GRID/bars_sweep_bs1.png (batch 1, 10-50%).

    python phase8_report.py GRID > GRID/report.md
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

G = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "phase8/grid")
SYS = [("lru", "LRU (MRU prefill)", "#9e9e9e"),
       ("lru-draft", "LRU + drafts (MRU prefill)", "#64b5f6"),
       ("v4p", "V4p (MRU prefill)", "#d32f2f"),
       ("mil", "MoE-Infinity (MI-L)", "#ffb74d")]
N_EXPERTS = 10240
USES_PER_TOKEN = 8 * 40
EXPERT_MIB = 6  # w13 + w2 of one Qwen3.5-35B-A3B expert, bf16
CAPS30 = 3072
BS = (1, 2, 4)
SWEEP = (1024, 2048, 3072, 4096, 5120)
METRICS = [("tpot_ms", "Time per output token (TPOT, mean)", "ms"),
           ("ttft_ms", "Time to first token (TTFT, mean)", "ms"),
           ("hit_tok", "Hit rate per generated token", "share of a token's 320 expert uses")]


def load(sys_: str, cap: int, bs: int) -> dict | None:
    f = G / f"{sys_}-c{cap}-b{bs}" / "cell.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    r = [x for x in d["requests"] if "error" not in x]
    if not r:
        return None
    c = d["counters"]
    dec = c["bucket"]["decode"]
    toks = sum(x["output_tokens"] for x in r) - len(r)
    pf = max(c.get("prefetch_loaded", 0), (c.get("fc_prefetch") or {}).get("issued", 0))
    return {
        "n": len(r), "errors": len(d["requests"]) - len(r), "warmup_errors": d.get("warmup_errors"),
        "tpot_ms": st.mean(x["tpot_s"] for x in r) * 1e3,
        "ttft_ms": st.mean(x["ttft_s"] for x in r) * 1e3,
        "ttft_med_ms": st.median(x["ttft_s"] for x in r) * 1e3,
        "e2e_s": st.mean(x["e2e_s"] for x in r),
        "out_tok": sum(x["output_tokens"] for x in r),
        "hit_step": dec["hits"] / max(1, dec["hits"] + dec["misses"]),
        "demand_per_tok": dec["misses"] / max(1, toks),
        "prefetch_per_tok": pf / max(1, toks),
        "hit_tok": 1 - dec["misses"] / max(1, toks) / USES_PER_TOKEN,
        "wall_s": d.get("wall_s"),
    }


def cap_label(cap: int) -> str:
    return f"{round(100 * cap / N_EXPERTS)}% ({cap * EXPERT_MIB / 1024:.0f} GiB)"


def table(res: dict, rows: list[tuple[int, int, str]], head: str) -> None:
    print(f"\n### {head}\n")
    print("| system | " + " | ".join(f"{h} TPOT ms / TTFT ms / hit per token" for _, _, h in rows) + " |")
    print("|---|" + "---|" * len(rows))
    for s, name, _ in SYS:
        cells = []
        for cap, bs, _ in rows:
            x, base = res.get(f"{s}-c{cap}-b{bs}"), res.get(f"lru-c{cap}-b{bs}")
            if x is None:
                cells.append("–")
                continue
            rel = "" if s == "lru" or base is None else f" ({(x['tpot_ms'] / base['tpot_ms'] - 1) * 100:+.0f}%)"
            err = f" [{x['errors']} err]" if x["errors"] else ""
            cells.append(f"{x['tpot_ms']:.1f}{rel} / {x['ttft_ms']:.0f} / {x['hit_tok']:.3f}{err}")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("\nPer generated token: demand loads / prefetch loads / per-step hit (engine counter)\n")
    print("| system | " + " | ".join(h for _, _, h in rows) + " |")
    print("|---|" + "---|" * len(rows))
    for s, name, _ in SYS:
        cells = []
        for cap, bs, _ in rows:
            x = res.get(f"{s}-c{cap}-b{bs}")
            cells.append("–" if x is None else
                         f"{x['demand_per_tok']:.1f} / {x['prefetch_per_tok']:.1f} / {x['hit_step']:.3f}")
        print(f"| {name} | " + " | ".join(cells) + " |")


def bars(res: dict, groups: list[tuple[int, int]], xlabels: list[str], title: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.9))
    w = 0.8 / len(SYS)
    x = np.arange(len(groups))
    for ax, (key, mtitle, unit) in zip(axes, METRICS):
        for i, (s, name, c) in enumerate(SYS):
            vals = [(res.get(f"{s}-c{cap}-b{bs}") or {}).get(key, np.nan) for cap, bs in groups]
            base = [(res.get(f"lru-c{cap}-b{bs}") or {}).get(key, np.nan) for cap, bs in groups]
            pos = x + (i - (len(SYS) - 1) / 2) * w
            bs_ = ax.bar(pos, vals, w, label=name, color=c,
                         edgecolor="black" if s == "v4p" else "none", linewidth=1.0)
            for b_, v, r in zip(bs_, vals, base):
                if np.isnan(v):
                    continue
                if key == "hit_tok":
                    lab = f"{v:.2f}"
                elif s == "lru" or np.isnan(r):
                    lab = f"{v:.0f}"
                else:
                    lab = f"{v:.0f}\n{(v / r - 1) * 100:+.0f}%"
                ax.text(b_.get_x() + b_.get_width() / 2, v, lab, ha="center", va="bottom", fontsize=6)
        ax.set_xticks(x, xlabels, fontsize=8)
        ax.set_ylabel(unit)
        ax.set_title(mtitle, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.margins(y=0.18)
        if key == "hit_tok":
            ax.set_ylim(0, 1.05)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(SYS), fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=150)
    print(f"\n![{out.stem}]({out.name})", flush=True)


def main() -> None:
    keys = {(cap, bs) for cap in SWEEP for bs in BS}
    res = {f"{s}-c{cap}-b{bs}": load(s, cap, bs) for s, _, _ in SYS for cap, bs in sorted(keys)}
    res = {k: v for k, v in res.items() if v is not None}
    (G / "summary.json").write_text(json.dumps(res, indent=1))
    hw = "Qwen3.5-35B-A3B on nebius_1 (RTX PRO 6000 Blackwell), 50 fresh requests"
    print(f"# MoE-Infinity Phase 8: {hw}\n\nTPOT/TTFT mean over requests; hit per token = 1 - decode "
          "demand loads per generated token / 320; % = TPOT change vs LRU. MoE-Infinity prefill = its "
          "own Algorithm 1.")
    table(res, [(CAPS30, b, f"bs{b}") for b in BS], f"Cache {cap_label(CAPS30)}, batch 1/2/4")
    table(res, [(c, 1, f"{round(100 * c / N_EXPERTS)}%") for c in SWEEP], "Batch 1, cache sweep")
    bars(res, [(CAPS30, b) for b in BS], [f"batch {b}" for b in BS],
         f"{hw}; expert cache {cap_label(CAPS30)} of 10,240 experts (60 GiB); % = vs LRU",
         G / "bars_30pct.png")
    bars(res, [(c, 1) for c in SWEEP], [cap_label(c) for c in SWEEP],
         f"{hw}; batch 1, expert cache 10-50% of 10,240 experts (60 GiB); % = vs LRU",
         G / "bars_sweep_bs1.png")


if __name__ == "__main__":
    main()

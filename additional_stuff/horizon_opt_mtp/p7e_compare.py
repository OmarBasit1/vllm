#!/usr/bin/env python3
"""agents_horizon_opt_MTP 7E: live LRU vs 2-step horizon-OPT per (K, bs),
next to the offline prediction (`p7c_horizon_capacity.py` at the same
capacity, linear in capacity between the two nearest simulated ones).

Live, per cell pair `lru-k{K}-b{b}` / `h2-k{K}-b{b}`:
- ratio = cache slots / distinct experts per decode step (decode refs /
  decode steps; a step's refs are distinct (layer, expert) pairs);
- decode hit rate, TPOT (mean over requests), misses per output token;
- miss_ms = misses saved per token x miss cost x bs (what the table predicts);
- overhead = miss_ms - measured TPOT saving (the forecast/drafting cost).
Predicted: the sim's LRU hit, horizon-OPT gain with a recall-.7 forecast
of 1 or 2 steps (the live arm forecasts 1 step + min(2K+1, 8) - K - ...
see PROGRESS 7E), and the ms it saves at the same miss cost.

    python p7e_compare.py --cells DIR --sim DIR --miss-ms 0.26 --out x.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

SLOTS_TOTAL = 40 * 256


def live(path: Path) -> dict | None:
    f = path / "cell.json"
    if not f.exists():
        return None
    c = json.loads(f.read_text())
    k = c["counters"]
    dec = k["bucket"]["decode"]
    steps = sum(int(n) for n in k["decode_batch_hist"].values())
    req_steps = sum(int(b) * int(n) for b, n in k["decode_batch_hist"].items())
    out = sum(r["output_tokens"] for r in c["requests"]) - len(c["requests"])
    refs = dec["hits"] + dec["misses"]
    return {"cap": c["cap"], "tpot_ms": st.mean(r["tpot_s"] for r in c["requests"] if r["tpot_s"]) * 1e3,
            "hit": dec["hits"] / refs, "misses_per_token": dec["misses"] / out,
            "distinct_per_step": refs / steps, "tokens_per_req_step": out / req_steps,
            "errors": sum("error" in r for r in c["requests"]), "wall_s": c["wall_s"]}


def sim_rows(sim_dir: Path, k: int) -> list[dict]:
    f = sim_dir / f"k{k}.json"
    return json.loads(f.read_text())["rows"] if f.exists() else []


def sim_at(rows: list[dict], b: int, cap_frac: float, pol: str, h: int, rec: float) -> dict | None:
    sel = {r["cap"]: r for r in rows if r["batch"] == b and r["policy"] == pol
           and (pol != "horizon_opt" or (r["horizon"] == h and abs(r["recall"] - rec) < 1e-9))}
    if not sel:
        return None
    caps = sorted(sel)
    lo = max([c for c in caps if c <= cap_frac + 1e-9], default=caps[0])
    hi = min([c for c in caps if c >= cap_frac - 1e-9], default=caps[-1])
    w = 0.0 if hi == lo else (cap_frac - lo) / (hi - lo)
    keys = ("decode_hit_rate", "misses_per_token", "refs_per_step", "tokens_per_step")
    return {k: (1 - w) * sel[lo][k] + w * sel[hi][k] for k in keys} | {"sim_caps": [lo, hi]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True, nargs="+", help="dirs holding lru-k*-b* / h2-k*-b* cells")
    ap.add_argument("--sim", required=True)
    ap.add_argument("--miss-ms", type=float, required=True, help="host->GPU ms per expert (p7e_h2d_bw)")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4, 6])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sim_dir = Path(a.sim)

    def find(name: str) -> dict | None:
        for d in a.cells:
            r = live(Path(d) / name)
            if r:
                return r
        return None

    rows = []
    hdr = (f"{'K':>2} {'bs':>2} | {'ratio':>5} {'LRU hit':>7} {'H2 hit':>6} {'gain':>5} {'LRU ms':>7} {'H2 ms':>7} "
           f"{'saved':>6} {'miss ms':>7} {'ovh':>5} | {'s.ratio':>7} {'s.LRU':>5} {'s.gH2':>5} {'s.gH1':>5} "
           f"{'s.msH2':>6} {'s.msH1':>6}")
    print(hdr)
    for k in a.k:
        srows = sim_rows(sim_dir, k)
        for b in a.batch:
            lru, h2 = find(f"lru-k{k}-b{b}"), find(f"h2-k{k}-b{b}")
            row = {"k": k, "batch": b, "live_lru": lru, "live_h2": h2}
            if lru:
                cap_frac = lru["cap"] / SLOTS_TOTAL
                s_lru = sim_at(srows, b, cap_frac, "lru", 0, 1.0)
                s_h = {h: sim_at(srows, b, cap_frac, "horizon_opt", h, 0.7) for h in (1, 2)}
                row["sim"] = {"lru": s_lru, "h1_r07": s_h[1], "h2_r07": s_h[2]}
                if s_lru and all(s_h.values()):
                    row["sim_ratio"] = lru["cap"] / s_lru["refs_per_step"]
                    for h in (1, 2):
                        row[f"sim_gain_h{h}"] = s_h[h]["decode_hit_rate"] - s_lru["decode_hit_rate"]
                        row[f"sim_ms_h{h}"] = (s_lru["misses_per_token"] - s_h[h]["misses_per_token"]) * a.miss_ms * b
                row["live_ratio"] = lru["cap"] / lru["distinct_per_step"]
            if lru and h2:
                row["live_gain"] = h2["hit"] - lru["hit"]
                row["live_saved_ms"] = lru["tpot_ms"] - h2["tpot_ms"]
                row["live_miss_ms"] = (lru["misses_per_token"] - h2["misses_per_token"]) * a.miss_ms * b
                row["live_overhead_ms"] = row["live_miss_ms"] - row["live_saved_ms"]
            rows.append(row)

            def f(key, fmt, scale=1.0):
                v = row.get(key)
                return format(v * scale, fmt) if v is not None else "-"
            print(f"{k:>2} {b:>2} | {f('live_ratio', '5.2f')} "
                  f"{format(lru['hit'], '7.3f') if lru else '-':>7} {format(h2['hit'], '6.3f') if h2 else '-':>6} "
                  f"{f('live_gain', '+5.1f', 100):>5} {format(lru['tpot_ms'], '7.2f') if lru else '-':>7} "
                  f"{format(h2['tpot_ms'], '7.2f') if h2 else '-':>7} {f('live_saved_ms', '+6.2f'):>6} "
                  f"{f('live_miss_ms', '7.2f'):>7} {f('live_overhead_ms', '5.2f'):>5} | "
                  f"{f('sim_ratio', '7.2f'):>7} "
                  f"{format(row['sim']['lru']['decode_hit_rate'], '5.3f') if row.get('sim', {}).get('lru') else '-':>5} "
                  f"{f('sim_gain_h2', '+5.1f', 100):>5} {f('sim_gain_h1', '+5.1f', 100):>5} "
                  f"{f('sim_ms_h2', '6.2f'):>6} {f('sim_ms_h1', '6.2f'):>6}")
    Path(a.out).write_text(json.dumps({"args": vars(a), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

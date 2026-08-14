#!/usr/bin/env python3
"""ROUND 7 read-out: prefetch-cost isolation (12a) + adaptive waves (12c).

Two tables, because round 7 asks two independent questions.

**12a** re-runs round 6's prefetch endpoints in one session and adds the
isolation arm (`--expert-cache-budget-safety 0`: full prefetch machinery,
zero speculative transfers). The round-6 re-audit found 58-98% of prefetch's
latency cost is NOT bytes; this decides whether that residual is CPU
bookkeeping in the issue path or copy-stream contention. The arm that answers
it is `a12_pf_nobytes`: it pays all the bookkeeping and none of the transfers.

**12c** compares fixed w1/w2 against adaptive under BOTH a pinned batch (which
holds cache pressure constant by construction, the regime round 6 measured) and
Poisson arrivals (where pressure moves within one run -- the regime no fixed
setting can serve). `chose_two`/`chose_one` are printed so a null result can be
told apart from a rule that never fired.

Usage: python3 round7_report.py [exp_root]
"""

import glob
import json
import sys

ROOT = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/round7_adaptive"
)
LAYERS = 48


def load(cap, name):
    # The engine flushes `*_b4_stats.json` periodically DURING a run, so its
    # presence does not mean the cell finished -- reading it mid-flight reports
    # a partial pass count as if it were the result. The bench `*_b4.json` is
    # written once, at the end, so gate on that.
    bench = glob.glob(f"{ROOT}/cap{cap}/{name}/results/*_b4.json")
    g = glob.glob(f"{ROOT}/cap{cap}/{name}/results/*_b4_stats.json")
    if not g or not bench:
        return None
    d = json.load(open(g[0]))
    b = d["btype"]["decode_only"]
    p = b["passes"]
    mspe = d["transfer_calibration"]["real_avg_ms_per_expert"]
    moved = (b["misses"] + b["pf_issued_sum"]) / p
    r = json.load(open(bench[0]))
    return dict(
        hr=b["hit_rate"],
        moved=moved,
        xfer=moved * mspe,
        moe=b["moe_forward_ms"]["mean"],
        mb=(b["bytes_demand"] + b.get("bytes_prefetch", 0)) / p / 1e6,
        ev=b["evictions"] / p,
        satfull=b.get("sat_full_rate", 0.0),
        tpot=r.get("mean_tpot_ms"),
        ttft=r.get("mean_ttft_ms"),
        thr=r.get("output_throughput"),
        aw=d.get("adaptive_waves", {}),
    )


def fmt(v, w=8, p=2):
    return " " * w if v is None else f"{v:{w}.{p}f}"


print("=" * 100)
print("PHASE 12a -- what is prefetch's latency cost actually made of? (cap3072)")
print("=" * 100)
# The three arms are a LADDER -- verified by reading `iter_expert_waves`:
# `predicted`/`horizon` are built unconditionally, while `_transfer_budget`
# gates only the transfer loop inside `_issue_prefetch`. So:
#   pf_off   : predict_k=0 -> no predictor, EMPTY horizon, no transfers
#   nobytes  : + predictor forward, + horizon eviction PROTECTION, no transfers
#   pf_on    : + speculative transfers and the slot churn they cause
# Each rung adds exactly one mechanism, so the two differences are clean:
#   nobytes - pf_off = cost of the machinery and protection (zero bytes moved)
#   pf_on  - nobytes = cost of the speculative transfers themselves
# Bonus: nobytes' hit rate isolates how much of prefetch's hit-rate gain is
# eviction PROTECTION rather than transfer -- protection is free, transfer is
# not, so a large protection share would be directly actionable.
arms = [
    ("a12_pf_off", "1. prefetch OFF (base)"),
    ("a12_pf_nobytes", "2. + machinery/protect"),
    ("a12_pf_on", "3. + transfers (full PF)"),
]
print(
    f"{'arm':26} {'hit':>6} {'moved/p':>8} {'predXfer':>9} {'moe_ms':>8} "
    f"{'residual':>9} {'satFull':>8} {'TPOT':>8}"
)
base = load(3072, "a12_pf_off")
for name, label in arms:
    c = load(3072, name)
    if c is None:
        print(f"{label:26} -- not yet complete --")
        continue
    resid = (c["moe"] - c["xfer"]) if base else None
    print(
        f"{label:26} {c['hr']:6.4f} {c['moved']:8.1f} {c['xfer']:9.2f} "
        f"{c['moe']:8.2f} {fmt(resid, 9)} {c['satfull']:8.3f} {fmt(c['tpot'])}"
    )
nb, on = load(3072, "a12_pf_nobytes"), load(3072, "a12_pf_on")
if base and nb and on:
    d_mach = nb["moe"] - base["moe"]
    d_xfer = on["moe"] - nb["moe"]
    d_tot = on["moe"] - base["moe"]
    print()
    print("  LADDER DECOMPOSITION (decode moe_forward_ms per pass)")
    print(f"    machinery + protection : {d_mach:+7.2f} ms   (rung 1 -> 2)")
    print(f"    speculative transfers  : {d_xfer:+7.2f} ms   (rung 2 -> 3)")
    print(f"    total prefetch penalty : {d_tot:+7.2f} ms")
    share = 100 * d_mach / d_tot if d_tot else float("nan")
    print(f"  => machinery explains {share:.0f}% of the total penalty")
    print(
        "  VERDICT: "
        + (
            "BOOKKEEPING -- the issue path itself is the cost; fix is "
            "engineering, prefetch stays closed until it is cheap"
            if share > 60
            else "TRANSFER-SIDE -- machinery is nearly free, so the cost is the "
            "speculative transfers (bytes + copy-stream contention). Round 6 "
            "already showed bytes alone do not explain it => contention, and "
            "prefetch is RE-OPENABLE behind demand-priority transfers"
            if share < 40
            else "MIXED -- both channels contribute materially"
        )
    )
    # How much of prefetch's hit-rate gain needs no transfer at all?
    g_prot = nb["hr"] - base["hr"]
    g_tot = on["hr"] - base["hr"]
    print()
    print(f"  hit rate: {base['hr']:.4f} -> {nb['hr']:.4f} -> {on['hr']:.4f}")
    if g_tot:
        print(
            f"  => eviction PROTECTION alone delivers {100 * g_prot / g_tot:.0f}% "
            f"of prefetch's hit-rate gain, at zero transfer cost"
        )

print()
print("=" * 100)
print("PHASE 12c -- adaptive vs fixed waves, pinned batch vs varying (Poisson) load")
print("=" * 100)
for shape, suffix in [("PINNED batch=4", "b4"), ("POISSON 2.0 req/s", "poisson")]:
    print(f"\n--- {shape} ---")
    print(
        f"{'cap':6} {'arm':10} {'hit':>6} {'moe_ms':>8} {'TPOT':>8} {'TTFT':>9} "
        f"{'tok/s':>7} {'MB/p':>8} {'2-wave share':>13}"
    )
    for cap in (1843, 3072):
        for arm in ("w1", "w2", "adaptive"):
            c = load(cap, f"c12_{arm}_{suffix}")
            if c is None:
                print(f"{cap:<6} {arm:10} -- not yet complete --")
                continue
            aw = c["aw"]
            two = aw.get("chose_two", {}).get("decode", 0)
            one = aw.get("chose_one", {}).get("decode", 0)
            share = f"{100 * two / (two + one):11.1f}%" if (two + one) else "     fixed"
            print(
                f"{cap:<6} {arm:10} {c['hr']:6.4f} {c['moe']:8.2f} {fmt(c['tpot'])} "
                f"{fmt(c['ttft'], 9, 1)} {fmt(c['thr'], 7, 2)} {c['mb']:8.1f} {share:>13}"
            )
    # The success bar: adaptive must match the better fixed arm per capacity,
    # and beat both under varying load.
    for cap in (1843, 3072):
        cells = {a: load(cap, f"c12_{a}_{suffix}") for a in ("w1", "w2", "adaptive")}
        if not all(cells.values()) or not all(c["tpot"] for c in cells.values()):
            continue
        best_fixed = min(cells["w1"]["tpot"], cells["w2"]["tpot"])
        delta = cells["adaptive"]["tpot"] - best_fixed
        verdict = (
            "BEATS both fixed"
            if delta < -1.0
            else "matches best fixed (config-removal win)"
            if delta < 2.0
            else "WORSE than best fixed"
        )
        print(f"  cap{cap}: adaptive {delta:+.1f} ms TPOT vs best fixed -> {verdict}")

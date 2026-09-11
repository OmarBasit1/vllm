"""Turn a Stage 4 run_ablation.py results.json into markdown tables for the
final report."""
from __future__ import annotations

import argparse
import json


def fmt(x):
    return "-" if x is None else f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    args = ap.parse_args()

    r = json.load(open(args.results))

    print(f"n_samples: {r['n_samples']}")
    print(f"workload_counts: {r['workload_counts']}")
    print(f"horizon_counts: {r['horizon_counts']}")
    print(f"accepted_frac: {r['accepted_frac']:.3f}")
    print()

    models = r["models"]

    print("### Overall top-8 hit-rate by model (test split)\n")
    print("| model | overall | early layers | mid layers | late layers | recall@16 |")
    print("|---|---|---|---|---|---|")
    for name, m in models.items():
        ov = m["overall"]
        r16 = m.get("recall_at_16", {}).get("overall", {}) if m.get("recall_at_16") else {}
        print(
            f"| {name} | {fmt(ov['overall'])} | {fmt(ov['early_layers'])} | "
            f"{fmt(ov['mid_layers'])} | {fmt(ov['late_layers'])} | {fmt(r16.get('overall'))} |"
        )
    print()

    print("### Horizon sweep (top-8 hit-rate, overall layers)\n")
    horizons = sorted({int(k.split("_")[1]) for m in models.values() for k in m if k.startswith("horizon_")})
    header = "| model | " + " | ".join(f"H={h}" for h in horizons) + " |"
    print(header)
    print("|---|" + "---|" * len(horizons))
    for name, m in models.items():
        row = [name]
        for h in horizons:
            key = f"horizon_{h}"
            v = m.get(key)
            row.append(fmt(v["overall"]) if v else "-")
        print("| " + " | ".join(row) + " |")
    print()

    print("### Accepted vs rejected draft tokens (top-8 hit-rate)\n")
    print("| model | accepted | rejected |")
    print("|---|---|---|")
    for name, m in models.items():
        acc = m.get("accepted")
        rej = m.get("rejected")
        print(f"| {name} | {fmt(acc['overall']) if acc else '-'} | {fmt(rej['overall']) if rej else '-'} |")


if __name__ == "__main__":
    main()

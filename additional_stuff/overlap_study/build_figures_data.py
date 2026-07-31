#!/usr/bin/env python
"""Phase 4 data prep: join Phase 2 (real measured overlap_bench.csv) with
Phase 3 (simulated sim_arms.csv) into one JSON payload for the plotting
artifact. Interpolates Phase 2's exposed_ms/overlap_frac (measured at
discrete M grid points) at each arm/capacity's simulated (possibly
fractional) average miss count.
"""

import csv
import json


def load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def bench_lookup(bench_rows, n):
    """Return sorted (M, exposed_ms, overlap_frac, t_c, t_x) tuples for a
    given N, for interpolation."""
    rows = [r for r in bench_rows if int(r["N"]) == n]
    rows.sort(key=lambda r: float(r["M"]))
    return [
        (
            float(r["M"]),
            float(r["exposed_ms"]),
            float(r["overlap_frac"]),
            float(r["t_c_ms"]),
            float(r["t_x_ms"]),
        )
        for r in rows
    ]


def interp(points, m):
    """Linear interpolation of (exposed_ms, overlap_frac) at fractional M."""
    if m <= points[0][0]:
        return points[0][1], points[0][2]
    if m >= points[-1][0]:
        return points[-1][1], points[-1][2]
    for (m0, e0, o0, *_), (m1, e1, o1, *_) in zip(points, points[1:]):
        if m0 <= m <= m1:
            frac = (m - m0) / (m1 - m0) if m1 > m0 else 0.0
            return e0 + frac * (e1 - e0), o0 + frac * (o1 - o0)
    return points[-1][1], points[-1][2]


def build_regime(bench_path, sim_path):
    bench_rows = load_csv(bench_path)
    sim_rows = load_csv(sim_path)

    n_grid = sorted({int(r["n"]) for r in sim_rows})
    capacities = sorted(
        {float(r["capacity_frac"]) for r in sim_rows if r["capacity_frac"]}
    )

    series = {"prefetch_only": {"exposed_ms": [], "overlap_frac": [], "hit_rate": []}}
    for cap in capacities:
        series[f"cap_{int(cap * 100)}"] = {
            "exposed_ms": [],
            "overlap_frac": [],
            "hit_rate": [],
        }

    break_even = []
    t_expert_samples = []

    for n in n_grid:
        points = bench_lookup(bench_rows, n)
        t_c = points[0][3]  # t_c is constant across M rows for a given N
        # per-expert transfer time from the largest-M row (most precise slope)
        m_max, _, _, _, t_x_max = points[-1]
        t_expert = t_x_max / m_max if m_max > 0 else 0.0
        t_expert_samples.append(t_expert)

        a_row = next(
            r for r in sim_rows if int(r["n"]) == n and r["arm"] == "prefetch_only"
        )
        a_avg_needed = float(a_row["avg_needed"])
        a_avg_misses = float(a_row["avg_misses"])
        e, o = interp(points, a_avg_misses)
        series["prefetch_only"]["exposed_ms"].append(e)
        series["prefetch_only"]["overlap_frac"].append(o)
        series["prefetch_only"]["hit_rate"].append(0.0)

        # break-even hit rate: h*(N) = 1 - W(N) / (A(N) * t_expert), clipped
        window = t_c
        needed_transfer_time = a_avg_needed * t_expert
        h_star = (
            1.0 - (window / needed_transfer_time)
            if needed_transfer_time > 0
            else 1.0
        )
        break_even.append(max(0.0, min(1.0, h_star)))

        for cap in capacities:
            b_row = next(
                r
                for r in sim_rows
                if int(r["n"]) == n
                and r["arm"] == "cache_belady"
                and r["capacity_frac"]
                and abs(float(r["capacity_frac"]) - cap) < 1e-9
            )
            avg_misses = float(b_row["avg_misses"])
            hit_rate = float(b_row["hit_rate"])
            e, o = interp(points, avg_misses)
            key = f"cap_{int(cap * 100)}"
            series[key]["exposed_ms"].append(e)
            series[key]["overlap_frac"].append(o)
            series[key]["hit_rate"].append(hit_rate)

    return {
        "n_grid": n_grid,
        "series": series,
        "break_even_hit_rate": break_even,
        "t_expert_ms_avg": sum(t_expert_samples) / len(t_expert_samples),
        "capacities_pct": [int(c * 100) for c in capacities],
    }


def main():
    payload = {
        "prefill": build_regime("overlap_prefill.csv", "sim_prefill.csv"),
        "decode": build_regime("overlap_decode.csv", "sim_decode.csv"),
    }
    with open("figures_data.json", "w") as f:
        json.dump(payload, f, indent=2)
    print("Wrote figures_data.json")
    print(
        "prefill t_expert_ms_avg:", payload["prefill"]["t_expert_ms_avg"],
        " decode:", payload["decode"]["t_expert_ms_avg"],
    )


if __name__ == "__main__":
    main()

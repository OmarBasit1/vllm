#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 5: summarize run_layered_sweep.sh's results into one table.

Reads every `${cfg}_b${batch}.json` bench-client result (ground truth:
TTFT/TPOT/throughput, unaffected by any offloader-internal stats bug) plus
the last "[ExpertCacheOffloader] stats" log line from each server log (a
proxy for total expert-load volume via hit/miss counts -- see PLAN.md sec 8
amendment / PROGRESS.md Phase 4 audit for the known prefill/decode-label
misattribution caveat on layered sub-passes; the AGGREGATE hit/miss totals
used here are not affected by that, only the per-bucket breakdown is).
"""

import argparse
import json
import re
from pathlib import Path

STATS_RE = re.compile(
    r"\[ExpertCacheOffloader\] stats \(pass=(\d+)\) prefill\+decode: "
    r"hits=(\d+) misses=(\d+) prefetch=(\d+) hit_rate=([\d.]+) "
    r"prefetch_ratio=([\d.]+)"
)


def last_stats_line(log_path: Path) -> dict | None:
    if not log_path.exists():
        return None
    best = None
    with open(log_path, errors="replace") as f:
        for line in f:
            m = STATS_RE.search(line)
            if m:
                best = m
    if best is None:
        return None
    pass_n, hits, misses, prefetch, hit_rate, prefetch_ratio = best.groups()
    return {
        "pass": int(pass_n),
        "hits": int(hits),
        "misses": int(misses),
        "prefetch": int(prefetch),
        "hit_rate": float(hit_rate),
        "prefetch_ratio": float(prefetch_ratio),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--exp-dir",
        default="/export3/obasit/ClusterMoE/experiments/exp30_layered_prefill_sweep",
    )
    ap.add_argument(
        "--bytes-per-expert-mib",
        type=float,
        default=9.0,
        help="w13+w2 bf16 bytes/expert on this model, per run_batch_sweep.sh's "
        "expert_cache sizing comment -- used to turn misses into an "
        "approximate load-volume figure.",
    )
    args = ap.parse_args()
    exp_dir = Path(args.exp_dir)
    results_dir = exp_dir / "results"
    logs_dir = exp_dir / "logs"

    rows = []
    for result_path in sorted(results_dir.glob("*.json")):
        cfg_batch = result_path.stem  # e.g. expert_cache_w2_layered_L4_b8
        m = re.match(r"(.+)_b(\d+)$", cfg_batch)
        if not m:
            continue
        cfg, batch = m.group(1), int(m.group(2))
        d = json.loads(result_path.read_text())
        stats = last_stats_line(logs_dir / f"server_{cfg}_b{batch}.log")
        rows.append(
            {
                "cfg": cfg,
                "batch": batch,
                "mean_ttft_ms": d.get("mean_ttft_ms"),
                "p50_ttft_ms": d.get("p50_ttft_ms"),
                "p90_ttft_ms": d.get("p90_ttft_ms"),
                "mean_tpot_ms": d.get("mean_tpot_ms"),
                "p50_tpot_ms": d.get("p50_tpot_ms"),
                "request_throughput": d.get("request_throughput"),
                "output_throughput": d.get("output_throughput"),
                "total_token_throughput": d.get("total_token_throughput"),
                "completed": d.get("completed"),
                "failed": d.get("failed"),
                "hits": stats["hits"] if stats else None,
                "misses": stats["misses"] if stats else None,
                "hit_rate": stats["hit_rate"] if stats else None,
                "load_gb_approx": (
                    round(stats["misses"] * args.bytes_per_expert_mib / 1024, 2)
                    if stats
                    else None
                ),
            }
        )

    rows.sort(key=lambda r: (r["batch"], r["cfg"]))

    cols = [
        "batch",
        "cfg",
        "mean_ttft_ms",
        "p50_ttft_ms",
        "p90_ttft_ms",
        "mean_tpot_ms",
        "p50_tpot_ms",
        "request_throughput",
        "output_throughput",
        "hit_rate",
        "load_gb_approx",
        "completed",
        "failed",
    ]
    widths = {c: max(len(c), *(len(str(r.get(c))) for r in rows)) if rows else len(c) for c in cols}
    header = " | ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-+-".join("-" * widths[c] for c in cols))
    for r in rows:
        print(" | ".join(str(r.get(c)).ljust(widths[c]) for c in cols))

    print(f"\n{len(rows)} configs found in {results_dir}")
    missing_stats = [r["cfg"] + f"_b{r['batch']}" for r in rows if r["hits"] is None]
    if missing_stats:
        print(f"(no ExpertCacheOffloader stats line found for: {missing_stats})")


if __name__ == "__main__":
    main()

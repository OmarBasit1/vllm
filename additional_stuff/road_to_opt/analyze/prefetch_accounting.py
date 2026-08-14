#!/usr/bin/env python
"""ROUND 5 Phase 11a: split the hit-rate metric before measuring prefetch.

A demand miss must be transferred to compute no matter what. Prefetching does
not avoid that transfer -- it moves it earlier, into the shadow of an earlier
layer's compute. The expert is then resident when demanded, so the engine
scores a HIT, with identical PCIe bytes. Turning prefetch on therefore raises
`hit_rate` mechanically, and most of that rise is an accounting artifact.

This script separates the two, using counters `_detailed_stats` already
writes, so "does prefetching help" can be answered on bytes rather than on a
metric that moves for free.

**Counter semantics, checked rather than assumed (Phase 11a's whole point).**
`hits_from_{prefetch,demand,warm}` attribute by the SLOT'S ADMISSION SOURCE
(`slot_source`, set at `_copy_into` and held for the whole residency episode)
-- NOT per hit. So `hits_from_demand` already lumps together the hit that
caused the transfer and every later free reuse of that same episode, and
`hits_from_warm` is a warm-START path (0 in every cell of this study), not
"resident from a prior episode". An earlier draft of this script used
`hits_from_warm` as the no-bytes numerator and read 0.0000 everywhere; that
was the bug this phase exists to catch.

The transfer-honest split comes from the EPISODE counters instead:

  reuse hit (free)      `hits - first_hits`   every hit after the first in a
                                              residency episode: no bytes, the
                                              only kind that is real capacity
  episode-opening hit   `first_hits`          one per residency; its bytes were
                                              moved either on demand (stall) or
                                              by prefetch (overlapped)
  overlapped fraction   `first_hit_prefetch_  of those openings, how many were
                        ratio`                paid for ahead of time
  wasted prefetch       `pf_wasted`/          fetched, evicted before use --
                        `bytes_wasted`        pure loss
  bytes from CPU        `bytes_demand`        the honest cost
                        + `bytes_prefetch`

Run against any cell directory tree containing `*_stats.json`.

Usage:
    python analyze/prefetch_accounting.py <exp_root> [<exp_root> ...]
"""

import argparse
import json
import sys
from pathlib import Path

MB = 1024.0 * 1024.0


def cells(root: Path):
    for p in sorted(root.rglob("*_stats.json")):
        # .../cap1843/<cell>/results/<backend>_stats.json
        try:
            name = p.parents[1].name
        except IndexError:  # pragma: no cover
            name = p.stem
        yield name, p


def summarize(path: Path) -> dict | None:
    d = json.loads(path.read_text())
    bt = d.get("btype", {})
    s = bt.get("decode_only")
    if not s:
        return None
    hits = s.get("hits", 0)
    misses = s.get("misses", 0)
    total = hits + misses
    if total == 0:
        return None
    passes = max(1, s.get("passes", 1))
    b_dem = s.get("bytes_demand", 0)
    b_pf = s.get("bytes_prefetch", 0)
    first_hits = (
        s.get("first_hits_from_prefetch", 0) + s.get("first_hits_from_demand", 0)
    )
    # Every residency episode opens with a transfer; only the hits AFTER that
    # opening cost nothing. That difference -- not any `hits_from_*` field --
    # is the part of the hit rate prefetch cannot inflate for free.
    reuse = max(0, hits - first_hits)
    return {
        "passes": passes,
        "hit_rate": hits / total,
        "reuse_rate": reuse / total,
        "open_rate": first_hits / total,
        "pf_open_ratio": s.get("first_hit_prefetch_ratio", 0.0),
        "mb_per_pass": (b_dem + b_pf) / MB / passes,
        "mb_wasted_per_pass": s.get("bytes_wasted", 0) / MB / passes,
        "pf_issued": s.get("pf_issued_sum", 0),
        "pf_precision": s.get("pf_precision", 0.0),
        "evict_pf_unused": s.get("evictions_of_prefetched_unused", 0),
        "evictions": s.get("evictions", 0),
        "moe_ms": s.get("moe_forward_ms", 0.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    args = ap.parse_args()

    rows = []
    for r in args.roots:
        for name, p in cells(Path(r)):
            got = summarize(p)
            if got:
                rows.append((name, got))
    if not rows:
        print("no decode_only stats found", file=sys.stderr)
        raise SystemExit(1)

    print("decode_only, per-cell. 'reuse' = hits after an episode's opening "
          "transfer:\nthe only part of hit_rate that represents real cache "
          "value and that prefetch\ncannot inflate for free.\n")
    hdr = ("%-26s %8s %8s %8s %8s %9s %9s %7s %7s" %
           ("cell", "hit_rate", "reuse", "open", "pfOpen", "MB/pass",
            "waste/p", "pf_iss", "evPFun"))
    print(hdr)
    print("-" * len(hdr))
    for name, g in rows:
        print("%-26s %8.4f %8.4f %8.4f %8.4f %9.1f %9.2f %7d %7d" % (
            name, g["hit_rate"], g["reuse_rate"], g["open_rate"],
            g["pf_open_ratio"], g["mb_per_pass"], g["mb_wasted_per_pass"],
            g["pf_issued"], g["evict_pf_unused"]))

    base = min(r[1]["mb_per_pass"] for r in rows)
    print("\nBytes-from-CPU is ROUND 5's primary metric "
          f"(best here: {base:.1f} MB/pass):")
    for name, g in rows:
        print("  %-26s %9.1f MB/pass  %+6.1f%% vs best" % (
            name, g["mb_per_pass"], 100.0 * (g["mb_per_pass"] / base - 1.0)))

    print("\nGuide (ROUND 5 Phase 11a):")
    print("  * With prefetch OFF, `pfOpen` and `pf_iss` MUST be 0.")
    print("  * `hit_rate = reuse + open`. Prefetch converts `open` from")
    print("    stalling to overlapped -- it moves `pfOpen`, NOT `reuse`.")
    print("  * A prefetch win must show up as lower MB/pass or higher `reuse`.")
    print("    A rise in `hit_rate` alone is the accounting artifact.")


if __name__ == "__main__":
    main()

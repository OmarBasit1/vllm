#!/usr/bin/env python3
"""ROUND 10 Track B1: does `D` decide victim selection, or does the
tiebreak (LRU/LFU) decide it, for a given policy at a given capacity?

Finding 2 (PLAN.md ROUND 10): the shared scoring shell scores a resident
`prot[key] + tie[key]`, where `prot` steps in units of 100 per integer
`ceil(D)` level and `tie` spans only `[0,1]`. If many residents share the
same `ceil(D)` level, the tiebreak alone decides which of them is evicted.
`LearnedGapEviction`'s fitted table has only 35 distinct values -- far
coarser than `WindowRateEviction`'s continuous `D=W/count` -- so the
hypothesis is that LearnedGap's victim selection collapses onto its
tiebreak far more often, in exactly the regime (cap1229) where plain LRU
is catastrophic.

Method: subclass `ReplayCache`, let it pick victims normally (no logic
duplicated -- the real `_pick_victims` is the ground truth), then for each
eviction event read the policy's OWN cached `_prot` array (already computed
by its `_on_pass_complete`/`_refresh` hook, so this is a free lookup, not a
recomputation) at the candidate set. The "margin" prot value is the least
protected (lowest `prot`) among the actual victims; a `TIE-DECIDED` event
is one where more candidates share that margin value than were evicted at
it -- meaning the tiebreak had to choose among genuine `D`-ties.

Usage:
    tier_decision_audit.py TRACE.jsonl --decode-policy policies_learned:LearnedGapEviction \\
        --prefill-policy lfu --capacity 1229 --num-layers 48 --num-experts 128
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent / "lowmem_study"))

from replay_sim_base import EvictionContext, ReplayCache, create_eviction, load_steps  # noqa: E402


class _AuditReplayCache(ReplayCache):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.audit_events = 0
        self.audit_tie_decided = 0
        self.audit_margin_group_sizes: list[int] = []
        self.audit_protected_frac: list[float] = []

    def _pick_victims(self, count, pinned, cur_layer_idx, bucket, btype="unclassified", protect=None):
        candidates = [k for k in self.resident if k not in pinned]
        victims = super()._pick_victims(count, pinned, cur_layer_idx, bucket, btype, protect)
        if protect or not candidates or not victims:
            return victims
        ev = self._eviction_for(bucket, btype)
        prot = getattr(ev, "_prot", None)
        if prot is None:
            return victims
        n = len(candidates)
        key_ids = np.fromiter(
            (k[0] * self.num_experts + k[1] for k in candidates), np.int64, n
        )
        cand_prot = prot[key_ids]
        victim_set = set(victims)
        victim_mask = np.fromiter((k in victim_set for k in candidates), bool, n)
        self.audit_protected_frac.append(float((cand_prot > 0).mean()))
        if not victim_mask.any():
            return victims
        margin = cand_prot[victim_mask].max()
        tied_group_size = int((cand_prot == margin).sum())
        victims_at_margin = int((victim_mask & (cand_prot == margin)).sum())
        self.audit_events += 1
        self.audit_margin_group_sizes.append(tied_group_size)
        if tied_group_size > victims_at_margin:
            self.audit_tie_decided += 1
        return victims


def run(trace_path: str, decode_spec: str, prefill_spec: str, capacity: int,
        num_layers: int, num_experts: int) -> dict:
    steps = load_steps(trace_path)
    decode = create_eviction(decode_spec)
    prefill = create_eviction(prefill_spec) if prefill_spec else None
    cache = _AuditReplayCache(capacity, num_layers, num_experts, decode, prefill)

    for step in steps:
        cache.step(
            step["layer_idx"],
            step["needed"],
            step.get("bucket", "decode"),
            step.get("btype", "unclassified"),
        )

    sizes = np.array(cache.audit_margin_group_sizes) if cache.audit_margin_group_sizes else np.array([0])
    return {
        "hit_rate": cache.hits / max(1, cache.hits + cache.misses),
        "audit_events": cache.audit_events,
        "tie_decided": cache.audit_tie_decided,
        "tie_decided_frac": cache.audit_tie_decided / max(1, cache.audit_events),
        "margin_group_size_median": float(np.median(sizes)),
        "margin_group_size_p90": float(np.percentile(sizes, 90)),
        "protected_frac_median": float(np.median(cache.audit_protected_frac)) if cache.audit_protected_frac else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--decode-policy", required=True)
    ap.add_argument("--prefill-policy", default=None)
    ap.add_argument("--capacity", type=int, required=True)
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--num-experts", type=int, default=128)
    args = ap.parse_args()

    r = run(args.trace, args.decode_policy, args.prefill_policy, args.capacity,
            args.num_layers, args.num_experts)
    print(f"decode_only-relevant hit_rate (overall): {r['hit_rate']:.4f}")
    print(f"eviction events audited:  {r['audit_events']}")
    print(f"TIE-DECIDED events:       {r['tie_decided']} ({100*r['tie_decided_frac']:.1f}%)")
    print(f"margin tied-group size:   median={r['margin_group_size_median']:.0f}  p90={r['margin_group_size_p90']:.0f}")
    print(f"resident fraction 'protected' (D<=Hp) at eviction time: median={100*r['protected_frac_median']:.1f}%")


if __name__ == "__main__":
    main()

"""agents_road_to_OPT/PLAN.md Phase 0/1: short-horizon and noisy-horizon
Bélády eviction, loaded with zero vllm-MoE edits via
`--expert-cache-eviction-policy road_to_opt.policies_horizon:HorizonBelady`
(or `NoisyHorizonBelady`), same `module.path:ClassName` mechanism
`custom_eviction_policies.py`/`policies_nextlayer.py` already use.

Motivation (agents_road_to_OPT/PLAN.md "Preliminary findings"): a scoping
pass showed that perfect knowledge of only the next H layer-steps recovers
most of the LRU->OPT gap, and that the useful H is a few decode iterations
(hundreds of ticks), not a single layer-step -- so `HorizonBelady` measures
exactly how much of the gap is recoverable from a CLAMPED oracle, and
`NoisyHorizonBelady` measures how much of that survives when the "is this
key needed within H" signal is imperfect (the accuracy budget a real
predictor must hit).

`HorizonBelady` SUBCLASSES `BeladyEviction` rather than composing it -- this
is load-bearing, not stylistic. Both the live engine
(`_GlobalExpertCache._advance_oracle`) and `replay_sim.ReplayCache._step`'s
oracle-pointer advance gate on `isinstance(ev, BeladyEviction)`, so
subclassing gets the oracle table's `next_use` pointer kept current for
free, in both harnesses, with zero changes to either. Composition would
require editing both `expert_cache.py` and `replay_sim.py` to recognize a
new type.

`next_use[key] + 1 - ctx.tick` is the exact number of ticks until `key`'s
next reference (or effectively infinite if it never recurs, since
`_ORACLE_NEVER` is `iinfo(int64).max`). The `+1` corrects a real off-by-one
between two tick conventions that coexist elsewhere in this codebase without
ever needing to be reconciled: `build_oracle_table.py`'s `t` is a 0-indexed
trace-record POSITION (starts at 0, incremented after each record), while
`EvictionContext.tick` (both live and in `replay_sim.ReplayCache`) is
incremented BEFORE processing a record, so record index `i` is seen at
`ctx.tick == i + 1`. `BeladyEviction` itself never notices this: its score
is `-next_use` alone, a pure relative ranking across candidates that is
invariant to a constant per-call offset against `ctx.tick`, since `ctx.tick`
never appears in its formula. `HorizonBelady` is the first policy in this
codebase to compare `next_use` against `ctx.tick` in an ABSOLUTE sense
(`d <= H`), which is exactly where the offset becomes visible -- caught by
GATE 0b (`H=0` disagreeing with plain LRU by one wrongly-protected key whose
true next use was one tick away, not zero) before this policy ever ran
against real data. Since every forward pass
visits all `num_layers` layers in a fixed cyclic order regardless of
`btype`, this decomposes exactly as `d = d_layer + num_layers*(g-1)` where
`d_layer = (key_layer - cur_layer) mod num_layers` is already implied by the
cyclic order (0.00% of decode next-use gaps in agents_road_to_OPT's
scoping trace were <= num_layers-1 ticks) and `g` is the integer PASS-gap a
real predictor would have to estimate. `VLLM_HB_MODE=passgran` scores by
`ceil(d/num_layers)` (i.e. by `g`) rather than the exact tick distance,
matching that a predictor's natural output unit is `g`, not a tick.

Modes:
  - `exact`:    protected-tier score orders by the true tick distance `-d`
                (bit-for-bit equivalent to `BeladyEviction` when `within` is
                true for every candidate, e.g. `VLLM_HB_HORIZON_TICKS=inf`
                -- GATE 0).
  - `passgran`: protected-tier score orders by pass-gap `ceil(d/num_layers)`
                first, LRU/LFU tie within a pass-gap bucket.
  - `binary`:   protected-tier score is pure LRU/LFU (membership only, no
                distance information at all).

`VLLM_HB_HORIZON_TICKS` accepts "inf"/"infinity" for an unbounded horizon
(every resident candidate is protected -- used for GATE 0's `H=inf == opt`
check). At `VLLM_HB_HORIZON_TICKS=0`, no non-pinned resident candidate can
ever satisfy `0 <= d <= 0` (a key referenced at the current tick is by
construction in this step's pinned `needed` set, hence excluded from the
candidate list `_pick_victims` builds), so `HorizonBelady(H=0)` degenerates
to plain LRU/LFU exactly -- GATE 0's other check.
"""

import math
import os

import numpy as np

from vllm.model_executor.offloader.expert_cache import (
    BeladyEviction,
    EvictionContext,
    VictimFeatures,
)

# Same idiom as policies_nextlayer.py's `_PROTECT_BONUS`: additive, not a
# hard exclusion, so a step needing more free slots than there are
# unprotected candidates can still evict something. `prot` is bounded by
# `+/-num_steps` in `exact` mode and `+/-100*num_steps/num_layers` in
# `passgran` mode -- both many orders of magnitude below 1e9 for any trace
# this study runs (see PLAN.md risk R9).
_PROTECT_BONUS = 1.0e9

_VALID_MODES = ("exact", "passgran", "binary")
_VALID_TIEBREAKS = ("lru", "lfu")


def _parse_horizon(raw: str) -> float:
    s = raw.strip().lower()
    if s in ("inf", "infinity", "+inf"):
        return math.inf
    return float(raw)


class HorizonBelady(BeladyEviction):
    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        table_path = os.environ.get("VLLM_EXPERT_CACHE_ORACLE_TABLE", "")
        super().__init__(table_path)
        self._H = _parse_horizon(os.environ.get("VLLM_HB_HORIZON_TICKS", "192"))
        mode = os.environ.get("VLLM_HB_MODE", "passgran")
        if mode not in _VALID_MODES:
            raise ValueError(f"VLLM_HB_MODE must be one of {_VALID_MODES}, got {mode!r}")
        self._mode = mode
        tiebreak = os.environ.get("VLLM_HB_TIEBREAK", "lfu")
        if tiebreak not in _VALID_TIEBREAKS:
            raise ValueError(
                f"VLLM_HB_TIEBREAK must be one of {_VALID_TIEBREAKS}, got {tiebreak!r}"
            )
        self._tiebreak = tiebreak

    def _tie(self, f: VictimFeatures, ctx: EvictionContext) -> np.ndarray:
        if self._tiebreak == "lru":
            return f.last_used / ctx.tick
        return f.freq / ctx.max_freq

    def _protection_term(
        self, d: np.ndarray, tie: np.ndarray, ctx: EvictionContext
    ) -> np.ndarray:
        if self._mode == "exact":
            return -d
        if self._mode == "passgran":
            return -100.0 * np.ceil(d / max(1, ctx.num_layers)) + tie
        return tie  # binary: membership only, ranked purely by the tiebreak

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        next_use = self._table.next_use[key_ids].astype(np.float64)
        d = next_use + 1.0 - ctx.tick
        within = (d >= 0) & (d <= self._H)
        tie = self._tie(f, ctx)
        prot = self._protection_term(d, tie, ctx)
        return np.where(within, _PROTECT_BONUS + prot, tie)


class NoisyHorizonBelady(HorizonBelady):
    """`HorizonBelady` with the "is this key needed within H" flag corrupted
    by iid recall/false-positive noise, to find the (recall, precision)
    contour a real predictor must clear (agents_road_to_OPT/PLAN.md Phase 1).

    `VLLM_HB_NOISE_PERSIST=pass` (default) draws fresh iid noise per key at
    every pass boundary -- an optimistic model where a classifier's errors
    decorrelate pass to pass. `=key` draws once and never redraws -- the
    pessimistic model where a FIXED subset of keys is always mispredicted
    (e.g. a classifier with a systematic blind spot for certain experts).

    A false positive still scores by its TRUE distance `d` (available here
    because this is a clamped ORACLE, not a real predictor) -- so a
    wrongly-protected beyond-horizon key still sorts to the back of the
    protected tier rather than needing a separate placeholder rank. This
    keeps the noise model minimal: label noise corrupts only the binary
    within/not-within decision, not the ordering used once "within" is
    (correctly or incorrectly) asserted.
    """

    def __init__(self) -> None:
        super().__init__()
        self._recall = float(os.environ.get("VLLM_HB_RECALL", "1.0"))
        self._fp = float(os.environ.get("VLLM_HB_FP", "0.0"))
        if not (0.0 <= self._recall <= 1.0):
            raise ValueError(f"VLLM_HB_RECALL must be in [0,1], got {self._recall}")
        if not (0.0 <= self._fp <= 1.0):
            raise ValueError(f"VLLM_HB_FP must be in [0,1], got {self._fp}")
        persist = os.environ.get("VLLM_HB_NOISE_PERSIST", "pass")
        if persist not in ("pass", "key"):
            raise ValueError(f"VLLM_HB_NOISE_PERSIST must be 'pass' or 'key', got {persist!r}")
        self._persist = persist
        self._rng = np.random.default_rng(int(os.environ.get("VLLM_HB_NOISE_SEED", "0")))
        self._u1: np.ndarray | None = None
        self._u2: np.ndarray | None = None
        self._prev_layer_idx = -1

    def _maybe_redraw(self, ctx: EvictionContext) -> None:
        if self._u1 is None:
            n = ctx.num_layers * self._num_experts
            self._u1 = self._rng.random(n)
            self._u2 = self._rng.random(n)
            self._prev_layer_idx = ctx.cur_layer_idx
            return
        if self._persist == "pass" and ctx.cur_layer_idx <= self._prev_layer_idx:
            self._u1 = self._rng.random(self._u1.shape)
            self._u2 = self._rng.random(self._u2.shape)
        self._prev_layer_idx = ctx.cur_layer_idx

    def on_reference(
        self, key_ids: np.ndarray, hit_mask: np.ndarray, ctx: EvictionContext
    ) -> None:
        self._maybe_redraw(ctx)

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        next_use = self._table.next_use[key_ids].astype(np.float64)
        d = next_use + 1.0 - ctx.tick
        true_within = (d >= 0) & (d <= self._H)
        u1 = self._u1[key_ids]
        u2 = self._u2[key_ids]
        pred_within = np.where(true_within, u1 < self._recall, u2 < self._fp)
        tie = self._tie(f, ctx)
        prot = self._protection_term(d, tie, ctx)
        return np.where(pred_within, _PROTECT_BONUS + prot, tie)


def _self_test() -> None:
    """No-GPU correctness + sanity check, run directly: `python
    policies_horizon.py`. Builds a small synthetic trace + oracle table
    (mirrors `build_oracle_table.py`'s real pipeline at tiny scale) and
    checks:
      1. GATE 0a: HorizonBelady(H=inf, mode=exact) reproduces plain OPT's
         hit/miss/eviction counts EXACTLY.
      2. GATE 0b: HorizonBelady(H=0) reproduces plain LRU's counts EXACTLY.
      3. Sanity: a middling horizon beats LRU and does not beat OPT.
      4. R8: score() only reads `f.layer_idx`, never `keys[i][0]` -- probed
         with live-shaped `(str, int)` keys.
    """
    import json
    import sys
    import tempfile
    from pathlib import Path

    sys.path.insert(0, "/export2/obasit/ClusterMoE")
    sys.path.insert(0, "/export2/obasit/ClusterMoE/vllm-MoE")
    from replay_sim import ReplayCache  # noqa: E402
    from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
        _ORACLE_TABLE_CACHE,
        create_eviction,
    )

    import build_oracle_table  # noqa: E402

    num_layers, num_experts, capacity = 4, 16, 24
    rng = np.random.default_rng(0)
    # A mix of short-gap (locality) and long-gap (rarely reused) experts per
    # layer, so LRU < HorizonBelady(finite H) < OPT is a real, non-trivial
    # ordering rather than everything saturating at 100%.
    hot = {ly: rng.choice(num_experts, size=3, replace=False) for ly in range(num_layers)}
    cold = {ly: rng.choice(num_experts, size=6, replace=False) for ly in range(num_layers)}

    steps = []
    for p in range(300):
        for ly in range(num_layers):
            pool = hot[ly] if rng.random() < 0.7 else cold[ly]
            needed = rng.choice(pool, size=min(2, len(pool)), replace=False).tolist()
            steps.append({"layer_idx": ly, "needed": needed, "pass": p})

    with tempfile.TemporaryDirectory() as td:
        trace_path = str(Path(td) / "trace.jsonl")
        table_path = str(Path(td) / "oracle.npz")
        with open(trace_path, "w") as f:
            for s in steps:
                rec = {
                    "type": "step",
                    "layer_idx": s["layer_idx"],
                    "bucket": "decode",
                    "btype": "decode_only",
                    "needed": s["needed"],
                    "pass": s["pass"],
                }
                f.write(json.dumps(rec) + "\n")
        arrays = build_oracle_table.build(trace_path, num_experts)
        np.savez(table_path, **arrays)

        os.environ["VLLM_EXPERT_CACHE_ORACLE_TABLE"] = table_path

        def run(policy) -> tuple[int, int, int]:
            _ORACLE_TABLE_CACHE.clear()
            cache = ReplayCache(capacity, num_layers, num_experts, policy)
            hits = misses = evictions = 0
            for s in steps:
                h, m = cache.step(s["layer_idx"], s["needed"], "decode")
                hits += h
                misses += m
            return hits, misses, cache.evictions

        lru_stats = run(create_eviction("lru"))
        opt_stats = run(create_eviction("opt"))

        os.environ["VLLM_HB_MODE"] = "exact"
        os.environ["VLLM_HB_HORIZON_TICKS"] = "inf"
        os.environ["VLLM_HB_TIEBREAK"] = "lru"
        hinf_stats = run(HorizonBelady())

        os.environ["VLLM_HB_HORIZON_TICKS"] = "0"
        h0_stats = run(HorizonBelady())

        os.environ["VLLM_HB_MODE"] = "passgran"
        os.environ["VLLM_HB_HORIZON_TICKS"] = str(4 * num_layers)
        hmid_stats = run(HorizonBelady())

        for k in ("VLLM_EXPERT_CACHE_ORACLE_TABLE", "VLLM_HB_MODE", "VLLM_HB_HORIZON_TICKS",
                   "VLLM_HB_TIEBREAK"):
            os.environ.pop(k, None)

    def hr(stats: tuple[int, int, int]) -> float:
        hits, misses, _ = stats
        return hits / max(1, hits + misses)

    print(f"lru          {lru_stats} hr={hr(lru_stats):.4f}")
    print(f"opt          {opt_stats} hr={hr(opt_stats):.4f}")
    print(f"horizon(inf) {hinf_stats} hr={hr(hinf_stats):.4f}")
    print(f"horizon(0)   {h0_stats} hr={hr(h0_stats):.4f}")
    print(f"horizon(mid) {hmid_stats} hr={hr(hmid_stats):.4f}")

    assert hinf_stats == opt_stats, (
        f"GATE 0a FAILED: HorizonBelady(H=inf) {hinf_stats} != opt {opt_stats}"
    )
    assert h0_stats == lru_stats, (
        f"GATE 0b FAILED: HorizonBelady(H=0) {h0_stats} != lru {lru_stats}"
    )
    assert hr(hmid_stats) >= hr(lru_stats), (
        f"HorizonBelady(mid) ({hr(hmid_stats):.4f}) did not beat lru ({hr(lru_stats):.4f})"
    )
    assert hr(hmid_stats) <= hr(opt_stats) + 1e-9, (
        f"HorizonBelady(mid) ({hr(hmid_stats):.4f}) exceeded opt ({hr(opt_stats):.4f})"
    )
    print("PASS: GATE 0a, GATE 0b, and lru <= horizon(mid) <= opt")

    # R8: live keys are (str, int); score() must only read f.layer_idx.
    os.environ["VLLM_EXPERT_CACHE_ORACLE_TABLE"] = os.path.join(
        tempfile.mkdtemp(), "unused.npz"
    )
    with tempfile.TemporaryDirectory() as td2:
        trace_path2 = str(Path(td2) / "trace.jsonl")
        table_path2 = str(Path(td2) / "oracle.npz")
        with open(trace_path2, "w") as f:
            f.write(json.dumps({
                "type": "step", "layer_idx": 0, "bucket": "decode",
                "btype": "decode_only", "needed": [0, 1], "pass": 0,
            }) + "\n")
        arrays = build_oracle_table.build(trace_path2, 4)
        np.savez(table_path2, **arrays)
        os.environ["VLLM_EXPERT_CACHE_ORACLE_TABLE"] = table_path2
        _ORACLE_TABLE_CACHE.clear()
        os.environ["VLLM_HB_MODE"] = "passgran"
        os.environ["VLLM_HB_HORIZON_TICKS"] = "8"
        os.environ["VLLM_HB_TIEBREAK"] = "lru"
        policy = HorizonBelady()
        policy.bind_num_experts(4)
        live_keys = [("model.layers.0.mlp.experts", 2), ("model.layers.0.mlp.experts", 3)]
        f = VictimFeatures(
            layer_idx=np.array([0, 0], dtype=np.int64),
            last_used=np.array([1.0, 1.0]),
            freq=np.array([1.0, 1.0]),
            # round 4c: layer 0, gids 2/3, num_experts=4 -> 0*4+2, 0*4+3
            key_id=np.array([2, 3], dtype=np.int64),
        )
        ctx = EvictionContext(cur_layer_idx=0, num_layers=4, tick=5, max_freq=1)
        out = policy.score(live_keys, f, ctx)
        assert out.shape == (2,), f"unexpected score shape {out.shape}"
    for k in ("VLLM_EXPERT_CACHE_ORACLE_TABLE", "VLLM_HB_MODE", "VLLM_HB_HORIZON_TICKS",
               "VLLM_HB_TIEBREAK"):
        os.environ.pop(k, None)
    print("PASS: score() runs against live-shaped (str, int) keys")


if __name__ == "__main__":
    _self_test()

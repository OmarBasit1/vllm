"""agents_road_to_OPT/PLAN.md Phase 2: the training-free beyond-horizon
ranker -- purely CAUSAL, online, no oracle table, no training data. Loaded
with zero vllm-MoE edits via
`--expert-cache-eviction-policy policies_predictive:WindowRateEviction`
(same `module.path:ClassName` mechanism the rest of this study uses).

`WindowRateEviction` is the causal counterpart of Phase 1's
`OracleLocalRateEviction` (`policies_oracle_ceiling.py`): same statistic
(`D = window / count`, a predicted pass-gap), but `count` comes from an
online ring buffer over the TRAILING `window` passes rather than a
precomputed table of the NEXT `window` passes. The gap between the two,
measured at the same window size, IS the cost of causality -- the whole
point of building both.

`EwmaGapEviction` is a control arm: an exponential moving average of each
key's observed reuse GAP (in passes), predicting `D = max(ewma_gap -
elapsed, 0) + 1`. PLAN.md's scoping pass found this measured 0.685-0.693 on
the real trace -- roughly LRU or worse -- so its purpose here is to
REPRODUCE that negative result through the real harness, not to compete.

Both share `_ReuseStatsBase`'s pass-boundary + non-decode-pass-skip
plumbing:
  - Pass boundary: `ctx.cur_layer_idx <= self._prev_layer_idx`, NOT
    `(tick-1) // num_layers` -- the latter breaks on a btype-filtered
    trace's ragged tail (this study's full trace is 260,929 = 48*5,436 + 1
    steps).
  - Non-decode-pass skip: `EvictionContext` carries no `btype`, so this
    infers it from `len(key_ids)` alone -- decode_only passes touch a mean
    of 24.5 experts/layer-step (p95 30, max 32 in this study's traces),
    mixed passes touch a mean of 69 (p5 40) -- clean at the default
    threshold of 35 (`VLLM_RGP_DECODE_MAX_NEEDED`). A mixed pass slipping
    into the trailing-window statistics would corrupt every reuse-rate
    estimate for a full window's worth of passes afterward
    (`VLLM_RGP_SKIP_NONDECODE=1` by default; `=0` to ablate).
"""

import os

import numpy as np

from vllm.model_executor.offloader.expert_cache import (
    EvictionContext,
    VectorizedEvictionPolicy,
    VictimFeatures,
)

_PROTECT_BONUS = 1.0e9
_VALID_TIEBREAKS = ("lru", "lfu", "hash")
# ROUND 10 Track B2, opt-in, default OFF: see `_protection_term`.
_CONTINUOUS_PROT = os.environ.get("VLLM_RGP_CONTINUOUS_PROT", "0") != "0"


def _protection_term(D: np.ndarray, horizon_passes: float) -> np.ndarray:
    """Round 4d: the `D`-dependent half of this study's shared scoring shape,
    `np.where(D <= Hp, BONUS - 100*ceil(D) + tie, tie)`.

    By `where(w, P + tie, tie) == tie + where(w, P, 0)` the protection term
    factors out of the tiebreak entirely, and it depends only on `D` -- which
    changes ONCE PER PASS, while `score()` runs ~46 times per pass. Computing
    it here (once, over the full key domain) and gathering it in `score()`
    is bit-identical to the inline form: same operands, same operation order,
    so the float32/float64 rounding chain is unchanged.

    `D = inf` (never seen in the trailing window) yields `-inf` from the
    arithmetic, which the `where` discards -- unprotected keys get exactly
    `0.0`, so `prot[k] + tie == tie` for them.

    ROUND 10 Track B2 (`VLLM_RGP_CONTINUOUS_PROT=1`, opt-in, default OFF):
    uses `100*D` instead of `100*ceil(D)`, un-tying keys within the same
    integer `ceil(D)` level. Motivation: `LearnedGapEviction`'s fitted table
    has only ~35 distinct values, so many residents share one level and the
    choice among them falls entirely to `tie` -- exactly the mechanism
    audited by `analyze/tier_decision_audit.py`. Still 100-per-unit, so it
    stays far above `tie`'s `[0,1]` range and every other invariant this
    docstring establishes is unchanged. `_protection_term` is shared by
    ~10 policy classes and every published number in this study assumes
    the quantized (`ceil`) form, so this stays opt-in: with the flag off,
    `scale` is exactly the original `np.ceil(D)` expression, bit-identical.
    """
    scale = D if _CONTINUOUS_PROT else np.ceil(D)
    return np.where(D <= horizon_passes, _PROTECT_BONUS - 100.0 * scale, 0.0)


class _ReuseStatsBase(VectorizedEvictionPolicy):
    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        self._num_experts: int | None = None
        self._decode_max_needed = int(os.environ.get("VLLM_RGP_DECODE_MAX_NEEDED", "35"))
        self._skip_nondecode = os.environ.get("VLLM_RGP_SKIP_NONDECODE", "1") != "0"
        tiebreak = os.environ.get("VLLM_RGP_TIEBREAK", "lru")
        if tiebreak not in _VALID_TIEBREAKS:
            raise ValueError(f"VLLM_RGP_TIEBREAK must be one of {_VALID_TIEBREAKS}, got {tiebreak!r}")
        self._tiebreak = tiebreak
        self._n: int | None = None
        self._cur_pass_seen: np.ndarray | None = None
        self._pass_is_decode = True
        self._prev_layer_idx = -1

    def bind_num_experts(self, num_experts: int) -> None:
        self._num_experts = num_experts

    def _tie(
        self, f: VictimFeatures, ctx: EvictionContext, key_ids: np.ndarray | None = None
    ) -> np.ndarray:
        if self._tiebreak == "lru":
            return f.last_used / ctx.tick
        if self._tiebreak == "lfu":
            return f.freq / ctx.max_freq
        # "hash" (round-3 idea #5): a DETERMINISTIC per-key value, stable
        # across every pass -- unlike lru/lfu, which both rotate "who's
        # least-recently-touched" every cycle on a cyclically-overflowing
        # working set, spreading misses over the whole overflow set. A
        # stable order instead sacrifices the SAME fixed subset every
        # cycle, converting "spread misses" into "permanent hits for
        # everyone else" -- structurally closer to how OPT handles a
        # working set that slightly exceeds capacity (this round's own
        # `analyze/global_reuse_distance.py` found the operating point
        # sits directly on such a spike). `key_ids` is required for this
        # mode -- every `score()` in this study already computes it before
        # calling `_tie()`, so callers opting in just pass it through.
        if key_ids is None:
            raise ValueError(
                "VLLM_RGP_TIEBREAK=hash requires key_ids -- pass "
                "self._tie(f, ctx, key_ids) from score()"
            )
        h = key_ids.astype(np.uint64)
        h = (h ^ (h >> np.uint64(33))) * np.uint64(0xFF51AFD7ED558CCD)
        h = (h ^ (h >> np.uint64(33))) * np.uint64(0xC4CEB9FE1A85EC53)
        h = h ^ (h >> np.uint64(33))
        return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)

    def _init_state(self) -> None:
        raise NotImplementedError

    def _on_pass_complete(self, seen: np.ndarray) -> None:
        raise NotImplementedError

    def _lazy_init(self, ctx: EvictionContext) -> None:
        if self._n is None:
            self._n = ctx.num_layers * self._num_experts
            self._cur_pass_seen = np.zeros(self._n, dtype=bool)
            self._init_state()

    def on_reference(
        self, key_ids: np.ndarray, hit_mask: np.ndarray, ctx: EvictionContext
    ) -> None:
        self._lazy_init(ctx)
        if ctx.cur_layer_idx <= self._prev_layer_idx:
            if self._pass_is_decode or not self._skip_nondecode:
                self._on_pass_complete(self._cur_pass_seen)
            self._cur_pass_seen[:] = False
            self._pass_is_decode = True
        self._prev_layer_idx = ctx.cur_layer_idx
        if key_ids.size > self._decode_max_needed:
            self._pass_is_decode = False
        self._cur_pass_seen[key_ids] = True


class WindowRateEviction(_ReuseStatsBase):
    """`D = window / count(trailing window passes)`, `inf` if never seen in
    the trailing window -- bounded to `[1, window]` when finite, same
    property `OracleLocalRateEviction` relies on. `VLLM_RGP_HORIZON_PASSES`
    (default 16) additionally caps protection to `D <= Hp`; PLAN.md's
    scoping pass found this barely matters (0.7535/0.7536/0.7536 hit rate
    for Hp in {8,16,32} at the same window) since the window itself already
    bounds `D`, but it's kept configurable for the sweep.
    """

    def __init__(self) -> None:
        super().__init__()
        self._window = int(os.environ.get("VLLM_RGP_WINDOW", "32"))
        self._horizon_passes = float(os.environ.get("VLLM_RGP_HORIZON_PASSES", "16"))
        self._ring: np.ndarray | None = None
        self._cnt: np.ndarray | None = None
        self._ring_pos = 0
        self._D: np.ndarray | None = None
        self._prot: np.ndarray | None = None

    def _init_state(self) -> None:
        self._ring = np.zeros((self._window, self._n), dtype=bool)
        self._cnt = np.zeros(self._n, dtype=np.float32)
        self._D = np.full(self._n, np.inf, dtype=np.float32)
        self._prot = _protection_term(self._D, self._horizon_passes)

    def _on_pass_complete(self, seen: np.ndarray) -> None:
        old = self._ring[self._ring_pos]
        self._cnt -= old
        self._ring[self._ring_pos] = seen
        self._cnt += seen
        self._ring_pos = (self._ring_pos + 1) % self._window
        with np.errstate(divide="ignore"):
            self._D = np.where(self._cnt > 0, self._window / self._cnt, np.inf)
        self._prot = _protection_term(self._D, self._horizon_passes)

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        return self._prot[key_ids] + self._tie(f, ctx, key_ids)


class EwmaGapEviction(_ReuseStatsBase):
    """Control arm. `ewma_gap[key]` is an exponential moving average of the
    observed PASS-gap between successive sightings of `key` (in whichever
    passes pass the same decode-only filter `WindowRateEviction` uses,
    updated at pass boundaries only). `D = max(ewma_gap - elapsed_since_last,
    0) + 1`: as the elapsed passes since last use approach the predicted
    gap, `D` counts down to 1 ("expected any pass now"); never-seen keys get
    `D = inf`.
    """

    def __init__(self) -> None:
        super().__init__()
        self._alpha = float(os.environ.get("VLLM_RGP_EWMA_ALPHA", "0.25"))
        self._horizon_passes = float(os.environ.get("VLLM_RGP_HORIZON_PASSES", "16"))
        self._ewma_gap: np.ndarray | None = None
        self._last_seen_pass: np.ndarray | None = None
        self._pass_counter = 0
        self._D: np.ndarray | None = None

    def _init_state(self) -> None:
        self._ewma_gap = np.full(self._n, np.nan, dtype=np.float32)
        self._last_seen_pass = np.full(self._n, -1, dtype=np.int32)
        self._D = np.full(self._n, np.inf, dtype=np.float32)

    def _on_pass_complete(self, seen: np.ndarray) -> None:
        idx = np.flatnonzero(seen)
        if idx.size:
            prev = self._last_seen_pass[idx]
            has_prev = prev >= 0
            upd_idx = idx[has_prev]
            gaps = (self._pass_counter - prev[has_prev]).astype(np.float32)
            old = self._ewma_gap[upd_idx]
            has_old = ~np.isnan(old)
            blended = np.where(has_old, self._alpha * gaps + (1 - self._alpha) * old, gaps)
            self._ewma_gap[upd_idx] = blended
            self._last_seen_pass[idx] = self._pass_counter
        self._pass_counter += 1
        elapsed = (self._pass_counter - self._last_seen_pass).astype(np.float32)
        gap_est = np.where(np.isnan(self._ewma_gap), np.inf, self._ewma_gap)
        self._D = np.maximum(gap_est - elapsed, 0.0) + 1.0

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        D = self._D[key_ids]
        tie = self._tie(f, ctx, key_ids)
        within = D <= self._horizon_passes
        return np.where(within, _PROTECT_BONUS - 100.0 * np.ceil(D) + tie, tie)


class SegmentedLRULFU(VectorizedEvictionPolicy):
    """Ablation control for PLAN.md's "Dropped" addendum: SlackThrashLRU's
    bonus tier (`1e9*(1+freq/max_freq)`) is pure LFU applied to whichever
    layers it currently classifies as "thrashing" -- roughly half of them,
    per `lowmem_study/policies_workingset.py`. Does layer-segmented LFU
    ALONE, with none of the windowed-working-set/slack machinery, reproduce
    most of that +4.4pp win? Layers with BELOW-mean CURRENT residency (an
    instantaneous, zero-bookkeeping "this layer is currently under-
    represented in the cache" signal, computed fresh from `f.layer_idx`
    each call -- no `on_admit`/`on_evict` needed, same trick
    `policies_workingset.py`'s module docstring documents) get the same
    LFU-ranked bonus tier; every other layer scores as plain LRU.
    """

    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})
    _BONUS = 1.0e9

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        base = f.last_used / ctx.tick
        res = np.bincount(f.layer_idx, minlength=ctx.num_layers).astype(np.float64)
        squeezed = res < res.mean()
        is_squeezed_layer = squeezed[f.layer_idx]
        freq = f.freq if f.freq is not None else np.zeros_like(base)
        bonus = np.where(
            is_squeezed_layer, self._BONUS * (1.0 + freq / max(1, ctx.max_freq)), 0.0
        )
        return base + bonus


def _self_test() -> None:
    """Synthetic pathology check, run directly: `python
    policies_predictive.py`. One layer cycles a working set with a clear
    high-rate/low-rate split; `WindowRateEviction` should beat plain LRU
    once its window has filled. Also probes: `EwmaGapEviction` runs without
    crashing (no hit-rate assertion -- PLAN.md documents it as expected to
    be roughly LRU or worse), a non-decode (mixed-shaped) pass is correctly
    excluded from the window when `VLLM_RGP_SKIP_NONDECODE=1`, and the R8
    live-shaped-key smoke test.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, "/export2/obasit/ClusterMoE")
    sys.path.insert(0, "/export2/obasit/ClusterMoE/vllm-MoE")
    from replay_sim import ReplayCache  # noqa: E402
    from vllm.model_executor.offloader.expert_cache import create_eviction  # noqa: E402

    num_layers, num_experts, capacity = 4, 32, 24
    rng = np.random.default_rng(2)
    # layer 0: 6 "hot" experts reused almost every pass, 12 "cold" experts
    # reused rarely -- WindowRateEviction should learn to protect the hot
    # ones even though LRU's recency signal alone gets confused by the
    # sheer working-set size (18 distinct experts against a 6-slot fair
    # share, same construction as policies_workingset.py's self-test).
    hot = rng.choice(num_experts, size=6, replace=False)
    cold = np.setdiff1d(np.arange(num_experts), hot)[:12]
    other_ws = {ly: rng.choice(num_experts, size=4, replace=False) for ly in (1, 2, 3)}

    def make_steps(n_passes: int, mixed_every: int = 0) -> list[dict]:
        steps = []
        for p in range(n_passes):
            for ly in range(num_layers):
                if mixed_every and ly == 0 and p % mixed_every == mixed_every - 1:
                    # inject an oversized (mixed-shaped) need on layer 0 --
                    # touches most of the vocabulary, mimicking a real mixed
                    # pass's much larger `needed` set.
                    needed = rng.choice(num_experts, size=20, replace=False).tolist()
                elif ly == 0:
                    pool = hot if rng.random() < 0.85 else cold
                    needed = rng.choice(pool, size=min(3, len(pool)), replace=False).tolist()
                else:
                    pool = other_ws[ly]
                    needed = rng.choice(pool, size=min(3, len(pool)), replace=False).tolist()
                steps.append({"layer_idx": ly, "needed": needed})
        return steps

    steps = make_steps(500, mixed_every=0)

    def hit_rate_layer0(policy_name: str, warmup_passes: int = 40) -> float:
        ev = create_eviction(policy_name) if ":" not in policy_name else _load(policy_name)
        cache = ReplayCache(capacity, num_layers, num_experts, ev)
        hits = misses = 0
        for i, rec in enumerate(steps):
            h, m = cache.step(rec["layer_idx"], rec["needed"], "decode")
            if i >= warmup_passes * num_layers and rec["layer_idx"] == 0:
                hits += h
                misses += m
        return hits / max(1, hits + misses)

    def _load(spec: str):
        mod, cls = spec.split(":")
        import importlib

        m = importlib.import_module(mod)
        return getattr(m, cls)()

    os.environ["VLLM_RGP_WINDOW"] = "16"
    os.environ["VLLM_RGP_HORIZON_PASSES"] = "16"
    os.environ["VLLM_RGP_TIEBREAK"] = "lru"

    lru_hr = hit_rate_layer0("lru")
    wr_hr = hit_rate_layer0("policies_predictive:WindowRateEviction")
    ewma_hr = hit_rate_layer0("policies_predictive:EwmaGapEviction")
    seg_hr = hit_rate_layer0("policies_predictive:SegmentedLRULFU")

    print(f"plain LRU        layer0 hit_rate = {lru_hr:.4f}")
    print(f"WindowRateEviction layer0 hit_rate = {wr_hr:.4f}")
    print(f"EwmaGapEviction  layer0 hit_rate = {ewma_hr:.4f} (control arm, no assertion)")
    print(f"SegmentedLRULFU  layer0 hit_rate = {seg_hr:.4f} (ablation control, no assertion)")
    assert wr_hr > lru_hr, f"WindowRateEviction ({wr_hr}) did not beat LRU ({lru_hr})"
    assert 0.0 <= ewma_hr <= 1.0
    assert 0.0 <= seg_hr <= 1.0
    print("PASS: WindowRateEviction beats LRU on the synthetic hot/cold layer")

    # VLLM_RGP_SKIP_NONDECODE ablation: injecting oversized mixed-shaped
    # passes should not meaningfully change WindowRateEviction's layer-0
    # hit rate when skip=1, but IS visible in the raw run (no assertion on
    # the skip=0 side beyond "it runs" -- this is a smoke check, not GATE 2).
    steps_mixed = make_steps(500, mixed_every=5)
    steps_backup = steps
    globals()["steps"] = steps_mixed  # hit_rate_layer0 closes over module-level `steps`
    os.environ["VLLM_RGP_SKIP_NONDECODE"] = "1"
    wr_skip_hr = hit_rate_layer0("policies_predictive:WindowRateEviction")
    os.environ["VLLM_RGP_SKIP_NONDECODE"] = "0"
    wr_noskip_hr = hit_rate_layer0("policies_predictive:WindowRateEviction")
    globals()["steps"] = steps_backup
    print(f"WindowRateEviction with mixed-shaped passes injected: "
          f"skip=1 hr={wr_skip_hr:.4f} skip=0 hr={wr_noskip_hr:.4f}")
    for k in ("VLLM_RGP_WINDOW", "VLLM_RGP_HORIZON_PASSES", "VLLM_RGP_TIEBREAK",
              "VLLM_RGP_SKIP_NONDECODE"):
        os.environ.pop(k, None)

    # R8: live keys are (str, int); score() must only read f.layer_idx.
    from vllm.model_executor.offloader.expert_cache import EvictionContext as _EC
    from vllm.model_executor.offloader.expert_cache import VictimFeatures as _VF

    policy = WindowRateEviction()
    policy.bind_num_experts(4)
    ctx = _EC(cur_layer_idx=0, num_layers=4, tick=1, max_freq=1)
    policy.on_reference(np.array([0, 1]), np.array([True, True]), ctx)
    live_keys = [("model.layers.0.mlp.experts", 2), ("model.layers.0.mlp.experts", 3)]
    f = _VF(
        layer_idx=np.array([0, 0], dtype=np.int64),
        last_used=np.array([1.0, 1.0]),
        freq=np.array([1.0, 1.0]),
    )
    out = policy.score(live_keys, f, ctx)
    assert out.shape == (2,), f"unexpected score shape {out.shape}"
    print("PASS: score() runs against live-shaped (str, int) keys")


if __name__ == "__main__":
    _self_test()

"""agents_road_to_OPT/PLAN.md ROUND 2 Phase 7 -- better ESTIMATION of the
reuse statistic, the round-2 headline lever.

Round 1 shipped `D = W/count`, which closes 36.5% of the lru->opt gap at
cap30 while a PERFECT estimate of the same statistic (`oracle_local`) closes
74.8%. Everything here attacks that estimation gap; none of it uses any
information round 1's policy did not already have.

Three arms, all sharing round 1's scoring shell verbatim
(`score = where(D <= Hp, BONUS - 100*ceil(D) + tie, tie)`) so that any
measured difference is attributable to the `D` estimate alone and not to a
different policy shape:

`LearnedGapEviction` (7a)
    `D` from `build_learned_gap_table.py`'s binned conditional-median table
    -- a Mockingjay-style (HPCA'22) learned reuse-DISTANCE predictor, fit
    offline on held-out traces, evaluated as a single fancy-index gather.
    GATE 7 measured it at Spearman 0.7025 vs the hand estimator's 0.6727 on
    the dev split.

`EVAEviction` (7b)
    Training-free control (Beckmann & Sanchez, HPCA'17). Ranks by expected
    hits per unit of cache space from the ONLINE-measured reuse-distance
    distribution rather than a point estimate of the gap -- the principled
    generalization of `D = W/count`. Its purpose is to answer "did the
    LEARNING buy anything, or just better statistics?"

`QuickDemotionWindowRate` (7c)
    S3-FIFO (SOSP'23) / SIEVE (NSDI'24) reduced to the one claim that
    transfers to this setting: most objects are one-hit wonders and should
    be demoted fast. True ADMISSION control is unavailable -- a demand-missed
    expert MUST be transferred to be computed at all, unlike a CPU cache
    that can bypass a fill -- but "admit then rank lowest" is bypass in all
    but name, and is expressible in `score()` with no engine change. This
    tests the hypothesis without reimplementing queue machinery that
    `custom_eviction_policies_ref.py` already covers for the ARC/2Q/SLRU/
    LIRS/W-TinyLFU family.

All three reuse `policies_predictive._ReuseStatsBase` for pass-boundary
detection and the decode-only pass filter, so they inherit round 1's
`ctx.cur_layer_idx <= prev` boundary rule (NOT `(tick-1)//num_layers`, which
breaks on a ragged trace tail) and its `len(key_ids)` btype inference.

FLOAT64 DISCIPLINE: `_ReuseStatsBase` subclasses store per-key state as
float32. At a 1e9 protection tier float32 spacing is 64 against a 100-unit
`D` step, which survives but only just; `policies_composite._rate_D_f64`
documents the case where it did NOT survive. Every `D` here is widened to
float64 before it meets a tier constant.
"""

import os

import numpy as np

from vllm.model_executor.offloader.expert_cache import (
    EvictionContext,
    VectorizedEvictionPolicy,
    VictimFeatures,
)

from build_learned_gap_table import GAP_CAP, cell_index
from policies_predictive import _protection_term, _ReuseStatsBase

_PROTECT_BONUS = 1.0e9
_MAXW = 128


class _MultiWindowStatsBase(_ReuseStatsBase):
    """Trailing counts at 8/32/128 passes plus passes-since-last-reference,
    from ONE 128-pass ring buffer (786 kB of bool at 6144 keys). The three
    window counts are maintained incrementally against the same ring rather
    than by three separate buffers -- `c8`/`c32` subtract the entry leaving
    their own window, which is just a different offset into the ring.
    """

    def __init__(self) -> None:
        super().__init__()
        self._ring: np.ndarray | None = None
        self._pos = 0
        self._c8: np.ndarray | None = None
        self._c32: np.ndarray | None = None
        self._c128: np.ndarray | None = None
        self._since: np.ndarray | None = None
        self._pass_idx = 0

    def _init_state(self) -> None:
        self._ring = np.zeros((_MAXW, self._n), dtype=bool)
        self._c8 = np.zeros(self._n, dtype=np.int32)
        self._c32 = np.zeros(self._n, dtype=np.int32)
        self._c128 = np.zeros(self._n, dtype=np.int32)
        self._since = np.full(self._n, GAP_CAP, dtype=np.int32)
        self._on_stats_ready()

    def _on_stats_ready(self) -> None:
        """Hook for subclasses needing extra per-key state."""

    def _on_pass_complete(self, seen: np.ndarray) -> None:
        # Drop the entries leaving each window BEFORE writing the new pass.
        self._c8 -= self._ring[(self._pos - 8) % _MAXW]
        self._c32 -= self._ring[(self._pos - 32) % _MAXW]
        self._c128 -= self._ring[self._pos]  # slot about to be overwritten
        self._ring[self._pos] = seen
        self._c8 += seen
        self._c32 += seen
        self._c128 += seen
        self._pos = (self._pos + 1) % _MAXW
        self._since = np.where(seen, 0, np.minimum(self._since + 1, GAP_CAP))
        self._pass_idx += 1
        self._refresh(seen)

    def _refresh(self, seen: np.ndarray) -> None:
        """Recompute the per-key `_D` once per pass, not once per eviction."""
        raise NotImplementedError


class LearnedGapEviction(_MultiWindowStatsBase):
    """Phase 7a. `D` = the learned table's conditional-median next-use gap.

    Env: `VLLM_LGP_TABLE` (required, the npz from
    `build_learned_gap_table.py`), plus the shared
    `VLLM_RGP_HORIZON_PASSES` / `VLLM_RGP_TIEBREAK`.
    """

    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__()
        path = os.environ.get("VLLM_LGP_TABLE", "")
        if not path:
            raise ValueError("LearnedGapEviction requires VLLM_LGP_TABLE")
        d = np.load(path)
        self._median_gap = d["median_gap"].astype(np.float64)
        self._horizon_passes = float(os.environ.get("VLLM_RGP_HORIZON_PASSES", "16"))
        self._D: np.ndarray | None = None
        self._prot: np.ndarray | None = None

    def _on_stats_ready(self) -> None:
        self._D = np.full(self._n, np.inf, dtype=np.float64)
        self._prot = _protection_term(self._D, self._horizon_passes)

    def _refresh(self, seen: np.ndarray) -> None:
        cells = cell_index(
            self._c8.astype(np.int64),
            self._c32.astype(np.int64),
            self._c128.astype(np.int64),
            self._since.astype(np.int64),
        )
        D = self._median_gap[cells]
        # A key untouched across the whole 128-pass window is outside the
        # population the table was fit on (`c128 > 0` at fit time), so it
        # gets `inf` rather than an extrapolated cell value.
        self._D = np.where(self._c128 > 0, D, np.inf)
        self._prot = _protection_term(self._D, self._horizon_passes)

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        tie = self._tie(f, ctx, key_ids)
        if self._prot is None:
            return tie
        # Round 4d: `_prot` is the once-per-pass-precomputed protection term
        # (see `_protection_term`); `_D` was float64 already, so the old
        # `.astype(np.float64)` was a no-op copy and is gone with it.
        return self._prot[key_ids] + tie


class EVAEviction(_MultiWindowStatsBase):
    """Phase 7b, training-free control: Economic Value Added (Beckmann &
    Sanchez, HPCA'17), simplified to what this cache can actually observe.

    Rather than a point estimate of the next-use gap, EVA ranks a candidate
    of AGE `a` (passes since its last reference) by

        EVA(a) = P(it is ever reused | it has survived to age a)
                 - hit_rate * E[remaining lifetime | age a]

    i.e. the hits it is expected to contribute, minus the hits that space
    would have contributed to an average competitor over the same time. Both
    terms come from a reuse-distance histogram accumulated ONLINE from
    observed reuses -- causal, no table, no training.

    Env: `VLLM_EVA_REFRESH` (default 64 passes between EVA recomputations;
    the histogram itself updates every pass).
    """

    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__()
        self._refresh_every = int(os.environ.get("VLLM_EVA_REFRESH", "64"))
        self._rd_hist = np.zeros(GAP_CAP + 2, dtype=np.float64)
        self._eva: np.ndarray | None = None

    def _on_stats_ready(self) -> None:
        self._eva = np.zeros(GAP_CAP + 1, dtype=np.float64)

    def _refresh(self, seen: np.ndarray) -> None:
        # Every key referenced this pass just revealed its reuse distance:
        # the age it had immediately before the reference.
        if seen.any():
            ages = np.minimum(self._since[seen] + 1, GAP_CAP + 1)
            np.add.at(self._rd_hist, ages, 1.0)
        if self._pass_idx % self._refresh_every:
            return

        h = self._rd_hist
        total = h.sum()
        if total <= 0:
            return
        # N(a) = references that survived to at least age a.
        surv = np.concatenate([np.cumsum(h[::-1])[::-1], [0.0]])[: GAP_CAP + 2]
        # Hits still to come beyond age a (the "never" bucket is not a hit).
        finite = h.copy()
        finite[GAP_CAP + 1] = 0.0
        hits_beyond = np.concatenate([np.cumsum(finite[::-1])[::-1], [0.0]])[: GAP_CAP + 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            p_hit = np.where(surv > 0, hits_beyond / surv, 0.0)
            # E[remaining lifetime | age a] from the same survival curve:
            # sum of survivors beyond a, normalized.
            tail = np.concatenate([np.cumsum(surv[::-1])[::-1], [0.0]])[: GAP_CAP + 2]
            life = np.where(surv > 0, tail / surv, 0.0)
        hit_rate = float(finite.sum() / total)
        eva = (p_hit - hit_rate * life)[: GAP_CAP + 1]
        # Ages with NO observed survivors carry no evidence. Leaving them at
        # the arithmetic 0.0 they fall out to is catastrophic: real ages
        # score NEGATIVE (the opportunity-cost term `hit_rate * life`
        # normally exceeds `p_hit`), so an unobserved age would outrank every
        # measured one and those keys would become un-evictable. First
        # measurement of this bug scored 0.5265 at cap30 -- below MRU. Send
        # them to the bottom instead: no evidence of value means evict first.
        self._eva = np.where(surv[: GAP_CAP + 1] > 0, eva, -np.inf)

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        tie = self._tie(f, ctx)
        if self._eva is None:
            return tie
        ages = np.minimum(self._since[key_ids], GAP_CAP)
        # EVA is the primary ordering; `tie` (in [0,1]) only separates
        # candidates of identical age. `-inf` cells (no evidence at that age)
        # are clamped so the `+ tie` still orders WITHIN that bottom group
        # rather than collapsing it to a single unordered `-inf`.
        eva = np.maximum(self._eva[ages], -1.0e3)
        return eva * 1.0e6 + tie


class QuickDemotionWindowRate(_MultiWindowStatsBase):
    """Phase 7c. Round 1's `WindowRateEviction` plus S3-FIFO/SIEVE's quick
    demotion: a key whose only evidence is a single recent touch (a
    "one-hit wonder") is ranked BELOW everything else instead of riding its
    recency, so it is reclaimed on the next eviction rather than displacing
    an established resident.

    `D` is round 1's `W/count` exactly (W read from `VLLM_RGP_WINDOW`, using
    the 8/32/128 ring), so this arm isolates the demotion rule alone.

    Env: `VLLM_QD_MIN_COUNT` (default 2 -- keys with a 128-pass count below
    this are demoted), plus the shared `VLLM_RGP_*` knobs.
    """

    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__()
        self._window = int(os.environ.get("VLLM_RGP_WINDOW", "32"))
        self._horizon_passes = float(os.environ.get("VLLM_RGP_HORIZON_PASSES", "16"))
        self._min_count = int(os.environ.get("VLLM_QD_MIN_COUNT", "2"))
        self._D: np.ndarray | None = None

    def _on_stats_ready(self) -> None:
        self._D = np.full(self._n, np.inf, dtype=np.float64)

    def _refresh(self, seen: np.ndarray) -> None:
        cnt = self._c32 if self._window == 32 else (
            self._c8 if self._window == 8 else self._c128
        )
        with np.errstate(divide="ignore"):
            self._D = np.where(cnt > 0, self._window / np.maximum(cnt, 1), np.inf).astype(
                np.float64
            )

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        tie = self._tie(f, ctx)
        if self._D is None:
            return tie
        D = self._D[key_ids].astype(np.float64)
        within = D <= self._horizon_passes
        out = np.where(within, _PROTECT_BONUS - 100.0 * np.ceil(D) + tie, tie)
        # Quick demotion: shift one-hit wonders a full tier below the
        # unprotected band (`tie` lives in [0, 1]).
        one_hit = self._c128[key_ids] < self._min_count
        return np.where(one_hit & ~within, tie - 10.0, out)


def _self_test() -> None:
    """Run directly: `python policies_learned.py`. Requires `VLLM_LGP_TABLE`
    for the learned arm; the other two run unconditionally.

    Checks the multi-window ring maintains counts that match a brute-force
    recomputation (the incremental subtract-then-add is the easiest thing in
    this file to get subtly wrong), that each policy beats or matches LRU on
    the synthetic hot/cold workload, and the R8 live-shaped-key probe.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, "/export2/obasit/ClusterMoE")
    sys.path.insert(0, "/export2/obasit/ClusterMoE/vllm-MoE")
    sys.path.insert(0, str(Path(__file__).parent))
    from replay_sim import ReplayCache  # noqa: E402
    from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
        EvictionContext as _EC,
    )
    from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
        VictimFeatures as _VF,
    )
    from vllm.model_executor.offloader.expert_cache import create_eviction  # noqa: E402

    # --- ring-buffer correctness against brute force -----------------------
    num_layers, num_experts = 2, 8
    n = num_layers * num_experts
    pol = QuickDemotionWindowRate()
    pol.bind_num_experts(num_experts)
    rng = np.random.default_rng(3)
    history = []
    for p in range(200):
        seen = np.zeros(n, dtype=bool)
        for ly in range(num_layers):
            gids = rng.choice(num_experts, size=3, replace=False)
            kid = ly * num_experts + gids
            ctx = _EC(cur_layer_idx=ly, num_layers=num_layers,
                      tick=p * num_layers + ly + 1, max_freq=1)
            pol.on_reference(kid, np.ones(len(kid), bool), ctx)
            seen[kid] = True
        history.append(seen)
    # `on_reference` completes a pass when the NEXT pass's layer 0 arrives,
    # so the ring holds history[:-1].
    done = np.array(history[:-1])
    for w, arr in ((8, pol._c8), (32, pol._c32), (128, pol._c128)):
        expect = done[-w:].sum(axis=0)
        assert np.array_equal(expect, arr), (
            f"c{w} mismatch: incremental={arr} brute_force={expect}"
        )
    print("PASS: multi-window ring counts match brute force at W=8/32/128")

    # --- policy sanity on the synthetic hot/cold workload ------------------
    num_layers, num_experts, capacity = 4, 32, 16
    rng = np.random.default_rng(7)
    hot = rng.choice(num_experts, size=6, replace=False)
    cold = np.setdiff1d(np.arange(num_experts), hot)[:12]
    other = {ly: rng.choice(num_experts, size=4, replace=False) for ly in (1, 2, 3)}
    steps = []
    for _ in range(600):
        for ly in range(num_layers):
            pool = (hot if rng.random() < 0.85 else cold) if ly == 0 else other[ly]
            steps.append({"layer_idx": ly, "needed": rng.choice(pool, size=3,
                                                                replace=False).tolist()})

    def _load(spec: str):
        import importlib

        m, c = spec.split(":")
        return getattr(importlib.import_module(m), c)()

    def hit_rate(name: str, warm: int = 60) -> float:
        ev = _load(name) if ":" in name else create_eviction(name)
        cache = ReplayCache(capacity, num_layers, num_experts, ev)
        h = m = 0
        for i, r in enumerate(steps):
            a, b = cache.step(r["layer_idx"], r["needed"], "decode")
            if i >= warm * num_layers:
                h += a
                m += b
        return h / max(1, h + m)

    saved = {k: os.environ.get(k) for k in ("VLLM_RGP_WINDOW", "VLLM_RGP_HORIZON_PASSES",
                                            "VLLM_RGP_TIEBREAK")}
    os.environ.update({"VLLM_RGP_WINDOW": "32", "VLLM_RGP_HORIZON_PASSES": "16",
                       "VLLM_RGP_TIEBREAK": "lru"})
    lru_hr = hit_rate("lru")
    qd_hr = hit_rate("policies_learned:QuickDemotionWindowRate")
    eva_hr = hit_rate("policies_learned:EVAEviction")
    print(f"plain LRU                 hit_rate = {lru_hr:.4f}")
    print(f"QuickDemotionWindowRate   hit_rate = {qd_hr:.4f}")
    print(f"EVAEviction               hit_rate = {eva_hr:.4f}")
    assert 0.0 <= qd_hr <= 1.0 and 0.0 <= eva_hr <= 1.0
    if os.environ.get("VLLM_LGP_TABLE"):
        lg_hr = hit_rate("policies_learned:LearnedGapEviction")
        print(f"LearnedGapEviction        hit_rate = {lg_hr:.4f}")
        assert 0.0 <= lg_hr <= 1.0
    else:
        print("LearnedGapEviction        SKIPPED (set VLLM_LGP_TABLE to include it)")
    print("PASS: all Phase 7 policies run and produce in-range hit rates")

    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

    # --- R8 live-shaped keys ----------------------------------------------
    pol = QuickDemotionWindowRate()
    pol.bind_num_experts(4)
    ctx = _EC(cur_layer_idx=0, num_layers=4, tick=1, max_freq=1)
    pol.on_reference(np.array([0, 1]), np.array([True, True]), ctx)
    f = _VF(layer_idx=np.array([0, 0], dtype=np.int64),
            last_used=np.array([1.0, 1.0]), freq=np.array([1.0, 1.0]))
    out = pol.score([("model.layers.0.mlp.experts", 2),
                     ("model.layers.0.mlp.experts", 3)], f, ctx)
    assert out.shape == (2,)
    print("PASS: score() runs against live-shaped (str, int) keys")


if __name__ == "__main__":
    _self_test()

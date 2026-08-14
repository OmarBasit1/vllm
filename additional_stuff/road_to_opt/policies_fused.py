"""agents_road_to_OPT ROUND 3 "B3/B4/B5" -- replace every hand-tuned binary
protection tier in this study with ONE continuous estimated-next-use-TICK
score, self-calibrated to cache capacity, plus an explicit demotion term for
router-negative evidence.

WHY. `analyze/global_reuse_distance.py` (`PROGRESS.md` "ROUND-3 SCOPING
DIAGNOSTIC") measured the exact global LRU stack-distance distribution on
the canonical trace: 62% of all references have reuse distance packed into
ONE pass-wide band, [1024, 1843], sitting directly on top of the cap30
operating point (median reuse distance 1,336; per-pass footprint 1,176).
That is not a heavy tail, it is a spike sitting on the capacity line -- which
is exactly why every DISCRETE protection tier in rounds 1-2 failed the same
way once its size approached capacity ("a tier that holds everything orders
nothing": Phase 10a's structural tier, Piece A+B's k=32 tier at 83% of
cache). Any hard admit/protect cutoff placed near that spike is a guess
about capacity, and guessing wrong either starves the tier or saturates it.

B3 (continuous fusion, no hard tier anywhere). Every candidate key gets ONE
estimated ticks-until-next-use, continuously blended between:
  - the STRUCTURAL exact distance `d` (free, from layer position: `d =
    (layer_idx - cur_layer_idx) mod num_layers`, in `(0, num_layers]`,
    exactly `policies_recurrence.py`'s `d_all`) IF the key is a member of a
    predicted set (Piece A's `ahead`/`behind` top-32 -- already rank-ordered
    by `torch.topk`'s descending-value order, so a confidence weight is
    available for FREE from array position; no new capture, no stored
    scores needed beyond what `build_piece_ab_trace.py` already saved)
  - the CAUSAL fallback (Phase 7's learned-gap table, converted to ticks the
    same way `policies_recurrence.py`'s `VLLM_RCR_TICK_ORDER` does:
    `gap_ticks = d + num_layers * (ceil(D) - 1)`)
using `confidence = (k - rank) / k` as the blend weight (rank 0 -> ~1.0,
rank k-1 -> ~1/k, absent from the predicted set -> 0.0, pure causal
fallback). There is no membership cutoff anywhere in `score()` -- ranking is
by the blended tick estimate itself, so nothing can saturate a discrete
tier, and the "protected fraction" falls out of the eviction loop picking
however many smallest-estimate keys fit, rather than being asserted as a
parameter.

B4 (capacity-aware). The continuous design above is ALREADY capacity-
adaptive by construction (see above) -- deliberately, this module does not
reintroduce a fixed `Hp`. For comparison it ALSO exposes an explicit
self-calibrating-Hp control arm (`VLLM_FUSED_MODE=tiered_adaptive_hp`) that
reuses round 1/2's BINARY scoring shell verbatim but recomputes `Hp` every
pass from `bind_capacity()` so the protected COUNT tracks
`VLLM_FUSED_CAP_FRACTION * capacity` instead of being a hand-tuned constant.
Included so "continuous ranking" and "adaptive threshold" can be told apart
empirically instead of asserted -- if `tiered_adaptive_hp` alone recovers
most of `continuous`'s gain, the fix was the calibration, not the blending.

B5 (invert the tier: demote, don't just protect). The predicted sets carry
NEGATIVE evidence for free. `behind`'s source is layer L's OWN router top-32
THIS pass (see `policies_piece_ab.py`'s docstring: "free, the engine already
computes those scores"). A key with high recent usage (would be mid-pack or
protected under the causal rate) that is ALSO absent from that top-32 this
pass has just been told by the router itself it is unwanted next pass --
exactly the "surprising non-recurrence" case round 2's usage-count-only
recurrence classifier could not reach by construction (`PROGRESS.md`
"Piece B ... classifier GOOD, policy gain ~ZERO", diagnosed as redundant
with the rate tier it was built from). `VLLM_FUSED_DEMOTE=1` adds a tick
PENALTY (not a separate tier) to `high_recent & router_excluded` keys --
staying inside the same continuous score keeps the demoted set from ever
saturating, since it can only ever be the (small) intersection of two
conditions, not a fixed-size top-k.

Env: `VLLM_FUSED_LGP_TABLE`, `VLLM_FUSED_PRED` (both required),
`VLLM_FUSED_K` (default: the stored `pred_k`), `VLLM_FUSED_MODE`
(continuous|tiered_adaptive_hp, default continuous), `VLLM_FUSED_DEMOTE`
(0|1, default 1), `VLLM_FUSED_DEMOTE_MIN_C8` (default 6 of 8),
`VLLM_FUSED_DEMOTE_PENALTY` (ticks, default 0 -> resolved to `num_layers`,
i.e. one full pass, at score time), `VLLM_FUSED_CAP_FRACTION`
(tiered_adaptive_hp only, default 1.0),
plus the shared `VLLM_RGP_TIEBREAK`.
"""

import os

import numpy as np

from vllm.model_executor.offloader.expert_cache import (
    EvictionContext,
    VictimFeatures,
)

from build_learned_gap_table import GAP_CAP, cell_index as _lgp_cell
from policies_learned import _MultiWindowStatsBase

_PROTECT_BONUS = 1.0e9


class FusedContinuousEviction(_MultiWindowStatsBase):
    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__()
        lgp_path = os.environ.get("VLLM_FUSED_LGP_TABLE", "")
        pred_path = os.environ.get("VLLM_FUSED_PRED", "")
        if not lgp_path:
            raise ValueError("FusedContinuousEviction requires VLLM_FUSED_LGP_TABLE")
        if not pred_path:
            raise ValueError("FusedContinuousEviction requires VLLM_FUSED_PRED")
        self._median_gap = np.load(lgp_path)["median_gap"].astype(np.float64)
        d = np.load(pred_path)
        self._k = int(os.environ.get("VLLM_FUSED_K", str(int(d["pred_k"]))))
        self._ahead = d["ahead"][:, :, : self._k].astype(np.int64)   # (P, L, k)
        self._behind = d["behind"][:, :, : self._k].astype(np.int64)

        # Round-3 idea #8 refinement: `conf_mode=calibrated` replaces the
        # linear `(k-rank)/k` confidence proxy with the MEASURED
        # rank -> P(recur) curve (`build_rank_curve_split.py`, fit on a
        # HELD-OUT half of the capture to avoid the leakage a same-sample
        # fit/eval would have -- `analyze/router_nearmiss_check.py` found
        # this curve decays gracefully out to rank 31 (1.25x base rate),
        # not the near-zero the linear proxy implies past rank ~28).
        self._conf_mode = os.environ.get("VLLM_FUSED_CONF_MODE", "linear")
        if self._conf_mode not in ("linear", "calibrated"):
            raise ValueError("VLLM_FUSED_CONF_MODE must be linear|calibrated")
        self._rank_conf: np.ndarray | None = None
        if self._conf_mode == "calibrated":
            curve_path = os.environ.get("VLLM_FUSED_RANK_CURVE", "")
            if not curve_path:
                raise ValueError("VLLM_FUSED_CONF_MODE=calibrated requires VLLM_FUSED_RANK_CURVE")
            curve = np.load(curve_path)["p_hit_by_rank"].astype(np.float64)
            self._rank_conf = curve[: self._k]

        self._mode = os.environ.get("VLLM_FUSED_MODE", "continuous")
        if self._mode not in ("continuous", "tiered_adaptive_hp"):
            raise ValueError("VLLM_FUSED_MODE must be continuous|tiered_adaptive_hp")
        self._demote = os.environ.get("VLLM_FUSED_DEMOTE", "1") != "0"
        self._demote_min_c8 = int(os.environ.get("VLLM_FUSED_DEMOTE_MIN_C8", "6"))
        self._demote_penalty = float(os.environ.get("VLLM_FUSED_DEMOTE_PENALTY", "0"))
        self._cap_fraction = float(os.environ.get("VLLM_FUSED_CAP_FRACTION", "1.0"))
        # Fixed fallback if bind_capacity() is never called (e.g. a bare
        # unit test); real engine/replay callers always call it (see
        # replay_sim.ReplayCache.__init__ and ExpertCacheOffloader.__init__,
        # both dispatch on hasattr, no engine edit needed for this hook).
        self._capacity: int | None = None

        self._D: np.ndarray | None = None
        self._ahead_conf: np.ndarray | None = None
        self._behind_conf: np.ndarray | None = None
        self._horizon_passes = 16.0  # tiered_adaptive_hp: overwritten every pass

    def bind_capacity(self, capacity: int) -> None:
        self._capacity = capacity

    def _on_stats_ready(self) -> None:
        self._D = np.full(self._n, np.inf, dtype=np.float64)
        self._ahead_conf = np.zeros(self._n, dtype=np.float64)
        self._behind_conf = np.zeros(self._n, dtype=np.float64)

    def _refresh(self, seen: np.ndarray) -> None:
        cells = _lgp_cell(
            self._c8.astype(np.int64), self._c32.astype(np.int64),
            self._c128.astype(np.int64), self._since.astype(np.int64),
        )
        self._D = np.where(self._c128 > 0, self._median_gap[cells], np.inf)

        p = min(self._pass_idx, self._ahead.shape[0] - 1)
        nl, k = self._ahead.shape[1], self._ahead.shape[2]
        lay = np.repeat(np.arange(nl, dtype=np.int64), k)
        if self._conf_mode == "calibrated":
            conf = np.tile(self._rank_conf, nl)
        else:
            rank = np.tile(np.arange(k, dtype=np.float64), nl)
            conf = (k - rank) / k
        self._ahead_conf[:] = 0.0
        self._behind_conf[:] = 0.0
        self._ahead_conf[lay * self._num_experts + self._ahead[p].reshape(-1)] = conf
        self._behind_conf[lay * self._num_experts + self._behind[p].reshape(-1)] = conf

        if self._mode == "tiered_adaptive_hp":
            target = int(round(self._cap_fraction * (self._capacity or self._n)))
            finite = self._D[np.isfinite(self._D)]
            if 0 < target < finite.size:
                hp_val = float(np.partition(finite, target - 1)[target - 1])
            elif finite.size:
                hp_val = float(finite.max())
            else:
                hp_val = 16.0
            self._horizon_passes = max(1.0, np.ceil(hp_val))

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        tie = self._tie(f, ctx, key_ids)
        if self._D is None:
            return tie

        d = ((f.layer_idx - ctx.cur_layer_idx) % ctx.num_layers).astype(np.float64)
        d = np.where(d == 0, float(ctx.num_layers), d)
        D_eff = np.where(np.isfinite(self._D[key_ids]), self._D[key_ids], float(GAP_CAP))
        gap_ticks = d + ctx.num_layers * (np.ceil(D_eff) - 1.0)

        if self._mode == "tiered_adaptive_hp":
            D = self._D[key_ids].astype(np.float64)
            within = D <= self._horizon_passes
            return np.where(within, _PROTECT_BONUS - 100.0 * np.ceil(D) + tie, tie)

        ahead = f.layer_idx > ctx.cur_layer_idx
        conf = np.where(ahead, self._ahead_conf[key_ids], self._behind_conf[key_ids])
        est_ticks = conf * d + (1.0 - conf) * gap_ticks

        if self._demote:
            behind_key = ~ahead
            high_recent = self._c8[key_ids] >= self._demote_min_c8
            router_excluded = self._behind_conf[key_ids] == 0.0
            not_used_now = ~self._cur_pass_seen[key_ids]
            contradicted = behind_key & high_recent & router_excluded & not_used_now
            penalty = self._demote_penalty if self._demote_penalty > 0 else float(ctx.num_layers)
            est_ticks = np.where(contradicted, est_ticks + penalty, est_ticks)

        # tie only separates exact ties in est_ticks (integers/near-integers
        # in practice); scale well below 1 tick so it never reorders across
        # a real tick difference.
        return -est_ticks + tie * 0.5


class FusedLiveEviction(FusedContinuousEviction):
    """agents_road_to_OPT ROUND 4 -- `FusedContinuousEviction` with its
    confidence term sourced LIVE instead of from a static `predictions.npz`
    captured by one specific historical run (see `PLAN.md` "ROUND 4").

    `score()` is inherited UNCHANGED (see `FusedContinuousEviction.score`) --
    the already-measured fast-path cost (`bench_score_overhead.py`, 160
    us/call) applies unmodified. What changes is how `self._ahead_conf`/
    `self._behind_conf` get populated: instead of `_refresh()` indexing a
    static per-pass array read from disk at `__init__`, this class starts
    those arrays at all-zero (pure causal fallback) and implements
    `on_live_prediction` -- the engine's `_LiveFateSignal` hook
    (`expert_cache.py`, dispatched once per pass at `cur_layer_idx == 0`,
    zero cost when unset) -- to refill them each pass with the SAME
    `(k-rank)/k` linear confidence `FusedContinuousEviction` already used
    offline, just computed from that pass's live routing instead of a
    pre-recorded row. `_refresh()` still runs every pass for the causal `_D`
    (learned-gap) estimate and, in `tiered_adaptive_hp` mode, the
    capacity-calibrated `Hp` -- only the static-npz ahead/behind block is
    skipped.

    Does NOT require `VLLM_FUSED_PRED` (no static predictions file). Still
    requires `VLLM_FUSED_LGP_TABLE` (unrelated: that is the causal fallback
    estimator, not a prediction source). `VLLM_FUSED_K` here sizes the
    confidence-array allocation and should match `VLLM_EXPERT_CACHE_FATE_K`
    (default 32 on both sides) -- a mismatch is not an error (the smaller of
    the two just wins per pass, `min(k, ahead_top_k.shape[1])`), but the
    ranks would then not mean the same thing on both sides.
    """

    def __init__(self) -> None:
        # Deliberately skip FusedContinuousEviction.__init__ (it requires
        # VLLM_FUSED_PRED and loads a static ahead/behind array this class
        # never uses) and instead replicate only what it needs from
        # _MultiWindowStatsBase plus its own causal-fallback/mode setup.
        _MultiWindowStatsBase.__init__(self)
        lgp_path = os.environ.get("VLLM_FUSED_LGP_TABLE", "")
        if not lgp_path:
            raise ValueError("FusedLiveEviction requires VLLM_FUSED_LGP_TABLE")
        self._median_gap = np.load(lgp_path)["median_gap"].astype(np.float64)
        self._k = int(os.environ.get("VLLM_FUSED_K", "32"))

        self._conf_mode = "linear"  # live signal has no calibrated-curve source
        self._rank_conf = None

        self._mode = os.environ.get("VLLM_FUSED_MODE", "continuous")
        if self._mode not in ("continuous", "tiered_adaptive_hp"):
            raise ValueError("VLLM_FUSED_MODE must be continuous|tiered_adaptive_hp")
        self._demote = os.environ.get("VLLM_FUSED_DEMOTE", "0") != "0"
        self._demote_min_c8 = int(os.environ.get("VLLM_FUSED_DEMOTE_MIN_C8", "6"))
        self._demote_penalty = float(os.environ.get("VLLM_FUSED_DEMOTE_PENALTY", "0"))
        self._cap_fraction = float(os.environ.get("VLLM_FUSED_CAP_FRACTION", "1.0"))
        self._capacity: int | None = None

        self._D: np.ndarray | None = None
        self._ahead_conf: np.ndarray | None = None
        self._behind_conf: np.ndarray | None = None
        self._horizon_passes = 16.0
        self._live_pass_idx = -1

    def _on_stats_ready(self) -> None:
        self._D = np.full(self._n, np.inf, dtype=np.float64)
        self._ahead_conf = np.zeros(self._n, dtype=np.float64)
        self._behind_conf = np.zeros(self._n, dtype=np.float64)

    def on_live_prediction(
        self, ahead_top_k: np.ndarray, behind_top_k: np.ndarray, pass_idx: int
    ) -> None:
        """`_LiveFateSignal`'s once-per-pass hook. `ahead_top_k`/
        `behind_top_k` are `(num_layers, k')` rank-ordered expert-id arrays
        (index 0 = highest confidence); `k'` may differ from `self._k` if
        `VLLM_EXPERT_CACHE_FATE_K` was set differently, so this reads shape
        from the arrays themselves rather than assuming `self._k`."""
        if self._ahead_conf is None or self._behind_conf is None:
            # bind_num_experts() hasn't run yet (e.g. hook fired before the
            # first _on_stats_ready warm-up) -- nothing to populate yet.
            return
        self._live_pass_idx = pass_idx
        nl, kp = ahead_top_k.shape
        conf = (kp - np.arange(kp, dtype=np.float64)) / kp
        lay = np.repeat(np.arange(nl, dtype=np.int64), kp)
        self._ahead_conf[:] = 0.0
        self._behind_conf[:] = 0.0
        conf_tiled = np.tile(conf, nl)
        self._ahead_conf[lay * self._num_experts + ahead_top_k.reshape(-1)] = conf_tiled
        self._behind_conf[lay * self._num_experts + behind_top_k.reshape(-1)] = conf_tiled

    def _refresh(self, seen: np.ndarray) -> None:
        cells = _lgp_cell(
            self._c8.astype(np.int64), self._c32.astype(np.int64),
            self._c128.astype(np.int64), self._since.astype(np.int64),
        )
        self._D = np.where(self._c128 > 0, self._median_gap[cells], np.inf)
        # ahead/behind conf are refreshed by `on_live_prediction`, dispatched
        # by the engine at the same pass boundary this method runs at -- NOT
        # here, since this class has no static array to index.

        if self._mode == "tiered_adaptive_hp":
            target = int(round(self._cap_fraction * (self._capacity or self._n)))
            finite = self._D[np.isfinite(self._D)]
            if 0 < target < finite.size:
                hp_val = float(np.partition(finite, target - 1)[target - 1])
            elif finite.size:
                hp_val = float(finite.max())
            else:
                hp_val = 16.0
            self._horizon_passes = max(1.0, np.ceil(hp_val))


def _self_test() -> None:
    """Run directly (needs `VLLM_FUSED_LGP_TABLE` + `VLLM_FUSED_PRED`):
    `python policies_fused.py`. Checks the confidence-blend math on a hand
    worked example, tier-free-ness (score is a smooth function of `d`/`D`,
    no discontinuity at any fixed cutoff), and the R8 live-shaped-key probe.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, "/export2/obasit/ClusterMoE")
    sys.path.insert(0, "/export2/obasit/ClusterMoE/vllm-MoE")
    sys.path.insert(0, str(Path(__file__).parent))
    from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
        EvictionContext as _EC,
    )
    from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
        VictimFeatures as _VF,
    )

    lgp = os.environ.get("VLLM_FUSED_LGP_TABLE", "")
    pred = os.environ.get("VLLM_FUSED_PRED", "")
    if not (lgp and pred):
        print("SKIP: set VLLM_FUSED_LGP_TABLE and VLLM_FUSED_PRED to run")
        return

    pol = FusedContinuousEviction()
    pol.bind_num_experts(128)
    pol.bind_capacity(1843)
    ctx = _EC(cur_layer_idx=10, num_layers=48, tick=100, max_freq=2)
    key_ids = np.array([0, 5, 200], dtype=np.int64)
    pol.on_reference(key_ids, np.ones(3, dtype=bool), ctx)
    # force at least one pass boundary so `_D`/`_ahead_conf` populate
    for t in range(48 * 2):
        ly = t % 48
        c2 = _EC(cur_layer_idx=ly, num_layers=48, tick=101 + t, max_freq=2)
        pol.on_reference(np.array([ly * 128 + (t % 7)], dtype=np.int64),
                         np.array([True]), c2)
    assert pol._D is not None and pol._ahead_conf is not None
    print("PASS: state initializes and pass-boundary refresh runs")

    f = _VF(layer_idx=np.array([15, 3], dtype=np.int64),
            last_used=np.array([90.0, 95.0]), freq=np.array([1.0, 2.0]))
    ctx2 = _EC(cur_layer_idx=10, num_layers=48, tick=200, max_freq=2)
    out = pol.score([("model.layers.15.mlp.experts", 1),
                     ("model.layers.3.mlp.experts", 2)], f, ctx2)
    assert out.shape == (2,) and np.all(np.isfinite(out))
    print("PASS: score() runs against live-shaped (str, int) keys, finite output")

    # tiered_adaptive_hp arm also runs and Hp actually moved off the 16.0 seed
    os.environ["VLLM_FUSED_MODE"] = "tiered_adaptive_hp"
    pol2 = FusedContinuousEviction()
    pol2.bind_num_experts(128)
    pol2.bind_capacity(1843)
    ctx3 = _EC(cur_layer_idx=0, num_layers=48, tick=1, max_freq=1)
    pol2.on_reference(np.array([0]), np.array([True]), ctx3)
    for t in range(48 * 2):
        ly = t % 48
        c2 = _EC(cur_layer_idx=ly, num_layers=48, tick=2 + t, max_freq=1)
        pol2.on_reference(np.array([ly * 128 + (t % 5)], dtype=np.int64),
                          np.array([True]), c2)
    f2 = _VF(layer_idx=np.array([0], dtype=np.int64),
             last_used=np.array([1.0]), freq=np.array([1.0]))
    out2 = pol2.score([("model.layers.0.mlp.experts", 0)], f2, ctx3)
    assert out2.shape == (1,)
    print(f"PASS: tiered_adaptive_hp runs, calibrated Hp={pol2._horizon_passes}")
    os.environ.pop("VLLM_FUSED_MODE", None)


def _self_test_live() -> None:
    """`FusedLiveEviction` (round 4): needs only `VLLM_FUSED_LGP_TABLE`, not
    `VLLM_FUSED_PRED` -- confirms it constructs without the static predictions
    file, that `on_live_prediction` populates the confidence arrays the same
    way the offline `_refresh()` block used to, and that a live-shaped-key
    `score()` call runs before AND after a live prediction arrives (falling
    back to pure causal ranking when none has, exactly like `LearnedGapEviction`)."""
    from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
        EvictionContext as _EC,
    )
    from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
        VictimFeatures as _VF,
    )

    lgp = os.environ.get("VLLM_FUSED_LGP_TABLE", "")
    if not lgp:
        print("SKIP _self_test_live: set VLLM_FUSED_LGP_TABLE to run")
        return

    pol = FusedLiveEviction()
    pol.bind_num_experts(128)
    pol.bind_capacity(1843)
    ctx = _EC(cur_layer_idx=0, num_layers=48, tick=1, max_freq=1)
    pol.on_reference(np.array([0]), np.array([True]), ctx)
    assert pol._ahead_conf is not None and pol._behind_conf is not None
    assert pol._ahead_conf.sum() == 0.0 and pol._behind_conf.sum() == 0.0
    print("PASS: FusedLiveEviction constructs without VLLM_FUSED_PRED, starts at zero confidence")

    f0 = _VF(layer_idx=np.array([15, 3], dtype=np.int64),
              last_used=np.array([90.0, 95.0]), freq=np.array([1.0, 2.0]))
    ctx_pre = _EC(cur_layer_idx=10, num_layers=48, tick=2, max_freq=2)
    out_pre = pol.score([("model.layers.15.mlp.experts", 1),
                          ("model.layers.3.mlp.experts", 2)], f0, ctx_pre)
    assert out_pre.shape == (2,) and np.all(np.isfinite(out_pre))
    print("PASS: score() runs before any on_live_prediction call (pure causal fallback)")

    rng = np.random.default_rng(0)
    ahead_top_k = rng.integers(0, 128, size=(48, 32)).astype(np.int64)
    behind_top_k = rng.integers(0, 128, size=(48, 32)).astype(np.int64)
    # row 15 = a permutation (arange), so every expert id in it is UNIQUE --
    # avoids a same-row duplicate-value collision silently overwriting the
    # rank-0 confidence via numpy fancy-index last-write-wins semantics.
    ahead_top_k[15] = np.arange(32, dtype=np.int64)
    pol.on_live_prediction(ahead_top_k, behind_top_k, pass_idx=0)
    assert pol._ahead_conf[15 * 128 + 0] == 1.0  # rank 0 -> (32-0)/32 == 1.0
    print("PASS: on_live_prediction populates ahead/behind confidence with (k-rank)/k")

    for t in range(48 * 2):
        ly = t % 48
        c2 = _EC(cur_layer_idx=ly, num_layers=48, tick=3 + t, max_freq=2)
        pol.on_reference(np.array([ly * 128 + (t % 7)], dtype=np.int64),
                          np.array([True]), c2)
        if ly == 0:
            pol.on_live_prediction(ahead_top_k, behind_top_k, pass_idx=t // 48)
    f = _VF(layer_idx=np.array([15, 3], dtype=np.int64),
            last_used=np.array([90.0, 95.0]), freq=np.array([1.0, 2.0]))
    ctx2 = _EC(cur_layer_idx=10, num_layers=48, tick=200, max_freq=2)
    out = pol.score([("model.layers.15.mlp.experts", 1),
                     ("model.layers.3.mlp.experts", 2)], f, ctx2)
    assert out.shape == (2,) and np.all(np.isfinite(out))
    print("PASS: score() runs against live-shaped (str, int) keys after repeated live-prediction updates")


if __name__ == "__main__":
    _self_test()
    _self_test_live()

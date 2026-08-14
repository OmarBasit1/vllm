"""agents_road_to_OPT/PLAN.md ROUND 2 Phase 6 -- compose the two signals
round 1 validated independently but never combined, and measure what a
perfect short-horizon predictor would actually be worth ON TOP of the
deployable policy.

Round 1 shipped `policies_predictive.WindowRateEviction` (per-key trailing
windowed reuse rate) and, before it, `lowmem_study/policies_workingset.
SlackThrashLRU` (per-layer working-set slack + thrash protection). The two
are strictly orthogonal by construction -- `WindowRateEviction` never reads
`layer_idx` for anything but forming `key_id`, and `SlackThrashLRU` has no
per-key reuse statistic at all -- so their combination was never measured.

Both composite classes here work by DELEGATION rather than multiple
inheritance: they hold the round-1 policy objects and forward `on_reference`
to them, reading their maintained state in `score()`. That is deliberate.
`WindowRateSlackEviction` would otherwise need `_ReuseStatsBase` and
`_WindowedWSBase` in one MRO (both define `on_reference`), and
`OracleIntraCausalRateEviction` must subclass `BeladyEviction` for the
oracle-pointer advance (`replay_sim.py:176-178` and `expert_cache.py:
1151-1160` both gate `_advance_oracle` on `isinstance(ev, BeladyEviction)`)
so it cannot also subclass `_ReuseStatsBase`. Delegation additionally
guarantees the causal rate estimate is computed by LITERALLY the shipped
estimator's code, which is what makes GATE 6b's number attributable to the
membership oracle alone rather than to an accidentally-different `D`.

Reading the delegates' `_D` / `_ws_window()` / `_residency()` directly is
intentional for the same reason: adding public accessors to
`policies_predictive.py` would touch the module the round-2 regression
check pins (`WindowRateEviction(W=32,Hp=16,lru)` must still reproduce
0.7547/0.8529/0.9157).

SCORE TIER MAGNITUDES (asserted non-overlapping in `_self_test`): round 1's
policies both used `1e9` as their protection bonus, and `SlackThrashLRU`'s
is `1e9*(1 + freq/max_freq)` -- i.e. it OCCUPIES `[1e9, 2e9]`, which would
collide with a naive reuse of `WindowRateEviction`'s flat `1e9` tier. The
classes below therefore lift the per-key reuse tier to `3e9` so the
ordering is unambiguous:

    3e9 - 100*ceil(D) + base   per-key: predicted to recur within Hp passes
    [1e9, 2e9] by freq         per-layer: resident in a thrashing layer
    base ~ [-1, 2]             everything else, slack-adjusted recency

Per-key evidence of imminent reuse outranks the layer-level heuristic
deliberately: `D <= Hp` is direct evidence about THIS key, while "thrashing
layer" is a statement about its neighbours.
"""

import os

import numpy as np

from vllm.model_executor.offloader.expert_cache import (
    BeladyEviction,
    EvictionContext,
    VectorizedEvictionPolicy,
    VictimFeatures,
)

from policies_predictive import WindowRateEviction  # noqa: E402

try:  # `lowmem_study` is on PYTHONPATH via run_road_to_opt_grid.sh
    from policies_workingset import _WindowedWSBase
except ImportError:  # pragma: no cover - only when PYTHONPATH is incomplete
    raise ImportError(
        "policies_composite requires lowmem_study on PYTHONPATH "
        "(run_road_to_opt_grid.sh exports it as $LOWMEM)"
    )

_PROTECT_RATE = 3.0e9
_THRASH_BONUS = 1.0e9
_VALID_TIEBREAKS = ("lru", "lfu")


def _rate_D_f64(rate: WindowRateEviction, key_ids: np.ndarray, n: int) -> np.ndarray:
    """`WindowRateEviction._D` gathered and WIDENED TO float64.

    Load-bearing, not cosmetic. `_D` is stored as float32
    (`policies_predictive._init_state`), and under NEP 50 a Python-float
    scalar is "weak", so `3e9 - 100.0*np.ceil(D_f32)` evaluates entirely in
    float32 -- whose spacing is 64 at 1e9 and **256 at 3e9**. The `D` term
    steps by only 100, so at this module's 3e9 protection tier the reuse
    ranking would be quantized away completely (verified: it changed
    eviction decisions, caught by `_self_test`'s degeneracy check).

    Round 1's `WindowRateEviction` has the same float32 evaluation at its
    own 1e9 tier, where the 64-unit spacing stays below the 100-unit step
    so the ORDERING survives (max rounding error 32 < 50). Its published
    numbers therefore stand; see `PROGRESS.md` for the confirming 1-cell
    re-run. That latent fragility is exactly why every tier constant here
    is paired with an explicit float64 widening rather than relying on the
    magnitudes happening to work out.
    """
    if rate._D is None:
        return np.full(n, np.inf, dtype=np.float64)
    return rate._D[key_ids].astype(np.float64)


class WindowRateSlackEviction(VectorizedEvictionPolicy):
    """Phase 6a. `WindowRateEviction`'s per-key protection tier, over
    `SlackThrashLRU`'s per-layer slack-adjusted recency instead of the flat
    LRU/LFU tiebreak -- so the cross-layer ranking decides which layer to
    drain among keys the rate statistic cannot distinguish, which is most
    of them (at W=32, 34% of (pass, key) pairs have a zero trailing count
    and so `D = inf`).

    Env: `VLLM_RGP_WINDOW` / `VLLM_RGP_HORIZON_PASSES` / `VLLM_RGP_TIEBREAK`
    (shared with the round-1 policy, so a config is comparable cell-to-cell),
    plus `VLLM_WRS_SLACK_WEIGHT` (default 1.0, matching
    `VLLM_WSPOL_SLACK_WEIGHT`) and `VLLM_WRS_THRASH` (default "1"; "0"
    disables the per-layer thrash tier, isolating the slack term).
    `VLLM_WSPOL_WINDOW_PASSES` still configures the delegate's own
    working-set window (round 1's sweep used 4).
    """

    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        self._rate = WindowRateEviction()
        self._ws = _WindowedWSBase()
        self._horizon_passes = float(os.environ.get("VLLM_RGP_HORIZON_PASSES", "16"))
        tiebreak = os.environ.get("VLLM_RGP_TIEBREAK", "lru")
        if tiebreak not in _VALID_TIEBREAKS:
            raise ValueError(
                f"VLLM_RGP_TIEBREAK must be one of {_VALID_TIEBREAKS}, got {tiebreak!r}"
            )
        self._tiebreak = tiebreak
        self._slack_weight = float(os.environ.get("VLLM_WRS_SLACK_WEIGHT", "1.0"))
        self._use_thrash = os.environ.get("VLLM_WRS_THRASH", "1") != "0"
        self._num_experts: int | None = None
        self._capacity = 1

    def bind_num_experts(self, num_experts: int) -> None:
        self._num_experts = num_experts
        self._rate.bind_num_experts(num_experts)
        self._ws.bind_num_experts(num_experts)

    def bind_capacity(self, capacity: int) -> None:
        self._capacity = max(1, capacity)
        self._ws.bind_capacity(capacity)

    def on_reference(
        self, key_ids: np.ndarray, hit_mask: np.ndarray, ctx: EvictionContext
    ) -> None:
        self._rate.on_reference(key_ids, hit_mask, ctx)
        self._ws.on_reference(key_ids, hit_mask, ctx)

    def _tie(self, f: VictimFeatures, ctx: EvictionContext) -> np.ndarray:
        if self._tiebreak == "lru":
            return f.last_used / ctx.tick
        return f.freq / ctx.max_freq

    def _rate_D(self, key_ids: np.ndarray, n: int) -> np.ndarray:
        return _rate_D_f64(self._rate, key_ids, n)

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)

        ws = self._ws._ws_window(ctx)
        res = self._ws._residency(f, ctx)
        slack = (res - ws) / max(self._capacity, 1)
        base = self._tie(f, ctx) - self._slack_weight * slack[f.layer_idx]

        score = base
        if self._use_thrash:
            ratio = ws / np.maximum(res, 1.0)
            mean_ratio = ws.sum() / max(res.sum(), 1.0)
            is_thrash = (ratio > mean_ratio)[f.layer_idx]
            freq = f.freq if f.freq is not None else np.zeros_like(base)
            score = np.where(
                is_thrash,
                _THRASH_BONUS * (1.0 + freq / max(1, ctx.max_freq)),
                score,
            )

        D = self._rate_D(key_ids, len(keys))
        within = D <= self._horizon_passes
        return np.where(within, _PROTECT_RATE - 100.0 * np.ceil(D) + base, score)


class WindowRateEvictionF64(WindowRateEviction):
    """Verification control, not a contender: round 1's `WindowRateEviction`
    with the protected-tier arithmetic forced to float64 (see
    `_rate_D_f64`). Byte-identical policy otherwise.

    Exists to settle whether the float32 evaluation discovered while
    building this module perturbed round 1's published
    0.7547/0.8529/0.9157. The rounding error there is at most 32 against a
    100-unit step, so the reuse ordering should survive and this class
    should reproduce those numbers exactly -- but "should" is not
    "measured", and round 1's headline result is the round-2 baseline, so
    it gets measured. Run as its own 1-cell sweep arm per capacity.
    """

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        D = _rate_D_f64(self, key_ids, len(keys))
        tie = self._tie(f, ctx)
        within = D <= self._horizon_passes
        return np.where(within, 1.0e9 - 100.0 * np.ceil(D) + tie, tie)


class OracleIntraCausalRateEviction(BeladyEviction):
    """Phase 6b -- the missing measurement, and the gate that decides
    whether Phase 10's GPU work is worth doing at all.

    Round 1's `policies_oracle_ceiling.CombinedOracleEviction` measured
    ORACLE intra-pass membership over an ORACLE (future-window) rate tier,
    giving the 89.0% two-tier ceiling. This class is the same tier-1 oracle
    over the CAUSAL, deployable rate tier -- i.e. exactly what a perfect
    short-horizon membership predictor would add on top of what already
    ships. The difference between this and `WindowRateEviction` is the
    entire value of intra-pass prediction; the difference between this and
    `CombinedOracleEviction` is the value of better rate ESTIMATION.

    Tier 1 uses `BeladyEviction`'s own oracle pointer, which stays current
    for free through the `isinstance(ev, BeladyEviction)` advance gate.
    `d = next_use + 1 - ctx.tick` carries round 1's off-by-one fix (the
    oracle table is built from 0-indexed trace positions while
    `EvictionContext.tick` is a 1-indexed counter incremented BEFORE the
    step is processed) -- invisible to plain Bélády, which ranks purely
    relatively, but load-bearing for any absolute tick-distance test like
    `d <= H_intra`.

    Env: `VLLM_EXPERT_CACHE_ORACLE_TABLE` (via `BeladyEviction`),
    `VLLM_OIC_H_INTRA` (default 47, one pass minus one tick), plus the
    shared `VLLM_RGP_*` knobs for the causal tier.
    """

    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__(os.environ.get("VLLM_EXPERT_CACHE_ORACLE_TABLE", ""))
        self._rate = WindowRateEviction()
        self._H_intra = float(os.environ.get("VLLM_OIC_H_INTRA", "47"))
        # ROUND 2 Phase 10 decomposition. `d <= 47` conflates TWO different
        # prediction problems, because for a key at layer L' with the current
        # layer L:
        #   L' > L  ->  d = L' - L        "needed later in THIS pass"
        #                                 (cross-layer intra-pass membership)
        #   L' <= L ->  d = 48 - (L - L') "needed at its OWN layer next pass"
        #                                 (same-layer next-pass recurrence)
        # These need completely different predictors, so measure them apart.
        # "ahead" keeps only the first, "behind" only the second.
        self._side = os.environ.get("VLLM_OIC_SIDE", "both")
        if self._side not in ("both", "ahead", "behind"):
            raise ValueError("VLLM_OIC_SIDE must be both|ahead|behind")
        # `VLLM_OIC_RECALL`: degrade the oracle to a predictor of the given
        # RECALL, keeping precision perfect. This answers the question the
        # separate ahead/behind ceilings cannot: the two halves are strongly
        # SUPER-additive (+0.65 and +1.28 alone, +5.79 together), so knowing
        # each half's perfect value says nothing about what REAL predictors
        # of accuracy R deliver jointly. Errors are key-persistent within a
        # pass (a fresh iid draw every eviction would let a key be protected
        # at one tick and dropped at the next, which no real classifier does
        # and which would flatter the result).
        self._recall = float(os.environ.get("VLLM_OIC_RECALL", "1.0"))
        # `VLLM_OIC_FP`: probability a key NOT truly needed within H_intra is
        # protected anyway. Recall alone is not the operating point -- the
        # real Piece-B classifier reaches recall 0.745 only at precision 0.43,
        # and measured WORSE than baseline, so false positives are decisive
        # here even though round 1 found them cheap at fp<=0.15.
        self._fp = float(os.environ.get("VLLM_OIC_FP", "0.0"))
        self._noise_seed = int(os.environ.get("VLLM_OIC_NOISE_SEED", "0"))
        self._rng = np.random.default_rng(self._noise_seed)
        self._keep_mask: np.ndarray | None = None
        self._fp_mask: np.ndarray | None = None
        self._noise_pass = -1
        self._pass_counter = 0
        self._horizon_passes = float(os.environ.get("VLLM_RGP_HORIZON_PASSES", "16"))
        tiebreak = os.environ.get("VLLM_RGP_TIEBREAK", "lru")
        if tiebreak not in _VALID_TIEBREAKS:
            raise ValueError(
                f"VLLM_RGP_TIEBREAK must be one of {_VALID_TIEBREAKS}, got {tiebreak!r}"
            )
        self._tiebreak = tiebreak

    def bind_num_experts(self, num_experts: int) -> None:
        super().bind_num_experts(num_experts)
        self._rate.bind_num_experts(num_experts)

    def on_reference(
        self, key_ids: np.ndarray, hit_mask: np.ndarray, ctx: EvictionContext
    ) -> None:
        self._rate.on_reference(key_ids, hit_mask, ctx)
        if ctx.cur_layer_idx <= self._prev_pass_layer:
            self._pass_counter += 1
        self._prev_pass_layer = ctx.cur_layer_idx

    _prev_pass_layer = -1

    def _tie(self, f: VictimFeatures, ctx: EvictionContext) -> np.ndarray:
        if self._tiebreak == "lru":
            return f.last_used / ctx.tick
        return f.freq / ctx.max_freq

    def _recall_mask(self, key_ids: np.ndarray, n_keys: int) -> np.ndarray:
        """Key-persistent-within-pass recall draw (see `VLLM_OIC_RECALL`)."""
        if self._recall >= 1.0:
            return np.ones(len(key_ids), dtype=bool)
        if self._keep_mask is None or self._noise_pass != self._pass_counter:
            self._keep_mask = self._rng.random(n_keys) < self._recall
            self._noise_pass = self._pass_counter
        return self._keep_mask[key_ids]

    def _fp_add(self, key_ids: np.ndarray, n_keys: int) -> np.ndarray:
        if self._fp <= 0.0:
            return np.zeros(len(key_ids), dtype=bool)
        if self._fp_mask is None or self._fp_pass != self._pass_counter:
            self._fp_mask = self._rng.random(n_keys) < self._fp
            self._fp_pass = self._pass_counter
        return self._fp_mask[key_ids]

    _fp_pass = -1

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        tie = self._tie(f, ctx)

        D = _rate_D_f64(self._rate, key_ids, len(keys))
        within_rate = D <= self._horizon_passes

        next_use = self._table.next_use[key_ids].astype(np.float64)
        d = next_use + 1.0 - ctx.tick
        within_intra = (d >= 0) & (d <= self._H_intra)
        if self._side == "ahead":
            within_intra &= f.layer_idx > ctx.cur_layer_idx
        elif self._side == "behind":
            within_intra &= f.layer_idx <= ctx.cur_layer_idx
        n_keys = ctx.num_layers * self._num_experts
        within_intra = (within_intra & self._recall_mask(key_ids, n_keys)) | (
            ~within_intra & self._fp_add(key_ids, n_keys)
        )

        score = tie
        score = np.where(within_rate, _THRASH_BONUS - 100.0 * np.ceil(D) + tie, score)
        score = np.where(within_intra, _PROTECT_RATE - d, score)
        return score


def _self_test() -> None:
    """Run directly: `python policies_composite.py`. Checks:

    (a) the score tiers cannot collide (see module docstring);
    (b) DEGENERACY: `VLLM_WRS_SLACK_WEIGHT=0` + `VLLM_WRS_THRASH=0` must
        reproduce round 1's `WindowRateEviction` BIT-FOR-BIT -- the same
        style of equivalence check GATE 0 used to validate `HorizonBelady`
        against `opt`/`lru`, and the strongest available guarantee that the
        composition adds a term rather than perturbing the shipped policy;
    (c) it beats plain LRU on a synthetic workload combining BOTH
        pathologies it targets (one oversubscribed layer AND a hot/cold
        split within it -- neither round-1 self-test has both);
    (d) the R8 live-shaped-key probe.

    CAVEAT, deliberately not asserted: the slack term's magnitude relative
    to `tie` scales as 1/capacity, so at this test's toy capacity it is
    ~20x larger than at the study's real cap1843 and this workload cannot
    calibrate `VLLM_WRS_SLACK_WEIGHT`. That is what stage 6a's weight sweep
    is for; do not read the toy's ordering of weights as evidence.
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

    # (a) tier separation: the protected-rate tier's LOWEST possible value
    # must exceed the thrash tier's HIGHEST, and the thrash tier's lowest
    # must exceed any plausible `base`.
    hp_max = 128.0  # generous upper bound on VLLM_RGP_HORIZON_PASSES
    rate_tier_min = _PROTECT_RATE - 100.0 * hp_max - 2.0
    thrash_tier_max = 2.0 * _THRASH_BONUS
    assert rate_tier_min > thrash_tier_max, (
        f"rate tier floor {rate_tier_min} collides with thrash tier ceiling {thrash_tier_max}"
    )
    assert _THRASH_BONUS > 100.0, "thrash tier floor collides with base range"
    print(f"PASS: tier magnitudes disjoint (rate floor {rate_tier_min:.3g} > "
          f"thrash ceiling {thrash_tier_max:.3g})")

    # capacity 16 chosen because it is DISCRIMINATIVE: at the round-1
    # self-tests' capacity 24 this workload saturates (every policy lands
    # at ~0.983) and the assertion below would be vacuous.
    num_layers, num_experts, capacity = 4, 32, 16
    rng = np.random.default_rng(7)
    # Layer 0 is BOTH oversubscribed (18 distinct experts vs a 6-slot fair
    # share) AND internally split hot/cold -- the combination neither
    # round-1 self-test exercises. Layers 1-3 sit comfortably within share.
    hot = rng.choice(num_experts, size=6, replace=False)
    cold = np.setdiff1d(np.arange(num_experts), hot)[:12]
    other_ws = {ly: rng.choice(num_experts, size=4, replace=False) for ly in (1, 2, 3)}

    steps = []
    for _ in range(600):
        for ly in range(num_layers):
            if ly == 0:
                pool = hot if rng.random() < 0.85 else cold
                needed = rng.choice(pool, size=3, replace=False).tolist()
            else:
                needed = rng.choice(other_ws[ly], size=3, replace=False).tolist()
            steps.append({"layer_idx": ly, "needed": needed})

    def _load(spec: str):
        import importlib

        mod, cls = spec.split(":")
        return getattr(importlib.import_module(mod), cls)()

    def run(policy_name: str, warmup_passes: int = 60) -> tuple[float, tuple[int, int, int]]:
        """Returns (hit_rate, (hits, misses, evictions)) -- the raw counters
        too, so the degeneracy check below can compare bit-for-bit rather
        than on a rounded rate."""
        ev = _load(policy_name) if ":" in policy_name else create_eviction(policy_name)
        cache = ReplayCache(capacity, num_layers, num_experts, ev)
        hits = misses = 0
        for i, rec in enumerate(steps):
            h, m = cache.step(rec["layer_idx"], rec["needed"], "decode")
            if i >= warmup_passes * num_layers:
                hits += h
                misses += m
        return hits / max(1, hits + misses), (hits, misses, int(cache.evictions))

    def hit_rate(policy_name: str, warmup_passes: int = 60) -> float:
        return run(policy_name, warmup_passes)[0]

    saved = {k: os.environ.get(k) for k in
             ("VLLM_RGP_WINDOW", "VLLM_RGP_HORIZON_PASSES", "VLLM_RGP_TIEBREAK",
              "VLLM_WSPOL_WINDOW_PASSES", "VLLM_WRS_SLACK_WEIGHT", "VLLM_WRS_THRASH")}
    os.environ.update({
        "VLLM_RGP_WINDOW": "16",
        "VLLM_RGP_HORIZON_PASSES": "16",
        "VLLM_RGP_TIEBREAK": "lru",
        "VLLM_WSPOL_WINDOW_PASSES": "4",
        "VLLM_WRS_SLACK_WEIGHT": "1.0",
        "VLLM_WRS_THRASH": "1",
    })

    lru_hr = hit_rate("lru")
    wr_hr, wr_counters = run("policies_predictive:WindowRateEviction")
    wrs_hr = hit_rate("policies_composite:WindowRateSlackEviction")
    os.environ["VLLM_WRS_THRASH"] = "0"
    wrs_noth_hr = hit_rate("policies_composite:WindowRateSlackEviction")

    print(f"plain LRU                        hit_rate = {lru_hr:.4f}")
    print(f"WindowRateEviction  (round 1)    hit_rate = {wr_hr:.4f}")
    print(f"WindowRateSlackEviction thrash=1 hit_rate = {wrs_hr:.4f}")
    print(f"WindowRateSlackEviction thrash=0 hit_rate = {wrs_noth_hr:.4f}")
    assert wrs_hr > lru_hr, f"WindowRateSlackEviction ({wrs_hr}) did not beat LRU ({lru_hr})"
    print("PASS: WindowRateSlackEviction beats LRU on the combined-pathology workload")

    # (b) degeneracy: slack weight 0 + thrash off must BE WindowRateEviction.
    os.environ["VLLM_WRS_SLACK_WEIGHT"] = "0"
    os.environ["VLLM_WRS_THRASH"] = "0"
    _, degen_counters = run("policies_composite:WindowRateSlackEviction")
    assert degen_counters == wr_counters, (
        "WindowRateSlackEviction(weight=0, thrash=0) is not bit-identical to "
        f"WindowRateEviction: {degen_counters} vs {wr_counters}"
    )
    print(f"PASS: weight=0/thrash=0 reproduces WindowRateEviction bit-for-bit "
          f"(hits/misses/evictions = {wr_counters})")

    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

    # (c) R8: live keys are (str, int); score() must only read f.layer_idx.
    policy = WindowRateSlackEviction()
    policy.bind_num_experts(4)
    policy.bind_capacity(8)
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
    print("PASS: WindowRateSlackEviction.score() runs against live-shaped (str, int) keys")

    print("NOTE: OracleIntraCausalRateEviction needs a real oracle table; its "
          "live-shaped-key path is identical to CombinedOracleEviction's, "
          "already covered by policies_oracle_ceiling._self_test().")


if __name__ == "__main__":
    _self_test()

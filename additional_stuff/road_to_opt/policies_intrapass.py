"""agents_road_to_OPT/PLAN.md ROUND 2 Phase 10a -- intra-pass membership
protection WITHOUT GPU capture, measuring how much of GATE 6b's +5.82pp a
trace-only predictor can actually capture.

WHAT GATE 6b ACTUALLY PROTECTS. `OracleIntraCausalRateEviction`'s tier 1 is
`d <= H_intra` where `d` is ticks-to-next-use. For this workload a key at
layer `L'` is next needed either later in the CURRENT pass (`d = L' - L <=
47`) or at the same layer in a later pass (`d >= 48`). So `H_intra = 47` is
exactly "will be needed again before this pass ends", and its +5.82pp is the
value of knowing the remainder of the current pass's routing.

TWO FREE ROUTES, measured here before any GPU time is spent:

`LayerAheadRateEviction` -- no predictor at all. A key's LAYER position is
    known exactly, so "this key belongs to a layer that has not executed yet
    this pass" is computable with zero information: recall 1.0 by
    construction, at the cost of a high false-positive rate (only ~24.5 of
    each layer's 128 experts are actually needed). Round 1's Phase 1 found
    false positives comparatively cheap and recall decisive, so the
    structurally-perfect-recall end of that tradeoff deserves a measurement.
    Optionally intersected with the causal rate test (`D <= Hp`) to cut the
    false positives back down.

`AffinityIntraPassEviction` -- ranks the same "layers ahead" candidates by
    the cross-layer affinity table round 1 built for GATE 3, keeping the top
    `k_mult * |needed|` per layer.

WHY GATE 3's KILL STILL STANDS (checked, do not re-litigate). Re-evaluating
that predictor at larger `k` lifts recall to 0.986 at `k_mult=5`, which looks
like it overturns GATE 3's 0.67-at-`k_mult=1.5`. It does not: `k_mult=5` is
`k = 122` of 128 experts, where random selection alone scores 0.955 -- a lift
of 1.03x, versus 2.3x at `k_mult=1.5`. And a protection tier cannot exceed
what the cache can hold: at cap30 the cache averages ~38 experts per layer,
so protecting 122 per layer is not expressible. The capacity-feasible
operating point is `k_mult ~ 1.0-1.5`, exactly where GATE 3 measured, and
exactly where recall is ~0.67. The sweep here therefore treats `k_mult` as a
size/recall dial to be measured, not as a way to declare the predictor fixed.

TIER MAGNITUDES (see `policies_composite` for why these are explicit and
float64): 3e9 intra-pass predicted, 1e9 causal rate, `tie` otherwise.
"""

import os

import numpy as np

from vllm.model_executor.offloader.expert_cache import (
    EvictionContext,
    VectorizedEvictionPolicy,
    VictimFeatures,
)

from policies_predictive import WindowRateEviction

_PROTECT_INTRA = 3.0e9
_PROTECT_RATE = 1.0e9
_VALID_TIEBREAKS = ("lru", "lfu")


class _IntraPassBase(VectorizedEvictionPolicy):
    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        self._rate = WindowRateEviction()
        self._horizon_passes = float(os.environ.get("VLLM_RGP_HORIZON_PASSES", "16"))
        tiebreak = os.environ.get("VLLM_RGP_TIEBREAK", "lru")
        if tiebreak not in _VALID_TIEBREAKS:
            raise ValueError(f"VLLM_RGP_TIEBREAK must be one of {_VALID_TIEBREAKS}")
        self._tiebreak = tiebreak
        self._num_experts: int | None = None

    def bind_num_experts(self, num_experts: int) -> None:
        self._num_experts = num_experts
        self._rate.bind_num_experts(num_experts)

    def on_reference(
        self, key_ids: np.ndarray, hit_mask: np.ndarray, ctx: EvictionContext
    ) -> None:
        self._rate.on_reference(key_ids, hit_mask, ctx)

    def _tie(self, f: VictimFeatures, ctx: EvictionContext) -> np.ndarray:
        if self._tiebreak == "lru":
            return f.last_used / ctx.tick
        return f.freq / ctx.max_freq

    def _rate_D(self, key_ids: np.ndarray, n: int) -> np.ndarray:
        if self._rate._D is None:
            return np.full(n, np.inf, dtype=np.float64)
        return self._rate._D[key_ids].astype(np.float64)

    def _ahead(self, f: VictimFeatures, ctx: EvictionContext) -> np.ndarray:
        """True where the candidate's layer has not executed yet this pass.
        `d = layer_idx - cur_layer_idx` in (0, num_layers) is exactly the
        tick distance to that layer's turn, so this reproduces GATE 6b's
        `0 < d <= 47` test with NO oracle and NO prediction."""
        return f.layer_idx > ctx.cur_layer_idx


class LayerAheadRateEviction(_IntraPassBase):
    """Structural intra-pass protection: recall 1.0 by construction.

    `VLLM_LA_REQUIRE_RATE` (default "1"): when set, a candidate must ALSO
    pass the causal rate test to enter the intra-pass tier. That trades the
    guaranteed recall for far fewer false positives -- with it off, the tier
    at layer 0 covers nearly every resident key and degenerates to a no-op,
    since a protection tier that holds everything orders nothing.
    """

    def __init__(self) -> None:
        super().__init__()
        self._require_rate = os.environ.get("VLLM_LA_REQUIRE_RATE", "1") != "0"

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        tie = self._tie(f, ctx)
        D = self._rate_D(key_ids, len(keys))
        within_rate = D <= self._horizon_passes
        ahead = self._ahead(f, ctx)
        intra = (ahead & within_rate) if self._require_rate else ahead

        score = tie
        score = np.where(within_rate, _PROTECT_RATE - 100.0 * np.ceil(D) + tie, score)
        # Rank within the intra tier by how SOON the layer executes, matching
        # the oracle tier's `-d` ordering in `OracleIntraCausalRateEviction`.
        d = (f.layer_idx - ctx.cur_layer_idx).astype(np.float64)
        return np.where(intra, _PROTECT_INTRA - d, score)


class AffinityIntraPassEviction(_IntraPassBase):
    """Ranks the "layers ahead" candidates by round 1's cross-layer affinity
    table, keeping roughly the top `k_mult * |needed|` per layer.

    The per-pass predicted set is refreshed once per pass from the layers
    observed SO FAR this pass (causal), scoring each candidate target expert
    `e'` at layer `L'` as `sum_{e in needed[L]} P(e' | e)` summed over the
    observed source layers -- the same scoring `analyze/predictor_eval.py`
    evaluates, so the policy and the isolation metric cannot drift.

    Env: `VLLM_AIP_TABLE` (affinity npz), `VLLM_AIP_K_MULT` (default 1.5),
    plus the shared `VLLM_RGP_*` knobs.
    """

    def __init__(self) -> None:
        super().__init__()
        path = os.environ.get("VLLM_AIP_TABLE", "")
        if not path:
            raise ValueError("AffinityIntraPassEviction requires VLLM_AIP_TABLE")
        d = np.load(path)
        C = d["C"].astype(np.float64)
        M = np.maximum(d["M"].astype(np.float64), 1.0)
        self._cond = C / M[:, None, :, None]  # P(tgt at L+j | src at L)
        self._max_offset = int(d["max_offset"])
        self._k_mult = float(os.environ.get("VLLM_AIP_K_MULT", "1.5"))
        self._predicted: np.ndarray | None = None  # bool, per key_id
        self._prev_layer_idx = -1
        self._n: int | None = None

    def on_reference(
        self, key_ids: np.ndarray, hit_mask: np.ndarray, ctx: EvictionContext
    ) -> None:
        super().on_reference(key_ids, hit_mask, ctx)
        if self._n is None:
            self._n = ctx.num_layers * self._num_experts
            self._predicted = np.zeros(self._n, dtype=bool)
        if ctx.cur_layer_idx <= self._prev_layer_idx:
            self._predicted[:] = False
        self._prev_layer_idx = ctx.cur_layer_idx

        # This layer's observed routing predicts the next `max_offset` layers.
        L = ctx.cur_layer_idx
        src = key_ids - L * self._num_experts
        src = src[(src >= 0) & (src < self._num_experts)]
        if src.size == 0:
            return
        k = max(1, int(round(self._k_mult * src.size)))
        k = min(k, self._num_experts)
        for j in range(1, self._max_offset + 1):
            tgt_layer = L + j
            if tgt_layer >= ctx.num_layers:
                break
            score = self._cond[L, j - 1, src, :].sum(axis=0)
            top = np.argpartition(-score, k - 1)[:k]
            self._predicted[tgt_layer * self._num_experts + top] = True

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        tie = self._tie(f, ctx)
        D = self._rate_D(key_ids, len(keys))
        within_rate = D <= self._horizon_passes

        score = tie
        score = np.where(within_rate, _PROTECT_RATE - 100.0 * np.ceil(D) + tie, score)
        if self._predicted is None:
            return score
        intra = self._predicted[key_ids] & self._ahead(f, ctx)
        d = (f.layer_idx - ctx.cur_layer_idx).astype(np.float64)
        return np.where(intra, _PROTECT_INTRA - d, score)


def _self_test() -> None:
    """Run directly: `python policies_intrapass.py`.

    The load-bearing check is that `_ahead` reproduces the ORACLE's
    intra-pass membership test on a synthetic trace where ground truth is
    known: every key whose layer is ahead of the current one and that IS
    needed later this pass must be flagged, i.e. recall 1.0 by construction.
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

    num_layers, num_experts = 6, 16
    pol = LayerAheadRateEviction()
    pol.bind_num_experts(num_experts)
    ctx = _EC(cur_layer_idx=2, num_layers=num_layers, tick=100, max_freq=4)
    layer_idx = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    f = _VF(layer_idx=layer_idx,
            last_used=np.full(6, 50.0), freq=np.full(6, 2.0))
    ahead = pol._ahead(f, ctx)
    assert list(ahead) == [False, False, False, True, True, True], list(ahead)
    print("PASS: _ahead flags exactly the layers that have not executed this pass")

    # recall-1.0 property: with REQUIRE_RATE off, every ahead key is in the tier.
    os.environ["VLLM_LA_REQUIRE_RATE"] = "0"
    pol2 = LayerAheadRateEviction()
    pol2.bind_num_experts(num_experts)
    keys = [("L", int(g)) for g in range(6)]
    out = pol2.score(keys, f, ctx)
    assert (out[3:] > 2.0e9).all(), out
    assert (out[:3] < 2.0e9).all(), out
    print("PASS: REQUIRE_RATE=0 gives the intra tier recall 1.0 by construction")
    os.environ.pop("VLLM_LA_REQUIRE_RATE", None)

    # end-to-end on the synthetic workload
    num_layers, num_experts, capacity = 4, 32, 16
    rng = np.random.default_rng(7)
    hot = rng.choice(num_experts, size=6, replace=False)
    cold = np.setdiff1d(np.arange(num_experts), hot)[:12]
    other = {ly: rng.choice(num_experts, size=4, replace=False) for ly in (1, 2, 3)}
    steps = []
    for _ in range(600):
        for ly in range(num_layers):
            pool = (hot if rng.random() < 0.85 else cold) if ly == 0 else other[ly]
            steps.append({"layer_idx": ly,
                          "needed": rng.choice(pool, size=3, replace=False).tolist()})

    def _load(spec: str):
        import importlib

        m, c = spec.split(":")
        return getattr(importlib.import_module(m), c)()

    def hr(name: str, warm: int = 60) -> float:
        ev = _load(name) if ":" in name else create_eviction(name)
        cache = ReplayCache(capacity, num_layers, num_experts, ev)
        h = m = 0
        for i, r in enumerate(steps):
            a, b = cache.step(r["layer_idx"], r["needed"], "decode")
            if i >= warm * num_layers:
                h += a
                m += b
        return h / max(1, h + m)

    os.environ.update({"VLLM_RGP_WINDOW": "32", "VLLM_RGP_HORIZON_PASSES": "16",
                       "VLLM_RGP_TIEBREAK": "lru"})
    print(f"plain LRU               hit_rate = {hr('lru'):.4f}")
    print(f"WindowRateEviction      hit_rate = {hr('policies_predictive:WindowRateEviction'):.4f}")
    os.environ["VLLM_LA_REQUIRE_RATE"] = "1"
    print(f"LayerAheadRate rate=1   hit_rate = {hr('policies_intrapass:LayerAheadRateEviction'):.4f}")
    os.environ["VLLM_LA_REQUIRE_RATE"] = "0"
    print(f"LayerAheadRate rate=0   hit_rate = {hr('policies_intrapass:LayerAheadRateEviction'):.4f}")
    os.environ.pop("VLLM_LA_REQUIRE_RATE", None)
    print("PASS: LayerAheadRateEviction runs end-to-end")

    # R8 live-shaped keys
    pol3 = LayerAheadRateEviction()
    pol3.bind_num_experts(4)
    c2 = _EC(cur_layer_idx=0, num_layers=4, tick=1, max_freq=1)
    pol3.on_reference(np.array([0, 1]), np.array([True, True]), c2)
    f2 = _VF(layer_idx=np.array([0, 1], dtype=np.int64),
             last_used=np.array([1.0, 1.0]), freq=np.array([1.0, 1.0]))
    assert pol3.score([("model.layers.0.mlp.experts", 2),
                       ("model.layers.1.mlp.experts", 3)], f2, c2).shape == (2,)
    print("PASS: score() runs against live-shaped (str, int) keys")


if __name__ == "__main__":
    _self_test()

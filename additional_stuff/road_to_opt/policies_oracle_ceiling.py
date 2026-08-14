"""agents_road_to_OPT/PLAN.md Phase 1: information-source CEILINGS, not
deployable policies -- each uses knowledge no real predictor can have
(a stationary whole-trace popularity count, or a non-causal FUTURE window)
to measure how much of the LRU->OPT gap is recoverable from a given kind of
information, before any real predictor is built (PLAN.md's stated
discipline: don't build a predictor whose isolated accuracy already implies
a ceiling below what's worth the effort).

`OracleGlobalRateEviction` -- "perfect stationary LFU": ranks by the TRUE
whole-trace pass-presence count per key (built once by
`build_future_rate_table.py`, non-causally). PLAN.md's scoping pass found
this oracle scores BELOW plain LRU -- included here so that finding is
reproduced through the real harness, not taken on faith.

`OracleLocalRateEviction` -- the non-causal mirror of Phase 2's
`WindowRateEviction`: same `D = window / count` statistic, but `count` is
the number of the NEXT `window` passes referencing the key (from a
precomputed table) rather than the TRAILING `window` passes tracked online.
Directly comparable to `WindowRateEviction` at the same window size -- the
gap between the two IS the cost of causality.

`CombinedOracleEviction` -- PLAN.md Phase 1's decisive combination: exact
Bélády ordering (`BeladyEviction`'s own oracle) within `H_intra` ticks, the
non-causal local-rate score beyond that, plain LRU/LFU tie as the last
resort. Three additive-bonus tiers (largest bonus = least evictable), same
idiom as `policies_horizon.py`/`policies_nextlayer.py`.
"""

import os

import numpy as np

from vllm.model_executor.offloader.expert_cache import (
    BeladyEviction,
    EvictionContext,
    VectorizedEvictionPolicy,
    VictimFeatures,
)

_PROTECT_BONUS_RATE = 1.0e9
_PROTECT_BONUS_INTRA = 2.0e9

_VALID_TIEBREAKS = ("lru", "lfu")

_TABLE_CACHE: dict[str, dict[str, np.ndarray]] = {}


def _get_future_rate_table(path: str) -> dict[str, np.ndarray]:
    table = _TABLE_CACHE.get(path)
    if table is None:
        table = dict(np.load(path))
        _TABLE_CACHE[path] = table
    return table


def _load_future_rate(path: str, window: int) -> tuple[np.ndarray, int]:
    table = _get_future_rate_table(path)
    key = f"future_count_w{window}"
    if key not in table:
        raise ValueError(
            f"{path} has no {key!r}; built windows={table['windows'].tolist()}"
        )
    return table[key], int(table["num_passes"])


class _TieMixin:
    def _tie(self, f: VictimFeatures, ctx: EvictionContext) -> np.ndarray:
        if self._tiebreak == "lru":
            return f.last_used / ctx.tick
        return f.freq / ctx.max_freq


class OracleGlobalRateEviction(VectorizedEvictionPolicy):
    features = frozenset({"key_id", "layer_idx"})

    def __init__(self) -> None:
        path = os.environ.get("VLLM_OLR_TABLE", "")
        if not path:
            raise ValueError("OracleGlobalRateEviction requires VLLM_OLR_TABLE")
        table = _get_future_rate_table(path)
        self._global_count = table["global_count"]
        self._num_experts: int | None = None

    def bind_num_experts(self, num_experts: int) -> None:
        self._num_experts = num_experts

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        return self._global_count[key_ids].astype(np.float64)


class _PassWindowRateBase(_TieMixin, VectorizedEvictionPolicy):
    """Shared pass-boundary tracking + `_D` refresh for `OracleLocalRateEviction`
    and `CombinedOracleEviction`. `_D[key] = window / future_count`, `inf` if
    the key does not recur within the next `window` passes -- bounded by
    construction to `[1, window]` when finite, so no separate horizon-passes
    cutoff is needed (unlike Phase 2's `WindowRateEviction`, which needs one
    because its trailing count can be nonzero at any distance)."""

    def __init__(self, rate_table_path: str, window: int, tiebreak: str) -> None:
        if not rate_table_path:
            raise ValueError(f"{type(self).__name__} requires VLLM_OLR_TABLE")
        if tiebreak not in _VALID_TIEBREAKS:
            raise ValueError(f"tiebreak must be one of {_VALID_TIEBREAKS}, got {tiebreak!r}")
        self._future_count, self._num_passes = _load_future_rate(rate_table_path, window)
        self._window = window
        self._tiebreak = tiebreak
        self._num_experts: int | None = None
        self._pass_idx = 0
        self._prev_layer_idx = -1
        self._D: np.ndarray | None = None

    def bind_num_experts(self, num_experts: int) -> None:
        self._num_experts = num_experts

    def _refresh_D(self) -> None:
        p = min(self._pass_idx, self._num_passes - 1)
        cnt = self._future_count[p].astype(np.float64)
        with np.errstate(divide="ignore"):
            self._D = np.where(cnt > 0, self._window / cnt, np.inf)

    def on_reference(
        self, key_ids: np.ndarray, hit_mask: np.ndarray, ctx: EvictionContext
    ) -> None:
        if ctx.cur_layer_idx <= self._prev_layer_idx:
            self._pass_idx += 1
            self._refresh_D()
        self._prev_layer_idx = ctx.cur_layer_idx
        if self._D is None:
            self._refresh_D()


class OracleLocalRateEviction(_PassWindowRateBase):
    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__(
            os.environ.get("VLLM_OLR_TABLE", ""),
            int(os.environ.get("VLLM_OLR_WINDOW", "8")),
            os.environ.get("VLLM_OLR_TIEBREAK", "lru"),
        )

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        D = self._D[key_ids]
        tie = self._tie(f, ctx)
        finite = np.isfinite(D)
        return np.where(finite, _PROTECT_BONUS_RATE - 100.0 * D + tie, tie)


class CombinedOracleEviction(BeladyEviction):
    """The Phase 1 decisive measurement: exact Bélády ordering within
    `VLLM_CO_H_INTRA` ticks (tier 1, highest priority -- reuses
    `BeladyEviction`'s own oracle-table pointer, kept current for free via
    the same `isinstance(ev, BeladyEviction)` gate `HorizonBelady` relies
    on), `OracleLocalRateEviction`'s non-causal local-rate score beyond that
    (tier 2), plain LRU/LFU as the last resort (tier 3). Three additive
    tiers via layered `np.where` overlays applied lowest-priority first, the
    same idiom `policies_horizon.py`/`policies_nextlayer.py` use for a
    single tier -- correct here too since a later overlay unconditionally
    replaces the prior value at every cell its own condition selects.
    """

    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__(os.environ.get("VLLM_EXPERT_CACHE_ORACLE_TABLE", ""))
        self._H_intra = float(os.environ.get("VLLM_CO_H_INTRA", "47"))
        rate_table_path = os.environ.get("VLLM_OLR_TABLE", "")
        window = int(os.environ.get("VLLM_CO_WINDOW", "8"))
        tiebreak = os.environ.get("VLLM_CO_TIEBREAK", "lru")
        if tiebreak not in _VALID_TIEBREAKS:
            raise ValueError(f"VLLM_CO_TIEBREAK must be one of {_VALID_TIEBREAKS}, got {tiebreak!r}")
        self._tiebreak = tiebreak
        self._future_count, self._num_passes = _load_future_rate(rate_table_path, window)
        self._window = window
        self._pass_idx = 0
        self._prev_layer_idx = -1
        self._D: np.ndarray | None = None

    _tie = _TieMixin._tie

    def _refresh_D(self) -> None:
        p = min(self._pass_idx, self._num_passes - 1)
        cnt = self._future_count[p].astype(np.float64)
        with np.errstate(divide="ignore"):
            self._D = np.where(cnt > 0, self._window / cnt, np.inf)

    def on_reference(
        self, key_ids: np.ndarray, hit_mask: np.ndarray, ctx: EvictionContext
    ) -> None:
        if ctx.cur_layer_idx <= self._prev_layer_idx:
            self._pass_idx += 1
            self._refresh_D()
        self._prev_layer_idx = ctx.cur_layer_idx
        if self._D is None:
            self._refresh_D()

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        next_use = self._table.next_use[key_ids].astype(np.float64)
        d = next_use + 1.0 - ctx.tick
        within_intra = (d >= 0) & (d <= self._H_intra)
        D = self._D[key_ids]
        has_rate = np.isfinite(D)
        tie = self._tie(f, ctx)

        score = tie
        score = np.where(has_rate, _PROTECT_BONUS_RATE - 100.0 * D + tie, score)
        score = np.where(within_intra, _PROTECT_BONUS_INTRA - d, score)
        return score


def _self_test() -> None:
    """No-GPU check, run directly: `python policies_oracle_ceiling.py`.
    Builds a small synthetic trace + both oracle tables (Bélády next-use and
    future-rate) and checks all three ceilings run and land in
    `[lru, opt]`, plus the live-shaped-key smoke test on the most complex
    class (`CombinedOracleEviction`, R8 risk)."""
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

    import build_future_rate_table  # noqa: E402
    import build_oracle_table  # noqa: E402

    num_layers, num_experts, capacity = 4, 16, 24
    rng = np.random.default_rng(1)
    hot = {ly: rng.choice(num_experts, size=3, replace=False) for ly in range(num_layers)}
    cold = {ly: rng.choice(num_experts, size=6, replace=False) for ly in range(num_layers)}

    steps = []
    for p in range(300):
        for ly in range(num_layers):
            pool = hot[ly] if rng.random() < 0.7 else cold[ly]
            needed = rng.choice(pool, size=min(2, len(pool)), replace=False).tolist()
            steps.append({"layer_idx": ly, "needed": needed})

    with tempfile.TemporaryDirectory() as td:
        trace_path = str(Path(td) / "trace.jsonl")
        belady_table = str(Path(td) / "belady.npz")
        rate_table = str(Path(td) / "rate.npz")
        with open(trace_path, "w") as f:
            for s in steps:
                f.write(json.dumps({
                    "type": "step", "layer_idx": s["layer_idx"], "bucket": "decode",
                    "btype": "decode_only", "needed": s["needed"],
                }) + "\n")
        np.savez(belady_table, **build_oracle_table.build(trace_path, num_experts))
        np.savez(rate_table, **build_future_rate_table.build(trace_path, num_experts, [2, 4, 8, 16]))

        os.environ["VLLM_EXPERT_CACHE_ORACLE_TABLE"] = belady_table
        os.environ["VLLM_OLR_TABLE"] = rate_table

        def run(policy) -> float:
            _ORACLE_TABLE_CACHE.clear()
            cache = ReplayCache(capacity, num_layers, num_experts, policy)
            hits = misses = 0
            for s in steps:
                h, m = cache.step(s["layer_idx"], s["needed"], "decode")
                hits += h
                misses += m
            return hits / max(1, hits + misses)

        lru_hr = run(create_eviction("lru"))
        opt_hr = run(create_eviction("opt"))

        os.environ["VLLM_OLR_WINDOW"] = "8"
        global_hr = run(OracleGlobalRateEviction())
        local_hr = run(OracleLocalRateEviction())

        os.environ["VLLM_CO_H_INTRA"] = "24"
        os.environ["VLLM_CO_WINDOW"] = "8"
        combined_hr = run(CombinedOracleEviction())

        for k in ("VLLM_EXPERT_CACHE_ORACLE_TABLE", "VLLM_OLR_TABLE", "VLLM_OLR_WINDOW",
                   "VLLM_CO_H_INTRA", "VLLM_CO_WINDOW"):
            os.environ.pop(k, None)

    print(f"lru               hr={lru_hr:.4f}")
    print(f"opt               hr={opt_hr:.4f}")
    print(f"global_rate       hr={global_hr:.4f}")
    print(f"local_rate(w=8)   hr={local_hr:.4f}")
    print(f"combined(H=24,w=8) hr={combined_hr:.4f}")

    for name, hr in (("global_rate", global_hr), ("local_rate", local_hr), ("combined", combined_hr)):
        assert -1e-9 <= hr <= opt_hr + 1e-9, f"{name} ({hr:.4f}) exceeded opt ({opt_hr:.4f})"
    assert combined_hr >= lru_hr - 1e-9, (
        f"combined ({combined_hr:.4f}) did not reach at least lru ({lru_hr:.4f})"
    )
    print("PASS: all three ceilings run and land in [0, opt]; combined >= lru")

    # R8: live keys are (str, int); score() must only read f.layer_idx.
    with tempfile.TemporaryDirectory() as td2:
        trace_path2 = str(Path(td2) / "trace.jsonl")
        belady_table2 = str(Path(td2) / "belady.npz")
        rate_table2 = str(Path(td2) / "rate.npz")
        with open(trace_path2, "w") as f:
            for _ in range(3):
                for ly in range(4):
                    f.write(json.dumps({
                        "type": "step", "layer_idx": ly, "bucket": "decode",
                        "btype": "decode_only", "needed": [0, 1],
                    }) + "\n")
        np.savez(belady_table2, **build_oracle_table.build(trace_path2, 4))
        np.savez(rate_table2, **build_future_rate_table.build(trace_path2, 4, [2]))
        os.environ["VLLM_EXPERT_CACHE_ORACLE_TABLE"] = belady_table2
        os.environ["VLLM_OLR_TABLE"] = rate_table2
        os.environ["VLLM_CO_H_INTRA"] = "8"
        os.environ["VLLM_CO_WINDOW"] = "2"
        _ORACLE_TABLE_CACHE.clear()
        policy = CombinedOracleEviction()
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
        policy.on_reference(np.array([0, 1]), np.array([True, True]), ctx)
        out = policy.score(live_keys, f, ctx)
        assert out.shape == (2,), f"unexpected score shape {out.shape}"
        for k in ("VLLM_EXPERT_CACHE_ORACLE_TABLE", "VLLM_OLR_TABLE", "VLLM_CO_H_INTRA", "VLLM_CO_WINDOW"):
            os.environ.pop(k, None)
    print("PASS: CombinedOracleEviction.score() runs against live-shaped (str, int) keys")


if __name__ == "__main__":
    _self_test()

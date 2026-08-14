"""agents_road_to_OPT ROUND 3, idea #1 -- `LeCaRMixEviction`: a
regret-minimizing weighted mixture of two philosophically DIFFERENT
rankers, adapted online via ghost-list feedback (LeCaR, Vietri et al.
HotStorage'18 / CACHEUS, FAST'21).

WHY THIS PAIR OF EXPERTS. Classic LeCaR mixes LRU and LFU. Plain frequency
is a BAD second expert here -- round 1 measured a perfect stationary-
popularity oracle scoring BELOW plain LRU (`Verified facts`, PROGRESS.md),
i.e. identity-based popularity is actively harmful. The two genuinely
complementary, individually-good signals this study actually has are pure
RECENCY (LRU, strong when capacity is abundant) and the causal reuse-RATE
estimate (`LearnedGapEviction`'s learned gap table, strong when capacity is
constrained -- this is this study's own founding "LRU wins abundant, rate
wins constrained" observation, restated as the mixture's two experts
instead of asserted and hand-tuned away with a fixed `W=32,Hp=16`).

MECHANISM. Both experts' raw scores are rescaled to a comparable [0,1]
range WITHOUT a per-call sort (cheap: LRU is already `last_used/tick` in
[0,1]; the LGP score is linearly rescaled from `D` within `[1, Hp]` to
`[1, 0]`, `0` outside the horizon -- same "evict-first" semantics
`LearnedGapEviction`'s shell already uses). The final score is
`w * lru_score + (1-w) * lgp_score`, `w` a single scalar in [0,1] updated by
ghost-list feedback: two bounded FIFO "ghost" sets (sized to cache
capacity, matching ARC's canonical sizing) record, for every EVICTED key,
which expert would have ranked it higher (i.e. which expert's vote was
overridden). If that key resurfaces as a MISS later (a "ghost hit" -- this
eviction was avoidable), the OVERRIDDEN expert's weight is boosted
multiplicatively and the OTHER expert's is shrunk -- exactly LeCaR's
regret update, adapted from a binary policy-selection choice to a
continuous weight on a real-valued blend (a design choice made because
this study's per-candidate `score()` shape expects one full numeric
ranking, not a coin-flip between two rankings).

Self-contained bookkeeping (own `last_used` tracking via `on_reference`) so
`on_evict` -- which the engine calls with ONLY `key_ids`/`ctx`, no
freq/last_used -- can still recompute both experts' scores retrospectively
for ghost attribution, mirroring how `_MultiWindowStatsBase`'s ring/count
state is already independent of the engine's own dicts.

Env: `VLLM_LGP_TABLE` (required), `VLLM_LECAR_LR` (default 0.2, the
multiplicative weight-update rate), `VLLM_RGP_HORIZON_PASSES` (default 16,
shared with `LearnedGapEviction`, reused here as the LGP-score
normalization range).
"""

import os
from collections import OrderedDict

import numpy as np

from vllm.model_executor.offloader.expert_cache import (
    EvictionContext,
    VictimFeatures,
)

from build_learned_gap_table import cell_index as _lgp_cell
from policies_learned import _MultiWindowStatsBase


class LeCaRMixEviction(_MultiWindowStatsBase):
    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__()
        path = os.environ.get("VLLM_LGP_TABLE", "")
        if not path:
            raise ValueError("LeCaRMixEviction requires VLLM_LGP_TABLE")
        self._median_gap = np.load(path)["median_gap"].astype(np.float64)
        self._horizon_passes = float(os.environ.get("VLLM_RGP_HORIZON_PASSES", "16"))
        self._lr = float(os.environ.get("VLLM_LECAR_LR", "0.2"))
        self._w_lru = 0.5
        self._capacity = 2048  # overwritten by bind_capacity; sane fallback for unit tests
        self._ghost_lru: OrderedDict[int, None] = OrderedDict()  # blame LRU if these resurface
        self._ghost_lgp: OrderedDict[int, None] = OrderedDict()  # blame LGP if these resurface
        self._D: np.ndarray | None = None
        self._last_used_tick: np.ndarray | None = None

    def bind_capacity(self, capacity: int) -> None:
        self._capacity = max(1, capacity)

    def _on_stats_ready(self) -> None:
        self._D = np.full(self._n, np.inf, dtype=np.float64)
        self._last_used_tick = np.zeros(self._n, dtype=np.float64)

    def _refresh(self, seen: np.ndarray) -> None:
        cells = _lgp_cell(
            self._c8.astype(np.int64), self._c32.astype(np.int64),
            self._c128.astype(np.int64), self._since.astype(np.int64),
        )
        self._D = np.where(self._c128 > 0, self._median_gap[cells], np.inf)

    def _lgp_norm(self, D: np.ndarray) -> np.ndarray:
        span = max(1.0, self._horizon_passes - 1.0)
        raw = 1.0 - (np.ceil(D) - 1.0) / span
        return np.where(D <= self._horizon_passes, np.clip(raw, 0.0, 1.0), 0.0)

    def on_reference(
        self, key_ids: np.ndarray, hit_mask: np.ndarray, ctx: EvictionContext
    ) -> None:
        super().on_reference(key_ids, hit_mask, ctx)
        if self._last_used_tick is None:
            return
        self._last_used_tick[key_ids] = ctx.tick

        miss_ids = key_ids[~hit_mask]
        if miss_ids.size == 0:
            return
        for kid in miss_ids.tolist():
            if kid in self._ghost_lru:
                del self._ghost_lru[kid]
                self._w_lru = min(1.0, self._w_lru * np.exp(self._lr))
            elif kid in self._ghost_lgp:
                del self._ghost_lgp[kid]
                self._w_lru = max(0.0, self._w_lru * np.exp(-self._lr))

    def on_evict(self, key_ids: np.ndarray, ctx: EvictionContext) -> None:
        if self._last_used_tick is None or key_ids.size == 0:
            return
        lru_s = self._last_used_tick[key_ids] / max(1, ctx.tick)
        lgp_s = self._lgp_norm(self._D[key_ids])
        # LRU ranked it higher (would have protected it more) than LGP did
        # -> LGP's vote is what actually sacrificed it -> blame LGP.
        lru_would_protect_more = lru_s > lgp_s
        for i, kid in enumerate(key_ids.tolist()):
            if lru_would_protect_more[i]:
                self._ghost_lgp.pop(kid, None)  # re-insert at the end (MRU-of-ghosts)
                self._ghost_lgp[kid] = None
            else:
                self._ghost_lru.pop(kid, None)
                self._ghost_lru[kid] = None
        while len(self._ghost_lgp) > self._capacity:
            self._ghost_lgp.popitem(last=False)
        while len(self._ghost_lru) > self._capacity:
            self._ghost_lru.popitem(last=False)

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        if self._D is None:
            return f.last_used / ctx.tick
        lru_s = f.last_used / ctx.tick
        lgp_s = self._lgp_norm(self._D[key_ids])
        return self._w_lru * lru_s + (1.0 - self._w_lru) * lgp_s


class ShadowDuelEviction(_MultiWindowStatsBase):
    """agents_road_to_OPT ROUND 3, idea #2: DRRIP/set-dueling-style policy
    selection (Qureshi & Jaleel, ISCA'06), adapted from sampled-SET dueling
    (no natural notion of "sets" over this domain's 6144-key pool) to
    DIRECT COUNTERFACTUAL membership dueling. Unlike `LeCaRMixEviction`
    (regret feedback from actual eviction outcomes), this maintains an
    independent, CHEAP proxy of what a PURE-LRU-only and a PURE-rate-only
    cache of the SAME capacity would currently hold, and routes real
    ranking to whichever is winning HITS over a trailing window right now.

    Cheap by construction: shadow membership is a THRESHOLD (top-`capacity`
    by `last_used_tick` for the LRU shadow; smallest-`D` among the
    `D<=Hp` population for the rate shadow), recomputed via `argpartition`
    ONCE PER PASS (O(K), K=6144, not O(capacity) and not per-eviction) --
    not a full re-simulated cache with its own admission/eviction dynamics,
    which would double this policy's state and hook cost for a refinement
    this design does not need (the threshold IS what LRU's real residency
    set would be, exactly; it is an approximation for the rate-based
    shadow, since a real greedy cache's residency depends on eviction
    history too, but a cheap and reasonable one).

    `w_lru` for the CURRENT pass = LRU shadow's hit share over the trailing
    `VLLM_DUEL_WINDOW` passes (default 8) -- reusing the exact blend shape
    `LeCaRMixEviction` scores with, so the two mechanisms are a clean A/B
    on "regret feedback" vs "direct counterfactual dueling" alone.

    Env: `VLLM_LGP_TABLE` (required), `VLLM_RGP_HORIZON_PASSES` (default
    16), `VLLM_DUEL_WINDOW` (default 8, passes).
    """

    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__()
        path = os.environ.get("VLLM_LGP_TABLE", "")
        if not path:
            raise ValueError("ShadowDuelEviction requires VLLM_LGP_TABLE")
        self._median_gap = np.load(path)["median_gap"].astype(np.float64)
        self._horizon_passes = float(os.environ.get("VLLM_RGP_HORIZON_PASSES", "16"))
        self._duel_window = int(os.environ.get("VLLM_DUEL_WINDOW", "8"))
        self._capacity = 2048
        self._w_lru = 0.5
        self._D: np.ndarray | None = None
        self._last_used_tick: np.ndarray | None = None
        self._lru_member: np.ndarray | None = None
        self._lgp_member: np.ndarray | None = None
        self._lru_hits_ring: np.ndarray | None = None
        self._lgp_hits_ring: np.ndarray | None = None
        self._ring_pos = 0

    def bind_capacity(self, capacity: int) -> None:
        self._capacity = max(1, capacity)

    def _on_stats_ready(self) -> None:
        self._D = np.full(self._n, np.inf, dtype=np.float64)
        self._last_used_tick = np.zeros(self._n, dtype=np.float64)
        self._lru_member = np.zeros(self._n, dtype=bool)
        self._lgp_member = np.zeros(self._n, dtype=bool)
        self._lru_hits_ring = np.zeros(self._duel_window, dtype=np.float64)
        self._lgp_hits_ring = np.zeros(self._duel_window, dtype=np.float64)

    def _lgp_norm(self, D: np.ndarray) -> np.ndarray:
        span = max(1.0, self._horizon_passes - 1.0)
        raw = 1.0 - (np.ceil(D) - 1.0) / span
        return np.where(D <= self._horizon_passes, np.clip(raw, 0.0, 1.0), 0.0)

    def _refresh_shadow_membership(self) -> None:
        c = min(self._capacity, self._n)
        # LRU shadow: top-c by recency.
        if c < self._n:
            idx = np.argpartition(-self._last_used_tick, c - 1)[:c]
        else:
            idx = np.arange(self._n)
        self._lru_member[:] = False
        self._lru_member[idx] = True
        # Rate shadow: smallest-D among the D<=Hp population, capped at c.
        within = np.flatnonzero(self._D <= self._horizon_passes)
        if within.size > c:
            sub = np.argpartition(self._D[within], c - 1)[:c]
            within = within[sub]
        self._lgp_member[:] = False
        self._lgp_member[within] = True

    def _refresh(self, seen: np.ndarray) -> None:
        cells = _lgp_cell(
            self._c8.astype(np.int64), self._c32.astype(np.int64),
            self._c128.astype(np.int64), self._since.astype(np.int64),
        )
        self._D = np.where(self._c128 > 0, self._median_gap[cells], np.inf)
        self._refresh_shadow_membership()
        r = self._ring_pos % self._duel_window
        self._lru_hits_ring[r] = float(np.count_nonzero(seen & self._lru_member))
        self._lgp_hits_ring[r] = float(np.count_nonzero(seen & self._lgp_member))
        self._ring_pos += 1
        lru_tot = float(self._lru_hits_ring.sum())
        lgp_tot = float(self._lgp_hits_ring.sum())
        denom = lru_tot + lgp_tot
        self._w_lru = 0.5 if denom <= 0 else lru_tot / denom

    def on_reference(
        self, key_ids: np.ndarray, hit_mask: np.ndarray, ctx: EvictionContext
    ) -> None:
        super().on_reference(key_ids, hit_mask, ctx)
        if self._last_used_tick is not None:
            self._last_used_tick[key_ids] = ctx.tick

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        if self._D is None:
            return f.last_used / ctx.tick
        lru_s = f.last_used / ctx.tick
        lgp_s = self._lgp_norm(self._D[key_ids])
        return self._w_lru * lru_s + (1.0 - self._w_lru) * lgp_s


def _self_test() -> None:
    """Run directly (needs `VLLM_LGP_TABLE`): `python policies_lecar.py`.
    Checks the weight actually MOVES in response to a synthetic workload
    designed to punish one expert, and the R8 live-shaped-key probe."""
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

    path = os.environ.get("VLLM_LGP_TABLE", "")
    if not path:
        print("SKIP: set VLLM_LGP_TABLE to run")
        return

    # --- weight adapts under a synthetic workload -------------------------
    num_layers, num_experts, capacity = 2, 64, 24
    rng = np.random.default_rng(11)
    # A small hot set referenced every pass (favors rate/LGP-style
    # protection) plus rotating cold noise (favors nothing in particular,
    # just fills the rest) -- if the ghost mechanism works, `w_lru` should
    # move away from 0.5 as evictions accumulate evidence.
    hot = rng.choice(num_experts, size=6, replace=False)
    steps = []
    for _ in range(400):
        for ly in range(num_layers):
            cold = rng.choice(np.setdiff1d(np.arange(num_experts), hot), size=6, replace=False)
            steps.append({"layer_idx": ly, "needed": np.concatenate([hot, cold]).tolist()})

    pol = LeCaRMixEviction()
    cache = ReplayCache(capacity, num_layers, num_experts, pol)
    w_start = pol._w_lru
    for r in steps:
        cache.step(r["layer_idx"], r["needed"], "decode")
    w_end = pol._w_lru
    print(f"w_lru: start={w_start:.4f} end={w_end:.4f} "
          f"(ghost_lru={len(pol._ghost_lru)}, ghost_lgp={len(pol._ghost_lgp)})")
    assert abs(w_end - w_start) > 1e-6, "weight never moved -- ghost feedback is not wired up"
    print("PASS: w_lru adapts away from its 0.5 initialization under a real workload")

    # --- R8 live-shaped keys -----------------------------------------------
    pol2 = LeCaRMixEviction()
    pol2.bind_num_experts(4)
    pol2.bind_capacity(8)
    ctx = _EC(cur_layer_idx=0, num_layers=4, tick=5, max_freq=1)
    pol2.on_reference(np.array([0, 1]), np.array([True, False]), ctx)
    pol2.on_evict(np.array([1]), ctx)
    f = _VF(layer_idx=np.array([0, 0], dtype=np.int64),
            last_used=np.array([5.0, 4.0]), freq=np.array([1.0, 1.0]))
    out = pol2.score([("model.layers.0.mlp.experts", 2),
                      ("model.layers.0.mlp.experts", 3)], f, ctx)
    assert out.shape == (2,) and np.all(np.isfinite(out))
    print("PASS: score()/on_evict() run against live-shaped (str, int) keys")

    # --- ShadowDuelEviction: weight adapts, shadow membership is sane -----
    pol3 = ShadowDuelEviction()
    cache3 = ReplayCache(capacity, num_layers, num_experts, pol3)
    w3_start = pol3._w_lru
    for r in steps:
        cache3.step(r["layer_idx"], r["needed"], "decode")
    w3_end = pol3._w_lru
    print(f"[ShadowDuel] w_lru: start={w3_start:.4f} end={w3_end:.4f}, "
          f"lru_member={int(pol3._lru_member.sum())}, lgp_member={int(pol3._lgp_member.sum())}")
    assert abs(w3_end - w3_start) > 1e-6, "ShadowDuel weight never moved"
    assert pol3._lru_member.sum() <= capacity and pol3._lgp_member.sum() <= capacity
    print("PASS: ShadowDuelEviction weight adapts, shadow membership stays capacity-bounded")

    pol4 = ShadowDuelEviction()
    pol4.bind_num_experts(4)
    pol4.bind_capacity(8)
    ctx2 = _EC(cur_layer_idx=0, num_layers=4, tick=5, max_freq=1)
    pol4.on_reference(np.array([0, 1]), np.array([True, False]), ctx2)
    out2 = pol4.score([("model.layers.0.mlp.experts", 2),
                       ("model.layers.0.mlp.experts", 3)], f, ctx2)
    assert out2.shape == (2,) and np.all(np.isfinite(out2))
    print("PASS: ShadowDuelEviction score() runs against live-shaped (str, int) keys")


if __name__ == "__main__":
    _self_test()

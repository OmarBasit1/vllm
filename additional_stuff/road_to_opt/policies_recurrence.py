"""agents_road_to_OPT ROUND 2 "PIECE B" policy -- causal same-layer
next-pass recurrence protection.

Phase 10's decomposition (`VLLM_OIC_SIDE`) showed GATE 6b's headroom splits
into two halves with a PERFECT oracle:

    ahead  (cross-layer, needed later THIS pass)   +0.65 / +0.32 / +0.18 pp
    behind (same-layer, needed NEXT pass)          +1.28 / +0.93 / +0.54 pp
    both together                                  +5.79 / +3.11 / +1.43 pp

This module attacks the `behind` half, which is the larger one AND needs no
model internals: for a key at layer `L' < L` the next-use distance is
`d = num_layers - (L - L')` EXACTLY, whenever it recurs next pass. `d` is
free from layer positions, so the entire half reduces to one binary question
-- does it recur? -- answered by `build_recurrence_table.py`'s
`P(needed at own layer next pass)`.

`RecurrencePredictEviction` therefore mirrors the `behind` oracle's shape
exactly: a top tier of predicted-recurring behind-layer keys ordered by
`-d` (soonest first, as the oracle orders), over round 1's causal rate tier,
over the plain tiebreak. The ONLY difference from the oracle is that
membership in the top tier comes from a probability threshold instead of
ground truth -- so the shortfall against +1.28pp is attributable purely to
classifier error.

Env: `VLLM_RCR_TABLE` (required), `VLLM_RCR_THRESHOLD` (default 0.5),
plus the shared `VLLM_RGP_HORIZON_PASSES` / `VLLM_RGP_TIEBREAK`.
"""

import os

import numpy as np

from vllm.model_executor.offloader.expert_cache import (
    EvictionContext,
    VictimFeatures,
)

from build_recurrence_table import cell_index
from policies_learned import _MultiWindowStatsBase

_PROTECT_RECUR = 3.0e9
_PROTECT_RATE = 1.0e9


class RecurrencePredictEviction(_MultiWindowStatsBase):
    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__()
        path = os.environ.get("VLLM_RCR_TABLE", "")
        if not path:
            raise ValueError("RecurrencePredictEviction requires VLLM_RCR_TABLE")
        d = np.load(path)
        self._p_recur = d["p_recur"].astype(np.float64)
        self._threshold = float(os.environ.get("VLLM_RCR_THRESHOLD", "0.5"))
        # `VLLM_RCR_TICK_ORDER`: rank the RATE tier by predicted next-use TICK
        # (`d + num_layers*(D-1)`) instead of by `ceil(D)` alone. `d` is exact
        # and free from layer positions, and NO policy in this study has ever
        # used it -- round 1 dismissed the `d_layer` term at <=0.05pp, but that
        # was measured with an EXACT oracle pass-gap, where the coarse term
        # dominates. With an ESTIMATED `D` the tie-density is far higher, so
        # the free exact term has more ordering work to do. Cheap to falsify.
        self._tick_order = os.environ.get("VLLM_RCR_TICK_ORDER", "0") != "0"
        self._window = int(os.environ.get("VLLM_RGP_WINDOW", "32"))
        self._horizon_passes = float(os.environ.get("VLLM_RGP_HORIZON_PASSES", "16"))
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

    def _p(self, key_ids: np.ndarray) -> np.ndarray:
        """P(needed at own layer next pass). `used_now` comes from
        `_cur_pass_seen`, which `_ReuseStatsBase` keeps live MID-pass -- that
        is the feature the offline gap table structurally cannot use, and the
        single most informative one for this question."""
        used_now = self._cur_pass_seen[key_ids]
        cells = cell_index(
            used_now,
            self._c8[key_ids].astype(np.int64),
            self._c32[key_ids].astype(np.int64),
            self._since[key_ids].astype(np.int64),
        )
        return self._p_recur[cells]

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        tie = self._tie(f, ctx)
        if self._D is None:
            return tie

        D = self._D[key_ids].astype(np.float64)
        within_rate = D <= self._horizon_passes
        d_all = ((f.layer_idx - ctx.cur_layer_idx) % ctx.num_layers).astype(np.float64)
        if self._tick_order:
            # predicted next-use tick = within-pass offset + full passes to wait
            est_tick = d_all + ctx.num_layers * (np.ceil(D) - 1.0)
            rate_score = _PROTECT_RATE - est_tick + tie
        else:
            rate_score = _PROTECT_RATE - 100.0 * np.ceil(D) + tie
        score = np.where(within_rate, rate_score, tie)

        # `behind` keys only: layer already executed this pass, so its next
        # visit is next pass at distance `num_layers - (L - L')` in (0, 48).
        behind = f.layer_idx < ctx.cur_layer_idx
        d = (ctx.num_layers - (ctx.cur_layer_idx - f.layer_idx)).astype(np.float64)
        p = self._p(key_ids)
        recur = behind & (p >= self._threshold)
        # Ordered by -d to match the oracle; `p` only separates equal `d`.
        return np.where(recur, _PROTECT_RECUR - d + p, score)


def _self_test() -> None:
    """Run directly (needs `VLLM_RCR_TABLE`): `python policies_recurrence.py`.

    Checks the exact-`d` claim the whole design rests on -- that for a behind
    key the computed `d` equals the true ticks until its layer runs again --
    plus tier separation and the R8 live-shaped-key probe.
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

    NL = 48
    for cur in (5, 20, 47):
        for lay in range(cur):
            d = NL - (cur - lay)
            # ticks from now until layer `lay` executes again = same thing
            assert 0 < d < NL, (cur, lay, d)
            assert d == (lay - cur) % NL, (cur, lay, d, (lay - cur) % NL)
    print("PASS: behind-key distance d == (layer - cur_layer) mod num_layers, in (0, 48)")

    assert _PROTECT_RECUR - float(NL) + 1.0 > _PROTECT_RATE + 2.0, "tiers collide"
    print("PASS: recurrence tier sits strictly above the rate tier")

    if not os.environ.get("VLLM_RCR_TABLE"):
        print("SKIP: set VLLM_RCR_TABLE to run the live-shaped-key probe")
        return
    pol = RecurrencePredictEviction()
    pol.bind_num_experts(4)
    ctx = _EC(cur_layer_idx=2, num_layers=4, tick=10, max_freq=2)
    pol.on_reference(np.array([0, 5]), np.array([True, True]), ctx)
    f = _VF(layer_idx=np.array([0, 3], dtype=np.int64),
            last_used=np.array([5.0, 9.0]), freq=np.array([2.0, 1.0]))
    out = pol.score([("model.layers.0.mlp.experts", 0),
                     ("model.layers.3.mlp.experts", 1)], f, ctx)
    assert out.shape == (2,), out
    print("PASS: score() runs against live-shaped (str, int) keys")


if __name__ == "__main__":
    _self_test()

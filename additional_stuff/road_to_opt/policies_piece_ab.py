"""agents_road_to_OPT ROUND 2 -- the combined A+B policy, using REAL
model-internal predictions from the Piece-A capture.

Mirrors the shape of `OracleIntraCausalRateEviction` exactly, with ground
truth replaced by the two measured predictors, so the shortfall against that
oracle's +5.79pp is attributable purely to predictor error:

    tier 1 (3e9)  predicted needed within the next full pass, ordered by
                  -d (soonest first), where `d` is EXACT from layer
                  positions:
                    layer ahead  -> d = L' - L, membership from the Fate
                                    probe (`ahead`, top-32)
                    layer behind -> d = num_layers - (L - L'), membership
                                    from layer L''s own router top-32 this
                                    pass (`behind`) -- free, the engine
                                    already computes those scores
    tier 2 (1e9)  round 1's causal windowed rate, D <= Hp
    tier 3        plain LRU/LFU tiebreak

`VLLM_PAB_SIDE` (both|ahead|behind) isolates either half, matching the
oracle's own `VLLM_OIC_SIDE` switch, so the measured decomposition can be
compared against the measured oracle decomposition line for line.

Env: `VLLM_PAB_PRED` (predictions.npz), `VLLM_PAB_SIDE`, `VLLM_PAB_K`
(use only the first K of the stored top-32, to trade recall against false
positives without refitting), plus the shared `VLLM_RGP_*` knobs.
"""

import os

import numpy as np

from vllm.model_executor.offloader.expert_cache import (
    EvictionContext,
    VictimFeatures,
)

from build_learned_gap_table import cell_index as _lgp_cell
from policies_learned import _MultiWindowStatsBase

_PROTECT_PRED = 3.0e9
_PROTECT_RATE = 1.0e9


class PieceABEviction(_MultiWindowStatsBase):
    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__()
        path = os.environ.get("VLLM_PAB_PRED", "")
        if not path:
            raise ValueError("PieceABEviction requires VLLM_PAB_PRED")
        d = np.load(path)
        k = int(os.environ.get("VLLM_PAB_K", str(int(d["pred_k"]))))
        self._ahead = d["ahead"][:, :, :k].astype(np.int64)    # (P, L, k)
        self._behind = d["behind"][:, :, :k].astype(np.int64)
        self._side = os.environ.get("VLLM_PAB_SIDE", "both")
        if self._side not in ("both", "ahead", "behind"):
            raise ValueError("VLLM_PAB_SIDE must be both|ahead|behind")
        # `VLLM_PAB_BASE`: which estimator supplies TIER 2.
        #   "rate"    -> round 1's D = window/count (WindowRateEviction)
        #   "learned" -> round 2's learned gap table (LearnedGapEviction)
        # This axis exists because the first A+B sweep was built on "rate"
        # while the incumbent it was compared against was "learned" -- so
        # that comparison confounded the prediction tier with the estimator
        # underneath it. Both must be swept to attribute anything.
        self._base = os.environ.get("VLLM_PAB_BASE", "rate")
        if self._base not in ("rate", "learned"):
            raise ValueError("VLLM_PAB_BASE must be rate|learned")
        self._median_gap = None
        if self._base == "learned":
            lp = os.environ.get("VLLM_LGP_TABLE", "")
            if not lp:
                raise ValueError("VLLM_PAB_BASE=learned requires VLLM_LGP_TABLE")
            self._median_gap = np.load(lp)["median_gap"].astype(np.float64)
        self._window = int(os.environ.get("VLLM_RGP_WINDOW", "32"))
        self._horizon_passes = float(os.environ.get("VLLM_RGP_HORIZON_PASSES", "16"))
        self._D: np.ndarray | None = None
        self._pass_idx = -1
        self._ahead_set: np.ndarray | None = None
        self._behind_set: np.ndarray | None = None

    def _on_stats_ready(self) -> None:
        self._D = np.full(self._n, np.inf, dtype=np.float64)
        self._ahead_set = np.zeros(self._n, dtype=bool)
        self._behind_set = np.zeros(self._n, dtype=bool)

    def _refresh(self, seen: np.ndarray) -> None:
        if self._base == "learned":
            cells = _lgp_cell(
                self._c8.astype(np.int64), self._c32.astype(np.int64),
                self._c128.astype(np.int64), self._since.astype(np.int64),
            )
            self._D = np.where(self._c128 > 0, self._median_gap[cells], np.inf)
        else:
            cnt = self._c32 if self._window == 32 else (
                self._c8 if self._window == 8 else self._c128
            )
            with np.errstate(divide="ignore"):
                self._D = np.where(
                    cnt > 0, self._window / np.maximum(cnt, 1), np.inf
                ).astype(np.float64)
        # `_MultiWindowStatsBase` bumps `_pass_idx` itself; mirror the
        # prediction rows for the pass now beginning. Clamp rather than wrap:
        # a trace longer than the prediction table means the tail runs
        # unprotected, which is the conservative failure direction.
        p = min(self._pass_idx, self._ahead.shape[0] - 1)
        nl, k = self._ahead.shape[1], self._ahead.shape[2]
        lay = np.repeat(np.arange(nl, dtype=np.int64), k)
        self._ahead_set[:] = False
        self._behind_set[:] = False
        self._ahead_set[lay * self._num_experts + self._ahead[p].reshape(-1)] = True
        self._behind_set[lay * self._num_experts + self._behind[p].reshape(-1)] = True

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        tie = self._tie(f, ctx)
        if self._D is None:
            return tie

        D = self._D[key_ids].astype(np.float64)
        within_rate = D <= self._horizon_passes
        score = np.where(within_rate, _PROTECT_RATE - 100.0 * np.ceil(D) + tie, tie)

        ahead = f.layer_idx > ctx.cur_layer_idx
        # exact tick distance to the key's next layer visit, either way round
        d = ((f.layer_idx - ctx.cur_layer_idx) % ctx.num_layers).astype(np.float64)
        d = np.where(d == 0, float(ctx.num_layers), d)

        pred = np.zeros(len(keys), dtype=bool)
        if self._side in ("both", "ahead"):
            pred |= ahead & self._ahead_set[key_ids]
        if self._side in ("both", "behind"):
            pred |= (~ahead) & self._behind_set[key_ids]
        return np.where(pred, _PROTECT_PRED - d, score)

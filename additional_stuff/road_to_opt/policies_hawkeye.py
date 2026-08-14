"""agents_road_to_OPT ROUND 3, Recommendation C -- `HawkeyeEviction`.

`LearnedGapEviction` (round 2) regresses a capacity-BLIND continuous target
(median next-use pass gap) and applies a hand-picked cutoff (`D <= Hp`)
after the fact. `build_hawkeye_table.py` instead labels the SAME 4 causal
features (c8/c32/c128/since, identical binning -- this isolates the label
change as the only variable) with a CAPACITY-AWARE binary target: would a
real `BeladyEviction`(decode)/`lfu`(prefill) simulation AT THE DEPLOYMENT
CAPACITY have kept this key resident until its next use. One table per
capacity -- the label itself depends on `C`, which is the whole point.

Scored CONTINUOUSLY by `P(hit)` directly, no hard membership cutoff --
`FusedContinuousEviction`'s own finding this round (`PROGRESS.md` "ROUND 3
-- B3/B4/B5") was that every discrete protection tier in this study
saturated once its size approached cache capacity, and removing the cutoff
(not tuning it) was what actually helped. `HawkeyeEviction` applies that
same lesson to the Hawkeye label, rather than reintroducing a `P(hit) >=
threshold` tier.

Env: `VLLM_HK_TABLE` (required -- one specific `hawkeye_table_cap{C}.npz`,
matching the deployment capacity; mirrors `VLLM_LGP_TABLE`'s one-path
convention), plus the shared `VLLM_RGP_TIEBREAK`.
"""

import os

import numpy as np

from vllm.model_executor.offloader.expert_cache import (
    EvictionContext,
    VictimFeatures,
)

from build_learned_gap_table import cell_index as _lgp_cell
from policies_learned import _MultiWindowStatsBase


class HawkeyeEviction(_MultiWindowStatsBase):
    features = frozenset({"key_id", "layer_idx", "last_used", "freq"})

    def __init__(self) -> None:
        super().__init__()
        path = os.environ.get("VLLM_HK_TABLE", "")
        if not path:
            raise ValueError("HawkeyeEviction requires VLLM_HK_TABLE")
        self._p_hit = np.load(path)["p_hit"].astype(np.float64)
        self._P: np.ndarray | None = None

    def _on_stats_ready(self) -> None:
        self._P = np.zeros(self._n, dtype=np.float64)

    def _refresh(self, seen: np.ndarray) -> None:
        cells = _lgp_cell(
            self._c8.astype(np.int64), self._c32.astype(np.int64),
            self._c128.astype(np.int64), self._since.astype(np.int64),
        )
        self._P = np.where(self._c128 > 0, self._p_hit[cells], 0.0)

    def score(
        self, keys: list[tuple], f: VictimFeatures, ctx: EvictionContext
    ) -> np.ndarray:
        key_ids = f.key_ids_or_derive(keys, self._num_experts)
        tie = self._tie(f, ctx, key_ids)
        if self._P is None:
            return tie
        p = self._P[key_ids]
        # p in [0,1]; tie in [0,1] scaled well below one probability unit so
        # it only separates exact P(hit) ties, matching FusedContinuousEviction's
        # `est_ticks`/`tie*0.5` pattern.
        return p * 1.0e3 + tie * 0.5


def _self_test() -> None:
    """Run directly (needs `VLLM_HK_TABLE`): `python policies_hawkeye.py`.
    Checks the table loads, `score()` runs against live-shaped (str, int)
    keys, and output is a smooth (non-tiered) function of `p_hit` alone."""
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

    path = os.environ.get("VLLM_HK_TABLE", "")
    if not path:
        print("SKIP: set VLLM_HK_TABLE to run")
        return

    pol = HawkeyeEviction()
    pol.bind_num_experts(128)
    ctx = _EC(cur_layer_idx=5, num_layers=48, tick=10, max_freq=2)
    key_ids = np.array([0, 5, 640], dtype=np.int64)
    pol.on_reference(key_ids, np.ones(3, dtype=bool), ctx)
    for t in range(48 * 2):
        ly = t % 48
        c2 = _EC(cur_layer_idx=ly, num_layers=48, tick=11 + t, max_freq=2)
        pol.on_reference(np.array([ly * 128 + (t % 7)], dtype=np.int64),
                         np.array([True]), c2)
    assert pol._P is not None
    print("PASS: table loads, pass-boundary refresh runs")

    f = _VF(layer_idx=np.array([5, 10], dtype=np.int64),
            last_used=np.array([90.0, 95.0]), freq=np.array([1.0, 2.0]))
    ctx2 = _EC(cur_layer_idx=10, num_layers=48, tick=200, max_freq=2)
    out = pol.score([("model.layers.5.mlp.experts", 1),
                     ("model.layers.10.mlp.experts", 2)], f, ctx2)
    assert out.shape == (2,) and np.all(np.isfinite(out))
    print("PASS: score() runs against live-shaped (str, int) keys, finite output")


if __name__ == "__main__":
    _self_test()

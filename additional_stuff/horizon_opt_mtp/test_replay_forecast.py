# SPDX-License-Identifier: Apache-2.0
"""agents_horizon_opt_MTP Gate 2c: the D11 replay honours event order.

A hand-built log (2 layers x 4 experts, capacity 3) with a late install, a
drop, a rebuild, and a supersede. Victims per layer-step were computed by
hand (tick = step number; depth d of key (l, e) is used at T0 + 2d + l + 1):

  s1 L0[0]  s2 L1[0]  s3 L0[1]: fill (0,0) (1,0) (0,1), no eviction
  install seq0 before s4 (tick 3, T0 = 2, one layer late):
      (0,0)@5, (1,0)@6
  s4 L1[1]: (0,1) is the only unpredicted key          -> evict (0,1)
  rebuild seq0 before s5 (b removed): only (0,0)@5 left
  s5 L0[2]: (0,0)@5 protected; (1,0) lu2 < (1,1) lu4   -> evict (1,0)
  s6 L1[2]: (0,0)'s depth passed -> unpredicted lu1    -> evict (0,0)
  supersede seq2; install seq3 before s7 (tick 6, T0 = 6):
      (1,1)@8, (0,0)@9
  s7 L0[3]: (0,2) lu5 is the oldest unpredicted        -> evict (0,2)
  s8 L1[3]: (1,1)@8 protected; (1,2) lu6 < (0,3) lu7   -> evict (1,2)

Moving seq3's install one layer earlier (before s6) protects (0,0)@9 at s6:
victims become s6 (0,2), s7 (1,2), s8 (0,3).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_forecast as rf  # noqa: E402

L, E, CAP = 2, 4, 3


def _mask(entries):
    m = np.zeros(L * E, np.uint16)
    for (layer, g), d in entries:
        m[layer * E + g] |= 1 << d
    return m


MASKS = {
    "m0": _mask([((0, 0), 1), ((1, 0), 1)]),
    "m1": _mask([((0, 0), 1)]),
    "m2": _mask([((1, 1), 0), ((0, 0), 1)]),
}


def _step(layer, gids):
    return {"type": "step", "layer_idx": layer, "needed": gids, "bucket": "decode"}


def _log(seq3_before_s6=False, rebuild_before_s4=False):
    a, b = ["a", 0, 1], ["b", 1, 1]
    rebuild = {"type": "fc_rebuild", "seq": 0, "removed": [b], "reason": "finish",
               "tick": 3 if rebuild_before_s4 else 4, "mask_id": 1}
    inst3 = {"type": "fc_install", "seq": 3, "tick": 5 if seq3_before_s6 else 6, "layer_idx": 0,
             "t0": 6, "kept": [a], "mask_id": 2}
    recs = [
        _step(0, [0]), _step(1, [0]),
        {"type": "fc_publish", "seq": 0, "src_iter": 1, "t0": 2, "contributors": [a, b], "bucket": 2},
        {"type": "fc_drop", "seq": 1, "src_iter": 1},
        _step(0, [1]),
        {"type": "fc_install", "seq": 0, "tick": 3, "layer_idx": 1, "t0": 2, "kept": [a, b], "mask_id": 0},
    ]
    if rebuild_before_s4:
        recs.append(rebuild)
    recs.append(_step(1, [1]))
    if not rebuild_before_s4:
        recs.append(rebuild)
    recs += [
        _step(0, [2]),
        {"type": "fc_publish", "seq": 2, "src_iter": 2, "t0": 6, "contributors": [a], "bucket": 1},
        {"type": "fc_publish", "seq": 3, "src_iter": 3, "t0": 6, "contributors": [a], "bucket": 1},
    ]
    if seq3_before_s6:
        recs += [{"type": "fc_supersede", "seq": 2}, inst3, _step(1, [2])]
    else:
        recs += [_step(1, [2]), {"type": "fc_supersede", "seq": 2}, inst3]
    recs += [_step(0, [3]), _step(1, [3])]
    return recs


def _victims(recs, mode="predicted"):
    er = rf.EngineReplay(CAP, L, E, rf.create_eviction("horizon_opt"), None, track_victims=True)
    rf.replay_log(recs, MASKS, CAP, L, E, mode=mode, replay=er)
    return er.victims


def test_hand_computed_victims():
    assert _victims(_log()) == [[], [], [], [(0, 1)], [(1, 0)], [(0, 0)], [(0, 2)], [(1, 2)]]


def test_moving_an_install_one_layer_earlier_changes_victims():
    assert _victims(_log(seq3_before_s6=True))[5:] == [[(0, 2)], [(1, 2)], [(0, 3)]]


def test_moving_a_rebuild_one_layer_earlier_changes_victims():
    assert _victims(_log(rebuild_before_s4=True))[3] == [(1, 0)]


def test_empty_counterfactual_keeps_positions_and_is_lru():
    assert _victims(_log(), mode="empty") == [[], [], [], [(0, 0)], [(1, 0)], [(0, 1)], [(1, 1)], [(0, 2)]]


def test_tick_mismatch_is_caught():
    recs = _log()
    recs[5] = dict(recs[5], tick=2)
    with pytest.raises(AssertionError, match="live tick"):
        _victims(recs)


def test_truth_counterfactual_builds_contributor_masks():
    Lr, Er = rf.mf.NUM_LAYERS, rf.mf.NUM_EXPERTS
    top_a2 = np.tile(np.arange(8), (Lr, 1))
    top_b3 = np.tile(np.arange(8, 16), (Lr, 1))
    routes = {("a", 2): top_a2, ("b", 3): top_b3}
    recs = [
        {"type": "fc_publish", "seq": 0, "src_iter": 1, "t0": 0, "contributors": [["a", 0, 1], ["b", 1, 1]],
         "bucket": 2},
        {"type": "fc_install", "seq": 0, "tick": 0, "layer_idx": 0, "t0": 0,
         "kept": [["a", 0, 1], ["b", 1, 1]], "mask_id": 0},
    ]
    er = rf.EngineReplay(3072, Lr, Er, rf.create_eviction("horizon_opt"))
    rf.replay_log(recs, None, 3072, mode="truth", h_use=3, routes=routes, replay=er)
    want = rf.mf.truth_mask([top_a2, None, None], 3) | rf.mf.truth_mask([None, top_b3, None], 3)
    assert np.array_equal(er.cache.eviction._mask.reshape(-1), want)
    # rebuild without b: only a's depth-0 truth remains
    recs.append({"type": "fc_rebuild", "seq": 0, "removed": [["b", 1, 1]], "reason": "finish",
                 "tick": 0, "mask_id": 1})
    er = rf.EngineReplay(3072, Lr, Er, rf.create_eviction("horizon_opt"))
    rf.replay_log(recs, None, 3072, mode="truth", h_use=3, routes=routes, replay=er)
    assert np.array_equal(er.cache.eviction._mask.reshape(-1), rf.mf.truth_mask([top_a2, None, None], 3))


def test_report_paired_bootstrap_and_t_interval():
    import report

    rng = np.random.default_rng(0)
    a = {i: 1.0 + 0.01 * i for i in range(200)}
    b = {i: v + 0.1 + rng.normal(0, 0.05) for i, v in a.items()}  # a faster by ~0.1
    b[999] = 5.0  # unmatched ids are ignored
    r = report.paired_bootstrap(a, b)
    assert r["n"] == 200
    assert r["ci95"][0] < r["mean"] < r["ci95"][1] < 0
    assert r["ci95"][0] < -0.1 < r["ci95"][1]
    m, h = report.t_interval([1.0, 2.0, 3.0])
    assert m == 2.0 and abs(h - 4.303 * 1.0 / 3 ** 0.5) < 1e-3

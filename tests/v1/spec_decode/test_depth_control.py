# SPDX-License-Identifier: Apache-2.0
"""Phase 7H draft-depth controller: challenger epochs are scored against the
best-depth epochs around them, so slow drift in step time cancels; the best
depth follows the measured step time, including changes mid-run."""

import random

from vllm.v1.spec_decode.depth_control import DepthController


def _run(ctrl, cost, steps, batch=1, t=0.0, sid=0, drift=0.0, noise=0.0, rng=None):
    used = []
    for i in range(steps):
        d = ctrl.step(sid, batch, t)
        used.append(d)
        dt = cost[d] + drift * i
        if noise:
            dt *= 1 + rng.gauss(0, noise)
        t += dt
        sid += 1
    return used, t, sid


def test_finds_the_fastest_depth_under_drift_and_noise_then_follows_a_change():
    rng = random.Random(0)
    ctrl = DepthController([6, 4, 2, 0], epoch=16, warm=2)
    cost = {6: 0.0600, 4: 0.0572, 2: 0.0560, 0: 0.0532}
    # step time drifts up 50% over the run (longer contexts), 10% per-step noise
    used, t, sid = _run(ctrl, cost, 6000, drift=0.03 / 6000, noise=0.10, rng=rng)
    tail = used[3000:]
    assert ctrl.summary()["1"]["best"] == 0
    assert tail.count(0) > 0.75 * len(tail)
    cost = {6: 0.0400, 4: 0.0450, 2: 0.0500, 0: 0.0530}  # smaller cache: deep forecast pays
    used, _, _ = _run(ctrl, cost, 8000, t=t, sid=sid, noise=0.10, rng=rng)
    assert ctrl.summary()["1"]["best"] == 6
    assert used[4000:].count(6) > 0.75 * 4000


def test_gaps_and_other_batch_sizes_are_not_measured():
    ctrl = DepthController([6, 2], epoch=4, warm=0)
    t = 0.0
    for sid in (0, 1, 2, 3, 10):  # 10: a prefill step came in between
        ctrl.step(sid, 1, t)
        t += 0.05
    st = ctrl._b[1]
    assert st.last_best_ms == 50.0  # 3 intervals of 50 ms; the gap was dropped
    ctrl.step(11, 2, t + 5.0)  # another bucket: own state, no interval
    assert 2 in ctrl._b and not ctrl._b[2].acc_n


def test_switch_rebases_challengers_instead_of_restarting():
    ctrl = DepthController([6, 4, 2, 0], epoch=16, warm=2)
    st = ctrl._state(1)
    st.diffs[1].extend([-1.0, -1.0, -1.0])  # 4 vs best 6
    st.diffs[2].extend([-0.5, -0.5])        # 2 vs 6
    st.diffs[3].extend([-3.0, -3.0, -3.0])  # 0 vs 6
    ctrl._maybe_switch(st, 3)
    assert st.best == 3 and st.switches == 1
    assert list(st.diffs[1]) == [2.0, 2.0, 2.0] and list(st.diffs[2]) == [2.5, 2.5]
    assert list(st.diffs[0]) == [3.0, 3.0, 3.0] and not st.diffs[3]


def test_converges_fast_from_the_deepest_start():
    rng = random.Random(1)
    ctrl = DepthController([6, 4, 2, 0], epoch=32, warm=2)
    cost = {6: 0.0560, 4: 0.0555, 2: 0.0560, 0: 0.0532}
    used, _, _ = _run(ctrl, cost, 2500, noise=0.10, rng=rng)
    assert ctrl.summary()["1"]["best"] == 0
    assert used[1500:].count(0) > 0.75 * 1000

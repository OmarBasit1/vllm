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


@pytest.mark.parametrize("delay", [0, 1, 2, 5])
def test_install_delay_applies_installs_n_layer_steps_late(delay):
    """Phase 5e X1: installs/rebuilds keep their order and T0, and apply at
    their live tick + N (never past the end of the trace)."""
    er = rf.EngineReplay(CAP, L, E, rf.create_eviction("horizon_opt"), None)
    applied = []
    orig = er.install
    er.install = lambda mask, t0: (applied.append((er.tick, t0)), orig(mask, t0))[1]
    rf.replay_log(_log(), MASKS, CAP, L, E, replay=er, install_delay=delay)
    live = [(3, 2), (4, 2), (6, 6)]  # install seq0, rebuild, install seq3
    want = [(t + delay, t0) for t, t0 in live if t + delay < er.tick]
    assert applied == want
    if delay == 0:
        assert _victims(_log()) == [[], [], [], [(0, 1)], [(1, 0)], [(0, 0)], [(0, 2)], [(1, 2)]]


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


def test_gate3b_reference_reassembles_the_runtime_dump(tmp_path):
    """Gate 3b's independent reference (per-request token streams with the
    Stage 9 history rules) must equal what the runtime's ring fed the
    predictor, through prefill, mixed steps, finish and preempt/resume."""
    import gate3b
    import torch

    mf = rf.mf
    card = mf.ForecastCard(model_dir="x", h_model=2, n_hist=3, h_use=3, top_m=8)
    L_, E_ = mf.NUM_LAYERS, mf.NUM_EXPERTS

    def predictor(hid, ctx_ids, ctx_probs, dids, **kw):
        s = ctx_probs.float().sum((1, 2)) + kw["hist_probs"].float().sum((1, 2, 3)) + hid.sum((1, 2))
        return s[:, None, None, None] * torch.linspace(0, 1, E_) + torch.zeros(len(s), card.T, L_, E_)

    pool = mf.SlotPool(4)
    sink = type("S", (), {"on_forecast": lambda self, m, t0, now: None})()
    mgr = mf.ForecastManager(card, sink, pool)
    rt = mf.ForecastRuntime(card, mgr, predictor, torch.randn(1000, 4), max_num_seqs=2, quarantine=2,
                            device="cpu", drafter_dim=4, hidden_dtype=torch.float32,
                            logits_dtype=torch.float32, fake=mf.FakeSideStream(),
                            dump_path=str(tmp_path / "d"), dump_iters=100)
    g = torch.Generator().manual_seed(3)
    P, S = mf.ROLE_PROMPT, mf.ROLE_SAMPLED

    def pre(req, toks, roles=None, capped=None):
        return mf.ReqStep(req, len(toks), False, toks[-4:], (roles or [P] * len(toks))[-4:],
                          (capped or [False] * len(toks))[-4:] if capped else None)

    def dec(req, tok):
        return mf.ReqStep(req, 1, True, [tok], [S])

    tick = 0
    sched = [
        ([pre("a", [1, 2, 3, 4, 5, 6])], [], []),
        ([dec("a", 7)], [], []),
        ([dec("a", 8), pre("b", [20, 21])], [], []),   # mixed step
        ([dec("a", 9), dec("b", 22)], [], []),
        ([dec("b", 23)], ["a"], []),                  # a finished
        ([dec("b", 24)], [], []),
        ([], [], ["b"]),                               # b preempted
        ([pre("b", [20, 21, 22, 23, 24, 25], [P, P, S, S, S, S],
              [False, False, True, True, True, True])], [], []),  # recompute: capped offsets
        ([dec("b", 26)], [], []),
        ([dec("b", 27)], [], []),
    ]
    for it, (reqs, fin, pre_) in enumerate(sched, 1):
        rt.begin_step(mf.StepPlan(it, reqs, fin, pre_), tick)
        n = max(sum(r.num_tokens for r in reqs), 1)
        logits = torch.randn(L_, n, E_, generator=g)
        for layer in range(L_):
            mgr.poll(tick, layer)
            rt.capture_layer(layer, logits[layer], logits[layer].topk(8, -1).indices)
            tick += 1
        rt.drafter_buffer()[: len(reqs)] = torch.randn(len(reqs), card.k_draft, 4, generator=g)
        rt.end_step(torch.randint(0, 1000, (max(len(reqs), 1), card.k_draft), generator=g)[: len(reqs)],
                    tick, bool(reqs))
    rt.flush_dump()
    recs = gate3b.load_dump(str(tmp_path / "d"))
    ref, real = gate3b.reference_inputs(recs, card)
    fc = [(r, j) for r in recs for j in range(len(r.get("dec", [])))]
    assert len(fc) == 8
    for rec, j in fc:
        for k, want in ref[(rec["it"], j)].items():
            assert torch.equal(rec["inputs"][k][j].to(want.dtype), want), (rec["it"], k)
        assert rec["graph_vs_eager_max_abs"] == 0.0
    # the resumed request's recompute rows carry saturated offsets
    last = [(r, j) for r, j in fc if r["it"] == 9][0]
    assert last[0]["inputs"]["hist_offset"][last[1]].tolist() == [15, 15, 15]


def test_gate3b_compare_topm_separates_tie_order_from_real_mismatches():
    import gate3b
    import torch

    base_ids = torch.arange(32, dtype=torch.uint8)
    base_p = torch.cat([torch.linspace(0.5, 0.1, 8), torch.full((24,), 0.01)]).half()
    rows_l, rows_r = [], []
    rows_l.append((base_ids, base_p)); rows_r.append((base_ids, base_p))              # exact
    sw = base_ids.clone(); sw[[10, 11]] = sw[[11, 10]]
    rows_l.append((base_ids, base_p)); rows_r.append((sw, base_p))                    # order (tied)
    bd = base_ids.clone(); bd[31] = 200
    rows_l.append((base_ids, base_p)); rows_r.append((bd, base_p))                    # boundary tie
    bp = base_p.clone(); bp[3] = 0.2
    rows_l.append((base_ids, base_p)); rows_r.append((base_ids, bp))                  # prob differs
    mi = base_ids.clone(); mi[2] = 201
    rows_l.append((base_ids, base_p)); rows_r.append((mi, base_p))                    # top id differs
    st = lambda rows, i: torch.stack([r[i] for r in rows])  # noqa: E731
    r = gate3b.compare_topm(st(rows_l, 0), st(rows_l, 1), st(rows_r, 0), st(rows_r, 1))
    assert (r["exact"], r["order"], r["boundary"], r["mismatch"]) == (1, 1, 1, 2)


def test_truth_table_and_runtime_build_a4_blocks(tmp_path):
    """A4 end to end on CPU: fc_route records -> build_truth_table ->
    TruthRuntime masks through the manager's install path. Depth d of a
    request at position p is the logged top-8 of p+1+d, clipped at the end;
    a token mismatch diverges the request (zeros from then on); unknown
    tags contribute nothing."""
    import build_truth_table as btt

    mf = rf.mf
    rng = np.random.default_rng(0)
    P0, N = 30, 6
    tops = {p: rng.integers(0, 256, (40, 8)).tolist() for p in range(P0, P0 + N)}
    recs = [{"type": "fc_route", "iter": i, "req": "chatcmpl-hopt-3-abcd1234", "pos": p, "tok": 1000 + p,
             "top8": tops[p]} for i, p in enumerate(range(P0, P0 + N))]
    np.savez(tmp_path / "t.npz", **btt.build(btt.collect(recs)))
    table = mf.TruthTable(str(tmp_path / "t.npz"))
    card = mf.ForecastCard(model_dir="", h_model=2, n_hist=0, h_use=3)
    got = []
    sink = type("S", (), {"on_forecast": lambda self, m, t0, now: got.append(m.copy())})()
    mgr = mf.ForecastManager(card, sink, mf.SlotPool(4))
    rt = mf.TruthRuntime(card, mgr, table, max_num_seqs=2)
    live = "chatcmpl-hopt-3-ffff0000"   # another run, same tag
    S = mf.ROLE_SAMPLED

    def step(it, reqs):
        rt.begin_step(mf.StepPlan(it, reqs), it * 40)
        mgr.poll(it * 40, 0)
        rt.end_step(None, it * 40 + 40, False)

    want = lambda p: mf.truth_mask([np.array(tops[q]) if q in tops else None  # noqa: E731
                                    for q in range(p + 1, p + 4)], 3)
    step(1, [mf.ReqStep(live, 1, True, [1000 + P0], [S], pos=P0)])
    step(2, [mf.ReqStep(live, 1, True, [1000 + P0 + 3], [S], pos=P0 + 3),
             mf.ReqStep("chatcmpl-other-1", 1, True, [5], [S], pos=7)])
    assert np.array_equal(got[0], want(P0))
    step(3, [mf.ReqStep(live, 1, True, [1000 + P0 + 4], [S], pos=P0 + 4)])
    assert np.array_equal(got[1], want(P0 + 3))            # other-1 untracked: adds nothing
    step(4, [mf.ReqStep(live, 1, True, [999], [S], pos=P0 + 5)])   # diverged
    assert np.array_equal(got[2], want(P0 + 4))            # clipped: only p+1 = P0+5 exists
    step(5, [mf.ReqStep(live, 1, True, [1000 + P0 + 5], [S], pos=P0 + 5)])
    assert len(got) == 4 and not got[3].any()             # the diverged step's block is empty
    st = mgr.stats
    assert (st["truth_contributions"], st["truth_diverged"], st["truth_untracked"]) == (3, 1, 1)

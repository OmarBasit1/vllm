"""Phase 5 (MI-fc, agents/paper_mlsys/moe-infinty PLAN): Algorithm 1 over
V4p's forecaster probabilities. CPU tests (Gate 5a).

    CUDA_VISIBLE_DEVICES="" python -m pytest additional_stuff/moe_infinity/test_moe_infinity_fc.py -q
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "horizon_opt_mtp"))

from vllm.model_executor.offloader import moe_infinity as mi  # noqa: E402
from vllm.model_executor.offloader import mtp_forecast as mf  # noqa: E402
from vllm.model_executor.offloader.expert_cache import (  # noqa: E402
    ExpertCacheOffloader, MoEInfinityForecastEviction, MoEInfinityPEAMEviction, _GlobalExpertCache,
    create_eviction)


class _Fake(nn.Module):
    def __init__(self, name: str, E: int):
        super().__init__()
        self.layer_name = name
        self.global_num_experts = E
        self.local_num_experts = E
        self.register_parameter(
            "w13_weight", nn.Parameter(torch.zeros(1, 2, 2), requires_grad=False))


def _cache(L: int, E: int, pool: int, policy: str = "moe_infinity_fc") -> _GlobalExpertCache:
    c = _GlobalExpertCache(param_names=["w13_weight"], pool_experts=pool, global_num_experts=E,
                           device=torch.device("cpu"), eviction=create_eviction(policy),
                           per_expert_bytes=16)
    for i in range(L):
        c.register_layer(f"layer.{i}", _Fake(f"layer.{i}", E), {"w13_weight": torch.zeros(E, 2, 2)}, i)
    c.build_pool()
    return c


def _use(c, layer, gids):
    name = f"layer.{layer}"
    c.bump(name, gids)
    c.pin_step({(name, g) for g in gids})
    c.load([(name, g) for g in gids if (name, g) not in c.key_to_slot], set(), layer, "decode")
    c.unpin_step()


def _table(L, E, rows):
    """{layer: [values per expert]} -> flat table (other layers uniform)."""
    t = np.full((L, E), 1.0 / E)
    for layer, v in rows.items():
        t[layer] = np.asarray(v, float) / np.sum(v)
    return t.reshape(-1)


def test_depth_probs_sums_slots_and_normalizes_rows():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 9, mf.NUM_LAYERS, mf.NUM_EXPERTS, generator=g).to(torch.bfloat16)
    got = mf.depth_probs(logits, 3).numpy()
    x = logits.float().numpy()
    p = (1 / (1 + np.exp(-x[:, :3]))).sum(1)
    want = (p / p.sum(-1, keepdims=True)).reshape(2, -1)
    assert got.shape == (2, mf.NUM_KEYS) and got.dtype == np.float32
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(got.reshape(2, mf.NUM_LAYERS, -1).sum(-1), 1.0, rtol=1e-5)


def test_manager_passes_summed_probs_and_rebuilds_on_leave():
    """Install hands the sink the kept requests' tables summed (after the
    mask); a request leaving the in-force block rebuilds the table; a
    contributor gone before install is left out."""
    got_m, got_p, got_r = [], [], []

    def on_probs(t, rows=None):
        got_p.append(t.copy())
        got_r.append(rows.copy())

    sink = types.SimpleNamespace(on_forecast=lambda m, t0, now: got_m.append(m.copy()),
                                 on_forecast_probs=on_probs)
    assert mf.wants_probs(sink)
    assert not mf.wants_probs(types.SimpleNamespace(on_forecast=lambda *a: None))
    card = mf.ForecastCard(model_dir="", h_model=2, n_hist=0, h_use=3)
    pool = mf.SlotPool(6)
    mgr = mf.ForecastManager(card, sink, pool)
    rng = np.random.default_rng(1)
    for r in ("a", "b", "c"):
        pool.alloc(r)
    probs = rng.random((4, mf.NUM_KEYS)).astype(np.float32)
    masks = np.zeros((4, mf.NUM_KEYS), np.uint16)
    contrib = [pool.identity(r) for r in ("a", "b", "c")]
    pool.release("c", mf._DoneEvent())  # gone before install
    d2h = mgr.acquire_d2h()
    mgr.publish(mgr.next_seq(), 1, 40, contrib, 4, d2h, masks, mf._DoneEvent(), host_probs=probs)
    probs_before = probs.copy()
    assert mgr.poll(41, 1)
    probs[:] = -1  # the D2H slot is free again after install: rebuilds must use the copy
    assert len(got_m) == 1 and len(got_p) == 1
    np.testing.assert_allclose(got_p[0], probs_before[0].astype(np.float64) + probs_before[1])
    assert np.array_equal(got_r[0], probs_before[:2])  # the kept requests' own rows
    mgr.invalidate(["a"], "finished", 50)
    assert len(got_p) == 2
    np.testing.assert_allclose(got_p[1], probs_before[1].astype(np.float64))
    # without probs (e.g. A4 truth blocks) nothing extra is called
    d2h = mgr.acquire_d2h()
    mgr.publish(mgr.next_seq(), 2, 80, [pool.identity("b")], 1, d2h, masks, mf._DoneEvent())
    assert mgr.poll(81, 1) and len(got_p) == 2 and len(got_m) == 3


def test_runtime_emits_probs_of_the_forecast_slots(tmp_path):
    """ForecastRuntime(emit_probs) end to end on CPU: the sink's table is
    `depth_probs` of the predictor's logits over slots 0..H_use-1 for the
    decode request (the dump's live logits), row sums 1."""
    card = mf.ForecastCard(model_dir="x", h_model=2, n_hist=3, h_use=3, top_m=8)
    L_, E_ = mf.NUM_LAYERS, mf.NUM_EXPERTS
    W = torch.randn(card.T, L_, E_, generator=torch.Generator().manual_seed(5))

    def predictor(hid, ctx_ids, ctx_probs, dids, **kw):
        s = ctx_probs.float().sum((1, 2)) + hid.sum((1, 2))
        return W[None] + 0.01 * s[:, None, None, None]

    tables = []
    sink = types.SimpleNamespace(on_forecast=lambda m, t0, now: None,
                                 on_forecast_probs=lambda t, rows=None: tables.append(t.copy()))
    pool = mf.SlotPool(4)
    mgr = mf.ForecastManager(card, sink, pool)
    rt = mf.ForecastRuntime(card, mgr, predictor, torch.randn(1000, 4), max_num_seqs=2, quarantine=2,
                            device="cpu", drafter_dim=4, hidden_dtype=torch.float32,
                            logits_dtype=torch.float32, fake=mf.FakeSideStream(),
                            dump_path=str(tmp_path / "d"), dump_iters=10, emit_probs=True)
    g = torch.Generator().manual_seed(3)
    P, S = mf.ROLE_PROMPT, mf.ROLE_SAMPLED
    sched = [[mf.ReqStep("a", 4, False, [1, 2, 3, 4], [P] * 4)],
             [mf.ReqStep("a", 1, True, [7], [S])],
             [mf.ReqStep("a", 1, True, [8], [S])]]
    tick = 0
    for it, reqs in enumerate(sched, 1):
        rt.begin_step(mf.StepPlan(it, reqs), tick)
        n = sum(r.num_tokens for r in reqs)
        logits = torch.randn(L_, n, E_, generator=g)
        for layer in range(L_):
            mgr.poll(tick, layer)
            rt.capture_layer(layer, logits[layer], logits[layer].topk(8, -1).indices)
            tick += 1
        rt.drafter_buffer()[: len(reqs)] = torch.randn(len(reqs), card.k_draft, 4, generator=g)
        rt.end_step(torch.randint(0, 1000, (len(reqs), card.k_draft), generator=g), tick, True)
    mgr.poll(tick, 0)
    rt.flush_dump()
    import gate3b  # noqa: E402  (horizon_opt_mtp)
    recs = [r for r in gate3b.load_dump(str(tmp_path / "d")) if r.get("dec")]
    assert len(tables) == len(recs) == 2
    for rec, t in zip(recs, tables):
        want = mf.depth_probs(rec["logits_live"], 3)[0].numpy()
        np.testing.assert_allclose(rec["probs_live"][0].numpy(), want, rtol=1e-6)
        np.testing.assert_allclose(t, want, rtol=1e-6)
        np.testing.assert_allclose(t.reshape(L_, E_).sum(1), 1.0, rtol=1e-5)


def test_policy_is_algorithm1_with_lru_ties_and_fallback(monkeypatch):
    """No table: LRU. Table: the lowest Algorithm 1 score goes, which can
    differ from LRU; exact ties go to the least recently used. The debug
    self-check agrees with every decision."""
    monkeypatch.setenv("VLLM_EC_MI_FC_CHECK", "1")
    L, E, pool = 2, 4, 4
    c = _cache(L, E, pool)
    ev = c.eviction
    assert isinstance(ev, MoEInfinityForecastEviction)
    for layer, g in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        _use(c, layer, [g])
    _use(c, 0, [2])  # no table: LRU evicts (0, 0)
    assert ("layer.0", 0) not in c.key_to_slot
    # layer 0 weight 1, layer 1 weight 1/2: (1,1) p = .1 * .5 lowest
    t = _table(L, E, {0: [0.1, 0.4, 0.4, 0.1], 1: [0.7, 0.1, 0.1, 0.1]})
    ev.on_forecast_probs(t)
    kid = np.arange(L * E)
    np.testing.assert_array_equal(ev.keep_score(kid), mi.alg1_keep_score(t, t.reshape(L, E).sum(1), kid, E))
    _use(c, 0, [3])
    assert ("layer.1", 1) not in c.key_to_slot and ("layer.1", 0) in c.key_to_slot
    # tie: (0,1) and (0,2) equal; (0,1) used earlier -> evicted first
    ev.on_forecast_probs(_table(L, E, {0: [0.4, 0.2, 0.2, 0.2], 1: [0.97, 0.01, 0.01, 0.01]}))
    _use(c, 0, [0])
    assert ("layer.0", 1) not in c.key_to_slot and ("layer.0", 2) in c.key_to_slot
    chk = c.alg1_check_stats
    assert chk["calls"] == 3 and chk.get("fail", 0) == 0
    assert ev.calls >= 3 and ev.unpredicted_calls == 1 and ev.bad_row_sums == 0
    ev.clear_forecast()
    assert ev.keep_score(kid).sum() == 0


def test_selfcheck_accepts_any_pick_among_double_ties(monkeypatch):
    """Equal score AND equal last use: any pick is Algorithm 1 + LRU ties
    (`tie_only`); a pick with a higher score is a failure."""
    monkeypatch.setenv("VLLM_EC_MI_FC_CHECK", "1")
    c = _cache(2, 4, 8)
    ev = c.eviction
    _use(c, 0, [0, 1, 2, 3])  # one layer-step: equal last use
    _use(c, 1, [0])
    ev.on_forecast_probs(_table(2, 4, {0: [1, 1, 1, 1], 1: [1, 1, 1, 1]}))
    # (1,0) scores .125 (layer weight 1/2) and goes first; the second victim
    # is any of the four tied layer-0 experts (.25, same last use)
    for g in range(4):
        c._alg1_selfcheck([("layer.1", 0), ("layer.0", g)], ev, False)
    st = c.alg1_check_stats
    assert st["calls"] == 4 and st["tie_only"] == 3 and st.get("fail", 0) == 0
    c._alg1_selfcheck([("layer.0", 0), ("layer.0", 1)], ev, False)  # skips the lower (1,0)
    assert st["fail"] == 1


def test_bad_row_sums_counted():
    c = _cache(2, 4, 4)
    ev = c.eviction
    ev.on_forecast_probs(np.full(8, 0.3))
    assert ev.bad_row_sums == 1


def test_alg1_prefetch_victim_queue_order_and_floor():
    """Prefetch victims: lowest Algorithm 1 score first, ties least recently
    used; pinned / replaced slots skipped; stop at the first victim scoring
    above the floor; rebuilt after a table install."""
    L, E, pool = 2, 4, 6
    c = _cache(L, E, pool)
    for g in range(3):
        for layer in range(2):
            _use(c, layer, [g])
    # residents in LRU order: (0,0) (1,0) (0,1) (1,1) (0,2) (1,2)
    ev = c.eviction
    t = _table(L, E, {0: [0.1, 0.1, 0.5, 0.3], 1: [0.5, 0.1, 0.3, 0.1]})
    ev.on_forecast_probs(t)
    sc = {(lay, g): ev.keep_score(np.array([lay * E + g]))[0] for lay in range(2) for g in range(3)}
    # layer 0 weight 1, layer 1 weight 1/2: (1,1) .05 < (0,0) = (0,1) .1 < (1,2) .15 < (1,0) .25 < (0,2) .5
    c._pinned_mask[c.key_to_slot[("layer.1", 2)]] = True
    off = types.SimpleNamespace(_cache=c, _fcp=None, _FCP_VQ_LEN=128, _fcp_vq=[], _fcp_vq_i=0,
                                _fcp_vq_tick=-1, _fcp_vq_ver=-1)
    off._fcp_build_victims_alg1 = lambda: ExpertCacheOffloader._fcp_build_victims_alg1(off)
    nxt = lambda f: ExpertCacheOffloader._fcp_next_victim_alg1(off, f)  # noqa: E731
    key = {s: (int(c.slot_to_key[s][0][-1]), c.slot_to_key[s][1]) for s in range(pool)}
    assert key[nxt(1.0)] == (1, 1)
    assert key[nxt(1.0)] == (0, 0)          # tie with (0,1): older first
    assert nxt(0.09) == -1                  # next is (0,1) at .1 > .09: stop, not consumed
    assert key[nxt(sc[(0, 1)])] == (0, 1)   # equal score is allowed
    assert key[nxt(1.0)] == (1, 0)          # (1,2) pinned: skipped
    ev.on_forecast_probs(_table(L, E, {0: [0.1, 0.1, 0.1, 0.7], 1: [0.5, 0.1, 0.3, 0.1]}))
    assert key[nxt(1.0)] == (1, 1)          # new version: queue rebuilt from residents
    assert off._fcp_vq_ver == ev.version


def test_offloader_wires_policy_as_forecast_sink():
    off = ExpertCacheOffloader(pool_experts=4, waves=1, eviction_policy="moe_infinity_fc",
                               eviction_policy_prefill="lru")
    sink = off.forecast_sink()
    assert isinstance(sink, MoEInfinityForecastEviction) and mf.wants_probs(sink)
    assert not off.moe_infinity_active  # no EAMC predictor in MI-fc


# ---------------------------------------------------------------- Phase 6 (MI-L)
def test_card_reads_peam_flag(tmp_path):
    (tmp_path / "model_card.json").write_text('{"H": 8, "peam_head": {"file": "peam_head.pt"}}')
    assert mf.ForecastCard.load(tmp_path, h_use=3).peam
    (tmp_path / "model_card.json").write_text('{"H": 8}')
    assert not mf.ForecastCard.load(tmp_path, h_use=3).peam


def test_mil_scores_are_algorithm1_on_the_proximity_scaled_peam(monkeypatch):
    """Keep-score at current layer l = alg1_keep_score on the pEAM scaled by
    the paper's layer proximity at l (bitwise); victims follow it."""
    monkeypatch.setenv("VLLM_EC_MI_FC_CHECK", "1")
    L, E = 4, 8
    c = _cache(L, E, 6, "moe_infinity_peam")
    ev = c.eviction
    assert isinstance(ev, MoEInfinityPEAMEviction)
    rng = np.random.default_rng(2)
    rows = rng.random((2, L, E))
    rows /= rows.sum(-1, keepdims=True)
    ev.on_forecast_probs(rows.sum(0).reshape(-1), rows.reshape(2, -1))
    kid = np.arange(L * E)
    for cur in range(L):
        f = mi.layer_proximity(cur, L)
        scaled = (f[:, None] * rows.sum(0)).reshape(-1)
        want = mi.alg1_keep_score(scaled, f * rows.sum(0).sum(-1), kid, E)
        assert np.array_equal(ev.keep_score(kid, cur), want)
        assert np.array_equal(ev.reference_score(kid, cur), want)
    for layer, g in [(0, 0), (1, 1), (2, 2), (3, 3), (0, 4), (1, 5)]:
        _use(c, layer, [g])
    for layer, g in [(2, 6), (3, 7), (0, 7)]:
        _use(c, layer, [g])
    st = c.alg1_check_stats
    assert st["calls"] == 3 and st.get("fail", 0) == 0 and ev.unpredicted_calls == 0


def test_mil_prefetch_candidates_are_per_request_top8_union():
    L, E = 2, 16
    c = _cache(L, E, 4, "moe_infinity_peam")
    ev = c.eviction
    rng = np.random.default_rng(3)
    rows = rng.random((3, L, E))
    rows /= rows.sum(-1, keepdims=True)
    tot = rows.sum(0)
    ev.on_forecast_probs(tot.reshape(-1), rows.reshape(3, -1))
    for layer in range(L):
        u = sorted({int(g) for r in rows for g in np.argsort(-r[layer], kind="stable")[:8]})
        want = sorted(u, key=lambda g: (-tot[layer, g], g))
        assert ev.prefetch_candidates(layer).tolist() == want
    ev.clear_forecast()
    assert ev.prefetch_candidates(0).size == 0 and not ev.has_table


def test_runtime_uses_the_peam_head_output(tmp_path):
    """card.peam: the probability table is `forward_peam`'s pEAM (not the
    summed token probabilities); the masks still come from the logits."""
    card = mf.ForecastCard(model_dir="x", h_model=2, n_hist=3, h_use=3, top_m=8, peam=True)
    L_, E_ = mf.NUM_LAYERS, mf.NUM_EXPERTS
    W = torch.randn(card.T, L_, E_, generator=torch.Generator().manual_seed(5))
    P = torch.softmax(torch.randn(L_, E_, generator=torch.Generator().manual_seed(6)), -1)

    class Pred:
        def __call__(self, hid, ctx_ids, ctx_probs, dids, **kw):
            return W[None].expand(hid.shape[0], -1, -1, -1).clone()

        def forward_peam(self, *args, **kw):
            lg = self(*args, **kw)
            return lg, P[None].expand(lg.shape[0], -1, -1).clone()

    tables, masks = [], []
    sink = types.SimpleNamespace(on_forecast=lambda m, t0, now: masks.append(m.copy()),
                                 on_forecast_probs=lambda t, rows=None: tables.append(t.copy()))
    mgr = mf.ForecastManager(card, sink, mf.SlotPool(4))
    rt = mf.ForecastRuntime(card, mgr, Pred(), torch.randn(1000, 4), max_num_seqs=2, quarantine=2,
                            device="cpu", drafter_dim=4, hidden_dtype=torch.float32,
                            logits_dtype=torch.float32, fake=mf.FakeSideStream(), emit_probs=True)
    g = torch.Generator().manual_seed(3)
    Pr, S = mf.ROLE_PROMPT, mf.ROLE_SAMPLED
    tick = 0
    for it, reqs in enumerate([[mf.ReqStep("a", 4, False, [1, 2, 3, 4], [Pr] * 4)],
                               [mf.ReqStep("a", 1, True, [7], [S])]], 1):
        rt.begin_step(mf.StepPlan(it, reqs), tick)
        n = sum(r.num_tokens for r in reqs)
        lg = torch.randn(L_, n, E_, generator=g)
        for layer in range(L_):
            mgr.poll(tick, layer)
            rt.capture_layer(layer, lg[layer], lg[layer].topk(8, -1).indices)
            tick += 1
        rt.drafter_buffer()[: len(reqs)] = torch.randn(len(reqs), card.k_draft, 4, generator=g)
        rt.end_step(torch.randint(0, 1000, (len(reqs), card.k_draft), generator=g), tick, True)
    mgr.poll(tick, 0)
    assert len(tables) == 1 and len(masks) == 1
    np.testing.assert_allclose(tables[0], P.reshape(-1).numpy(), rtol=1e-6)
    assert np.array_equal(masks[0], mf.depth_masks(W[None], 8, 3)[0].numpy().astype(np.uint16))


def test_mil_prefetch_issue_budget_order_victims_and_last_layer():
    """Paper prefetch under the 7G budget: candidates in summed-pEAM order,
    resident ones skipped, truncated to the budget, victims by Algorithm 1
    (like a demand load), nothing after the last layer."""
    from collections import defaultdict

    L, E = 2, 8
    c = _cache(L, E, 4, "moe_infinity_peam")
    ev = c.eviction
    for g in range(4):
        _use(c, 0, [g])
    rows = np.full((1, L, E), 0.01)
    rows[0, 0] = [0.05, 0.4, 0.4, 0.05, 0.025, 0.025, 0.025, 0.025]
    rows[0, 1] = [0.3, 0.2, 0.1, 0.05, 0.02, 0.02, 0.01, 0.3]
    rows /= rows.sum(-1, keepdims=True)
    ev.on_forecast_probs(rows.sum(0).reshape(-1), rows.reshape(1, -1))
    off = types.SimpleNamespace(
        _layer_order=["layer.0", "layer.1"], _fcp_next_done_event=lambda: None,
        prefetch_loaded=0, bucket_stats=defaultdict(lambda: defaultdict(int)), bytes_streamed=0,
        btype_prefetch=defaultdict(lambda: types.SimpleNamespace(bytes_prefetch=0)),
        _pending_prefetch=[], _fcp_last_ev=None)
    fcp = types.SimpleNamespace(budget=lambda i: 2, stats=defaultdict(float))
    ExpertCacheOffloader._mil_prefetch_issue(off, 0, fcp, c, ev, fcp.stats, None)
    # layer 1 order: 0 (.3) = 7 (.3) -> 0 first (lower id), then 7; budget 2
    assert ("layer.1", 0) in c.key_to_slot and ("layer.1", 7) in c.key_to_slot
    # victims: lowest Algorithm 1 scores of layer 0 (experts 0 and 3 at .05)
    assert ("layer.0", 0) not in c.key_to_slot and ("layer.0", 3) not in c.key_to_slot
    assert fcp.stats["issued"] == 2 and fcp.stats["truncated"] == 6 and off.prefetch_loaded == 2
    n = len(c.key_to_slot)
    ExpertCacheOffloader._mil_prefetch_issue(off, 1, fcp, c, ev, fcp.stats, None)  # last layer
    assert len(c.key_to_slot) == n and fcp.stats["issued"] == 2


def test_peam_folder_reproduces_the_forecaster():
    """The pEAM folder's refactored forward (trunk + token head) equals the
    original module bitwise; forward_peam's pEAM rows sum to 1."""
    import importlib.util

    base = Path(__file__).resolve().parents[1] / "horizon_opt_mtp/assets/forecasters"
    src = next(base.glob("H8_*grouped8x256"))
    new = base / "H8-verify-peamhead"
    if not (src / "model.pt").exists():
        pytest.skip("forecaster weights not staged")

    def mod(folder):
        spec = importlib.util.spec_from_file_location(f"tp_{folder.name}", folder / "token_predictor.py")
        assert spec is not None and spec.loader is not None
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    a = mod(src).load_predictor(str(src / "model.pt"))
    nm = mod(new)
    b = nm.load_predictor(str(src / "model.pt"))
    b.peam_head = nm.PEAMHead(1024, 3, 64).eval()
    g = torch.Generator().manual_seed(0)
    hid = torch.randn(3, 8, 2048, generator=g)
    hid[:, 2:] = 0
    cid = torch.stack([torch.randperm(256, generator=g)[:32] for _ in range(3 * 40)]).view(3, 40, 32)
    cpr = torch.rand(3, 40, 32, generator=g)
    dids = torch.zeros(3, 8, dtype=torch.int64)
    dids[:, :2] = torch.randint(0, 1000, (3, 2), generator=g)
    with torch.no_grad():
        want = a(hid, cid, cpr, dids)
        lg, pe = b.forward_peam(hid, cid, cpr, dids)
        assert torch.equal(b(hid, cid, cpr, dids), want) and torch.equal(lg, want)
    assert pe.shape == (3, 40, 256) and torch.allclose(pe.sum(-1), torch.ones(3, 40))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

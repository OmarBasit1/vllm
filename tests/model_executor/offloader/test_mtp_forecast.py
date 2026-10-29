# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for live MTP forecasts (agents_horizon_opt_MTP PLAN Gate 1d and
the pure assembly functions). GPU parity is Gate 3-pre, not here."""

import numpy as np
import pytest
import torch

from vllm.model_executor.offloader import mtp_forecast as mf

L, E = mf.NUM_LAYERS, mf.NUM_EXPERTS


def _card(h_model=6, n_hist=10, h_use=None, top_m=8):
    return mf.ForecastCard(
        "unused", h_model, n_hist, 1 + h_model if h_use is None else h_use, top_m
    )


# -- pure functions ---------------------------------------------------------
def test_card_asserts():
    with pytest.raises(ValueError):
        _card(h_model=16)  # T = 17 > 16
    with pytest.raises(ValueError):
        _card(h_use=0)
    with pytest.raises(ValueError):
        _card(h_model=6, h_use=8)
    c = _card(h_model=6, n_hist=10)
    assert (c.T, c.k_draft, c.ring_len, c.h_use) == (7, 6, 11, 7)


def test_card_load_sets_model_shapes(tmp_path):
    """A card that names its MoE shape (Gemma-4-26B-A4B: 30 x 128 experts,
    1024-wide drafter rows) resets the module shape used by the masks; a card
    without those keys (Qwen3.5) gets 40 x 256 and 2048."""
    import json

    try:
        (tmp_path / "model_card.json").write_text(json.dumps(
            {"H": 8, "num_layers": 30, "num_experts": 128, "init_kwargs": {"drafter_dim": 1024}}))
        c = mf.ForecastCard.load(tmp_path, h_use=3)
        assert (c.num_layers, c.num_experts, c.drafter_dim) == (30, 128, 1024)
        assert (mf.NUM_LAYERS, mf.NUM_EXPERTS, mf.NUM_KEYS) == (30, 128, 3840)
        logits = torch.randn(2, c.T, 30, 128, generator=torch.Generator().manual_seed(0))
        bits = mf.depth_masks(logits, 8, c.h_use).to(torch.int16).numpy().view(np.uint16)
        top = logits.topk(8, -1).indices
        for d in range(3):
            want = np.zeros((2, 3840), bool)
            for b in range(2):
                for layer in range(30):
                    want[b, layer * 128 + top[b, d, layer].numpy()] = True
            assert np.array_equal((bits >> d) & 1 == 1, want), d
        (tmp_path / "model_card.json").write_text(json.dumps({"H": 8}))
        c = mf.ForecastCard.load(tmp_path)
        assert (mf.NUM_LAYERS, mf.NUM_EXPERTS, c.drafter_dim) == (40, 256, 2048)
    finally:
        mf.configure_shapes(40, 256)


def test_reduce_router_rows_splices_real_topk():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(5, 3, E, generator=g)
    p = torch.softmax(logits, -1)
    # a "real" top-8 that is not the softmax's own top-8 order
    real = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(15)]).view(5, 3, 8)
    ids, probs = mf.reduce_router_rows(logits, real)
    assert ids.dtype == torch.uint8 and probs.dtype == torch.float16
    assert torch.equal(ids[..., :8].long(), real)
    for i in range(5):
        for j in range(3):
            rest = p[i, j].clone()
            rest[real[i, j]] = -1
            want = rest.topk(24).indices
            assert torch.equal(ids[i, j, 8:].long(), want)
            assert torch.equal(probs[i, j], p[i, j][ids[i, j].long()].half())


class _RefRing:
    def __init__(self, R):
        self.R = R
        self.rows = {}  # slot -> list of rows, most recent first

    def push(self, slot, new_rows):
        self.rows[slot] = (list(reversed(new_rows)) + self.rows.get(slot, []))[: self.R]

    def reset(self, slot):
        self.rows[slot] = []


def _rand_rows(g, n):
    ids = torch.randint(0, 256, (n, L, 32), generator=g, dtype=torch.int64).to(torch.uint8)
    probs = torch.rand(n, L, 32, generator=g).half()
    tok = torch.randint(0, 1000, (n,), generator=g)
    role = torch.randint(0, 2, (n,), generator=g)
    it = torch.randint(0, 50, (n,), generator=g)
    return ids, probs, tok, role, it


def test_ring_push_matches_reference():
    g = torch.Generator().manual_seed(1)
    R, S = 4, 3
    ring = mf.HistoryRing(S, R, "cpu")
    ref = _RefRing(R)
    for step in range(12):
        slots = torch.randperm(S, generator=g)[: 1 + step % S]
        B = len(slots)
        n_new = torch.randint(0, R + 1, (B,), generator=g)
        ids, probs, tok, role, it = _rand_rows(g, B * R)
        ids, probs = ids.view(B, R, L, 32), probs.view(B, R, L, 32)
        tok, role, it = tok.view(B, R), role.view(B, R), it.view(B, R)
        ring.push(slots, ids, probs, tok, role, it, n_new)
        for b, s in enumerate(slots.tolist()):
            n = int(n_new[b])
            ref.push(s, [(ids[b, j], probs[b, j], int(tok[b, j]), int(role[b, j]), int(it[b, j])) for j in range(n)])
        if step == 6:
            ring.reset(torch.tensor([0]))
            ref.reset(0)
        for s in range(S):
            rows = ref.rows.get(s, [])
            assert int(ring.count[s]) == len(rows)
            for j, (a, p, t, r, i) in enumerate(rows):
                assert torch.equal(ring.ids[s, j], a) and torch.equal(ring.probs[s, j], p)
                assert (int(ring.tok[s, j]), int(ring.role[s, j]), int(ring.it[s, j])) == (t, r, i)


def test_assemble_inputs_roles_offsets_padding():
    R, n_hist = 5, 4
    ring = mf.HistoryRing(2, R, "cpu")
    g = torch.Generator().manual_seed(2)
    ids, probs, _, _, _ = _rand_rows(g, 3)
    # slot 0: prompt token (it=1), sampled at it=7, capped re-seen, ctx at it=9
    tok = torch.tensor([[11, 12, 13, 14]])
    role = torch.tensor([[mf.ROLE_PROMPT, mf.ROLE_SAMPLED, mf.ROLE_SAMPLED, mf.ROLE_SAMPLED]])
    it = torch.tensor([[1, 7, mf.CAPPED_ITER, 9]])
    ids4 = torch.cat([ids, ids[:1]]).unsqueeze(0)
    probs4 = torch.cat([probs, probs[:1]]).unsqueeze(0)
    ring.push(torch.tensor([0]), ids4, probs4, tok, role, it, torch.tensor([4]))
    emb = torch.arange(20 * 3, dtype=torch.float32).view(20, 3)
    out = mf.assemble_inputs(ring, torch.tensor([0]), 10, n_hist, emb)
    # most recent first: ctx = tok 14; history = 13 (capped), 12 (it 7), 11 (prompt), pad
    assert torch.equal(out["ctx_prob_ids"][0], ids4[0, 3])
    assert out["hist_tok"].tolist() == [[13, 12, 11, 0]]
    assert out["hist_valid"].tolist() == [[True, True, True, False]]
    assert out["hist_role"].tolist() == [[1, 1, 0, 0]]
    # offset = it_self - 1 - it, capped at 15; prompt -> 15; padding -> 0
    assert out["hist_offset"].tolist() == [[15, 2, 15, 0]]
    assert torch.equal(out["hist_prob_ids"][0, 3], torch.zeros(L, 32, dtype=torch.uint8))
    assert torch.equal(out["hist_token_emb"][0], emb[[13, 12, 11, 0]])
    assert set(mf.predictor_kwargs(out)) == {
        "hist_prob_ids", "hist_probs", "hist_role", "hist_offset", "hist_valid", "hist_token_emb",
    }


def test_depth_masks_bits_and_truncation():
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(2, 5, L, E, generator=g)
    bits = mf.depth_masks(logits, top_m=3, h_use=4)
    assert bits.shape == (2, L * E) and bits.dtype == torch.int32
    top = logits.topk(3, -1).indices
    want = np.zeros((2, L * E), np.int64)
    for b in range(2):
        for d in range(4):
            for layer in range(L):
                for e in top[b, d, layer].tolist():
                    want[b, layer * E + e] |= 1 << d
    assert np.array_equal(bits.numpy(), want)
    # int16 round trip reads back as uint16
    as_u16 = bits.to(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(as_u16.astype(np.int64), want)


def test_soft_rank_codes_match_simulator():
    """simulator_for_caching sim_verify_k_hopt_weighted.rank_codes."""
    assert mf.soft_rank_codes(8, 32).tolist() == list(range(9, 33))
    want = [8 + -(-24 * (i + 1 - 8) // 8) for i in range(8, 16)]
    assert mf.soft_rank_codes(8, 16).tolist() == want


def test_depth_masks_and_codes_ranks_9_to_32():
    g = torch.Generator().manual_seed(4)
    logits = torch.randn(2, 5, L, E, generator=g)
    bits, codes = mf.depth_masks_and_codes(logits, 8, 32, 4, mf.soft_rank_codes(8, 32))
    assert torch.equal(bits, mf.depth_masks(logits, 8, 4))
    assert codes.shape == (2, 4, L * E) and codes.dtype == torch.uint8
    order = logits[:, :4].argsort(-1, descending=True)
    want = torch.zeros(2, 4, L, E, dtype=torch.uint8)
    want.scatter_(-1, order[..., 8:32], torch.arange(9, 33, dtype=torch.uint8).expand(2, 4, L, 24))
    want = want.reshape(2, 4, L * E)
    assert torch.equal(codes, want)
    # verify_k = 2: depths 0-2 / 3-4 (of h_use 5) -> steps 0 / 1, best code per step
    logits5 = torch.randn(2, 5, L, E, generator=g)
    _, flat = mf.depth_masks_and_codes(logits5, 8, 32, 5, mf.soft_rank_codes(8, 32))
    _, steps = mf.depth_masks_and_codes(logits5, 8, 32, 5, mf.soft_rank_codes(8, 32), True, 2)
    assert steps.shape == (2, mf.soft_steps(5, True, 2), L * E) == (2, 2, L * E)
    f = torch.where(flat == 0, 255, flat.int())
    for j, (a, b) in enumerate(((0, 3), (3, 5))):
        best = f[:, a:b].amin(1)
        assert torch.equal(steps[:, j].int(), torch.where(best == 255, 0, best)), j
    _, one = mf.depth_masks_and_codes(logits5, 8, 32, 5, mf.soft_rank_codes(8, 32), True, None)
    assert one.shape == (2, 1, L * E)


def test_or_masks_and_truth_mask():
    m = np.array([[1, 0, 2], [4, 8, 0], [16, 0, 0]], np.uint16)
    assert mf.or_masks(m, np.array([True, False, True])).tolist() == [17, 0, 2]
    assert mf.or_masks(m, np.zeros(3, bool)).tolist() == [0, 0, 0]
    top = np.zeros((L, 2), np.int64)
    top[:, 1] = 5
    t = mf.truth_mask([top, None, top], h_use=2)
    assert t[0] == 1 and t[5] == 1 and t[E + 5] == 1 and t.sum() == 2 * L


def test_depth0_usable_fraction():
    m = np.zeros(L * E, np.uint16)
    m[[0, 1, 5 * E, 39 * E]] = 1  # depth 0 at layers 0, 0, 5, 39
    assert mf.depth0_usable_fraction(m, 0) == 1.0
    assert mf.depth0_usable_fraction(m, 1) == 0.5
    assert mf.depth0_usable_fraction(m, 6) == 0.25
    assert mf.depth0_usable_fraction(m, 40) == 0.0


# -- slot pool --------------------------------------------------------------------
class _Flag:
    def __init__(self, v=False):
        self.v = v

    def query(self):
        return self.v


def test_slot_pool_quarantine_and_generations():
    pool = mf.SlotPool(2)
    a = pool.alloc("a")
    b = pool.alloc("b")
    ident = pool.identity("a")
    flag = _Flag(False)
    pool.release("a", flag)
    assert not pool.is_current(ident)
    with pytest.raises(RuntimeError, match="exhausted"):
        pool.alloc("c")  # a's slot still quarantined: a pending graph may read it
    flag.v = True
    c = pool.alloc("c")
    assert c == a and pool.identity("c")[2] == ident[2] + 1
    g = pool.identity("b")
    pool.reset("b")
    assert pool.slot_of("b") == b and not pool.is_current(g)


# -- manager ---------------------------------------------------------------------
class _Sink:
    def __init__(self):
        self.calls = []
        self.soft = []

    def on_forecast(self, mask, t0, now, soft=None):
        self.calls.append((mask.copy(), t0, now))
        if soft is not None:
            self.soft.append((len(self.calls), soft.copy()))


def _mgr(n_d2h=2):
    pool = mf.SlotPool(8)
    events = []
    mgr = mf.ForecastManager(_card(), _Sink(), pool, n_d2h=n_d2h, write_event=events.append)
    return mgr, pool, events


def _publish(mgr, pool, reqs, masks, t0, done):
    seq = mgr.next_seq()
    d2h = mgr.acquire_d2h()
    if d2h is None:
        mgr.drop(seq, t0)
        return None
    host = np.zeros((8, L * E), np.uint16)
    host[: len(reqs)] = masks
    mgr.publish(seq, t0, t0, [pool.identity(r) for r in reqs], 1, d2h, host, done)
    return seq


def test_manager_install_supersede_drop_and_lag():
    mgr, pool, events = _mgr(n_d2h=2)
    for r in "ab":
        pool.alloc(r)
    m1 = np.zeros((1, L * E), np.uint16)
    m1[0, 3] = 1
    m2 = np.zeros((1, L * E), np.uint16)
    m2[0, 4] = 1
    f1, f2 = _Flag(), _Flag()
    _publish(mgr, pool, ["a"], m1, 40, f1)
    _publish(mgr, pool, ["b"], m2, 80, f2)
    assert _publish(mgr, pool, ["a"], m1, 120, _Flag()) is None  # both D2H slots busy
    assert not mgr.poll(80, 0)  # nothing complete: the policy never waits
    f1.v = f2.v = True
    assert mgr.poll(83, 3)  # both complete: newest wins, older superseded
    mask, t0, now = mgr.sink.calls[-1]
    assert (t0, now) == (80, 83) and mask[4] == 1 and mask[3] == 0
    s = mgr.summary()
    assert (s["published"], s["dropped"], s["superseded"], s["installed"]) == (2, 1, 1, 1)
    assert s["install_lag_hist"] == {3: 1}
    kinds = [e["type"] for e in events]
    assert kinds == ["fc_publish", "fc_publish", "fc_drop", "fc_supersede", "fc_install"]
    assert len(mgr._free_d2h) == 2  # both pinned slots released


def test_manager_rebuild_and_pending_filter():
    mgr, pool, events = _mgr()
    for r in "abc":
        pool.alloc(r)
    ma = np.zeros((2, L * E), np.uint16)
    ma[0, 10] = 1  # a
    ma[1, 11] = 2  # b
    f = _Flag(True)
    _publish(mgr, pool, ["a", "b"], ma, 0, f)
    mgr.poll(0, 0)
    assert mgr.sink.calls[-1][0][[10, 11]].tolist() == [1, 2]
    # finish of b: in-force block rebuilt without it, same T0
    pool.release("b", _Flag(True))
    mgr.invalidate(["b"], "finish", 5)
    mask, t0, now = mgr.sink.calls[-1]
    assert mask[10] == 1 and mask[11] == 0 and (t0, now) == (0, 5)
    assert events[-1]["type"] == "fc_rebuild" and events[-1]["reason"] == "finish"
    # a pending block whose contributor finished before install drops it
    mc = np.zeros((2, L * E), np.uint16)
    mc[0, 20] = 1  # a
    mc[1, 21] = 1  # c
    f2 = _Flag(False)
    _publish(mgr, pool, ["a", "c"], mc, 40, f2)
    pool.release("c", _Flag(True))
    f2.v = True
    mgr.poll(40, 0)
    mask = mgr.sink.calls[-1][0]
    assert mask[20] == 1 and mask[21] == 0
    assert mgr.stats["contributors_dropped_at_install"] == 1
    assert events[-1]["kept"] == [list(pool.identity("a"))]


def test_manager_violations():
    mgr, pool, _ = _mgr()
    for r in "ab":
        pool.alloc(r)
    m = np.zeros((2, L * E), np.uint16)
    _publish(mgr, pool, ["a", "b"], m, 0, _Flag(True))
    mgr.poll(0, 0)
    assert mgr.find_violations({"a": 1, "b": 1}, set()) == []
    assert mgr.find_violations({"a": 1}, {"b"}) == []  # finished is fine
    assert mgr.find_violations({"a": 1, "b": 3}, set()) == ["b"]
    assert mgr.find_violations({"a": 1}, set()) == ["b"]  # not scheduled


# -- runtime on CPU with fake events (Gate 1d) ---------------------------------------
class _FakePredictor:
    """Depth d of request b predicts experts (ctx top-8 + d) % 256 at every
    layer, so masks are a checkable function of the ring's ctx row."""

    def __init__(self, T):
        self.T = T
        self.calls = []

    def __call__(self, hid, ctx_ids, ctx_probs, dids, **hist):
        self.calls.append({"hid": hid.clone(), "ctx_ids": ctx_ids.clone(), "dids": dids.clone(), **hist})
        B = ctx_ids.shape[0]
        out = torch.full((B, self.T, L, E), -1.0)
        for d in range(self.T):
            out[:, d].scatter_(-1, (ctx_ids[..., :8].long() + d) % E, 1.0)
        return out


class _Sim:
    """Drives ForecastRuntime like the runner + offloader would: per step,
    begin_step -> 40 capture_layer calls -> end_step, with ticks advancing by
    40 per forward."""

    def __init__(self, card=None, n_d2h=2, auto=True, quarantine=2, max_seqs=4, n_buf=2,
                 hist_active_rows=False, capture_staged=False, topk_dtype=torch.int64,
                 stage_max_tokens=None, soft_top=0, predictor=None):
        self.card = card or _card(h_model=2, n_hist=3, top_m=8)
        self.pool = mf.SlotPool(max_seqs + quarantine)
        self.sink = _Sink()
        self.events = []
        self.mgr = mf.ForecastManager(self.card, self.sink, self.pool, n_d2h=n_d2h, write_event=self.events.append)
        self.fake = mf.FakeSideStream(auto_complete=auto)
        self.pred = predictor or _FakePredictor(self.card.T)
        self.emb = torch.randn(1000, 4)
        self.rt = mf.ForecastRuntime(
            self.card, self.mgr, self.pred, self.emb, max_num_seqs=max_seqs,
            quarantine=quarantine, device="cpu", n_buf=n_buf, drafter_dim=4,
            hidden_dtype=torch.float32, logits_dtype=torch.float32, fake=self.fake,
            hist_active_rows=hist_active_rows, capture_staged=capture_staged,
            stage_max_tokens=stage_max_tokens, soft_top=soft_top,
        )
        self.topk_dtype = topk_dtype
        self.tick = 0
        self.it = 0
        self.g = torch.Generator().manual_seed(7)
        self.ref = _RefRing(self.card.ring_len)
        self.top8 = {}  # (req_id, token id) -> (L, 8) routing, for checks

    def step(self, reqs, finished=(), preempted=(), drafted=True, ctx_rows=None, n_drafts=None):
        self.it += 1
        plan = mf.StepPlan(self.it, reqs, list(finished), list(preempted))
        rows = self.rt.begin_step(plan, self.tick)
        n_tok = sum(r.num_tokens for r in reqs)
        logits = torch.randn(L, max(n_tok, 1), E, generator=self.g)
        topk = logits.topk(8, -1).indices
        topk_in = topk.to(self.topk_dtype)
        self.last_logits, self.last_topk = logits, topk
        for layer in range(L):
            self.mgr.poll(self.tick, layer)
            self.rt.capture_layer(layer, logits[layer], topk_in[layer])
            self.tick += 1
        # reference ring: each request's last <= R rows, reduced like live
        start = 0
        for r in reqs:
            n = min(r.num_tokens, self.card.ring_len, len(r.tail_tok))
            rr = list(range(start + r.num_tokens - n, start + r.num_tokens))
            ids, probs = mf.reduce_router_rows(logits[:, rr].transpose(0, 1), topk[:, rr].transpose(0, 1))
            slot = self.pool.slot_of(r.req_id)
            capped = r.tail_capped or [False] * len(r.tail_tok)
            self.ref.push(slot, [
                (ids[j], probs[j], r.tail_tok[-n:][j], r.tail_role[-n:][j],
                 mf.CAPPED_ITER if capped[-n:][j] else self.it)
                for j in range(n)
            ])
            start += r.num_tokens
        self.rt.drafter_buffer()[: len(reqs)] = torch.randn(len(reqs), self.card.k_draft, 4)
        drafts = torch.randint(1, 1000, (len(reqs), n_drafts or self.card.k_draft))
        if ctx_rows is not None:
            self.rt.set_ctx_rows(torch.tensor(ctx_rows))
        self.rt.end_step(drafts if drafted else None, self.tick, drafted)
        return rows

    def check_ring(self):
        ring = self.rt.ring
        for req, slot in self.pool.owner.items():
            rows = self.ref.rows.get(slot, [])
            assert int(ring.count[slot]) == len(rows), req
            for j, (a, p, t, r, i) in enumerate(rows):
                assert torch.equal(ring.ids[slot, j], a) and torch.equal(ring.probs[slot, j], p)
                assert (int(ring.tok[slot, j]), int(ring.role[slot, j]), int(ring.it[slot, j])) == (t, r, i)


def _prefill(req, n, start_tok=100):
    toks = list(range(start_tok, start_tok + n))
    return mf.ReqStep(req, n, False, toks[-11:], [mf.ROLE_PROMPT] * min(n, 11))


def _decode(req, tok):
    return mf.ReqStep(req, 1, True, [tok], [mf.ROLE_SAMPLED])


def test_runtime_prefill_then_decode_publishes_and_installs():
    s = _Sim()
    s.step([_prefill("a", 6)])  # pure prefill: history updated, no forecast
    s.check_ring()
    assert s.mgr.stats["published"] == 0 and len(s.pred.calls) == 0
    s.step([_decode("a", 500)])
    s.check_ring()
    assert s.mgr.stats["published"] == 1
    call = s.pred.calls[-1]
    # ctx = the token just processed; history = the prompt tail, prompt offsets 15
    ring = s.rt.ring
    slot = s.pool.slot_of("a")
    assert torch.equal(call["ctx_ids"][0], ring.ids[slot, 0])
    assert call["hist_role"].tolist() == [[0, 0, 0]]
    assert call["hist_offset"].tolist() == [[15, 15, 15]]
    # installs at the next forward's layer 0, T0 = the tick after this forward
    s.step([_decode("a", 501)])
    mask, t0, now = s.sink.calls[0]
    assert t0 == 80 and now == 80
    ctx8 = call["ctx_ids"][0, :, :8].long()
    for d in range(s.card.h_use):
        want = np.zeros(L * E, bool)
        for layer in range(L):
            want[layer * E + ((ctx8[layer] + d) % E).numpy()] = True
        assert np.array_equal((mask >> d) & 1 == 1, want), d
    s.check_ring()
    # decode history offsets: the previous decode token is 1 iteration back
    assert s.pred.calls[-1]["hist_offset"].tolist()[0][0] == 1


def test_runtime_mixed_step_only_decode_requests_contribute():
    s = _Sim()
    s.step([_prefill("a", 4)])
    s.step([_decode("a", 7), _prefill("b", 5)])
    s.check_ring()
    blk = s.mgr.pending[-1]
    assert [c[0] for c in blk.contributors] == ["a"]
    assert s.pred.calls[-1]["ctx_ids"].shape[0] == 1


def test_runtime_short_last_chunk_keeps_earlier_tail():
    s = _Sim(card=_card(h_model=2, n_hist=5))
    s.step([_prefill("a", 8, 100)])
    s.step([mf.ReqStep("a", 2, False, [108, 109], [0, 0])])  # short final chunk
    s.check_ring()
    slot = s.pool.slot_of("a")
    assert s.rt.ring.tok[slot].tolist() == [109, 108, 107, 106, 105, 104]


def test_runtime_reorder_and_finish():
    s = _Sim()
    s.step([_prefill("a", 3), _prefill("b", 3, 200)])
    s.step([_decode("a", 1), _decode("b", 2)])
    s.step([_decode("b", 3), _decode("a", 4)])  # batch condensed/reordered
    s.check_ring()
    blk = s.mgr.pending[-1] if s.mgr.pending else s.mgr.in_force
    assert [c[0] for c in blk.contributors] == ["b", "a"]
    # a finishes: in-force block rebuilt without it at the next begin_step
    s.step([_decode("b", 5)], finished=["a"])
    rebuilds = [e for e in s.events if e["type"] == "fc_rebuild"]
    assert rebuilds and rebuilds[-1]["removed"][0][0] == "a"
    assert s.pool.slot_of("a") is None
    s.check_ring()


def test_runtime_preempt_resume_reseeds_with_capped_offsets():
    s = _Sim()
    s.step([_prefill("a", 3)])
    s.step([_decode("a", 10)])
    s.step([_decode("a", 11)])
    s.step([], preempted=["a"])
    assert s.pool.slot_of("a") is None
    # recompute prefill: prompt (0) + generated tokens re-seen (sampled, capped)
    s.step([mf.ReqStep("a", 5, False, [100, 101, 102, 10, 11], [0, 0, 0, 1, 1],
                       [False, False, False, True, True])])
    s.check_ring()
    s.step([_decode("a", 12)])
    call = s.pred.calls[-1]
    assert call["hist_role"].tolist() == [[1, 1, 0]]
    assert call["hist_offset"].tolist() == [[15, 15, 15]]


def test_runtime_violation_rebuilds_and_resets_slot():
    s = _Sim()
    s.step([_prefill("a", 3), _prefill("b", 3)])
    s.step([_decode("a", 1), _decode("b", 2)])
    s.step([_decode("a", 3), _decode("b", 4)])  # installs step-2 block, publishes step 3
    gen_b = s.pool.identity("b")[2]
    # b scheduled with 2 tokens while it is a live contributor -> violation
    s.step([_decode("a", 5), mf.ReqStep("b", 2, False, [6, 7], [1, 1])])
    assert s.mgr.stats["schedule_violations"] == 1
    assert s.pool.identity("b")[2] == gen_b + 1
    assert any(e["type"] == "fc_rebuild" and e["reason"] == "violation" for e in s.events)
    # the pending block published at step 3 still names b: filtered at install
    s.step([_decode("a", 8), _decode("b", 9)])
    inst = [e for e in s.events if e["type"] == "fc_install"][-1]
    assert all(c[0] != "b" or c[2] != gen_b for c in inst["kept"])
    # b's ring was reset (side stream) before step 4's two rows were pushed
    slot_b = s.pool.slot_of("b")
    assert int(s.rt.ring.count[slot_b]) == 3


def test_runtime_quarantine_blocks_reuse_while_graph_pending():
    s = _Sim(auto=False, quarantine=1, max_seqs=2)
    s.step([_prefill("a", 3), _prefill("b", 3)])
    s.step([_decode("a", 1), _decode("b", 2)])  # side work of this step still "pending"
    slot_a = s.pool.slot_of("a")
    s.step([_decode("b", 3)], finished=["a"])
    # a's slot is quarantined behind the pending side work; c gets the spare slot
    s.step([_decode("b", 4), _prefill("c", 2)])
    assert s.pool.slot_of("c") != slot_a
    with pytest.raises(RuntimeError, match="exhausted"):
        s.step([_decode("b", 5), _decode("c", 6), _prefill("d", 2)])


def test_runtime_drop_keeps_history_advancing():
    s = _Sim(auto=False, n_d2h=1)
    s.step([_prefill("a", 3)])
    s.step([_decode("a", 1)])  # takes the only D2H slot; never completes
    s.step([_decode("a", 2)])  # no free slot -> dropped
    s.step([_decode("a", 3)])
    assert s.mgr.stats["dropped"] == 2 and s.mgr.stats["published"] == 1
    s.check_ring()  # history kept advancing through the drops
    s.fake.complete_all()
    s.mgr.poll(s.tick, 0)
    assert s.mgr.stats["installed"] == 1


def test_runtime_no_draft_step_updates_history_only():
    s = _Sim()
    s.step([_prefill("a", 3)])
    s.step([_decode("a", 1)], drafted=False)
    s.check_ring()
    assert s.mgr.stats["published"] == 0


def test_runtime_padding_short_history():
    s = _Sim(card=_card(h_model=2, n_hist=6))
    s.step([_prefill("a", 2)])
    s.step([_decode("a", 9)])
    call = s.pred.calls[-1]
    assert call["hist_valid"].tolist() == [[True, True, False, False, False, False]]
    assert call["hist_offset"].tolist()[0][2:] == [0, 0, 0, 0]


def test_runtime_bucket_padding_uses_scratch_slot_only():
    """3 requests run in bucket 4: the padding row pushes nothing into the
    reserved scratch slot and no real slot is touched twice."""
    s = _Sim(max_seqs=4)
    s.step([_prefill("a", 3), _prefill("b", 4, 200), _prefill("c", 2, 300)])
    s.step([_decode("a", 1), _decode("b", 2), _decode("c", 3)])
    s.check_ring()
    assert int(s.rt.ring.count[s.rt.scratch_slot]) == 0
    assert s.pred.calls[-1]["ctx_ids"].shape[0] == 4  # forecast bucket 4
    blk = s.mgr.pending[-1]
    assert [c[0] for c in blk.contributors] == ["a", "b", "c"]
    assert mf._buckets(6) == [1, 2, 4, 6] and mf._bucket_of(5, [1, 2, 4, 6]) == 6


def test_runtime_active_row_history_matches_full_reduction():
    """Phase 5d O2: reducing only rows [0, b) on steps whose capture rows fit
    in the hist bucket gives the same ring as reducing the whole buffer,
    through prefill, mixed, reorder, finish and short-history steps."""
    sims = [_Sim(hist_active_rows=on) for on in (False, True)]
    kinds = []
    orig = sims[1].rt._run
    sims[1].rt._run = lambda kind, k, b: (kinds.append(kind), orig(kind, k, b))[1]
    script = [
        ([_prefill("a", 5)], ()),
        ([_decode("a", 1), _prefill("b", 3, 200)], ()),
        ([_decode("a", 2), _decode("b", 3)], ()),
        ([_decode("b", 4), _decode("a", 5)], ()),
        ([_decode("b", 6), _prefill("c", 1, 300)], ["a"]),
        ([_decode("c", 7), _decode("b", 8)], ()),
    ]
    for s in sims:
        for reqs, fin in script:
            s.step(reqs, finished=fin)
        s.check_ring()
    a, b = sims[0].rt.ring, sims[1].rt.ring
    for name in ("ids", "probs", "tok", "role", "it", "count"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    # full reduction only where a prefill chunk overflows the bucket (steps 1-2)
    assert kinds.count("hist") == 2 and kinds.count("hist_b") == 4


def test_runtime_staged_capture_matches_per_layer():
    """Phase 5e S1: staging the per-layer router logits / top-k and moving
    them into the capture buffers once per step gives bit-identical capture
    buffers, ring and predictor inputs, through prefill (identity and
    non-identity rows), a prefill larger than `max_rows` (per-layer
    fallback), mixed, reorder, finish and int32 top-k."""
    sims = []
    for on in (False, True):  # _Sim draws embeddings/drafts from the global RNG
        torch.manual_seed(0)
        sims.append(_Sim(capture_staged=on, topk_dtype=torch.int32))
    staged = []
    orig = sims[1].rt._flush_staged
    sims[1].rt._flush_staged = lambda k: (staged.append(sims[1].it), orig(k))[1]
    script = [
        ([_prefill("a", 5)], ()),
        ([_decode("a", 1), _prefill("b", 3, 200)], ()),
        ([_decode("a", 2), _decode("b", 3)], ()),
        # 22 tokens > max_rows (16): per-layer path; c's rows are not identity
        ([_decode("a", 10), _decode("b", 11), _prefill("c", 20, 300)], ()),
        ([_decode("b", 4), _decode("a", 5), _decode("c", 9)], ()),
        ([_decode("b", 6), _decode("c", 12), _prefill("d", 1, 400)], ["a"]),
        ([_decode("d", 7), _decode("c", 13), _decode("b", 8)], ()),
    ]
    caps = [[], []]
    for i, s in enumerate(sims):
        torch.manual_seed(1)
        for reqs, fin in script:
            s.step(reqs, finished=fin)
            k, n = s.rt._set, s.rt._n_rows
            caps[i].append((s.rt.cap_logits[k][:, :n].clone(), s.rt.cap_topk[k][:, :n].clone()))
        s.check_ring()
    for (la, ta), (lb, tb) in zip(*caps):
        assert torch.equal(la, lb) and torch.equal(ta, tb)
    a, b = sims[0].rt.ring, sims[1].rt.ring
    for name in ("ids", "probs", "tok", "role", "it", "count"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    for ca, cb in zip(sims[0].pred.calls, sims[1].pred.calls):
        for key in ca:
            assert torch.equal(ca[key], cb[key]), key
    assert staged == [1, 2, 3, 5, 6, 7]  # step 4 (20-token prefill) fell back
    assert sims[0].sink.calls and len(sims[0].sink.calls) == len(sims[1].sink.calls)


def test_verify_step_masks_groups_depths_by_verify_step():
    """7B V4: with k verified drafts, depths 0..k are the next step, the next
    k+1 depths the step after, and so on; None keeps all in the next step."""
    m = np.array([[1 << 0, 1 << 2, 1 << 3, 1 << 5, 1 << 6, (1 << 1) | (1 << 4)]], np.uint16)
    assert mf.verify_step_masks(m, 2).tolist() == [[1, 1, 2, 2, 4, 3]]
    assert mf.verify_step_masks(m, None).tolist() == [[1, 1, 1, 1, 1, 1]]


def test_manager_verify_maps_all_depths_to_next_step():
    """Phase 7B V1: every depth of a verify forecast is a row of the NEXT
    step, so install ORs the depth bits into bit 0; a live contributor may
    be scheduled with 1 + drafts tokens, but must be scheduled."""
    mgr, pool, _ = _mgr()
    mgr.verify = True
    for r in "ab":
        pool.alloc(r)
    m = np.zeros((2, L * E), np.uint16)
    m[0, 5] = 0b101
    m[1, 6] = 0b010
    _publish(mgr, pool, ["a", "b"], m, 0, _Flag(True))
    mgr.poll(0, 0)
    mask = mgr.sink.calls[-1][0]
    assert mask[[5, 6]].tolist() == [1, 1] and int(mask.max()) == 1
    assert mgr.find_violations({"a": 3, "b": 1}, set()) == []
    assert mgr.find_violations({"a": 3}, set()) == ["b"]


def test_runtime_verify_ctx_is_last_accepted_row():
    """Phase 7B: a verify step runs 1+K rows per request (> max_rows, still
    staged); the ring's ctx row is the one `set_ctx_rows` names after
    sampling (last accepted token), not the step's last row, and draft id
    columns past K stay zero for the H_model-wide predictor."""
    card = _card(h_model=2, n_hist=0, h_use=2)
    s = _Sim(card=card, capture_staged=True, stage_max_tokens=4 * 3)
    s.step([_prefill("a", 3), _prefill("b", 2, 200)])
    # a: bonus + 2 drafts, 1 accepted (row 1); b: bonus + 2 drafts, none (row 3)
    reqs = [mf.ReqStep("a", 3, True, [7], [mf.ROLE_SAMPLED]),
            mf.ReqStep("b", 3, True, [8], [mf.ROLE_SAMPLED])]
    s.step(reqs, ctx_rows=[1, 3], n_drafts=1)
    ring = s.rt.ring
    ids, probs = mf.reduce_router_rows(
        s.last_logits.transpose(0, 1), s.last_topk.transpose(0, 1))
    for req, row in (("a", 1), ("b", 3)):
        slot = s.pool.slot_of(req)
        assert torch.equal(ring.ids[slot, 0], ids[row]), req
        assert torch.equal(ring.probs[slot, 0], probs[row]), req
    call = s.pred.calls[-1]
    assert torch.equal(call["ctx_ids"], ids[[1, 3]])
    assert (call["dids"][:, 0] > 0).all() and (call["dids"][:, 1] == 0).all()
    # a mixed step over stage_max_tokens is captured per layer during the
    # forward: no error, the verify request's ctx is its bonus row (row 0)
    reqs = [mf.ReqStep("a", 3, True, [9], [mf.ROLE_SAMPLED], tail_offset=2),
            _prefill("c", 12, 300)]
    s.step(reqs, ctx_rows=[2, 14], n_drafts=1)
    ids, _ = mf.reduce_router_rows(
        s.last_logits.transpose(0, 1), s.last_topk.transpose(0, 1))
    assert torch.equal(ring.ids[s.pool.slot_of("a"), 0], ids[0])
    assert torch.equal(ring.ids[s.pool.slot_of("c"), 0], ids[14])
    assert s.mgr.stats["ctx_rows_unstaged"] == 1


def test_runtime_verify_gate_keeps_drafts_before_first_poorly_cached():
    """Phase 7B gate: a request keeps drafts 1..i-1 where draft i is the
    first whose predicted experts are < threshold resident; the dropped
    depths are cleared from the block before it installs."""
    card = _card(h_model=2, n_hist=0, h_use=3)
    s = _Sim(card=card, capture_staged=True, stage_max_tokens=4 * 3)
    s.step([_prefill("a", 3), _prefill("b", 2, 200)])
    reqs = [mf.ReqStep("a", 3, True, [7], [mf.ROLE_SAMPLED]),
            mf.ReqStep("b", 3, True, [8], [mf.ROLE_SAMPLED])]
    s.step(reqs, ctx_rows=[2, 5])
    blk = s.mgr.pending[-1]
    m = blk.host_masks[:2].copy()
    d1, d2 = (m >> 1) & 1 == 1, (m >> 2) & 1 == 1
    # a: depth 1 fully resident, depth 2 not at all -> keeps 1 draft;
    # b: nothing resident -> keeps 0
    resident = d1[0] & ~d2[0]
    kept = s.rt.gate_drafts(resident, 0.75)
    assert kept[0] == (0, 1)
    assert kept[1][1] == (1 if resident[d1[1]].mean() >= 0.75 else 0)
    after = blk.host_masks[:2]
    assert not ((after[0] >> 2) & 1).any() and np.array_equal(after[0] & 3, m[0] & 3)
    assert s.mgr.stats["gate_kept_hist"][1] >= 1
    # everything resident keeps all K drafts; a second call without a new
    # forecast is a no-op
    s.step(reqs, ctx_rows=[1, 3])
    assert s.rt.gate_drafts(np.ones(L * E, bool), 0.75) == [(0, 2), (1, 2)]
    assert s.rt.gate_drafts(np.ones(L * E, bool), 0.75) == []


def test_runtime_verify_gate_per_depth_thresholds():
    """A threshold list applies per draft depth (last value repeats): a
    draft at 60% availability passes a 0.5 bar but fails a 0.75 bar."""
    card = _card(h_model=3, n_hist=0, h_use=4)
    s = _Sim(card=card, capture_staged=True, stage_max_tokens=4 * 4)
    s.step([_prefill("a", 3)])
    reqs = [mf.ReqStep("a", 4, True, [7], [mf.ROLE_SAMPLED])]
    for thr, want in (([0.5], 3), ([0.5, 0.5, 0.75], 2), ([0.75], 0)):
        s.step(reqs, ctx_rows=[3])
        m = s.mgr.pending[-1].host_masks[:1].copy()
        resident = np.zeros(L * E, bool)
        for d in (1, 2, 3):  # 60% of each depth's own experts resident
            keys = np.flatnonzero((m[0] >> d) & 1)
            resident[keys[: int(0.6 * len(keys))]] = True
        pred = [np.flatnonzero((m[0] >> d) & 1) for d in (1, 2, 3)]
        fr = [resident[k].mean() for k in pred]
        assert all(0.5 <= f < 0.75 for f in fr), fr
        assert s.rt.gate_drafts(resident, thr) == [(0, want)]


def test_runtime_verify_gate_counts_base_token_experts():
    """With `count_base`, experts predicted for the next step's base tokens
    (depth 0 of every decode request) count as available: they load anyway."""
    card = _card(h_model=2, n_hist=0, h_use=3)
    s = _Sim(card=card, capture_staged=True, stage_max_tokens=4 * 3)
    s.step([_prefill("a", 3), _prefill("b", 2, 200)])
    reqs = [mf.ReqStep("a", 3, True, [7], [mf.ROLE_SAMPLED]),
            mf.ReqStep("b", 3, True, [8], [mf.ROLE_SAMPLED])]
    for count_base in (False, True):
        s.step(reqs, ctx_rows=[2, 5])
        m = s.mgr.pending[-1].host_masks[:2].copy()
        base = ((m & 1) != 0).any(0)
        d1a = (m[0] >> 1) & 1 == 1
        # a's depth-1 experts: all available only through the base tokens
        resident = d1a & ~base
        assert (d1a & base).any()
        kept = dict(s.rt.gate_drafts(resident, 0.999, count_base=count_base))
        assert (kept[0] >= 1) == count_base


@pytest.mark.parametrize("wait_l0", [False, True])
def test_runtime_wait_l0_installs_previous_block_at_layer0(wait_l0):
    """Phase 5d O12: with the host no longer waiting for the drafter in
    bookkeeping, the next iteration's layer-0 poll waits for the previous
    iteration's block, so it still installs at layer 0 (lag 0)."""
    s = _Sim(auto=False)
    s.rt.wait_l0 = wait_l0
    s.step([_prefill("a", 3)])
    s.step([_decode("a", 1)])  # publishes; its side work has not completed
    s.step([_decode("a", 2)])
    inst = [e for e in s.events if e["type"] == "fc_install"]
    if not wait_l0:
        assert not inst and s.mgr.stats["l0_waits"] == 0
        return
    assert [(e["layer_idx"], e["tick"] - e["t0"]) for e in inst] == [(0, 0)]
    assert s.mgr.stats["l0_waits"] == 1


def test_manager_install_drops_depths_past_the_drafted_ones():
    """7H (VLLM_MTP_BG_DEPTH): a block forecast from n drafts keeps depths
    0..n only (deeper depths came from zero drafter rows); a block without
    a draft count keeps every depth."""
    mgr, pool, _ = _mgr()
    pool.alloc("a")
    m = np.zeros((8, L * E), np.uint16)
    m[0, 5] = 0b1111  # depths 0-3
    for drafts, want in ((2, 0b0111), (None, 0b1111)):
        seq, d2h = mgr.next_seq(), mgr.acquire_d2h()
        mgr.publish(seq, 0, 0, [pool.identity("a")], 1, d2h, m.copy(), _Flag(True), drafts=drafts)
        assert mgr.poll(1, 1)
        assert mgr.sink.calls[-1][0][5] == want


class _RandPredictor:
    """Tie-free logits, kept for checks."""

    def __init__(self, T):
        self.T, self.out = T, []
        self.g = torch.Generator().manual_seed(12)

    def __call__(self, hid, ctx_ids, ctx_probs, dids, **hist):
        self.out.append(torch.randn(ctx_ids.shape[0], self.T, L, E, generator=self.g))
        return self.out[-1]


def test_runtime_soft_tier_installs_after_each_block():
    """VLLM_EC_FC_SOFT_TOP: every install is followed by the soft tier of the
    same block, the kept requests' codes for ranks 9..32 of each (depth,
    layer); without it the sink gets none."""
    card = _card(h_model=2, n_hist=3, top_m=8)
    s = _Sim(card, soft_top=32, predictor=_RandPredictor(card.T))
    s.step([_prefill("a", 6), _prefill("b", 4, 300)])
    s.step([_decode("a", 500), _decode("b", 501)])
    s.step([_decode("a", 502), _decode("b", 503)])
    assert len(s.sink.calls) == 1 and [n for n, _ in s.sink.soft] == [1]
    lg = s.pred.out[0][:2, : card.h_use]
    order = lg.argsort(-1, descending=True)
    codes = torch.zeros(2, card.h_use, L, E, dtype=torch.uint8)
    codes.scatter_(-1, order[..., 8:32], torch.arange(9, 33, dtype=torch.uint8).expand(
        2, card.h_use, L, 24))
    got = s.sink.soft[0][1]
    assert got.shape == (2, card.h_use, L * E) and (got > 8).sum() > 1000
    assert np.array_equal(got, codes.reshape(2, card.h_use, L * E).numpy())
    plain = _Sim(card, predictor=_RandPredictor(card.T))
    for reqs in ([_prefill("a", 6)], [_decode("a", 500)], [_decode("a", 501)]):
        plain.step(reqs)
    assert len(plain.sink.calls) == 1 and plain.sink.soft == []


def test_manager_retire_drops_the_in_force_block():
    """7H depth controller "off": retire() drops the in-force block and tells
    the sink (the policy falls back to its unpredicted order)."""
    mgr, pool, _ = _mgr()
    cleared = []
    mgr.sink.on_forecast_cleared = lambda: cleared.append(1)
    pool.alloc("a")
    m = np.zeros((8, L * E), np.uint16)
    m[0, 5] = 1
    seq, d2h = mgr.next_seq(), mgr.acquire_d2h()
    mgr.publish(seq, 0, 0, [pool.identity("a")], 1, d2h, m, _Flag(True))
    assert mgr.poll(1, 1) and mgr.in_force is not None
    mgr.retire()
    assert mgr.in_force is None and cleared == [1] and mgr.stats["retired"] == 1
    mgr.retire()  # nothing in force: no-op
    assert cleared == [1]

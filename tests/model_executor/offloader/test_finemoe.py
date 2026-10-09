# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the FineMoE core (agents/paper_mlsys/finemoe PLAN Phase 1):
searches against brute force, Eqs. 6-8 and RDY by hand, eviction order."""

import numpy as np
import pytest

from vllm.model_executor.offloader import finemoe as fm
from vllm.model_executor.offloader.expert_cache import (
    EvictionContext,
    FineMoEEviction,
    VictimFeatures,
    create_eviction,
)

L, J, H, D = 8, 16, 12, 3


def _maps(rng, n, num_layers=L, num_experts=J):
    return rng.dirichlet(np.full(num_experts, 0.3), size=(n, num_layers)).astype(
        np.float32
    )


def _store(rng, n, capacity=None):
    s = fm.ExpertMapStore(capacity or n, L, J, H, D)
    s.insert_batch(rng.normal(size=(n, H)), _maps(rng, n))
    return s


def _cos(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


def test_semantic_search_matches_brute_force_and_ties_lowest():
    rng = np.random.default_rng(0)
    s = _store(rng, 30)
    q = rng.normal(size=(4, H))
    scores, idx = s.semantic_search(q)
    raw = s.embeddings
    for b in range(4):
        ref = [_cos(q[b], raw[c]) for c in range(30)]
        assert idx[b] == int(np.argmax(ref))
        assert scores[b] == pytest.approx(max(ref), abs=1e-6)
    # an exact duplicate of entry 5 appended later: entry 5 wins the tie
    s2 = fm.ExpertMapStore(40, L, J, H, D)
    s2.insert_batch(raw, s.maps)
    s2.insert(raw[5], s.maps[5])
    assert s2.semantic_search(raw[5])[1][0] == 5


def test_trajectory_incremental_matches_brute_force():
    rng = np.random.default_rng(1)
    s = _store(rng, 50)
    cur = _maps(rng, 3)
    search = fm.TrajectorySearch(s, 3)
    for m in range(L):
        scores, idx = search.observe(cur[:, m])
        for b in range(3):
            ref = [
                _cos(cur[b, : m + 1].ravel(), s.maps[c, : m + 1].ravel())
                for c in range(50)
            ]
            assert idx[b] == int(np.argmax(ref))
            assert scores[b] == pytest.approx(max(ref), abs=1e-6)
    with pytest.raises(ValueError):
        search.observe(cur[:, 0])


def test_trajectory_rebuilds_after_mid_iteration_insert():
    rng = np.random.default_rng(2)
    s = _store(rng, 10, capacity=20)
    cur = _maps(rng, 1)
    search = fm.TrajectorySearch(s, 1)
    search.observe(cur[:, 0])
    search.observe(cur[:, 1])
    # insert an entry identical to the current trajectory: it must win, exactly
    s.insert(rng.normal(size=H), cur[0])
    scores, idx = search.observe(cur[:, 2])
    assert idx[0] == 10 and scores[0] == pytest.approx(1.0, abs=1e-6)


def test_rdy_replaces_most_redundant_by_hand():
    rng = np.random.default_rng(3)
    s = _store(rng, 6)
    e_new, m_new = rng.normal(size=H), _maps(rng, 1)[0]
    w = D / L
    ref = [
        w * _cos(e_new, s.embeddings[c])
        + (1 - w) * _cos(m_new.ravel(), s.maps[c].ravel())
        for c in range(6)
    ]
    np.testing.assert_allclose(s.redundancy(e_new, m_new), ref, atol=1e-6)
    want = int(np.argmax(ref))
    before = s.maps.copy()
    v = s.version
    assert s.insert(e_new, m_new) == want
    assert s.size == 6 and s.version == v + 1
    np.testing.assert_array_equal(s.maps[want], m_new)
    keep = [c for c in range(6) if c != want]
    np.testing.assert_array_equal(s.maps[keep], before[keep])


def test_rdy_weights_semantic_by_d_over_l():
    # Two entries: one with the same embedding, one with the same map. With
    # d/L < 1/2 the map match is the more redundant one.
    e0, e1 = np.eye(H)[0], np.eye(H)[1]
    m0: np.ndarray = np.full((L, J), 1.0 / J, np.float32)
    m1: np.ndarray = np.zeros((L, J), np.float32)
    m1[:, 0] = 1.0
    s = fm.ExpertMapStore(2, L, J, H, D)
    s.insert(e0, m1)  # same embedding as the new entry
    s.insert(e1, m0)  # same map as the new entry
    assert s.insert(e0, m0) == 1


def test_select_prefetch_eqs_6_to_8():
    p: np.ndarray = np.zeros(J, np.float32)
    p[[3, 1, 7, 2]] = [0.5, 0.25, 0.125, 0.125]
    # delta 0.75 is met with equality by {3, 1}: Eq. 7 is >=
    assert set(np.flatnonzero(fm.select_prefetch(p, 0.25, top_k=1))) == {3, 1}
    # delta 0.8: needs a third expert; the 0.125 tie goes to expert 2
    assert set(np.flatnonzero(fm.select_prefetch(p, 0.2, top_k=1))) == {3, 1, 2}
    # high score: delta 0, so only the K minimum (Eq. 8)
    assert set(np.flatnonzero(fm.select_prefetch(p, 1.0, top_k=2))) == {3, 1}
    assert fm.select_prefetch(p, 0.99, top_k=8).sum() == 8
    # negative score: delta clipped to 1, every nonzero expert
    assert set(np.flatnonzero(fm.select_prefetch(p, -0.5, top_k=1))) == {3, 1, 7, 2}
    # batched rows with per-row scores
    rows = np.stack([p, p[::-1]])
    m = fm.select_prefetch(rows, np.array([1.0, 0.25]), top_k=1)
    assert m[0].sum() == 1 and m[0, 3]
    assert set(np.flatnonzero(m[1])) == {J - 1 - 3, J - 1 - 1}
    with pytest.raises(ValueError):
        fm.select_prefetch(p, 0.5, top_k=0)


def test_combine_requests_union_and_max():
    probs = np.array([[0.6, 0.1, 0.3], [0.2, 0.7, 0.1]])
    masks = np.array([[True, False, False], [False, True, False]])
    p, m = fm.combine_requests(probs, masks)
    np.testing.assert_allclose(p, [0.6, 0.7, 0.3])
    np.testing.assert_array_equal(m, [True, True, False])


def test_predictor_layers_and_order():
    rng = np.random.default_rng(4)
    s = _store(rng, 20)
    pred = fm.FineMoEPredictor(s, top_k=2)
    q = s.embeddings[[7, 7]] * 2.0  # exact matches: score 1, delta 0
    sem = pred.begin(q)
    assert [x.layer for x in sem] == list(range(D))
    for x in sem:
        assert x.mask.sum() == 2 and (x.entries == 7).all()
        np.testing.assert_allclose(x.p, s.maps[7, x.layer])
    cur = _maps(rng, 2)
    with pytest.raises(ValueError):
        pred.observe(1, cur[:, 1])
    targets = [pred.observe(m, cur[:, m]) for m in range(L)]
    assert [t.layer for t in targets if t] == list(range(D, L))
    assert all(t is None for t in targets[L - D :])
    t = targets[0]
    assert t is not None
    np.testing.assert_allclose(t.p, s.maps[t.entries, D].max(0))


def test_prefetch_queue_priority_by_hand():
    q = fm.PrefetchQueue(num_layers=4, num_experts=4)
    for layer, row in [(1, [0.5, 0.0, 0.2, 0.0]), (3, [0.0, 0.9, 0.0, 0.3])]:
        q.add(
            fm.LayerPrediction(
                layer, np.array(row), np.array(row) > 0, np.zeros(1), np.zeros(1)
            )
        )
    # now = 0: 1:0 -> 0.5, 3:1 -> 0.3, 1:2 -> 0.2, 3:3 -> 0.1
    np.testing.assert_array_equal(q.ordered(0), [4, 13, 6, 15])
    # now = -1 (iteration start): 1:0 0.25, 3:1 0.225, 1:2 0.1, 3:3 0.075
    np.testing.assert_array_equal(q.ordered(-1), [4, 13, 6, 15])
    # resident keys and passed layers drop out
    resident: np.ndarray = np.zeros(16, bool)
    resident[13] = True
    np.testing.assert_array_equal(q.ordered(1, resident), [15])
    q.discard([4])
    np.testing.assert_array_equal(q.ordered(0), [13, 6, 15])
    # equal priority: lower key first
    q.reset()
    q.add(
        fm.LayerPrediction(
            2, np.array([0.4, 0.4, 0, 0]), np.array([1, 1, 0, 0], bool),
            np.zeros(1), np.zeros(1),
        )
    )
    np.testing.assert_array_equal(q.ordered(0), [8, 9])


def test_prefetch_queue_top_equals_ordered_prefix():
    """The live issue path's partial sort must pick exactly what the full
    sort does, ties at the cut included (coarse p makes them common)."""
    rng = np.random.default_rng(5)
    for _ in range(300):
        q = fm.PrefetchQueue(num_layers=L, num_experts=J)
        for layer in rng.choice(L, size=rng.integers(1, L + 1), replace=False):
            p = rng.integers(0, 4, size=J) / 4.0
            q.add_row(int(layer), p, rng.random(J) < 0.5)
        q.discard(rng.choice(L * J, size=10))
        now = int(rng.integers(-1, L))
        resident = rng.random(L * J) < 0.5 if rng.random() < 0.7 else None
        for k in (0, 1, 2, 3, 8, 1000):
            np.testing.assert_array_equal(
                q.top(now, resident, k), q.ordered(now, resident)[:k]
            )


def test_store_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(5)
    s = _store(rng, 9)
    path = str(tmp_path / "store.npz")
    s.save(path)
    t = fm.ExpertMapStore.load(path, capacity=12)
    assert (t.size, t.capacity, t.distance) == (9, 12, D)
    np.testing.assert_array_equal(t.maps, s.maps)
    np.testing.assert_allclose(t.embeddings, s.embeddings, atol=1e-7)


def test_store_rejects_bad_maps():
    s = fm.ExpertMapStore(2, L, J, H, D)
    with pytest.raises(ValueError):
        s.insert(np.ones(H), np.ones((L, J), np.float32))  # rows sum to J
    with pytest.raises(ValueError):
        s.insert(np.ones(H), np.full((L, J + 1), 1 / (J + 1), np.float32))
    with pytest.raises(ValueError):
        s.semantic_search(np.ones(H))  # empty store


def _ctx():
    return EvictionContext(cur_layer_idx=0, num_layers=2, tick=1, max_freq=1)


def test_finemoe_eviction_p_times_freq():
    ev = create_eviction("finemoe")
    assert isinstance(ev, FineMoEEviction)
    ev.bind_num_experts(4)
    ev.bind_num_layers(2)
    kid = np.array([0, 1, 5, 6])
    freq = np.array([3.0, 1.0, 2.0, 0.0])
    f = VictimFeatures(freq=freq, key_id=kid)
    # p starts at 1.0: plain LFU order
    np.testing.assert_allclose(ev.score([], f, _ctx()), freq)
    ev.set_layer_p(1, np.array([0.0, 0.9, 0.05, 0.0]))
    np.testing.assert_allclose(ev.score([], f, _ctx()), [3.0, 1.0, 1.8, 0.0])
    ev.reset_p(1 / 4)
    np.testing.assert_allclose(ev.score([], f, _ctx()), freq / 4)


def test_finemoe_eviction_key_id_tiebreak():
    ev = FineMoEEviction(tiebreak_key_id=True)
    ev.bind_num_experts(4)
    ev.bind_num_layers(2)
    f = VictimFeatures(
        freq=np.array([2.0, 1.0, 1.0, 1.0]), key_id=np.array([7, 5, 2, 3])
    )
    rank = ev.score([], f, _ctx())
    # keep 1.0 three-way tie -> key 2, 3, 5; then key 7
    np.testing.assert_array_equal(np.argsort(rank), [2, 3, 1, 0])


def test_capture_rows_layout():
    from types import SimpleNamespace as NS

    from vllm.model_executor.offloader import finemoe_runtime as fr

    reqs = {
        # decode: input token = output[done - n_prompt]
        "a": NS(num_computed_tokens=5, num_prompt_tokens=3,
                output_token_ids=[10, 11, 12], prompt_token_ids=[1, 2, 3]),
        # chunk that completes the prompt: rows 3..6, prompt ends at row 5
        "b": NS(num_computed_tokens=2, num_prompt_tokens=5,
                output_token_ids=[], prompt_token_ids=[4, 5, 6, 7, 8]),
        # a mid-prompt chunk: nothing recorded
        "c": NS(num_computed_tokens=0, num_prompt_tokens=9,
                output_token_ids=[], prompt_token_ids=list(range(9))),
        "d": NS(num_computed_tokens=3, num_prompt_tokens=3,
                output_token_ids=[42], prompt_token_ids=[1, 2, 3]),
    }
    rows = fr.capture_rows(["a", "b", "c", "d"], [1, 3, 4, 1], reqs)
    got = [(r.req_id, r.kind, r.row, r.position, r.token_id) for r in rows]
    assert got == [
        ("a", fr.KIND_DECODE, 0, 5, 12),
        ("b", fr.KIND_PROMPT_END, 3, 4, 8),
        ("d", fr.KIND_DECODE, 8, 3, 42),
    ]


def test_capture_writes_softmax_and_topk(tmp_path):
    import torch

    from vllm.model_executor.offloader import finemoe_runtime as fr

    cap = fr.FineMoECapture(str(tmp_path))
    cap.bind(3)
    g = torch.Generator().manual_seed(0)
    logits = [torch.randn(5, J, generator=g) for _ in range(3)]
    topk = [torch.randint(0, J, (5, 2), generator=g) for _ in range(3)]

    def step(rows, layers=3):
        cap.begin_step(rows)
        for i in range(layers):
            cap.capture_layer(i, logits[i], topk[i])
        cap.end_step()

    step([fr.CaptureRow("x", 0, 4, 7, 99), fr.CaptureRow("y", 0, 1, 3, 98)])
    step([fr.CaptureRow("x", 0, 0, 8, 97)], layers=1)  # incomplete: dropped
    step([fr.CaptureRow("z", 1, 2, 5, 96)])
    # readable before close (the server is killed, never closed)
    c = fr.load_capture(tmp_path)
    assert c.req_id.tolist() == ["x", "y", "z"]
    assert c.kind.tolist() == [0, 0, 1] and c.position.tolist() == [7, 3, 5]
    assert c.token_id.tolist() == [99, 98, 96]
    rows = [4, 1, 2]
    want = torch.stack([torch.softmax(lg[rows].float(), -1) for lg in logits], 1)
    np.testing.assert_allclose(c.probs, want.numpy(), atol=1e-7)
    np.testing.assert_array_equal(
        c.topk, torch.stack([t[rows] for t in topk], 1).numpy()
    )
    assert cap.stats == {"steps": 2, "rows": 3, "incomplete_steps": 1}
    # a torn last write: rows.jsonl ahead of the data is cut to the data
    with open(tmp_path / "rows.jsonl", "a") as f:
        f.write('["w", 0, 1, 1]\n')
    assert fr.load_capture(tmp_path).req_id.tolist() == ["x", "y", "z"]
    cap.close()


# -- GPU port (PLAN D12) vs the numpy reference ---------------------------------
_DEVICES = ["cpu"] + (["cuda"] if __import__("torch").cuda.is_available() else [])


def _gap_ok(sims_row, tol=1e-4):
    top = np.sort(sims_row)[-2:]
    return top[1] - top[0] > tol


@pytest.mark.parametrize("device", _DEVICES)
def test_gpu_select_prefetch_matches_numpy(device):
    import torch

    from vllm.model_executor.offloader import finemoe_gpu as fg

    rng = np.random.default_rng(6)
    probs = _maps(rng, 50)[:, 0]  # (50, J)
    scores = rng.uniform(-0.2, 1.1, size=50)
    want = fm.select_prefetch(probs, scores, top_k=3)
    got = fg.select_prefetch(
        torch.tensor(probs, device=device), torch.tensor(scores, device=device), 3
    )
    np.testing.assert_array_equal(got.cpu().numpy(), want)
    p = np.zeros(J, np.float32)
    p[[3, 1, 7, 2]] = [0.5, 0.25, 0.125, 0.125]
    m = fg.select_prefetch(
        torch.tensor(p, device=device), torch.tensor(0.2, device=device), 1
    )
    assert set(np.flatnonzero(m.cpu().numpy())) == {3, 1, 2}


@pytest.mark.parametrize("device", _DEVICES)
def test_gpu_searches_match_numpy(device):
    import torch

    from vllm.model_executor.offloader import finemoe_gpu as fg

    rng = np.random.default_rng(7)
    s = _store(rng, 40)
    g = fg.GpuExpertMapStore(s, device, top_k=2)
    ref = fm.FineMoEPredictor(s, top_k=2)
    q = rng.normal(size=(3, H))
    cur = _maps(rng, 3)
    want = ref.begin(q)
    got = g.begin(torch.tensor(q, dtype=torch.float32, device=device))
    for w, x in zip(want, got):
        assert w.layer == x.layer
        np.testing.assert_array_equal(x.entries.cpu().numpy(), w.entries)
        np.testing.assert_allclose(x.scores.cpu().numpy(), w.scores, atol=1e-5)
        np.testing.assert_allclose(x.p.cpu().numpy(), w.p, atol=1e-7)
        np.testing.assert_array_equal(x.mask.cpu().numpy(), w.mask)
    search = fm.TrajectorySearch(s, 3)
    for m in range(L):
        w = ref.observe(m, cur[:, m])
        x = g.observe(m, torch.tensor(cur[:, m], device=device))
        assert (w is None) == (x is None)
        search.observe(cur[:, m])
        if w is None or x is None:
            continue
        sims = search._dots / (
            np.sqrt(search._sq)[:, None] * s.prefix_norms[None, :, m]
        )
        if not all(_gap_ok(r) for r in sims):
            continue  # an fp32 near-tie may pick the other entry
        assert x.layer == w.layer
        np.testing.assert_array_equal(x.entries.cpu().numpy(), w.entries)
        np.testing.assert_allclose(x.scores.cpu().numpy(), w.scores, atol=1e-5)
        np.testing.assert_array_equal(x.mask.cpu().numpy(), w.mask)


@pytest.mark.parametrize("device", _DEVICES)
def test_gpu_insert_matches_numpy(device):
    import torch

    from vllm.model_executor.offloader import finemoe_gpu as fg

    rng = np.random.default_rng(8)
    s = _store(rng, 12)
    g = fg.GpuExpertMapStore(s, device)
    e_new, m_new = rng.normal(size=(5, H)), _maps(rng, 5)
    np.testing.assert_allclose(
        g.redundancy(torch.tensor(e_new[0], device=device),
                     torch.tensor(m_new[0], device=device)).cpu().numpy(),
        s.redundancy(e_new[0], m_new[0]), atol=1e-5,
    )
    want = s.insert_batch(e_new, m_new)
    got = g.insert_batch(torch.tensor(e_new, dtype=torch.float32, device=device),
                         torch.tensor(m_new, device=device))
    assert [int(i) for i in got] == want
    back = g.to_numpy_store()
    np.testing.assert_array_equal(back.maps, s.maps)
    np.testing.assert_allclose(back.embeddings, s.embeddings, atol=1e-6)
    np.testing.assert_allclose(g.pnorm.cpu().numpy(), s.prefix_norms, rtol=1e-5)
    np.testing.assert_array_equal(
        g.maps_lm.cpu().numpy(), s.maps.transpose(1, 0, 2)
    )


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="CUDA graphs")
def test_graphed_search_matches_eager():
    import torch

    from vllm.model_executor.offloader import finemoe_gpu as fg

    rng = np.random.default_rng(9)
    s = _store(rng, 30)
    eager = fg.GpuExpertMapStore(s, "cuda", top_k=2, max_batch=4)
    gs = fg.GraphedSearch(fg.GpuExpertMapStore(s, "cuda", top_k=2, max_batch=4))
    for b in (3, 1):
        q = torch.tensor(rng.normal(size=(b, H)), dtype=torch.float32, device="cuda")
        cur = torch.tensor(_maps(rng, b), device="cuda")  # (b, L, J)
        gs.emb_in[:b] = q
        gs.logits_in[:, :b] = cur.transpose(0, 1).log()  # softmax(log p) ~= p
        gs.begin(b)
        for m in range(L):
            gs.observe(b, m)
        torch.cuda.synchronize()
        rows = gs.rows_in[:, :b].clone()
        torch.testing.assert_close(rows, cur.transpose(0, 1), atol=1e-6, rtol=1e-5)
        want = eager.begin(q)
        for m in range(L):
            x = eager.observe(m, rows[m])
            if x is not None:
                want.append(x)
        torch.cuda.synchronize()
        for w in want:
            t = w.layer
            if t < D:  # semantic: torch path, all outputs
                torch.testing.assert_close(gs.out_p[t], w.p)
                assert torch.equal(gs.out_mask[t], w.mask)
                assert torch.equal(gs.out_idx[t, :b], w.entries)
                torch.testing.assert_close(gs.out_score[t, :b], w.scores)
            pack = gs.out_pack[t]  # trajectory: Triton select, packed only
            torch.testing.assert_close(pack[:J], w.p)
            assert torch.equal(pack[J : 2 * J] > 0.5, w.mask)
            torch.testing.assert_close(pack[2 * J], w.scores.mean())
    e, m = rng.normal(size=H), _maps(rng, 1)[0]
    gs.ins_emb.copy_(torch.tensor(e, dtype=torch.float32))
    gs.ins_map.copy_(torch.tensor(m))
    gs.insert()
    want_idx = eager.insert(torch.tensor(e, dtype=torch.float32, device="cuda"),
                            torch.tensor(m, device="cuda"))
    torch.cuda.synchronize()
    assert int(gs.ins_idx) == int(want_idx)
    assert torch.equal(gs.g.maps, eager.maps) and torch.equal(gs.g.maps_lm, eager.maps_lm)
    torch.testing.assert_close(gs.g.pnorm, eager.pnorm)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="CUDA graphs")
def test_runtime_step_matches_numpy_predictor(tmp_path, monkeypatch):
    """The live per-layer path (side-stream replays, host pack, queue) yields
    the numpy predictor's sets and leaves the caller's stream current."""
    import torch

    from vllm.model_executor.offloader import finemoe_runtime as fr

    load = fm.ExpertMapStore.load
    monkeypatch.setattr(
        fm.ExpertMapStore, "load", staticmethod(lambda path: load(path, 40))
    )
    rng = np.random.default_rng(11)
    s = _store(rng, 40)
    s.save(str(tmp_path / "store.npz"))
    table = torch.tensor(rng.normal(size=(50, H)), dtype=torch.float32, device="cuda")
    rt = fr.FineMoERuntime(
        str(tmp_path / "store.npz"), torch.device("cuda"), max_batch=3,
        embed_fn=lambda ids: table[ids], top_k=2,
    )
    ref = fm.ExpertMapStore.load(str(tmp_path / "store.npz"))
    main = torch.cuda.Stream()
    n_pred = 0
    # (rows of this forward, row index of each request): identity, then gather
    for n_tok, rows_at, tok in ((2, [0, 1], [3, 7]), (3, [2], [9])):
        rows = [fr.CaptureRow(f"r{i}", fr.KIND_DECODE, r, 5, t)
                for i, (r, t) in enumerate(zip(rows_at, tok))]
        cur = _maps(rng, n_tok)  # (n_tok, L, J)
        emb = table[tok].double().cpu().numpy()
        pred = fm.FineMoEPredictor(ref, top_k=2)
        want = pred.begin(emb)
        with torch.cuda.stream(main):
            rt.begin_step(rows, has_prompt=False, new_prompt=False)
            for m in range(L):
                rt.consume(m)
                logits = torch.tensor(np.log(cur[:, m]), device="cuda")
                rt.capture_layer(m, logits)
                assert torch.cuda.current_stream() == main
                x = pred.observe(m, cur[rows_at, m])
                if x is not None:
                    want.append(x)
            rt.end_step()
        torch.cuda.synchronize()
        n_pred += len(want)
        assert rt.stats["predictions"] == n_pred
        ref.insert_batch(emb, cur[rows_at])  # the runtime's end_step inserts
        for w in want:
            np.testing.assert_array_equal(rt.queue._pending[w.layer], w.mask)
            np.testing.assert_allclose(
                rt.queue._p[w.layer][w.mask], w.p[w.mask], rtol=1e-5, atol=1e-6
            )


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="Triton")
def test_triton_select_pack_matches_torch():
    import torch

    from vllm.model_executor.offloader import finemoe_gpu as fg

    g = torch.Generator(device="cpu").manual_seed(10)
    C, Jr = 50, 256
    maps = torch.distributions.Dirichlet(torch.full((Jr,), 0.3)).sample((C,))
    maps[3, :16] = 1.0 / 64  # exact ties
    maps[3, 16:] *= (1 - 0.25) / maps[3, 16:].sum()
    maps = maps.cuda()
    out = torch.zeros(2 * Jr + 1, device="cuda")
    for trial in range(40):
        b = 1 + trial % 4
        idx = torch.randint(0, C, (b,), generator=g).cuda()
        if trial % 5 == 0:
            idx[0] = 3
        score = (torch.rand(b, generator=g) * 1.4 - 0.2).cuda()
        for k in (1, 8):
            fg._select_pack_kernel[(1,)](maps, idx, score.clamp(-1, 1), out, b, k, J=Jr)
            probs = maps[idx]
            m = fg.select_prefetch(probs, score.clamp(-1, 1), k)
            torch.testing.assert_close(out[:Jr], probs.amax(0))
            assert torch.equal(out[Jr : 2 * Jr] > 0.5, m.any(0)), (trial, k)
            torch.testing.assert_close(out[2 * Jr], score.clamp(-1, 1).mean())

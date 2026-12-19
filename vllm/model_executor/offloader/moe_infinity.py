# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoE-Infinity (Xue et al., arXiv:2401.14361 v3) as an expert-cache baseline.

Contract: `agents/paper_mlsys/moe-infinty/PLAN.md`. Pure numpy (no torch, no
vLLM imports) so the live offloader, the offline replay and the tests run the
same code; helper scripts load this file by path.

Terms (paper Sec 4.3/4.5):

* EAM: an L x E table of counts; cell (i, j) = tokens routed to expert j of
  layer i.
* rEAM: a request's EAM summed over its iterations (decode only here; the
  prefill rEAM is kept apart, as in the paper).
* EAMC: a fixed-capacity collection of finished requests' rEAMs. A full EAMC
  replaces the entry most similar to the incoming one (Appendix B.1).

Similarity (Sec 4.5): cosine of the flattened EAMs after each row is
normalized to relative frequencies (an all-zero row stays zero).

The per-layer hot loops are numba kernels (vLLM already depends on numba).

Per decode-only iteration (PLAN section 2, O1/O2/O5/O6):

* after routing at layer l, each request's iEAM (this iteration only) is
  matched over layers 0..l; the best EAMC entry plus exact ties are summed and
  row-normalized; rows i > l are scaled by `1 - (i - l)/L` (Figure 5). Batch
  > 1: per-request pEAMs are summed (Q7);
* eviction (Algorithm 1): keep-score
  `p = (pEAM[l][e] + eps) * (1 - l/L) / sum_j pEAM[l][j]`, layers from 0,
  smallest evicted first, ties to the least recently used;
* prefetch: each decode request's top-8 experts of layer l + 1 by pEAM (> 0);
  nothing after the last layer.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from numba import njit

NUM_LAYERS = 40
NUM_EXPERTS = 256
EAMC_CAPACITY = 1000  # authors' trace_capacity; PLAN Q3
EPS = 1e-8  # Algorithm 1's epsilon (authors' code); PLAN O3
PREFETCH_TOP = 8  # per request (PLAN Q4b)


def row_normalize(eam: np.ndarray) -> np.ndarray:
    """Rows of `eam` ([..., L, E]) divided by their sums; zero rows stay zero."""
    eam = np.asarray(eam, dtype=np.float32)
    s = eam.sum(axis=-1, keepdims=True)
    return np.divide(eam, s, out=np.zeros_like(eam), where=s > 0)


class EAMC:
    """Fixed-capacity EAM collection (paper Sec 4.5, Appendix B.1).

    Keeps, per slot, the raw counts, the row-normalized table (also as an
    [L, E, C] copy, so one layer's few routed experts are a contiguous gather
    across all entries) and the prefix sums over layers of its squared row
    norms (for the incremental cosine over layers 0..l, PLAN section 4).
    """

    def __init__(self, capacity: int = EAMC_CAPACITY,
                 num_layers: int = NUM_LAYERS, num_experts: int = NUM_EXPERTS):
        self.capacity = int(capacity)
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        shape = (self.capacity, self.num_layers, self.num_experts)
        self.counts: np.ndarray = np.zeros(shape, np.float32)
        self.norm: np.ndarray = np.zeros(shape, np.float32)
        self.norm_t: np.ndarray = np.zeros(
            (self.num_layers, self.num_experts, self.capacity), np.float32)
        self.row_tot: np.ndarray = np.zeros((self.capacity, self.num_layers), np.float64)
        # sq_prefix[c, l] = sum_{i <= l} ||norm[c, i]||^2
        self.sq_prefix: np.ndarray = np.zeros((self.capacity, self.num_layers), np.float64)
        # inv_root[l, c] = 1 / sqrt(sq_prefix[c, l]), 0 where the prefix is empty
        self.inv_root: np.ndarray = np.zeros((self.num_layers, self.capacity), np.float64)
        self.size = 0
        self.inserts = 0
        self.replacements = 0

    def _store(self, slot: int, eam: np.ndarray) -> None:
        self.counts[slot] = eam
        self.norm[slot] = row_normalize(eam)
        self.norm_t[:, :, slot] = self.norm[slot]
        self.row_tot[slot] = self.norm[slot].sum(axis=-1, dtype=np.float64)
        self.sq_prefix[slot] = sq = np.cumsum(
            np.square(self.norm[slot], dtype=np.float64).sum(axis=-1))
        root = np.sqrt(sq)
        self.inv_root[:, slot] = np.divide(1.0, root, out=np.zeros_like(root), where=root > 0)

    def whole_cosine(self, eam: np.ndarray) -> np.ndarray:
        """Cosine of the flattened row-normalized `eam` with every stored entry."""
        q: np.ndarray = row_normalize(eam).reshape(-1).astype(np.float64)
        n = self.size
        dots = self.norm[:n].reshape(n, -1) @ q
        qn = np.sqrt(np.dot(q, q))
        en = np.sqrt(self.sq_prefix[:n, -1])
        den = qn * en
        return np.divide(dots, den, out=np.zeros(n), where=den > 0)

    def insert(self, eam: np.ndarray) -> int:
        """Add a finished request's rEAM; return its slot.

        Not full: next free slot. Full: replace the entry with the smallest
        cosine distance (largest cosine) to the incoming EAM (Appendix B.1,
        Figure 10); ties go to the lowest slot. An all-zero EAM is rejected
        (-1): it has no direction to compare.
        """
        eam = np.asarray(eam, dtype=np.float32)
        if eam.shape != (self.num_layers, self.num_experts):
            raise ValueError(f"EAM shape {eam.shape}")
        if not eam.any():
            return -1
        if self.size < self.capacity:
            slot = self.size
            self.size += 1
        else:
            slot = int(np.argmax(self.whole_cosine(eam)))
            self.replacements += 1
        self._store(slot, eam)
        self.inserts += 1
        return slot

    def save(self, path: str) -> None:
        np.save(path, self.counts[: self.size])

    @classmethod
    def from_counts(cls, counts: np.ndarray, capacity: int = EAMC_CAPACITY) -> EAMC:
        """An EAMC holding `counts` ([n, L, E], n <= capacity) in slot order."""
        counts = np.asarray(counts, dtype=np.float32)
        n, num_layers, num_experts = counts.shape
        if n > capacity:
            raise ValueError(f"{n} entries > capacity {capacity}")
        eamc = cls(capacity, num_layers, num_experts)
        for i in range(n):
            eamc._store(i, counts[i])
        eamc.size = n
        return eamc


def layer_proximity(cur_layer: int, num_layers: int) -> np.ndarray:
    """Figure 5 step 3: rows i > l scaled by `1 - (i - l)/L`; rows <= l by 1."""
    f: np.ndarray = np.ones(num_layers, np.float64)
    i = np.arange(cur_layer + 1, num_layers)
    f[cur_layer + 1:] = 1.0 - (i - cur_layer) / num_layers
    return f


def alg1_keep_score(peam: np.ndarray, row_sum: np.ndarray, key_id: np.ndarray,
                    num_experts: int, eps: float = EPS) -> np.ndarray:
    """Algorithm 1 lines 11-12 for cached experts `key_id` (= layer * E + e).

    `p = (pEAM[l][e] + eps) * (1 - l/L) / sum_j pEAM[l][j]`, layers from 0 (O5),
    with `peam` the flat [L * E] predicted EAM and `row_sum` its [L] row sums.
    A layer whose row sum is 0 scores 0 (predicted inactive); decode rEAMs
    never have such a row.
    """
    num_layers = row_sum.shape[0]
    layer: np.ndarray = key_id // num_experts
    s = row_sum[layer]
    num = (peam[key_id] + eps) * (1.0 - layer / num_layers)
    return np.divide(num, s, out=np.zeros(key_id.shape, np.float64), where=s > 0)


@njit(cache=True)
def _nb_add_layer(dot, qsq, m, ids, n):  # pragma: no cover - numba
    """dot[r, :n] += mean_j m[ids[r, j], :n]; qsq[r] += 1/k (one token per
    request, k distinct experts: the iEAM row is 1/k on ids[r])."""
    R, k = ids.shape
    inv_k = 1.0 / k
    acc = np.empty(n, np.float64)
    for r in range(R):
        acc[:] = 0.0
        for j in range(k):
            row = m[ids[r, j]]
            for c in range(n):
                acc[c] += row[c]
        for c in range(n):
            dot[r, c] += acc[c] * inv_k
        qsq[r] += inv_k


@njit(cache=True)
def _nb_match(dot, qsq, inv_root, cos, match, nmatch):  # pragma: no cover - numba
    """cos = dot * inv_root / |q|; match[r, :nmatch[r]] = entries equal to the max."""
    R, n = dot.shape
    for r in range(R):
        s = 1.0 / np.sqrt(qsq[r])
        best = -np.inf
        for c in range(n):
            v = dot[r, c] * inv_root[c] * s
            cos[r, c] = v
            if v > best:
                best = v
        m = 0
        for c in range(n):
            if cos[r, c] == best:
                match[r, m] = c
                m += 1
        nmatch[r] = m


@njit(cache=True)
def _nb_sum_slots(norm, slots, out):  # pragma: no cover - numba
    """out = sum over r of norm[slots[r]] (float64, in order of r)."""
    out[:] = 0.0
    L, E = out.shape
    for r in range(slots.shape[0]):
        t = norm[slots[r]]
        for i in range(L):
            for e in range(E):
                out[i, e] += t[i, e]


@njit(cache=True)
def _nb_ptable(x, f, coef, eps, out):  # pragma: no cover - numba
    """Algorithm 1 table: out[l * E + e] = (x[l, e] * f[l] + eps) * coef[l]."""
    L, E = x.shape
    for i in range(L):
        a = f[i]
        b = coef[i]
        for e in range(E):
            out[i * E + e] = (x[i, e] * a + eps) * b


@njit(cache=True)
def _nb_topk_union(rows, summed, top):  # pragma: no cover - numba
    """Per row its `top` largest positive entries (ties: lower index), union
    ordered by `summed` descending (ties: lower index)."""
    R, E = rows.shape
    mark = np.zeros(E, np.bool_)
    for r in range(R):
        order = np.argsort(-rows[r], kind="mergesort")
        for j in range(min(top, E)):
            e = order[j]
            if rows[r, e] > 0:
                mark[e] = True
    ids = np.flatnonzero(mark)
    return ids[np.argsort(-summed[ids], kind="mergesort")]


@njit(cache=True)
def _nb_top_rows(norm, slots, nxt, top, summed, mark, out):  # pragma: no cover - numba
    """`_nb_topk_union` / the one-request branch of `prefetch_candidates`
    without sorting all E values: per slot, its `top` largest entries of row
    `nxt` (ties: lower index; only > 0) are marked; the marked ids are written
    to `out` by `summed` descending (ties: lower index). Returns the count."""
    E = mark.shape[0]
    mark[:] = False
    mine = np.zeros(E, np.bool_)
    for r in range(slots.shape[0]):
        row = norm[slots[r], nxt]
        mine[:] = False
        for _ in range(min(top, E)):
            best = -1.0
            bi = -1
            for e in range(E):
                v = row[e]
                if v > best and not mine[e]:
                    best = v
                    bi = e
            if bi < 0 or not row[bi] > 0:
                break
            mine[bi] = True
            mark[bi] = True
    m = 0
    for e in range(E):
        if mark[e]:
            m += 1
    taken = np.zeros(E, np.bool_)
    for j in range(m):
        best = -np.inf
        bi = -1
        for e in range(E):
            if mark[e] and not taken[e] and summed[e] > best:
                best = summed[e]
                bi = e
        taken[bi] = True
        out[j] = bi
    return m


@njit(cache=True)
def _nb_layer_step(dot, qsq, m, ids, n, inv_root, cos, match, nmatch, norm, row_tot,
                   f, g, nxt, top, sum_out, rs, coef, mark, cand):  # pragma: no cover
    """One decode layer of the predictor in one call (fair-baselines Phase 4e):
    `_nb_add_layer` (ids sorted per row) and `_nb_match`, then -- unless some
    request has tied best entries (status 2: the caller finalizes in Python) --
    what `_finalize` derives: `rs = f * tot`, `coef = g / rs` (0 where
    rs == 0), the pEAM sum for more than one request (`_nb_sum_slots` into
    `sum_out`; one request: the matched entry's row, read by the caller), and
    layer `nxt`'s prefetch ids into `cand`. Same float operations, same order.
    Returns (status, number of ids): status 0 = no prediction, 1 = prediction."""
    R, k = ids.shape
    L, E = row_tot.shape[1], norm.shape[2]
    inv_k = 1.0 / k
    acc = np.empty(n, np.float64)
    for r in range(R):
        acc[:] = 0.0
        for j in range(k):
            row = m[ids[r, j]]
            for c in range(n):
                acc[c] += row[c]
        for c in range(n):
            dot[r, c] += acc[c] * inv_k
        qsq[r] += inv_k
    tied = False
    for r in range(R):
        s = 1.0 / np.sqrt(qsq[r])
        best = -np.inf
        for c in range(n):
            v = dot[r, c] * inv_root[c] * s
            cos[r, c] = v
            if v > best:
                best = v
        cnt = 0
        for c in range(n):
            if cos[r, c] == best:
                match[r, cnt] = c
                cnt += 1
        nmatch[r] = cnt
        if cnt != 1:
            tied = True
    if tied:
        return 2, 0
    tot = np.zeros(L, np.float64)
    for r in range(R):
        sl = match[r, 0]
        for i in range(L):
            tot[i] += row_tot[sl, i]
    has = False
    for i in range(L):
        rs[i] = f[i] * tot[i]
        coef[i] = g[i] / rs[i] if rs[i] > 0 else 0.0
        if rs[i] != 0:
            has = True
    if R > 1:
        sum_out[:] = 0.0
        for r in range(R):
            t = norm[match[r, 0]]
            for i in range(L):
                for e in range(E):
                    sum_out[i * E + e] += t[i, e]
    if not has:
        return 0, 0
    if nxt >= L:
        return 1, 0
    if R == 1:
        summed = norm[match[0, 0], nxt].astype(np.float64)
    else:
        summed = sum_out[nxt * E:(nxt + 1) * E]
    return 1, _nb_top_rows(norm, match[:, 0].copy(), nxt, top, summed, mark, cand)


class _ReqTrace:
    __slots__ = ("decode", "prefill", "cos", "match", "peam_rows", "peam_tot")

    def __init__(self, num_layers: int, num_experts: int):
        self.decode: np.ndarray = np.zeros((num_layers, num_experts), np.float32)
        self.prefill: np.ndarray = np.zeros((num_layers, num_experts), np.float32)
        self.cos: np.ndarray | None = None  # [C] cosine over layers 0..l
        self.match: np.ndarray | None = None  # matched EAMC slots
        self.peam_rows: np.ndarray | None = None  # [L, E] row-normalized, no proximity
        self.peam_tot: np.ndarray | None = None  # [L] row sums of peam_rows (1 or 0)


class MoEInfinityPredictor:
    """Tracer + PredictEAM for one engine (PLAN Phase 2).

    Per iteration: `begin_step(layout, finished)` with the batch layout in row
    order (request id, rows, is decode); then `observe_layer(l, topk)` at each
    MoE layer in order with that layer's routed expert ids ([rows, k]).

    Every step traces each request's rEAMs. On a decode-only step,
    `observe_layer` also adds layer l to each request's running dot product
    and query norm (one [R, C] array for the batch); the match (best + exact
    ties) and the pEAM are finalized lazily, at the first read of
    `has_prediction` / `keep_score` / `prefetch_candidates` / `peam` after
    the layer, so a layer with no miss pays only the running update. The pEAM
    is kept as per-request row-normalized tables, their sum and the proximity
    vector; `peam` materializes the summed L x E table.
    """

    def __init__(self, eamc: EAMC, eps: float = EPS, prefetch_top: int = PREFETCH_TOP):
        self.eamc = eamc
        self.L = eamc.num_layers
        self.E = eamc.num_experts
        self.eps = eps
        self.prefetch_top = prefetch_top
        self.reqs: dict[str, _ReqTrace] = {}
        self.layout: list[tuple[str, int, bool]] = []
        self.decode_only = False
        # predict on steps that include a prompt too (fair-baselines PLAN 4.3)
        self.predict_prefill = False
        self._predict = False
        self.cur_layer = -1
        self.row_sum: np.ndarray = np.zeros(self.L, np.float64)
        self._g: np.ndarray = 1.0 - np.arange(self.L) / self.L  # Algorithm 1 layer weight (O5)
        self._prox: np.ndarray = np.stack([layer_proximity(i, self.L) for i in range(self.L)])
        self._f: np.ndarray = self._prox[0]  # proximity at the current layer
        self._coef: np.ndarray = np.zeros(self.L, np.float64)  # _g / row_sum
        self._rows: list[np.ndarray] = []  # per-request [L, E] row-normalized
        self._sum: np.ndarray | None = None  # [L * E] float64 sum of _rows
        self._p: np.ndarray | None = None  # [L * E] Algorithm 1 table, built on first use
        self._n = 0  # EAMC entries compared this step
        self._dot: np.ndarray = np.zeros((0, 0), np.float64)  # [R, n]
        self._qsq: np.ndarray = np.zeros(0, np.float64)  # [R]
        self._cos: np.ndarray = np.zeros((0, 0), np.float64)  # [R, n]
        self._mt: np.ndarray = np.zeros((0, 0), np.int64)  # [R, n] matched slots
        self._nm: np.ndarray = np.zeros(0, np.int64)  # [R] number matched
        self._dirty = False
        self._has_pred = False
        self._fast = False  # decode-only step, one token per request (`observe_layer_eager`)
        self._cand: np.ndarray | None = None  # next-layer ids from `_nb_layer_step`
        self._mark: np.ndarray = np.zeros(self.E, np.bool_)
        self.version = 0  # bumped whenever the prediction may change
        self.stats = {"steps": 0, "decode_steps": 0, "matches": 0, "tied_matches": 0,
                      "finished": 0, "eamc_inserts": 0, "empty_finished": 0}
        _warm_kernels()

    def begin_step(self, layout: Sequence[tuple[str, int, bool]],
                   finished: Iterable[str] = ()) -> None:
        for rid in finished:
            tr = self.reqs.pop(rid, None)
            if tr is None:
                continue
            self.stats["finished"] += 1
            if self.eamc.insert(tr.decode) < 0:
                self.stats["empty_finished"] += 1
            else:
                self.stats["eamc_inserts"] += 1
        self.layout = [(r, int(n), bool(d)) for r, n, d in layout]
        self.decode_only = bool(self.layout) and all(d for _, _, d in self.layout)
        for rid, _, _ in self.layout:
            tr = self.reqs.get(rid)
            if tr is None:
                tr = self.reqs[rid] = _ReqTrace(self.L, self.E)
            tr.cos = tr.match = tr.peam_rows = tr.peam_tot = None
        self._n = self.eamc.size
        self._predict = bool(self.layout) and (self.decode_only or self.predict_prefill)
        self._fast = self.decode_only and all(n == 1 for _, n, _ in self.layout)
        self._cand = None
        self.version += 1
        r = len(self.layout) if self._predict else 0
        self._dot = np.zeros((r, self._n), np.float64)
        self._qsq = np.zeros(r, np.float64)
        self._cos = np.empty((r, self._n), np.float64)
        self._mt = np.empty((r, self._n), np.int64)
        self._nm = np.zeros(r, np.int64)
        self.cur_layer = -1
        self._dirty = False
        self._has_pred = False
        self._rows = []
        self._sum = None
        self._p = None
        self.stats["steps"] += 1
        self.stats["decode_steps"] += int(self.decode_only)

    def observe_layer(self, layer: int, topk: np.ndarray) -> None:
        if layer != self.cur_layer + 1:
            raise ValueError(f"layer {layer} after {self.cur_layer}")
        self.cur_layer = layer
        self._cand = None
        self.version += 1
        topk = np.asarray(topk)
        if sum(n for _, n, _ in self.layout) != topk.shape[0]:
            raise ValueError(f"layout rows != routing rows {topk.shape[0]}")
        norm_t = self.eamc.norm_t
        n_ent = self._n
        if self.decode_only and all(n == 1 for _, n, _ in self.layout):
            ids = np.sort(topk, axis=1).astype(np.int64)
            if not (ids[:, 1:] == ids[:, :-1]).any():
                # one token per request, distinct experts: iEAM row = 1/k on `ids`
                for i, (rid, _, _) in enumerate(self.layout):
                    self.reqs[rid].decode[layer, ids[i]] += 1.0
                if n_ent:
                    _nb_add_layer(self._dot, self._qsq, norm_t[layer], ids, n_ent)
                    self._dirty = True
                return
        start = 0
        for i, (rid, n, is_decode) in enumerate(self.layout):
            rows = topk[start:start + n]
            start += n
            counts = np.bincount(rows.reshape(-1), minlength=self.E)
            tr = self.reqs[rid]
            (tr.decode if is_decode else tr.prefill)[layer] += counts
            if self._predict and n_ent:
                nz = np.flatnonzero(counts)
                q = counts[nz] / counts.sum()
                self._dot[i] += q @ norm_t[layer, nz, :n_ent].astype(np.float64)
                self._qsq[i] += float(np.dot(q, q))
                self._dirty = True

    def observe_layer_eager(self, layer: int, topk: np.ndarray) -> None:
        """`observe_layer`, then (decode-only steps, one token per request,
        distinct experts) the match, pEAM, Algorithm 1 table and next-layer
        prefetch ids at once in `_nb_layer_step`: the state `has_prediction`,
        `ptable` and `prefetch_candidates` read afterwards is the one the lazy
        path builds, value for value. Other steps: `observe_layer` as is."""
        n_ent = self._n
        if not (self._fast and n_ent and layer == self.cur_layer + 1):
            self.observe_layer(layer, topk)
            return
        topk = np.asarray(topk)
        if len(self.layout) != topk.shape[0]:
            raise ValueError(f"layout rows != routing rows {topk.shape[0]}")
        ids = np.sort(topk, axis=1).astype(np.int64)
        if (ids[:, 1:] == ids[:, :-1]).any():
            self.observe_layer(layer, topk)
            return
        self.cur_layer = layer
        for i, (rid, _, _) in enumerate(self.layout):
            self.reqs[rid].decode[layer, ids[i]] += 1.0
        eamc = self.eamc
        R = len(self.layout)
        f = self._prox[layer]
        sum_out = np.empty(self.L * self.E if R > 1 else 0, np.float64)
        rs = np.empty(self.L, np.float64)
        coef = np.empty(self.L, np.float64)
        cand = np.empty(self.prefetch_top * R, np.int64)
        status, nc = _nb_layer_step(
            self._dot, self._qsq, eamc.norm_t[layer], ids, n_ent, eamc.inv_root[layer, :n_ent],
            self._cos, self._mt, self._nm, eamc.norm, eamc.row_tot, f, self._g,
            layer + 1, self.prefetch_top, sum_out, rs, coef, self._mark, cand)
        self.version += 1
        if status == 2:
            self._dirty = True  # tied entries: `_finalize` at the first read
            self._cand = None
            return
        self.stats["matches"] += R
        self._dirty = False
        self._rows = []
        self._sum = eamc.norm[self._mt[0, 0]].reshape(-1) if R == 1 else sum_out
        self._f = f
        self.row_sum = rs
        self._coef = coef
        self._has_pred = status == 1
        self._p = None
        self._cand = cand[:nc]

    def score_parts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(x, f, coef) with Algorithm 1 keep-score `(x[k] * f[l] + EPS) *
        coef[l]` for key k of layer l -- what `ptable` tabulates; None
        without a prediction."""
        if not self.has_prediction or self._sum is None:
            return None
        return self._sum, self._f, self._coef

    def _finalize(self) -> None:
        """Best entry + exact ties per request (cosine over layers 0..l), then
        the summed, row-normalized pEAM with layer proximity (Figure 5)."""
        self.version += 1
        self._dirty = False
        self._p = None
        layer, eamc = self.cur_layer, self.eamc
        _nb_match(self._dot, self._qsq, eamc.inv_root[layer, : self._n],
                  self._cos, self._mt, self._nm)
        rows: list[np.ndarray] = []
        tot: np.ndarray = np.zeros(self.L, np.float64)
        for i, (rid, _, _) in enumerate(self.layout):
            tr = self.reqs[rid]
            tr.cos = self._cos[i]
            tr.match = m = self._mt[i, : self._nm[i]].copy()
            self.stats["matches"] += 1
            if m.size == 1:
                tr.peam_rows = eamc.norm[m[0]]
                tr.peam_tot = eamc.row_tot[m[0]]
            else:
                self.stats["tied_matches"] += 1
                tr.peam_rows = row_normalize(eamc.counts[m].sum(axis=0))
                tr.peam_tot = tr.peam_rows.sum(axis=-1, dtype=np.float64)
            rows.append(tr.peam_rows)
            tot += tr.peam_tot
        self._rows = rows
        if len(rows) == 1:
            self._sum = rows[0].reshape(-1)
        elif (self._nm == 1).all():
            out: np.ndarray = np.empty((self.L, self.E), np.float64)
            _nb_sum_slots(eamc.norm, self._mt[:, 0].copy(), out)
            self._sum = out.reshape(-1)
        else:
            self._sum = np.sum(rows, axis=0, dtype=np.float64).reshape(-1)
        self._f = f = self._prox[layer]
        self.row_sum = rs = f * tot
        self._coef = self._g / rs if rs.all() else np.divide(
            self._g, rs, out=np.zeros(self.L), where=rs > 0)
        self._has_pred = bool(rs.any())

    @property
    def has_prediction(self) -> bool:
        if self._dirty:
            self._finalize()
        return self._has_pred

    @property
    def peam(self) -> np.ndarray:
        """The summed pEAM, flat [L * E] (diagnostics and tests)."""
        if not self.has_prediction or self._sum is None:
            return np.zeros(self.L * self.E, np.float64)
        return (self._sum.reshape(self.L, self.E) * self._f[:, None]).reshape(-1)

    def ptable(self) -> np.ndarray | None:
        """The Algorithm 1 keep-score of every key, flat [L * E]:
        `(f_l * x + eps) * (1 - l/L) / row_sum_l`, built once per layer.
        None without a prediction (every score 0)."""
        if not self.has_prediction or self._sum is None:
            return None
        if self._p is None:
            self._p = np.empty(self.L * self.E, np.float64)
            _nb_ptable(self._sum.reshape(self.L, self.E), self._f, self._coef, self.eps, self._p)
        return self._p

    def keep_score(self, key_id: np.ndarray) -> np.ndarray:
        """`alg1_keep_score(self.peam, self.row_sum, key_id)`, as a gather from
        `ptable`."""
        p = self.ptable()
        if p is None:
            return np.zeros(key_id.shape, np.float64)
        return p[key_id]

    def prefetch_candidates(self) -> np.ndarray:
        """Expert ids of layer l + 1: per decode request its top-`prefetch_top`
        by pEAM (> 0, ties to the lower id), union ordered by the summed pEAM
        (descending). Empty after the last layer (O6) or without a prediction."""
        if self._cand is not None:
            return self._cand
        nxt = self.cur_layer + 1
        if nxt >= self.L or not self.has_prediction or self._sum is None:
            return np.zeros(0, np.int64)
        if len(self._rows) == 1:
            row = self._rows[0][nxt]
            top = np.argsort(-row, kind="stable")[: self.prefetch_top]
            return top[row[top] > 0]
        rows = np.stack([r[nxt] for r in self._rows])                       # [R, E]
        summed = self._sum[nxt * self.E:(nxt + 1) * self.E]
        return _nb_topk_union(rows, summed, self.prefetch_top)


_WARM = False


def _warm_kernels() -> None:
    """Compile the numba kernels for the dtypes the predictor uses (once per
    process; `cache=True` keeps the machine code on disk across processes)."""
    global _WARM
    if _WARM:
        return
    m32: np.ndarray = np.zeros((4, 3), np.float32)
    dot = np.zeros((1, 3))
    _nb_add_layer(dot, np.ones(1), m32, np.zeros((1, 2), np.int64), 3)
    _nb_match(dot, np.ones(1), np.ones(3), np.empty((1, 3)), np.empty((1, 3), np.int64),
              np.zeros(1, np.int64))
    xs: list[np.ndarray] = [m32, m32.astype(np.float64)]
    for x in xs:
        _nb_ptable(x, np.ones(4), np.ones(4), EPS, np.empty(12))
    _nb_topk_union(m32, np.zeros(3), 2)
    n3 = np.zeros((3, 4, 3), np.float32)
    _nb_layer_step(np.zeros((1, 3)), np.zeros(1), m32[:3].T.copy(), np.zeros((1, 2), np.int64),
                   3, np.ones(3), np.empty((1, 3)), np.empty((1, 3), np.int64),
                   np.zeros(1, np.int64), n3, np.zeros((3, 4)), np.ones(4), np.ones(4),
                   1, 2, np.empty(0), np.empty(4), np.empty(4), np.zeros(3, np.bool_),
                   np.empty(2, np.int64))
    _nb_sum_slots(np.zeros((2, 4, 3), np.float32), np.zeros(1, np.int64), np.empty((4, 3)))
    _WARM = True

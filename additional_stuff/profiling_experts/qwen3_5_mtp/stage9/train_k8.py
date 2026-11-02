"""K=8 predictor training / feature screening on horizon_cache_s9.

The K=4 trainers (stage7/horizon_models.py, phase_*_screen.py) are hardwired
to the K=4 caches and their 1+4 label tokens, so nothing could read the Stage 9
dataset. This is their K=8 successor: 1+H label tokens for H up to 8, the new
top-32-with-ids routing input, the token-identity features of PLAN Decision 7M,
and the from-prefill samples the K=4 cache always dropped.

Reused unchanged from the K=4 code so numbers stay comparable: the trunk shape,
masked BCE, the request-grouped 70/15/15 seed-0 split, and `ap_per_layer` /
`coverage` from stage7.horizon_models.

Variants are '+'-joined feature sets; `base` alone is drafter_hidden +
last_accepted_topk (the adopted Session 14 stack minus its extras).

  base        drafter_hidden[:H] + last_accepted_topk            (always on)
  soft_w      router weights in the multi-hot instead of 1.0     [adopted S14]
  draft_ids   embedded d_1..d_H                                  [adopted S14]
  prior       empirical P(expert | token id, layer) of d_1..d_H  [4a.1]
  prev_ids    embedded ids of the last 3 real tokens             [4a.3]
  top32       last accepted token's top-32 probs scattered at their REAL
              expert ids -- untestable on the K=4 corpus, which stored the
              tail's values without ids. `tail32` (values only) was rejected
              at -0.0014; this is the version with identity.        [7M]
  curr        the stale current_topk, kept only for A/B
  nacc        num_accepted_prev / from_prefill as scalars        [4a.5]
  decay       decayed expert-frequency window over this request's recent real
              tokens (half-life 64). NOT the rejected `history`, which was a
              3-iteration binary multi-hot.                        [4b.3]
  scalars     per-layer top1-top8 weight margin of the last real token, and the
              stickiness overlap between the last two real tokens. Entropy is
              deliberately absent -- top-32 holds only ~34% of this router's
              softmax mass, so a trace-derived entropy is a truncated
              estimate, while the margin is exact.                   [4c]

--embed-init {none,init,frozen} seeds the token-embedding table from the target
model's own input embedding (stage9/embed_init.py); `frozen` also stops its
gradient, which is the variant that would claw back the +17M params.

  python -m stage9.train_k8 --H 1 --device cuda:0 --out OUT.json \\
      --variants base,base+prior,base+draft_ids+soft_w

MEMORY: drafter_hidden is sliced to H steps at load, so H=1 holds ~3 GB of
features on the GPU but H=8 holds ~23 GB. Use --max-per-workload to trim.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage9.training_utils import L, E, ap_per_layer, coverage, request_grouped_split  # noqa: E402
from stage9.joint_infer import (PRIOR_SOURCES, GatedPrior, HistoryEncoder, build_decoder,  # noqa: E402
                                history_padding_mask)

CACHE_ROOT = Path("/export3/obasit/ClusterMoE/mtp_pred/horizon_cache_s9")
PRIOR_PATH = Path(os.environ.get(
    "MTP_PRIOR_PATH", "/export3/obasit/ClusterMoE/mtp_pred/token_prior_s9/prior.npz"))
WORKLOADS = ("codegen", "sharegpt", "wildchat")
WIN_CFG = {"hidden": 4096, "depth": 3, "dropout": 0.1, "lr": 3e-4, "batch_size": 512, "weight_decay": 0.0}
VOCAB_SIZE, EMBED_DIM, TOP_M = 260_000, 64, 32
ALL_FEATURES = ("soft_w", "draft_ids", "prior", "prev_ids", "top32", "curr", "nacc",
                "decay", "scalars")
EMBED_INIT = Path(os.environ.get(
    "MTP_EMBED_INIT_PATH", "/export3/obasit/ClusterMoE/mtp_pred/token_embed_init_s9/embed_init.npz"))
ROUTER_PATH = Path("/export3/obasit/ClusterMoE/mtp_pred/router_weights_s9/router.npz")
LOSSES = ("bce", "softmax", "bce_softmax", "soft_bce", "bce_hardneg", "asl", "bce_trunc_kd", "bce_rank32")
TEACHER_LOSSES = ("soft_bce", "bce_trunc_kd", "bce_rank32")     # need the router top-32 fields
LOSS_DEFAULTS = {"hardneg_lambda": 0.1, "hardneg_k": 8,
                 "soft_weight": 1.0, "trunc_lambda": 1.0, "rank_lambda": 0.1, "rank_margin": 0.0, "rank_kneg": 8,
                 "asl_gamma_neg": 4.0, "asl_gamma_pos": 0.0, "asl_clip": 0.05}
TEACHER_FIELDS = ("bonus_prob_ids", "bonus_probs", "draft_prob_ids", "draft_probs")
HIST_FIELDS = ("hist_trow", "hist_tok", "hist_role", "hist_offset")     # stage9.build_history


def hardneg_rank(logits, y, k: int = 8):
    """(b,T,L,E) -> (b,T): pairwise logistic ranking of each target layer's 8 TRUE
    experts over its k highest-scoring WRONG experts (user, 2026-09-23).

    Hard negatives are chosen on DETACHED scores (selection is not differentiated),
    then every (true, hard-negative) pair pays softplus(s_neg - s_pos): the RankNet
    / BPR form, smooth and margin-free. Mean over the 8*k pairs, then over layers,
    so it is a per-token quantity exactly like BCE's and masks the same way.

    Unlike the softmax loss that failed here, this never REPLACES BCE: it only adds
    a within-row ordering pressure on the few negatives that actually compete for
    the top-8, and leaves BCE to set the cross-row calibration that micro-AP needs."""
    pos = y.topk(8, -1).indices                                        # the 8 true experts
    neg = logits.detach().masked_fill(y > 0, float("-inf")).topk(k, -1).indices
    s_p = logits.gather(-1, pos)                                       # (b,T,L,8)
    s_n = logits.gather(-1, neg)                                       # (b,T,L,k)
    return F.softplus(s_n[..., None, :] - s_p[..., :, None]).mean((-2, -1)).mean(-1)


def asymmetric_loss(logits, y, gamma_neg: float = 4.0, gamma_pos: float = 0.0,
                    clip: float = 0.05, eps: float = 1e-8):
    """(b,T,L,E) -> (b,T): Asymmetric Loss, Ridnik et al. 2021 (arXiv:2009.14119),
    written to match the authors' reference AsymmetricLoss:
      * negatives: probability SHIFTING by `clip` (p_m = max(p - m, 0)), which zeroes
        the loss of very easy negatives outright, and focusing (p_m)^gamma_neg
      * positives: focusing (1-p)^gamma_pos (0 here: plain log-likelihood)
      * the focusing weight is computed without gradient
        (disable_torch_grad_focal_loss=True in the reference)
    Defaults are the paper's recommended multi-label setting. Mean over (L,E) per
    token, like BCE, so the masking and reduction downstream are unchanged."""
    p = torch.sigmoid(logits)
    p_neg = (1 - p + clip).clamp(max=1) if clip > 0 else 1 - p        # = 1 - max(p - m, 0)
    los = y * torch.log(p.clamp(min=eps)) + (1 - y) * torch.log(p_neg.clamp(min=eps))
    if gamma_neg > 0 or gamma_pos > 0:
        with torch.no_grad():
            pt = p * y + p_neg * (1 - y)
            w = torch.pow(1 - pt, gamma_pos * y + gamma_neg * (1 - y))
        los = los * w
    return -los.mean((2, 3))


def trunc_kd(logits, t_ids, t_p):
    """Tier option 2 (user, 2026-10-28): truncated distillation. (b,T,L,E) logits, router
    top-32 ids / probs (b,T,L,32) -> (b,T): -sum_{i in top32} q_i log_softmax(z)_i with q the
    top-32 probs renormalised to 1; experts outside the top-32 get no target and are pushed
    down by the normalisation. Divided by E so that lambda=1 gives the same per-logit
    gradient scale as the BCE term (which averages over E)."""
    q = t_p / t_p.sum(-1, keepdim=True).clamp(min=1e-8)
    lsm = F.log_softmax(logits, -1).gather(-1, t_ids)
    return -(q * lsm).sum(-1).div(logits.shape[-1]).mean(-1)


def rank32(logits, t_ids, k_neg: int = 8, margin: float = 0.0):
    """Tier option 3 (user, 2026-10-28): pairwise logistic ranking. Every router top-32
    expert's logit should exceed the k_neg highest-scoring experts OUTSIDE the top-32
    (hard negatives, chosen on detached scores) by `margin`, and within the top-32 the
    router order should hold (all 496 ordered pairs). softplus = smooth hinge. Mean over
    pairs, then layers -> (b,T)."""
    s_p = logits.gather(-1, t_ids)                                        # (b,T,L,32) router order
    inside = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, t_ids, True)
    neg = logits.detach().masked_fill(inside, float("-inf")).topk(k_neg, -1).indices
    s_n = logits.gather(-1, neg)                                          # (b,T,L,k)
    out_pairs = F.softplus(s_n[..., None, :] - s_p[..., :, None] + margin).mean((-2, -1))
    n = s_p.shape[-1]
    upper = torch.triu(torch.ones(n, n, dtype=torch.bool, device=logits.device), 1)   # i < k
    diff = s_p[..., :, None] - s_p[..., None, :]                          # s_i - s_k
    in_pairs = (F.softplus(-diff) * upper).sum((-2, -1)) / upper.sum()
    return ((out_pairs + in_pairs) / 2).mean(-1)


def token_loss(logits, y, loss: str, cfg: dict | None = None, teacher=None):
    """(b,T,L,E) -> per-token loss (b,T), averaged over layers.

    bce          the v1 loss: 10,240 independent sigmoids per token
    softmax      Round 5 #4: per-layer listwise -- mean -log softmax over the 8 true
                 experts. Trains the per-layer ranking that hit@8 measures, but is
                 shift-invariant per row, so eval scores it by log-softmax
    bce_softmax  the sum of the two
    soft_bce     TODO 6.2 (truncated distillation, SiDA-MoE): plain BCE, but `y`
                 already carries soft targets for the teacher's ranks 9..T
                 (Data.y_soft). No per-token normalisation, which is what sank
                 every softmax variant under a per-layer-across-tokens AP
    bce_hardneg  BCE + hardneg_lambda * hardneg_rank (2026-09-23): BCE stays the
                 main objective
    asl          asymmetric_loss INSTEAD of BCE (2026-09-23): still 10,240
                 independent sigmoids, only the per-element weighting changes
    """
    cfg = {**LOSS_DEFAULTS, **(cfg or {})}
    if loss == "asl":
        return asymmetric_loss(logits, y, cfg["asl_gamma_neg"], cfg["asl_gamma_pos"], cfg["asl_clip"])
    out = 0
    if loss == "soft_bce":
        # tier option 1 (user, 2026-10-28): soft entries (0 < y < 1, router ranks 9..T) are
        # down-weighted in the LOSS by soft_weight so they cannot dilute the top-8 signal
        el = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        w = torch.where((y > 0) & (y < 1), torch.full_like(y, cfg["soft_weight"]), torch.ones_like(y))
        out = (el * w).mean((2, 3))
    elif loss in ("bce", "bce_softmax", "bce_hardneg", "bce_trunc_kd", "bce_rank32"):
        out = F.binary_cross_entropy_with_logits(logits, y, reduction="none").mean((2, 3))
    if loss == "bce_trunc_kd":
        out = out + cfg["trunc_lambda"] * trunc_kd(logits, *teacher)
    if loss == "bce_rank32":
        out = out + cfg["rank_lambda"] * rank32(logits, teacher[0], cfg["rank_kneg"], cfg["rank_margin"])
    if loss in ("softmax", "bce_softmax"):
        out = out - (F.log_softmax(logits, -1) * y).sum(-1).div(8.0).mean(-1)
    if loss == "bce_hardneg":
        out = out + cfg["hardneg_lambda"] * hardneg_rank(logits, y, cfg["hardneg_k"])
    return out


def token_names(H: int) -> list[str]:
    return ["bonus"] + [f"draft_{i}" for i in range(1, H + 1)]


class HostHidden:
    """`drafter_hidden` left on the host, gathered per batch.

    At H=8 the Stage 9 + Stage 10 union is 1.93M x 8 x 2048 fp16 = 63 GB, which
    no 46 GB GPU holds. The arrays stay as memmaps, so the two concurrent
    trainings share ONE copy through the page cache instead of each pinning
    their own; a 512-row batch is 16 MB, small next to a 470 s epoch. Rows are
    read in file order within each part (random mmap reads are much slower)
    and scattered back into the caller's order."""

    def __init__(self, parts: list, H: int, device: str):
        self.parts, self.H, self.device = parts, H, device
        self.offsets = np.cumsum([0] + [len(p) for p in parts])
        self.shape = (int(self.offsets[-1]), H, parts[0].shape[2])
        self.dtype = parts[0].dtype

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        i = idx.detach().cpu().numpy() if torch.is_tensor(idx) else np.asarray(idx)
        out = np.empty((len(i), self.H, self.shape[2]), dtype=self.dtype)
        part = np.searchsorted(self.offsets, i, side="right") - 1
        for k, p in enumerate(self.parts):
            sel = np.nonzero(part == k)[0]
            if not len(sel):
                continue
            loc = i[sel] - self.offsets[k]
            order = np.argsort(loc, kind="stable")
            out[sel[order]] = p[loc[order], :self.H]
        return torch.from_numpy(out).to(self.device, non_blocking=True)


class HostRows:
    """Rows of several same-shaped memmapped tables addressed by ONE global row
    index (Decision 7W: the history routing tables, ~28 GB over both caches). Like
    HostHidden, the files stay memmapped so concurrent trainings share one
    page-cache copy, and each gather reads in file order. Index -1 = padding:
    returns zeros there."""

    def __init__(self, parts: list, device: str):
        self.parts, self.device = parts, device
        self.offsets = np.cumsum([0] + [len(p) for p in parts])
        self.row_shape, self.dtype = parts[0].shape[1:], parts[0].dtype

    def __len__(self):
        return int(self.offsets[-1])

    def gather(self, rows: torch.Tensor) -> torch.Tensor:
        r = rows.detach().cpu().numpy().reshape(-1).astype(np.int64)
        out = np.zeros((len(r),) + self.row_shape, dtype=self.dtype)
        part = np.searchsorted(self.offsets, r, side="right") - 1
        for k, p in enumerate(self.parts):
            sel = np.nonzero((part == k) & (r >= 0))[0]
            if not len(sel):
                continue
            loc = r[sel] - self.offsets[k]
            order = np.argsort(loc, kind="stable")
            out[sel[order]] = p[loc[order]]
        return torch.from_numpy(out.reshape(tuple(rows.shape) + self.row_shape)).to(self.device, non_blocking=True)


def load_target_embed() -> torch.Tensor:
    """The TARGET model's input embedding (V, 2048) as a bf16 CPU tensor -- the
    history slots' token-id input (Decision 7W). Frozen: the serving loop feeds
    embed_tokens(id) itself, so the deployed model never carries this table."""
    from stage9.embed_init import load_embed
    return torch.from_numpy(load_embed()).to(torch.bfloat16)


def load_cache(H: int, max_per_workload: int | None, drop_from_prefill: bool, extra: tuple = (),
               roots: tuple = (CACHE_ROOT,), hid_host: bool = False) -> dict:
    """`extra`: optional per-sample fields added to the cache later (e.g.
    prev2_real_topk for #2e), loaded only when a run needs them.

    `roots`: one entry per cache generation (Stage 9, Stage 10, ...). Samples are
    concatenated in root order and `src` records which root each came from, so
    main() can split each generation on its own request ids and keep an older
    test set frozen. `hid_host` keeps drafter_hidden on the host (see HostHidden)."""
    flat = ("label_num_accepted", "request_id", "num_accepted_prev", "from_prefill",
            "n_prev_token_ids", "position")
    per = ("bonus_topk", "draft_topk", "drafter_hidden", "last_accepted_topk", "last_accepted_weights",
           "last_accepted_prob_ids", "last_accepted_probs", "draft_token_ids", "current_topk",
           "prev_token_ids", "prev_real_topk", "decay_ids", "decay_vals") + tuple(extra)
    if hid_host and (max_per_workload or drop_from_prefill):
        raise SystemExit("--hid-host keeps row order fixed: not compatible with "
                         "--max-per-workload / --drop-from-prefill")
    if hid_host:
        per = tuple(k for k in per if k != "drafter_hidden")
    hist = "hist_trow" in per
    parts: dict[str, list] = {k: [] for k in flat + per + ("wl", "src")}
    hid_parts = []
    tab_ids, tab_p, tab_off = [], [], 0
    for r, root in enumerate(roots):
        for wl in WORKLOADS:
            d = Path(root) / wl
            if not d.exists():
                raise SystemExit(f"missing {d} -- run stage9.build_horizon_cache first")
            sl = slice(None, max_per_workload)
            keep = None
            if drop_from_prefill:
                keep = np.load(d / "from_prefill.npy")[sl] == 0
            for k in flat + per:
                a = np.load(d / f"{k}.npy", mmap_mode="r")[sl]
                if k in ("draft_topk", "drafter_hidden", "draft_token_ids", "draft_prob_ids", "draft_probs"):
                    a = a[:, :H]
                a = np.asarray(a)
                parts[k].append(a[keep] if keep is not None else a)
            if hid_host:
                hid_parts.append(np.load(d / "drafter_hidden.npy", mmap_mode="r"))
            if hist:
                # each workload's hist_trow indexes its OWN table: shift to the global row
                tab_ids.append(np.load(d / "hist_table_prob_ids.npy", mmap_mode="r"))
                tab_p.append(np.load(d / "hist_table_probs.npy", mmap_mode="r"))
                tr_ = parts["hist_trow"][-1]
                parts["hist_trow"][-1] = np.where(tr_ >= 0, tr_ + tab_off, -1).astype(np.int64)
                tab_off += len(tab_ids[-1])
            n = len(parts["request_id"][-1])
            parts["wl"].append(np.full(n, wl))
            parts["src"].append(np.full(n, r, np.int8))
    out = {k: np.concatenate(v) for k, v in parts.items()}
    if hid_host:
        out["_hid_parts"] = hid_parts
    if hist:
        out["_hist_tables"] = (tab_ids, tab_p)
    return out


def load_prior(draft_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(N,H) token ids -> (N,H,40,8) expert ids, (N,H,40,8) frequencies, and the
    fraction of lookups that hit a covered id rather than the marginal fallback."""
    if not PRIOR_PATH.exists():
        raise SystemExit(f"missing {PRIOR_PATH} -- run stage9.build_token_prior first")
    z = np.load(PRIOR_PATH)
    ids, topk, freq = z["ids"], z["topk"], z["freq"]
    lut = np.full(int(ids.max()) + 2, -1, np.int64)
    lut[ids] = np.arange(len(ids))
    flat = np.clip(draft_ids.reshape(-1).astype(np.int64), 0, len(lut) - 1)
    pos = lut[flat]
    hit = pos >= 0
    out_t = np.broadcast_to(z["fallback_ids"], (len(flat), L, 8)).copy()
    out_f = np.broadcast_to(z["fallback"], (len(flat), L, 8)).copy()
    out_t[hit], out_f[hit] = topk[pos[hit]], freq[pos[hit]]
    sh = draft_ids.shape + (L, 8)
    return out_t.reshape(sh), out_f.reshape(sh), float(hit.mean())


class DenseHead(nn.Module):
    """The v1 output: one dense (T*L*E) layer, every expert logit independent."""

    def __init__(self, d: int, T: int, **_):
        super().__init__()
        self.T, self.out = T, nn.Linear(d, T * L * E)

    def forward(self, h):
        return self.out(h).view(h.shape[0], self.T, L, E)


class LowRankHead(nn.Module):
    """Round 5 #3: logit[t,l,e] = q[t,l] . v[l,e] + b[l,e]. The trunk emits one
    rank-r query per (token, layer) and every (layer, expert) owns a learned
    r-dim embedding -- per layer, because expert e at layer 3 and at layer 7 are
    unrelated weights."""

    def __init__(self, d: int, T: int, rank: int = 64, **_):
        super().__init__()
        self.T, self.r = T, rank
        self.q = nn.Linear(d, T * L * rank)
        self.v = nn.Parameter(torch.randn(L, E, rank) / rank ** 0.5)
        self.b = nn.Parameter(torch.zeros(L, E))

    def forward(self, h):
        q = self.q(h).view(h.shape[0], self.T, L, self.r)
        return torch.einsum("btlr,ler->btle", q, self.v) + self.b


class RouterHead(nn.Module):
    """Round 5 #1: predict each layer's gate input and score it with the target
    model's REAL router (post_attention_layernorm folded in, frozen). The trunk
    emits a rank-r code per (token, layer); a shared r->2048 up-projection plus a
    per-layer offset makes the 2048-d vector, which is RMS-normalised exactly as
    the real gate input is. Only a per-layer temperature and expert bias are
    learned on the logit side.

    `resid` adds a small learned low-rank correction to the logits, so the head
    can fix what the frozen router cannot express -- the A/B tells us how much
    of the pure head's score is the router prior."""

    def __init__(self, d: int, T: int, rank: int = 128, resid: bool = False, **_):
        super().__init__()
        self.T, self.r = T, rank
        w = np.load(ROUTER_PATH)["w_eff"].astype(np.float32)                    # (40,256,2048)
        self.register_buffer("w", torch.from_numpy(w))
        dm = w.shape[2]
        self.q = nn.Linear(d, T * L * rank)
        self.up = nn.Linear(rank, dm, bias=False)
        self.off = nn.Parameter(torch.zeros(L, dm))
        # the real logits are unit-RMS input times rows of norm ~0.85: start at scale 1
        self.log_scale = nn.Parameter(torch.zeros(L))
        self.b = nn.Parameter(torch.zeros(L, E))
        self.resid = LowRankHead(d, T, rank=16) if resid else None

    def forward(self, h):
        q = self.q(h).view(h.shape[0], self.T, L, self.r)
        z = self.up(q) + self.off                                                # (b,T,L,2048)
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-6)
        out = torch.einsum("btld,led->btle", z, self.w) * self.log_scale.exp()[:, None] + self.b
        if self.resid is not None:
            out = out + self.resid(h)
        return out


HEADS = {"dense": DenseHead, "lowrank": LowRankHead, "router": RouterHead,
         "router_resid": lambda d, T, rank: RouterHead(d, T, rank=rank, resid=True)}


class Predictor(nn.Module):
    """v1 trunk; every routing-style feature is one (40,256) scatter block."""

    def __init__(self, H: int, n_steps: int, hidden: int, depth: int, dropout: float,
                 feats: frozenset, drafter_dim: int = 2048, head: str = "dense", rank: int = 128):
        super().__init__()
        self.H, self.T, self.n_steps, self.feats = H, 1 + H, n_steps, feats
        self.register_buffer("hid_mean", torch.zeros(n_steps * drafter_dim))
        self.register_buffer("hid_std", torch.ones(n_steps * drafter_dim))
        n_blocks = (1 + ("curr" in feats) + ("top32" in feats) + ("decay" in feats)
                    + (H if "prior" in feats else 0))
        in_dim = n_steps * drafter_dim + n_blocks * L * E
        if "scalars" in feats:
            in_dim += 2 * L
        n_embed = (H if "draft_ids" in feats else 0) + (3 if "prev_ids" in feats else 0)
        if n_embed:
            self.embed = nn.Embedding(VOCAB_SIZE, EMBED_DIM)
            in_dim += n_embed * EMBED_DIM
        if "nacc" in feats:
            in_dim += 2
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        self.net = nn.Sequential(*layers, HEADS[head](d, self.T, rank=rank))
        self.in_dim = in_dim

    def _block(self, ids, vals, b):
        m = torch.zeros(b, L, E, device=ids.device)
        return m.scatter_(2, ids.long(), vals.float() if vals is not None else
                          torch.ones_like(ids, dtype=torch.float32)).reshape(b, -1)

    def forward(self, hid, lacc, lacc_w, curr=None, t32_ids=None, t32_p=None,
                prior_ids=None, prior_f=None, dids=None, pids=None, nacc=None,
                dec_ids=None, dec_v=None, scal=None, *_):
        b = hid.shape[0]
        parts = [(hid.reshape(b, -1).float() - self.hid_mean) / self.hid_std,
                 self._block(lacc, lacc_w if "soft_w" in self.feats else None, b)]
        if "curr" in self.feats:
            parts.append(self._block(curr, None, b))
        if "top32" in self.feats:
            parts.append(self._block(t32_ids, t32_p, b))
        if "decay" in self.feats:
            parts.append(self._block(dec_ids, dec_v, b))
        if "scalars" in self.feats:
            parts.append(scal.reshape(b, -1).float())
        if "prior" in self.feats:
            for j in range(self.H):
                parts.append(self._block(prior_ids[:, j], prior_f[:, j], b))
        emb = []
        if "draft_ids" in self.feats:
            emb.append(self.embed(dids.long()).reshape(b, -1))
        if "prev_ids" in self.feats:
            emb.append(self.embed(pids.long()).reshape(b, -1))
        parts += emb
        if "nacc" in self.feats:
            parts.append(nacc.float())
        return self.net(torch.cat(parts, 1))


class JointPredictor(nn.Module):
    """Round 5 #2: ONE model for every horizon -- a small transformer whose
    sequence is the draft chain itself.

      [ctx] [bonus] [d_1] ... [d_H]
      ctx    last_accepted_topk (soft) -- the only routing context
      bonus  a learned slot (the bonus token's id is not known until verify)
      d_t    drafter_hidden step t-1 + embed(d_t) + prior(d_t)

    `ctx` / `n_ctx` (Round 5 #2e): `top32` feeds the last accepted token's
    top-32 router probs at their real expert ids instead of its top-8 weights;
    n_ctx > 1 adds the 2nd/3rd-most-recent real tokens' top-8 routing as extra
    context slots, each with its OWN projection, so attention -- not a fixed
    concatenation -- decides how they combine. Sequence becomes
    [ctx_1..ctx_n] [bonus] [d_1..d_H].

    `mask` (see build_mask): `full` (default) lets bonus..d_H see every slot;
    `lead` restricts d_t to d_1..d_t, matching the per-H MLP's information;
    `self` removes cross-slot attention altogether.

    `bonus_slot=ctx` is the Decision 7N ablation: remove the learned bonus
    input, let the most-recent context slot attend to the completed draft
    chain, and use that encoded context position as the bonus output.  The
    output remains [bonus, d_1..d_H], so loss and metrics are unchanged.

    `drop_draft_embed` is the Decision 7P structural simplification: remove
    the explicit draft-token embedding table and its draft-input projection
    slice. Draft token ids remain available to build the empirical prior.

    Takes the same input tuple as Predictor; needs feats {prior, draft_ids}."""

    def __init__(self, H: int, n_steps: int, feats: frozenset, d_model: int = 1024, n_layers: int = 4,
                 n_heads: int = 8, dropout: float = 0.1, drafter_dim: int = 2048, head: str = "dense",
                 rank: int = 128, mask: str = "full", ctx: str = "top8", n_ctx: int = 1,
                 bonus_slot: str = "learned", ablate_input: str = "none",
                 drop_draft_embed: bool = False, decoder: str = "none", dec_hidden: int = 256,
                 dec_groups: int = 8, prior_mode: str = "static", prior_sources=PRIOR_SOURCES,
                 gate_hidden: int = 128, gp_tables: dict | None = None, n_hist: int = 0,
                 hist_embed_dim: int = 2048):
        super().__init__()
        if not {"prior", "draft_ids"} <= feats:
            raise SystemExit("--arch joint needs prior and draft_ids in the variant")
        if n_layers < 1:
            raise ValueError("n_layers must be positive")
        if n_heads < 1 or d_model % n_heads:
            raise ValueError(f"d_model={d_model} must be divisible by positive n_heads={n_heads}")
        if bonus_slot not in ("learned", "ctx"):
            raise ValueError(bonus_slot)
        if bonus_slot == "ctx" and mask != "all":
            raise SystemExit("--bonus-slot ctx requires --mask all so the bonus query can read the drafts")
        if ablate_input not in ("none", "hid", "ctx", "draft_ids", "prior"):
            raise ValueError(ablate_input)
        if drop_draft_embed and ablate_input == "draft_ids":
            raise SystemExit("--drop-draft-embed already removes the draft embedding; do not also ablate it")
        self.H, self.T, self.feats, self.ctx, self.n_ctx = H, 1 + H, feats, ctx, n_ctx
        self.bonus_slot, self.ablate_input = bonus_slot, ablate_input
        self.drop_draft_embed = drop_draft_embed
        self.register_buffer("hid_mean", torch.zeros(n_steps * drafter_dim))
        self.register_buffer("hid_std", torch.ones(n_steps * drafter_dim))
        if not drop_draft_embed:
            self.embed = nn.Embedding(VOCAB_SIZE, EMBED_DIM)
        self.ctx_in = nn.Linear(L * E, d_model)
        self.ctx_prev = nn.ModuleList([nn.Linear(L * E, d_model) for _ in range(n_ctx - 1)])
        draft_embed_dim = 0 if drop_draft_embed else EMBED_DIM
        # Decision 7V: prior_mode 'gated' swaps the static token->routing block for
        # joint_infer.GatedPrior (bigram / token / global, blended by a learned gate)
        # plus its confidence features. Tables are non-persistent buffers here, so
        # they stay out of every state_dict copy; export rebuilds them from disk.
        if prior_mode not in ("static", "gated"):
            raise ValueError(prior_mode)
        self.prior_mode = prior_mode
        self.gprior = None
        n_conf = 0
        if prior_mode == "gated":
            if gp_tables is None:
                raise ValueError("prior_mode='gated' needs gp_tables")
            self.gprior = GatedPrior(prior_sources, drafter_dim, d_model, gate_hidden, persistent=False)
            self.gprior.load_tables(gp_tables)
            n_conf = self.gprior.n_conf
        self.draft_in = nn.Linear(drafter_dim + draft_embed_dim + L * E + n_conf, d_model)
        if bonus_slot == "learned":
            self.bonus = nn.Parameter(torch.zeros(d_model))
        else:
            self.register_parameter("bonus", None)
        self.pos = nn.Parameter(torch.randn(n_ctx + (bonus_slot == "learned") + H, d_model) * 0.02)
        # Decision 7W: n_hist history slots right after the ctx slot(s); inputs only.
        # Built AFTER every pre-existing module, so n_hist=0 draws the same init RNG
        # stream as before and reproduces earlier runs exactly
        if n_hist and n_ctx != 1:
            raise SystemExit("--n-hist needs --n-ctx 1 (the history slots replace older ctx slots)")
        self.n_hist = n_hist
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        # the head sees one position at a time, so it is built for a single token
        self.head = HEADS[head](d_model, 1, rank=rank)
        # layer-specific nonlinear decoder, RESIDUAL on the linear head (user,
        # 2026-09-23). Kept out of `net` so n_params_head and score_token's
        # RouterHead check keep meaning exactly what they meant before.
        self.dec = build_decoder(decoder, d_model, dec_hidden, dec_groups)
        # history slots count as context slots for the mask
        self.register_buffer("mask", self.build_mask((1 if bonus_slot == "learned" else 0) + H,
                                                     mask, n_ctx + n_hist))
        self.hist = HistoryEncoder(n_hist, d_model, hist_embed_dim) if n_hist else None
        self.in_dim = drafter_dim + draft_embed_dim + L * E + n_conf
        self.net = nn.ModuleList([self.head])                                   # for n_params_head

    @staticmethod
    def build_mask(t: int, mode: str, n_ctx: int = 1) -> torch.Tensor:
        """(n_ctx+t, n_ctx+t) bool, True = blocked; rows attend, columns are
        attended to. t = 1+H token slots after the n_ctx context slots. Context
        slots see only context slots; token slots always see every context slot.
          all   nothing is blocked: the ctx slot reads the drafts as well, so its
                vector stops being a pure function of real routing. Asked for by
                the user 2026-09-21 as the counterpart to `full`
          full  bonus..d_H see every slot. For a predictor
                issued once drafting has finished (the verify pass needs all
                drafts anyway) -- the user's 2026-09-18 default
          lead  d_t sees ctx, bonus, d_1..d_t; bonus also sees d_1. Each output
                uses exactly what the per-H MLP at H=t had
          self  every token slot sees ctx and itself only: a shared per-position
                encoder with NO cross-token attention (#2b ablation)"""
        if mode == "lead":
            tok = torch.ones(t, t, dtype=torch.bool).triu(1)
            if t > 1:
                tok[0, 1] = False                                                # bonus sees d_1
        elif mode in ("full", "all"):
            tok = torch.zeros(t, t, dtype=torch.bool)
        elif mode == "self":
            tok = ~torch.eye(t, dtype=torch.bool)
        else:
            raise ValueError(mode)
        n = n_ctx + t
        m = torch.zeros(n, n, dtype=torch.bool)
        if mode != "all":
            m[:n_ctx, n_ctx:] = True                                             # ctx sees only ctx
        m[n_ctx:, n_ctx:] = tok
        return m

    @staticmethod
    def _block(ids, vals):
        m = torch.zeros(*ids.shape[:-2], L, E, device=ids.device)
        return m.scatter_(-1, ids.long(), vals.float()).flatten(-2)

    def forward(self, hid, lacc, lacc_w, curr=None, t32_ids=None, t32_p=None,
                prior_ids=None, prior_f=None, dids=None, pids=None, nacc=None,
                dec_ids=None, dec_v=None, scal=None, p2_ids=None, p2_w=None, bid=None, tbl=None,
                h_pid=None, h_pp=None, h_emb=None, h_role=None, h_off=None, h_valid=None):
        b = hid.shape[0]
        h = ((hid.reshape(b, -1).float() - self.hid_mean) / self.hid_std).view(b, self.H, -1)
        if self.ablate_input == "hid":
            h = torch.zeros_like(h)
        if self.ctx == "top32":
            ctx_block = self._block(t32_ids, t32_p)
        else:
            w = lacc_w if "soft_w" in self.feats else torch.ones_like(lacc, dtype=torch.float32)
            ctx_block = self._block(lacc, w)
        if self.ablate_input == "ctx":
            ctx_block = torch.zeros_like(ctx_block)
        ctx = [self.ctx_in(ctx_block)]
        for j, proj in enumerate(self.ctx_prev):
            block = self._block(p2_ids[:, j], p2_w[:, j])
            if self.ablate_input == "ctx":
                block = torch.zeros_like(block)
            ctx.append(proj(block))
        if self.gprior is not None:
            prior_block, conf = self.gprior(h, ctx[0], dids, bid, tbl)
            tail = [prior_block, conf]
        else:
            prior_block = self._block(prior_ids, prior_f)
            tail = [prior_block]
        if self.ablate_input == "prior":
            tail = [torch.zeros_like(x_) for x_ in tail]
        if self.drop_draft_embed:
            drafts = self.draft_in(torch.cat([h] + tail, -1))
        else:
            draft_embed = self.embed(dids.long())
            if self.ablate_input == "draft_ids":
                draft_embed = torch.zeros_like(draft_embed)
            drafts = self.draft_in(torch.cat([h, draft_embed] + tail, -1))
        ctx = torch.stack(ctx, 1)
        if self.bonus_slot == "learned":
            x = torch.cat([ctx, self.bonus.expand(b, 1, -1), drafts], 1) + self.pos
        else:
            x = torch.cat([ctx, drafts], 1) + self.pos
        pad = None
        if self.hist is not None:
            hv = self.hist(h_pid, h_pp, h_emb, h_role, h_off, h_valid)
            x = torch.cat([x[:, :self.n_ctx], hv, x[:, self.n_ctx:]], 1)
            pad = history_padding_mask(h_valid, self.n_ctx, x.shape[1] - self.n_ctx - self.n_hist)
        # is_causal=False: skips a per-call mask==causal check that syncs with the host
        x = self.norm(self.enc(x, mask=self.mask, src_key_padding_mask=pad, is_causal=False))
        if self.hist is not None:
            x = torch.cat([x[:, :self.n_ctx], x[:, self.n_ctx + self.n_hist:]], 1)   # inputs only
        if self.bonus_slot == "learned":
            x = x[:, self.n_ctx:]                              # learned bonus + drafts
        else:
            x = torch.cat([x[:, :1], x[:, self.n_ctx:]], 1)   # newest ctx as bonus + drafts
        x = x.reshape(b * self.T, -1)
        out = self.head(x).view(b, self.T, L, E)
        if self.dec is not None:
            # ctx_block is the (possibly ablated) top-32 context, (b, 40*256): the
            # layer-conditioned decoder reads each target layer's own 256-wide slice
            out = out + self.dec(x, ctx_block, self.T)
        return out


def relabel_continuation(lab: np.ndarray, arr: dict, T: int) -> np.ndarray:
    """Label policy "continuation" (user, 2026-09-22): a REJECTED draft slot is
    relabelled with the routing of the real token that actually ended up at that
    sequence position -- the token "run in its place to generate the correct
    sequence" -- instead of the routing the target really executed on the draft
    that was then thrown away.

    Every real token's routing is logged exactly once: chunk t's rows 0..acc_t are
    real and cover absolute positions pos0_t .. pos0_t+acc_t, and verify_traces'
    `cont` invariant (pos0_{t+1} == pos0_t + 1 + acc_t) makes those ranges tile the
    sequence with no gap and no overlap. So a (request, position) -> (sample, row)
    index resolves slot j of chunk t to whatever token really occupied pos0_t + j.
    For the FIRST rejected slot that token is the correction sampled at row acc_t,
    which `join` says becomes chunk t+1's bonus row; later slots come from up to
    ~3 iterations further on.

    `lab` is relabelled IN PLACE -- it is 5.5 GB at H=8 and will not fit twice.
    Sources are always ACCEPTED slots and targets always REJECTED ones, so the two
    sets are disjoint and an in-place write can never corrupt a source.

    Returns an (N, T) bool mask of slots whose label is now known: every accepted
    slot, plus every rejected slot the corpus could resolve. The ~0.2% of rejected
    slots that run past the end of a traced request stay False and are masked out
    of the loss rather than given a fabricated label.
    """
    lacc = arr["label_num_accepted"].astype(np.int64)
    pos = arr["position"].astype(np.int64)
    n = len(lacc)
    # request ids are unique only WITHIN a cache generation, so key on (src, rid)
    tag = np.char.add(np.char.add(arr["src"].astype(str), "|"), arr["request_id"].astype(str))
    _, req = np.unique(tag, return_inverse=True)
    shift = 1 << 22
    if int(pos.max()) + T >= shift:
        raise SystemExit(f"position {pos.max()} too large for the packed (request, position) key")
    cnt = lacc + 1                                        # real rows per chunk
    samp = np.repeat(np.arange(n), cnt)
    row = np.arange(len(samp)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    key = req[samp] * shift + pos[samp] + row
    order = np.argsort(key, kind="stable")
    key, samp, row = key[order], samp[order], row[order]
    if len(np.unique(key)) != len(key):
        raise SystemExit("real-token positions overlap -- the `cont` invariant does not hold")
    acc_mask = lacc[:, None] >= np.arange(T)[None, :]
    resolved = acc_mask.copy()
    n_fixed = 0
    for j in range(T):
        need = np.nonzero(~acc_mask[:, j])[0]
        if not len(need):
            continue
        q = req[need] * shift + pos[need] + j
        p = np.clip(np.searchsorted(key, q), 0, len(key) - 1)
        hit = key[p] == q
        tgt, s_i, s_r = need[hit], samp[p[hit]], row[p[hit]]
        assert bool((lacc[s_i] >= s_r).all()), "continuation source is not an accepted slot"
        lab[tgt, j] = lab[s_i, s_r]
        resolved[tgt, j] = True
        n_fixed += int(hit.sum())
    tot = int((~acc_mask).sum())
    print(f"label-policy=continuation: relabelled {n_fixed:,}/{tot:,} rejected slots "
          f"({n_fixed / tot:.2%}); {tot - n_fixed:,} unresolvable at request ends -> masked out",
          flush=True)
    return resolved


class Data:
    def __init__(self, arr: dict, H: int, device: str, feats: frozenset, full_labels: bool = False,
                 label_policy: str = "executed", static_prior: bool = True, n_hist: int = 0,
                 tok_embed: torch.Tensor | None = None):
        """`full_labels` (user, 2026-09-22): train on the COMPLETE corpus. A rejected
        draft's row still has real, trace-verified target routing -- it was really
        executed before being rejected (build_horizon_cache.py: "rejected rows
        included -- mask with label_num_accepted") -- so `self.mask` can simply be
        all-ones instead of acceptance-gated. `self.acc_mask` keeps the original
        acceptance mask regardless, so eval can always be split by it."""
        self.H, self.T, self.device, self.feats = H, 1 + H, device, feats
        self.full_labels, self.label_policy = full_labels, label_policy
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)  # noqa: E731
        self.hid = (HostHidden(arr["_hid_parts"], H, device) if "_hid_parts" in arr
                    else t(arr["drafter_hidden"]))
        self.lacc, self.lacc_w = t(arr["last_accepted_topk"]), t(arr["last_accepted_weights"])
        self.curr = t(arr["current_topk"]) if "curr" in feats else None
        self.t32_ids = t(arr["last_accepted_prob_ids"]) if "top32" in feats else None
        self.t32_p = t(arr["last_accepted_probs"]) if "top32" in feats else None
        self.dids = t(arr["draft_token_ids"]) if "draft_ids" in feats else None
        self.pids = t(arr["prev_token_ids"]) if "prev_ids" in feats else None
        self.prior_ids = self.prior_f = None
        if "prior" in feats and static_prior:
            pi, pf, hit = load_prior(arr["draft_token_ids"])
            self.prior_ids, self.prior_f, self.prior_hit = t(pi), t(pf), hit
        # gated prior (Decision 7V) looks its tables up on the fly from these two;
        # the ~15 GB static per-sample prior above is then not materialised at all
        self.bid = t(arr["bonus_token_id"]) if "bonus_token_id" in arr else None
        self.tbl = t(arr["prior_table"]) if "prior_table" in arr else None
        self.p2_ids = t(arr["prev2_real_topk"]) if "prev_ctx" in feats else None
        self.p2_w = t(arr["prev2_real_weights"]) if "prev_ctx" in feats else None
        # Decision 7W: history slots. Per-sample indices live on the GPU; the routing
        # tables and the target embedding stay on the host and are gathered per batch
        self.n_hist = n_hist
        if n_hist:
            self.h_trow = t(arr["hist_trow"][:, :n_hist])
            self.h_tok = torch.from_numpy(np.ascontiguousarray(arr["hist_tok"][:, :n_hist]))
            self.h_role = t(arr["hist_role"][:, :n_hist])
            self.h_off = t(arr["hist_offset"][:, :n_hist])
            self.h_ids_tab = HostRows(arr["_hist_tables"][0], device)
            self.h_p_tab = HostRows(arr["_hist_tables"][1], device)
            self.tok_embed = tok_embed
        self.dec_ids = t(arr["decay_ids"]) if "decay" in feats else None
        self.dec_v = t(arr["decay_vals"]) if "decay" in feats else None
        self.scal = None
        if "scalars" in feats:
            w = arr["last_accepted_weights"].astype(np.float32)
            margin = w[:, :, 0] - w[:, :, 7]                      # exact; entropy is not
            la, pr = arr["last_accepted_topk"], arr["prev_real_topk"]
            stick = np.empty(la.shape[:2], np.float32)
            for s in range(0, len(la), 50_000):
                a_, b_ = la[s:s + 50_000].astype(np.int16), pr[s:s + 50_000].astype(np.int16)
                stick[s:s + 50_000] = (a_[:, :, :, None] == b_[:, :, None, :]).any(-1).sum(-1) / 8.0
            self.scal = t(np.stack([margin, stick], 1))           # (N, 2, 40)
        self.nacc = None
        if "nacc" in feats:
            self.nacc = t(np.stack([arr["num_accepted_prev"], arr["from_prefill"]], 1).astype(np.float32))
        self.t_ids = self.t_p = None
        if "bonus_prob_ids" in arr:
            # teacher top-32 per label token: 21 GB at H=8, so it stays in
            # host memory (pinned if possible) and only each batch is copied over
            def cat(a, b):
                t = torch.from_numpy(np.concatenate([arr[a][:, None], arr[b]], 1))
                if os.environ.get("TEACHER_PIN", "1") == "0":
                    return t
                try:        # pinning 2 x 11 GB can fail or stall when two runs pin at
                    return t.pin_memory()   # once; TEACHER_PIN=0 skips it
                except RuntimeError:
                    return t
            self.t_ids = cat("bonus_prob_ids", "draft_prob_ids")                  # (N,T,40,32) uint8
            self.t_p = cat("bonus_probs", "draft_probs")                          # (N,T,40,32) fp16
            for k in TEACHER_FIELDS:        # the concatenated copies are the only ones needed (66 GB at H=8)
                arr.pop(k, None)
        lab = np.concatenate([arr["bonus_topk"][:, None], arr["draft_topk"]], 1)
        resolved = relabel_continuation(lab, arr, self.T) if label_policy == "continuation" else None
        self.lab = t(lab)
        lacc_n = torch.from_numpy(arr["label_num_accepted"].astype(np.int64)).to(device)
        self.acc_mask = lacc_n[:, None] >= torch.arange(self.T, device=device)[None, :]
        # `resolved` already contains every accepted slot, so it is a strictly safer
        # all-ones than --full-labels: it trains on the whole corpus MINUS the slots
        # whose true-continuation token the trace never reached
        self.resolved = None if resolved is None else t(resolved)
        if self.resolved is not None:
            self.mask = self.resolved
        elif full_labels:
            self.mask = torch.ones_like(self.acc_mask)
        else:
            self.mask = self.acc_mask

    def x(self, idx):
        g = lambda a: None if a is None else a[idx]  # noqa: E731
        return (self.hid[idx], self.lacc[idx], self.lacc_w[idx], g(self.curr), g(self.t32_ids),
                g(self.t32_p), g(self.prior_ids), g(self.prior_f), g(self.dids), g(self.pids),
                g(self.nacc), g(self.dec_ids), g(self.dec_v), g(self.scal), g(self.p2_ids), g(self.p2_w),
                g(self.bid), g(self.tbl)) + self.x_hist(idx)

    def x_hist(self, idx) -> tuple:
        """(h_pid, h_pp, h_emb, h_role, h_off, h_valid), or () without history."""
        if not self.n_hist:
            return ()
        rows = self.h_trow[idx]
        emb = self.tok_embed[self.h_tok[idx.cpu()].long()].to(self.device, non_blocking=True)
        return (self.h_ids_tab.gather(rows), self.h_p_tab.gather(rows), emb,
                self.h_role[idx], self.h_off[idx], rows >= 0)

    def y(self, idx):
        return torch.zeros(len(idx), self.T, L, E, device=self.device).scatter_(3, self.lab[idx].long(), 1.0)

    def teacher_batch(self, idx):
        """(ids (b,T,40,32) long, probs (b,T,40,32) float) of the router's top-32 per label token."""
        ic = idx.cpu()
        return (self.t_ids[ic].to(self.device, non_blocking=True).long(),
                self.t_p[ic].to(self.device, non_blocking=True).float())

    def y_soft(self, idx, T: int, lam: float, tau: float):
        """Hard top-8 = 1 as in y(); the teacher's ranks 9..T get
        lam * (p / p_8) ** tau, where p_8 is the 8th-largest prob. The raw
        ratio is too flat to use directly (on average p_9/p_8 = 0.94,
        p_16/p_8 = 0.74), so tau sharpens it toward the top-8 boundary."""
        y = self.y(idx)
        ic = idx.cpu()
        ids = self.t_ids[ic][..., 8:T].to(self.device, non_blocking=True).long()
        p = self.t_p[ic].to(self.device, non_blocking=True).float()
        v = (p[..., 8:T] / p[..., 7:8].clamp(min=1e-8)).clamp(max=1.0).pow(tau) * lam
        return y.scatter_(3, ids, v)

    def token_rows(self, idx, j, which: str = "accepted"):
        """which: 'accepted' (default -- matches every earlier run, incl. when
        full_labels trained on more), 'rejected', or 'all'. Uses acc_mask, NOT
        self.mask, so eval splits are correct regardless of the training mode."""
        if which == "accepted":
            return idx[self.acc_mask[idx, j]]
        # under label_policy=continuation an unresolved rejected slot has NO ground
        # truth, so it is dropped from the rejected/combined splits as well as the loss
        ok = self.resolved[idx, j] if self.resolved is not None else None
        if which == "rejected":
            m = ~self.acc_mask[idx, j]
            return idx[m if ok is None else (m & ok)]
        if which == "all":
            return idx if ok is None else idx[ok]
        raise ValueError(which)

    def y_token(self, idx, j, chunk=32768):
        if len(idx) == 0:
            # bonus has no 'rejected' rows by construction (build_horizon_cache.py:
            # the bonus token is always real) -- torch.cat([]) on an empty chunk list
            # would otherwise crash EvalSet construction for that split
            return torch.zeros(0, L, E, dtype=torch.bool)
        return torch.cat([torch.zeros(len(idx[i:i + chunk]), L, E, dtype=torch.bool, device=self.device)
                          .scatter_(2, self.lab[idx[i:i + chunk], j].long(), True).cpu()
                          for i in range(0, len(idx), chunk)])

    def hid_stats(self, idx):
        d = self.hid.shape[1] * self.hid.shape[2]
        chunk = max(1024, (1 << 27) // d)                     # ~1 GB of float64 per chunk at any H
        if isinstance(self.hid, HostHidden):
            chunk = min(chunk, 65536)                         # each chunk is a page-cache gather
        s = torch.zeros(d, dtype=torch.float64, device=self.device)
        s2 = torch.zeros_like(s)
        for i in range(0, len(idx), chunk):
            h = self.hid[idx[i:i + chunk]].reshape(-1, d).double()
            s += h.sum(0)
            s2 += (h * h).sum(0)
        mean = s / len(idx)
        return mean.float(), (s2 / len(idx) - mean * mean).clamp(min=0).sqrt().clamp(min=1e-6).float()


class EvalSet:
    def __init__(self, data: Data, idx, which: str = "accepted"):
        self.rows = [data.token_rows(idx, j, which) for j in range(data.T)]
        self.y = [data.y_token(self.rows[j], j) for j in range(data.T)]


@torch.no_grad()
def score_token(model, data, rows, j, bs=4096):
    model.eval()
    if isinstance(model.net[-1], RouterHead):
        # the router head materialises a (rows, T, 40, 2048) gate input:
        # 4096 x 9 tokens is 11 GB, so shrink the eval batch to ~1.3 GB
        bs = max(64, 65536 // (data.T * 8))
    f = (lambda s: F.log_softmax(s, -1)) if getattr(model, "loss", "bce") == "softmax" else (lambda s: s)
    return torch.cat([f(model(*data.x(rows[i:i + bs]))[:, j]).cpu() for i in range(0, len(rows), bs)])


def eval_ap(model, data, ev):
    return [float(np.mean(ap_per_layer(score_token(model, data, ev.rows[j], j), ev.y[j], data.device)))
            for j in range(data.T)]


def eval_by_acceptance(model, data, idx, names: list[str]) -> dict:
    """--full-labels reporting (user, 2026-09-22): the SAME model, scored three
    ways -- accepted rows only (what every earlier run's number means), rejected
    rows only (drafts that were proposed, really routed, but not committed), and
    all rows combined. bonus has no 'rejected' rows by construction (it is always
    real), so that cell is None rather than a crash on an empty AP."""
    out = {}
    for report_as, which in (("accepted", "accepted"), ("rejected", "rejected"), ("combined", "all")):
        ev = EvalSet(data, idx, which)
        aps, cov, nrows = {}, {}, {}
        for j in range(data.T):
            nrows[names[j]] = int(len(ev.rows[j]))
            if len(ev.rows[j]) == 0:
                aps[names[j]] = None
                cov[names[j]] = None
                continue
            s = score_token(model, data, ev.rows[j], j)
            aps[names[j]] = round(float(np.mean(ap_per_layer(s, ev.y[j], data.device))), 4)
            cov[names[j]] = {k: round(v, 4) for k, v in coverage(s, ev.y[j], data.device).items()}
            del s
        valid = [v for v in aps.values() if v is not None]
        out[report_as] = {"test_ap_per_token": aps,
                          "test_ap_mean_over_tokens": float(np.mean(valid)) if valid else None,
                          "test_coverage_per_token": cov, "n_rows_per_token": nrows}
    return out


def apply_embed_init(model, mode: str) -> dict:
    """Seed the token table from the target model's own input embedding."""
    if not hasattr(model, "embed"):
        return {"embed_init": "dropped"}
    if mode == "none":
        return {"embed_init": "none"}
    if not EMBED_INIT.exists():
        raise SystemExit(f"missing {EMBED_INIT} -- run stage9.embed_init first")
    w = np.load(EMBED_INIT)["weight"].astype(np.float32)
    n = min(w.shape[0], model.embed.weight.shape[0])
    with torch.no_grad():
        model.embed.weight[:n].copy_(torch.from_numpy(w[:n]).to(model.embed.weight.device))
    if mode == "frozen":
        model.embed.weight.requires_grad_(False)
    return {"embed_init": mode, "embed_rows_initialised": int(n)}


def warm_start(model, path: str) -> dict:
    """Initialise from an exported model folder (stage9.export_model) instead of
    from scratch -- a two-stage curriculum, e.g. continuation labels then executed
    labels (user, 2026-09-23).

    The deployed JointTokenExpertPredictor shares parameter NAMES with the training
    JointPredictor (export_joint copies the state dict across verbatim), so the only
    differences are the bundled `prior_*` lookup buffers -- which the trainer reads
    from the cache instead -- and the `net.*` aliases of `head`, which are literally
    the same tensors under a second name (`self.net = nn.ModuleList([self.head])`)
    and so are filled by loading `head.*`.

    Shapes are checked explicitly: a checkpoint from a different d_model/n_layers
    would otherwise half-load and train from a silently corrupt initialisation.
    """
    p = Path(path)
    p = p / "model.pt" if p.is_dir() else p
    if not p.exists():
        raise SystemExit(f"--init-from: no checkpoint at {p}")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith("prior_")}
    own = model.state_dict()
    # light forecaster (2026-10-28): a shallower student may warm-start from a deeper
    # checkpoint's first n_layers encoder layers; deeper layers are dropped, nothing else
    n_own = len(model.enc.layers)
    dropped = [k for k in sd if k.startswith("enc.layers.") and int(k.split(".")[2]) >= n_own]
    for k in dropped:
        del sd[k]
    if dropped:
        print(f"  warm start: dropped {len(dropped)} tensors of encoder layers >= {n_own}", flush=True)
    bad = {k: (tuple(v.shape), tuple(own[k].shape)) for k, v in sd.items()
           if k in own and v.shape != own[k].shape}
    if bad:
        raise SystemExit(f"--init-from shape mismatch (different architecture?): {bad}")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    real_missing = [m for m in missing if not m.startswith("net.")]
    if real_missing or unexpected:
        raise SystemExit(f"--init-from mismatch: missing={real_missing} unexpected={unexpected}")
    n_heads = ck.get("init_kwargs", {}).get("n_heads")
    if n_heads is not None and n_heads != model.enc.layers[0].self_attn.num_heads:
        # n_heads is not a tensor, so a mismatch loads cleanly and computes something else
        raise SystemExit(f"--init-from n_heads={n_heads} != this model's "
                         f"{model.enc.layers[0].self_attn.num_heads}")
    print(f"  warm start <- {p} ({len(sd)} tensors)", flush=True)
    return {"init_from": str(p), "init_from_card_name": (ck.get("extra") or {}).get("card", {}).get("name")}


def train_one(data, feats, tr, va, max_epochs, patience, seed, tag, embed_init="none",
              head="dense", rank=128, loss_name="bce", arch="mlp", joint_cfg=None, soft_cfg=None,
              loss_cfg=None,
              init_from=None, dist_ctx=None, distill=None):
    """dist_ctx = (rank, world) under torchrun (user, 2026-09-24: one run on both
    GPUs). Data parallel: every rank holds the full data and the same model; each
    global batch of WIN_CFG["batch_size"] is split across ranks, so the global
    batch, loss and learning rate are unchanged. Rank 0 alone evaluates, decides
    early stopping, and keeps the best state; other ranks return (None, None)."""
    rank, world = dist_ctx or (0, 1)
    torch.manual_seed(seed)
    if arch == "joint":
        model = JointPredictor(data.H, data.hid.shape[1], feats, head=head, rank=rank,
                               **(joint_cfg or {})).to(data.device)
    else:
        model = Predictor(data.H, data.hid.shape[1], WIN_CFG["hidden"], WIN_CFG["depth"],
                          WIN_CFG["dropout"], feats, head=head, rank=rank).to(data.device)
    model.loss = loss_name
    einfo = apply_embed_init(model, embed_init)
    winfo = warm_start(model, init_from) if init_from else {}
    teacher = None
    if distill:
        # light forecaster (2026-10-28): knowledge distillation from an exported (deeper) model.
        # The teacher's architecture comes from its checkpoint; it takes the same input tuple.
        ck = torch.load(Path(distill["path"]) / "model.pt" if Path(distill["path"]).is_dir()
                        else distill["path"], map_location="cpu", weights_only=True)
        ik = ck["init_kwargs"]
        tcfg = dict(joint_cfg or {})
        tcfg.update({k: ik[k] for k in ("d_model", "n_layers", "n_heads", "mask", "ctx", "n_ctx",
                                        "bonus_slot", "drop_draft_embed", "decoder", "dec_hidden",
                                        "dec_groups") if k in ik})
        tcfg["n_hist"] = ik.get("n_hist", 0)
        teacher = JointPredictor(data.H, data.hid.shape[1], feats, head=head, rank=rank, **tcfg).to(data.device)
        winfo["distill"] = {**distill, **warm_start(teacher, distill["path"])}
        teacher.eval().requires_grad_(False)
        print(f"  distill <- {distill['path']} lambda={distill['lam']} tau={distill['tau']}", flush=True)
    mean, std = data.hid_stats(tr)
    model.hid_mean.copy_(mean)
    model.hid_std.copy_(std)
    net = model
    if world > 1:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel
        # same seed on every rank -> identical init; DDP also broadcasts rank 0's
        # parameters at wrap. Buffers (hid stats, mask) are identical by construction.
        net = DistributedDataParallel(model, device_ids=[torch.device(data.device).index],
                                      broadcast_buffers=False)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=WIN_CFG["lr"], weight_decay=WIN_CFG["weight_decay"])
    if data.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(data.device)
    gen = torch.Generator(device=data.device).manual_seed(seed)
    # every rank must draw the SAME permutation: a CPU generator guarantees it
    cpu_gen = torch.Generator().manual_seed(seed) if world > 1 else None
    if init_from:
        a0 = eval_ap(model, data, va)
        winfo["val_ap_before_training"] = round(float(np.mean(a0)), 4)
        print(f"  [{tag}] epoch 0 (warm start, untrained on this objective) "
              f"val_ap={np.mean(a0):.4f} per_token={[round(x, 3) for x in a0]}", flush=True)
    best, best_state, best_ep, best_tok, since = -1.0, None, -1, None, 0
    for epoch in range(max_epochs):
        model.train()
        t0 = time.time()
        if world > 1:
            perm = tr[torch.randperm(len(tr), generator=cpu_gen).to(data.device)]
        else:
            perm = tr[torch.randperm(len(tr), device=data.device, generator=gen)]
        tot = torch.zeros((), device=data.device)
        for i in range(0, len(perm), WIN_CFG["batch_size"]):
            b = perm[i:i + WIN_CFG["batch_size"]]
            n_glob = len(b)
            if world > 1:
                if n_glob < world:
                    continue                          # a rank would get an empty shard
                b = b[rank::world]
            m = data.mask[b].float()
            msum = m.sum()
            if world > 1:
                msum = msum.clone()
                dist.all_reduce(msum)                 # the GLOBAL batch's mask count
            opt.zero_grad(set_to_none=True)
            y = data.y_soft(b, **soft_cfg) if loss_name == "soft_bce" else data.y(b)
            xb = data.x(b)
            logits = net(*xb)
            tb = data.teacher_batch(b) if loss_name in ("bce_trunc_kd", "bce_rank32") else None
            per_tok = token_loss(logits, y, loss_name, loss_cfg, teacher=tb)
            if teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_logits = teacher(*xb)
                tau = distill["tau"]
                soft = torch.sigmoid(t_logits.float() / tau)
                kd = F.binary_cross_entropy_with_logits(logits / tau, soft, reduction="none").mean((2, 3))
                per_tok = per_tok + distill["lam"] * kd
            part = (per_tok * m).sum() / msum         # this rank's share of the global loss
            # DDP AVERAGES gradients over ranks; x world makes the result the gradient
            # of the global-batch loss -- exactly the single-GPU objective
            (part * world).backward()
            opt.step()
            tot += part.detach() * n_glob
        if world > 1:
            dist.all_reduce(tot)
        stop = torch.zeros((), device=data.device)
        if rank == 0:
            aps = eval_ap(model, data, va)
            ap = float(np.mean(aps))
            print(f"  [{tag}] epoch {epoch+1} loss={float(tot)/len(tr):.4f} val_ap={ap:.4f} "
                  f"per_token={[round(a,3) for a in aps]} ({time.time()-t0:.0f}s)", flush=True)
            if ap > best:
                best, best_state, best_ep, best_tok, since = ap, copy.deepcopy(model.state_dict()), epoch, aps, 0
            else:
                since += 1
                if since >= patience:
                    stop.fill_(1.0)
        if world > 1:
            dist.broadcast(stop, 0)                   # rank 0 decides early stopping
        if bool(stop):
            break
    if rank != 0:
        return None, None
    model.load_state_dict(best_state)
    peak = torch.cuda.max_memory_allocated(data.device) if data.device.startswith("cuda") else None
    return model, {"best_epoch": best_ep + 1, "n_epochs_run": epoch + 1, "best_val_ap": best,
                   "data_parallel": ({"world": world, "per_gpu_batch": WIN_CFG["batch_size"] // world,
                                      "global_batch": WIN_CFG["batch_size"]} if world > 1 else None),
                   "best_val_ap_per_token": best_tok, "in_dim": model.in_dim, **einfo, **winfo,
                   "head": head, "rank": rank, "loss": loss_name, "arch": arch,
                   # gp_tables are tensors handed to the model, not config: never record
                   # them (json.dumps of results/model card would fail at the very end)
                   "joint_cfg": ({k: v for k, v in joint_cfg.items() if k != "gp_tables"}
                                 if arch == "joint" else None),
                   "soft_cfg": soft_cfg if loss_name == "soft_bce" else None,
                   "loss_cfg": ({k: v for k, v in {**LOSS_DEFAULTS, **(loss_cfg or {})}.items()
                                 if k.startswith("hardneg" if loss_name == "bce_hardneg" else "asl")}
                                if loss_name in ("bce_hardneg", "asl") else None),
                   "n_params_head": sum(p.numel() for p in model.net[-1].parameters()),
                   "n_params_decoder": (sum(p.numel() for p in model.dec.parameters())
                                        if getattr(model, "dec", None) is not None else 0),
                   "n_params": sum(p.numel() for p in model.parameters()),
                   "n_params_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
                   "gpu_peak_memory_bytes": peak}


GROUND_TRUTH_DOC = {
    "accepted": "bonus token always; draft_i only when accepted in the iteration that verified it "
                "(rejected drafts masked out of training loss and all metrics)",
    "full": "every one of the 1+H rows the target model really executed, accepted or not -- a rejected "
            "draft's routing is real, trace-verified routing, it was executed before being rejected",
    "continuation": "the routing of the real token that OCCUPIED each sequence position: bonus and "
                    "accepted drafts as logged, and every rejected draft slot relabelled with the "
                    "token actually run in its place (the correction sampled at the rejection point, "
                    "or a token from a later iteration for slots further out). Slots past the end of a "
                    "traced request have no continuation token and are masked out. NOTE: these are NOT "
                    "the experts the target executes at THIS step for a rejected slot -- they are the "
                    "experts of the true continuation",
}


def model_folder_name(H: int, joint_cfg: dict, label_policy: str = "executed") -> str:
    """Session 13's naming protocol, carried over: what it predicts, then what
    it reads, then the architecture."""
    toks = f"{1 + H}-tokens-bonus+draft1-{H}" if H > 1 else "2-tokens-bonus+draft1"
    ctx = "top32ctx" if joint_cfg["ctx"] == "top32" else "top8ctx"
    return (f"H{H}_per-token-routing_{toks}"
            f"__in-drafterhidden-{H}steps-plus-{ctx}-plus-draftids-plus-prior"
            f"__joint-transformer-d{joint_cfg['d_model']}x{joint_cfg['n_layers']}-h{joint_cfg['n_heads']}"
            f"-{joint_cfg['mask']}mask"
            + _decoder_tag(joint_cfg)
            + (f"-hist{joint_cfg['n_hist']}" if joint_cfg.get("n_hist") else "")
            + ("-continuation-labels" if label_policy == "continuation" else ""))


def _decoder_tag(jc: dict) -> str:
    kind = jc.get("decoder", "none")
    if kind == "grouped":
        return f"-dec-grouped{jc['dec_groups']}x{jc['dec_hidden']}"
    if kind == "layercond":
        return f"-dec-layercond{jc['dec_hidden']}"
    return ""


def model_card(a, names: list[str], variant: str, entry: dict, res: dict) -> dict:
    H, jc = a.H, entry["joint_cfg"]
    cov = entry["test_coverage_per_token"]
    return {
        "name": model_folder_name(H, jc, a.label_policy),
        "H": H,
        "tokens": names,
        "task": (f"per-token top-8 expert-routing prediction for the {1 + H} tokens of the next K={H} "
                 f"spec-decode chunk {names} (per token: multi-label over 40 layers x 256 experts), "
                 "issued as ONE joint forward pass over the whole chunk"),
        "ground_truth": GROUND_TRUTH_DOC[a.label_policy if a.label_policy != "executed"
                                         else ("full" if a.full_labels else "accepted")],
        "inputs": {
            "drafter_hidden": f"float (B, {H}, 2048): row t-1 = MTP drafter hidden state that produced "
                              "draft_t (step t's input_hidden; for row 0 taken from step 0's output_hidden, "
                              "use index num_accepted, NOT the last row). Raw; z-scored inside the model",
            "ctx_prob_ids": "int (B, 40, 32): expert ids of the target model's top-32 router probabilities "
                            "for the LAST ACCEPTED real token (prob_ids; ranks 0..7 are its real top-8)",
            "ctx_probs": "float (B, 40, 32): the matching probabilities",
            "draft_token_ids": f"int (B, {H}): the drafter's proposed token ids for this chunk",
            **({"hist_*": (f"the {jc['n_hist']} real tokens BEFORE the ctx token, most recent first "
                           "(see token_predictor.JointTokenExpertPredictor.forward): hist_prob_ids / "
                           "hist_probs (B,N,40,32) top-32 router probs, hist_token_emb (B,N,2048) = "
                           "target embed_tokens(id), hist_role (B,N) 0 prompt / 1 sampled / 2 accepted "
                           "draft, hist_offset (B,N) verify iterations back (cap 15), hist_valid (B,N)")}
               if jc.get("n_hist") else {})},
        "output": (f"logits (B, {1 + H}, 40, 256); axis 1 = {names}. sigmoid -> per-expert probability "
                   "(uncalibrated). topk per token/layer = predicted routing"),
        "arch": {"type": "joint transformer over [ctx, bonus, d_1..d_H]", **jc,
                 "head": entry["head"], "loss": entry["loss"],
                 "embed_init": entry["embed_init"], "features": entry["features"],
                 "n_params": entry["n_params"], "n_params_trainable": entry["n_params_trainable"]},
        "train_config": {**WIN_CFG, "max_epochs": a.max_epochs, "patience": a.patience,
                         "best_epoch": entry["best_epoch"], "n_epochs_run": entry["n_epochs_run"]},
        "seed": a.seed,
        "variant": variant,
        "val_ap_mean_over_tokens": entry["best_val_ap"],
        "test_ap_per_token": entry["test_ap_per_token"],
        "test_ap_mean_over_tokens": entry["test_ap_mean_over_tokens"],
        "test_hit_rate_at_8_per_token": {n: cov[n]["coverage_at_8_mean"] for n in names},
        "test_coverage_per_token": cov,
        "prior_lookup_hit_frac": entry.get("prior_lookup_hit_frac"),
        "data": {"corpus": "Stage 9 traces (Qwen3.5-35B-A3B, K=8 MTP, bs=1; codegen/sharegpt/wildchat)",
                 "cache": str(CACHE_ROOT), "split": "request-grouped 70/15/15, seed 0",
                 **res["split_sizes"], "n_samples": res["n_samples"]},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--H", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="base,base+draft_ids+soft_w")
    ap.add_argument("--max-per-workload", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--val-select-n", type=int, default=60000)
    ap.add_argument("--embed-init", choices=["none", "init", "frozen"], default="none",
                    help="seed the token table from the target model's input embedding (TODO 4a.2)")
    ap.add_argument("--head", choices=list(HEADS), default="dense",
                    help="output head (Round 5: router = #1, lowrank = #3)")
    ap.add_argument("--rank", type=int, default=128, help="per-(token,layer) code size for lowrank/router")
    ap.add_argument("--loss", choices=LOSSES, default="bce", help="Round 5 #4: softmax / bce_softmax; 6.2: soft_bce")
    ap.add_argument("--soft-T", type=int, default=32, help="soft_bce: teacher ranks 9..T get soft targets")
    ap.add_argument("--soft-lambda", type=float, default=0.5, help="soft_bce: target scale for ranks 9..T")
    ap.add_argument("--soft-tau", type=float, default=4.0, help="soft_bce: sharpening exponent on p/p_8")
    ap.add_argument("--soft-weight", type=float, default=LOSS_DEFAULTS["soft_weight"],
                    help="soft_bce: loss weight of the soft (rank 9..T) entries (tier option 1)")
    ap.add_argument("--trunc-lambda", type=float, default=LOSS_DEFAULTS["trunc_lambda"],
                    help="bce_trunc_kd: weight of the truncated top-32 CE term (tier option 2)")
    ap.add_argument("--rank-lambda", type=float, default=LOSS_DEFAULTS["rank_lambda"])
    ap.add_argument("--rank-margin", type=float, default=LOSS_DEFAULTS["rank_margin"])
    ap.add_argument("--rank-kneg", type=int, default=LOSS_DEFAULTS["rank_kneg"])
    ap.add_argument("--hardneg-lambda", type=float, default=LOSS_DEFAULTS["hardneg_lambda"],
                    help="bce_hardneg: weight of the hard-negative ranking term (BCE weight is 1)")
    ap.add_argument("--hardneg-k", type=int, default=LOSS_DEFAULTS["hardneg_k"],
                    help="bce_hardneg: hard negatives per (token, layer)")
    ap.add_argument("--asl-gamma-neg", type=float, default=LOSS_DEFAULTS["asl_gamma_neg"])
    ap.add_argument("--asl-gamma-pos", type=float, default=LOSS_DEFAULTS["asl_gamma_pos"])
    ap.add_argument("--asl-clip", type=float, default=LOSS_DEFAULTS["asl_clip"],
                    help="asl: probability margin m for negatives (p_m = max(p - m, 0))")
    ap.add_argument("--arch", choices=["mlp", "joint"], default="mlp",
                    help="Round 5 #2: joint = one transformer over [ctx, bonus, d_1..d_H]")
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=8,
                    help="number of joint-transformer attention heads (must divide --d-model)")
    ap.add_argument("--mask", choices=["full", "lead", "self", "all"], default="full",
                    help="joint attention mask; see JointPredictor.build_mask")
    ap.add_argument("--ctx", choices=["top8", "top32"], default="top8",
                    help="#2e: last accepted token's routing as top-8 weights or top-32 probs")
    ap.add_argument("--n-ctx", type=int, default=1, choices=[1, 2, 3],
                    help="#2e: recent real tokens given their own context slot (1 = last only)")
    ap.add_argument("--bonus-slot", choices=["learned", "ctx"], default="learned",
                    help="Decision 7N: learned input slot, or reuse encoded newest ctx as bonus output")
    ap.add_argument("--ablate-input", choices=["none", "hid", "ctx", "draft_ids", "prior"],
                    default="none", help="Decision 7O: zero exactly one joint-model input signal")
    ap.add_argument("--drop-draft-embed", action="store_true",
                    help="Decision 7P: structurally remove the explicit draft-token embedding")
    ap.add_argument("--decoder", choices=["none", "grouped", "layercond"], default="none",
                    help="user 2026-09-23: layer-specific NONLINEAR decoder, residual on the linear "
                         "head. grouped = a small MLP per group of contiguous target layers; "
                         "layercond = one shared MLP, FiLM-conditioned on target-layer identity and "
                         "fed that layer's own top-32 routing context")
    ap.add_argument("--dec-hidden", type=int, default=256, help="decoder hidden width")
    ap.add_argument("--prior-mode", choices=["static", "gated"], default="static",
                    help="Decision 7V: 'gated' = learned per-layer blend of context-conditioned priors")
    ap.add_argument("--prior-sources", default=",".join(PRIOR_SOURCES),
                    help="--prior-mode gated: comma list from bi,uni,glob (uni required)")
    ap.add_argument("--gate-hidden", type=int, default=128)
    ap.add_argument("--dec-groups", type=int, default=8,
                    help="--decoder grouped: number of contiguous target-layer groups (must divide 40)")
    ap.add_argument("--n-hist", type=int, default=0,
                    help="Decision 7W (user, 2026-09-24): N history slots, the N real tokens before "
                         "the ctx token, each = executed top-32 routing + target token embedding + "
                         "role + iteration offset + distance; inputs only (outputs dropped). 0 = off")
    ap.add_argument("--full-labels", action="store_true",
                    help="user 2026-09-22: train on the COMPLETE corpus -- draft positions are no "
                         "longer masked by acceptance in the LOSS (a rejected draft's row still has "
                         "real, trace-verified routing: it was really executed). Validation / "
                         "early-stopping and the headline test_ap_* stay accepted-only, unchanged and "
                         "comparable with every earlier run; per-variant results additionally report "
                         "accepted / rejected / combined test AP under test_sets.<name>.by_acceptance")
    ap.add_argument("--init-from", default=None, metavar="DIR",
                    help="warm start from an exported model folder (or its model.pt) instead of "
                         "from scratch; the architecture flags must match that checkpoint")
    ap.add_argument("--distill-from", default=None, metavar="DIR",
                    help="exported teacher model folder: add lambda * BCE(student/tau, sigmoid(teacher/tau))")
    ap.add_argument("--distill-lambda", type=float, default=1.0)
    ap.add_argument("--distill-tau", type=float, default=1.0)
    ap.add_argument("--label-policy", choices=["executed", "continuation"], default="executed",
                    help="user 2026-09-22 (option B): 'executed' keeps each slot's own logged routing "
                         "(what --full-labels trains on); 'continuation' relabels every REJECTED draft "
                         "slot with the routing of the real token that actually occupied that sequence "
                         "position, and trains on every slot whose continuation token the trace reached")
    ap.add_argument("--seed", type=int, default=0,
                    help="model init + batch order only; the data split is always seed 0")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="learning curve: train on this fraction of train requests (val/test unchanged)")
    ap.add_argument("--drop-from-prefill", action="store_true",
                    help="A/B the samples the K=4 cache always dropped")
    ap.add_argument("--cache-roots", default=None,
                    help="comma list of horizon caches; each is split on its own request ids and "
                         "the FIRST one's test set is the headline (comparable) number")
    ap.add_argument("--hid-host", action="store_true",
                    help="keep drafter_hidden on the host and gather per batch (needed above ~1M samples at H=8)")
    ap.add_argument("--save-model", default=None, metavar="DIR",
                    help="package the trained model as a standalone folder (stage9.export_model); "
                         "needs --arch joint and exactly one --variants entry")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    dist_ctx = None
    if "LOCAL_RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        # launched by torchrun: one process per GPU, data parallel (see train_one)
        import datetime
        import torch.distributed as dist
        # rank 0 evaluates alone every epoch while the others wait in a collective
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
        dist_ctx = (dist.get_rank(), dist.get_world_size())
        a.device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
        torch.cuda.set_device(a.device)
        if a.arch != "joint" or len([v for v in a.variants.split(",") if v.strip()]) != 1:
            raise SystemExit("data-parallel runs support --arch joint with exactly one --variants entry")
        if dist_ctx[0] != 0:
            sys.stdout = open(os.devnull, "w")        # rank 0 owns the log and every output file
    if not 1 <= a.H <= 8:
        raise SystemExit("H must be 1..8")
    if a.arch == "joint" and (a.n_layers < 1 or a.n_heads < 1 or a.d_model % a.n_heads):
        raise SystemExit("--arch joint requires positive --n-layers/--n-heads and --d-model divisible by --n-heads")
    names = token_names(a.H)
    t_start = time.time()

    parsed: dict[str, frozenset] = {}
    for v in [s.strip() for s in a.variants.split(",") if s.strip()]:
        feats = frozenset(f for f in v.split("+") if f and f != "base")
        bad = feats - set(ALL_FEATURES)
        if bad:
            raise SystemExit(f"unknown features {sorted(bad)} in '{v}'; valid: {ALL_FEATURES}")
        parsed[v] = feats

    if a.arch != "joint" and (a.ctx != "top8" or a.n_ctx != 1):
        raise SystemExit("--ctx / --n-ctx only apply to --arch joint")
    if a.arch != "joint" and a.ablate_input != "none":
        raise SystemExit("--ablate-input only applies to --arch joint")
    if a.arch != "joint" and a.drop_draft_embed:
        raise SystemExit("--drop-draft-embed only applies to --arch joint")
    if a.arch != "joint" and a.decoder != "none":
        raise SystemExit("--decoder only applies to --arch joint")
    if a.n_hist and (a.arch != "joint" or not 1 <= a.n_hist <= 10):
        raise SystemExit("--n-hist needs --arch joint and 1..10 (build_history stores 10)")
    if a.save_model and (a.arch != "joint" or len(parsed) != 1 or a.n_ctx != 1 or
                         a.ctx != "top32" or a.ablate_input != "none"):
        # --bonus-slot ctx and --drop-draft-embed ARE packageable (joint_infer carries
        # both); --ablate-input is a diagnostic and deliberately stays unexportable
        raise SystemExit("--save-model packages the deployed configuration: --arch joint, --ctx top32, "
                         "--n-ctx 1, --ablate-input none, and exactly one --variants entry")
    # joint-only inputs ride in on internal feature flags, so Data loads them
    ctx_feats = frozenset(({"top32"} if a.ctx == "top32" else set()) | ({"prev_ctx"} if a.n_ctx > 1 else set()))
    roots = tuple(Path(r) for r in a.cache_roots.split(",")) if a.cache_roots else (CACHE_ROOT,)
    arrays = load_cache(a.H, a.max_per_workload, a.drop_from_prefill,
                        extra=(("prev2_real_topk", "prev2_real_weights") if a.n_ctx > 1 else ())
                        + (TEACHER_FIELDS if a.loss in TEACHER_LOSSES else ())
                        + (("bonus_token_id",) if a.prior_mode == "gated" else ())
                        + (HIST_FIELDS if a.n_hist else ()),
                        roots=roots, hid_host=a.hid_host)
    # Each cache generation is split on ITS OWN request ids, so Stage 9's seed-0
    # split is bit-for-bit what every earlier run used and its test AP stays
    # comparable; every later generation contributes train/val and keeps a test
    # set of its own, reported separately (user's choice, 2026-09-21).
    tr_np, va_np, tests = [], [], {}
    for r, root in enumerate(roots):
        rows = np.nonzero(arrays["src"] == r)[0]
        tr_r, va_r, te_r = request_grouped_split(arrays["request_id"][rows], seed=0)
        tr_np.append(rows[tr_r]); va_np.append(rows[va_r])
        tests[Path(root).name] = rows[te_r]
    tr_np, va_np = np.concatenate(tr_np), np.concatenate(va_np)
    # A routing prior is built from labels, so it must be fit on EXACTLY this run's
    # S9 train requests. Priors built after 2026-09-23 record them; older ones used a
    # per-workload split that put 305 of 450 S9 test requests into the prior.
    prior_split = None
    if any("prior" in f for f in parsed.values()):
        zp = np.load(PRIOR_PATH)
        if "train_requests" not in zp.files:
            prior_split = "UNVERIFIED: pre-2026-09-23 prior (per-workload split, leaks S9 test routing)"
            print(f"WARNING {PRIOR_PATH}: {prior_split}", flush=True)
        elif a.max_per_workload or Path(roots[0]).name != "horizon_cache_s9":
            prior_split = "not checked (truncated or non-S9-first run re-splits requests)"
        else:
            s9_tr = set(np.unique(arrays["request_id"][tr_np[arrays["src"][tr_np] == 0]]).tolist())
            if set(zp["train_requests"].tolist()) != s9_tr:
                raise SystemExit(f"{PRIOR_PATH} was fit on different train requests than this run's "
                                 "S9 split -- it would leak held-out routing into an input")
            prior_split = "verified: prior train requests == this run's S9 train requests"
            # a prior fit on further generations (build_token_prior --stages) records
            # each one's train requests; every one must match this run's split of it
            for key in [f for f in zp.files if f.startswith("train_requests_")]:
                gen_name = {"stage10": "horizon_cache_s10"}.get(key[len("train_requests_"):])
                r = next((i for i, root in enumerate(roots) if Path(root).name == gen_name), None)
                if r is None:
                    raise SystemExit(f"{PRIOR_PATH} was also fit on {key[15:]}, which this run does not "
                                     "load -- cannot verify its split")
                g_tr = set(np.unique(arrays["request_id"][tr_np[arrays["src"][tr_np] == r]]).tolist())
                if set(zp[key].tolist()) != g_tr:
                    raise SystemExit(f"{PRIOR_PATH} {key} differs from this run's {gen_name} train split "
                                     "-- it would leak held-out routing into an input")
                prior_split += f"; {key[15:]} train requests verified too"
        print(f"prior split: {prior_split}", flush=True)
    gp_tables, prior_sources = None, tuple(x for x in a.prior_sources.split(",") if x)
    if a.prior_mode == "gated":
        from stage9.gated_prior_tables import BIGRAM_PATH, fold_assignment, gated_tables
        gp_tables = gated_tables(PRIOR_PATH, prior_sources, BIGRAM_PATH)
        tbl = np.zeros(len(arrays["request_id"]), np.int8)
        if "bi" in prior_sources:
            # out-of-fold: a Stage 9 TRAIN sample reads the bigram table built from the
            # OTHER fold; everything else (val, test, Stage 10) reads table 0
            if Path(roots[0]).name != "horizon_cache_s9":
                raise SystemExit("the bigram prior is fit on Stage 9: the first --cache-roots must be it")
            fa, fb = fold_assignment(BIGRAM_PATH)
            s9_train = set(np.unique(arrays["request_id"][tr_np[arrays["src"][tr_np] == 0]]).tolist())
            # full runs: the folds must partition EXACTLY this split's S9 train requests;
            # --max-per-workload smoke runs see a subset, which must still be covered
            # truncated smoke runs re-split a smaller request set, so only the
            # disjointness of the folds can be checked there
            exact = not a.max_per_workload
            if fa & fb or (exact and fa | fb != s9_train):
                raise SystemExit("bigram folds do not partition this run's Stage 9 TRAIN requests "
                                 f"({len(fa | fb)} fold ids vs {len(s9_train)} train ids)")
            s9 = arrays["src"] == 0
            rid = arrays["request_id"]
            tbl[s9 & np.isin(rid, list(fa))] = 2
            tbl[s9 & np.isin(rid, list(fb))] = 1
            print(f"bigram tables: OOF fold-A rows {int((tbl == 2).sum()):,}, fold-B rows "
                  f"{int((tbl == 1).sum()):,}, table-0 rows {int((tbl == 0).sum()):,}", flush=True)
        arrays["prior_table"] = tbl
    te_np = np.concatenate(list(tests.values()))
    if len(tests) > 1:
        tests["all"] = te_np
    if a.train_frac < 1.0:
        # learning curve: keep a random fraction of TRAIN REQUESTS (whole
        # requests, like the split itself); val and test stay identical, so
        # points at different fractions are directly comparable
        rq = np.unique(arrays["request_id"][tr_np])
        keep = np.random.RandomState(1000 + a.seed).choice(rq, int(round(len(rq) * a.train_frac)), replace=False)
        tr_np = tr_np[np.isin(arrays["request_id"][tr_np], keep)]
    print(f"H={a.H} samples={len(arrays['request_id'])} train={len(tr_np)} val={len(va_np)} "
          f"test={{{', '.join(f'{k}:{len(v)}' for k, v in tests.items())}}} "
          f"from_prefill={int(arrays['from_prefill'].sum())} variants={list(parsed)}", flush=True)

    res: dict = {"H": a.H, "tokens": names, "config": WIN_CFG, "cache": [str(r) for r in roots],
                 "drop_from_prefill": a.drop_from_prefill, "embed_init": a.embed_init,
                 "head": a.head, "rank": a.rank, "loss": a.loss, "arch": a.arch,
                 "n_samples": int(len(arrays["request_id"])),
                 "split_sizes": {"train": len(tr_np), "val": len(va_np), "test": len(te_np),
                                 "test_sets": {k: len(v) for k, v in tests.items()}},
                 "seed": a.seed, "train_frac": a.train_frac, "label_policy": a.label_policy,
                 "full_labels": a.full_labels, "init_from": a.init_from,
                 "prior_path": str(PRIOR_PATH), "prior_split": prior_split, "runs": {},
                 "data_parallel_world": dist_ctx[1] if dist_ctx else 1}
    rng = np.random.RandomState(0)
    va_sel = np.sort(rng.choice(va_np, size=min(a.val_select_n, len(va_np)), replace=False))
    tok_embed = load_target_embed() if a.n_hist else None
    max_epochs = 2 if a.smoke else a.max_epochs

    for variant, feats in parsed.items():
        feats = feats | ctx_feats
        data = Data(arrays, a.H, a.device, feats, full_labels=a.full_labels,
                    label_policy=a.label_policy, static_prior=a.prior_mode == "static",
                    n_hist=a.n_hist, tok_embed=tok_embed)
        tr = torch.from_numpy(tr_np).to(a.device)
        head_test = list(tests)[0]                       # first root = the frozen, comparable test set
        va = EvalSet(data, torch.from_numpy(va_sel).to(a.device))
        te = EvalSet(data, torch.from_numpy(tests[head_test]).to(a.device))
        model, hist = train_one(data, feats, tr, va, max_epochs, a.patience, a.seed, variant, a.embed_init,
                                a.head, a.rank, a.loss, a.arch,
                                {"d_model": a.d_model, "n_layers": a.n_layers, "n_heads": a.n_heads,
                                 "mask": a.mask,
                                 "ctx": a.ctx, "n_ctx": a.n_ctx, "bonus_slot": a.bonus_slot,
                                 "ablate_input": a.ablate_input,
                                 "drop_draft_embed": a.drop_draft_embed,
                                 "decoder": a.decoder, "dec_hidden": a.dec_hidden,
                                 "dec_groups": a.dec_groups,
                                 "prior_mode": a.prior_mode, "prior_sources": list(prior_sources),
                                 "gate_hidden": a.gate_hidden, "gp_tables": gp_tables,
                                 "n_hist": a.n_hist},
                                {"T": a.soft_T, "lam": a.soft_lambda, "tau": a.soft_tau},
                                init_from=a.init_from, dist_ctx=dist_ctx,
                                distill=({"path": a.distill_from, "lam": a.distill_lambda,
                                          "tau": a.distill_tau} if a.distill_from else None),
                                loss_cfg={"hardneg_lambda": a.hardneg_lambda, "hardneg_k": a.hardneg_k,
                                          "soft_weight": a.soft_weight, "trunc_lambda": a.trunc_lambda,
                                          "rank_lambda": a.rank_lambda, "rank_margin": a.rank_margin,
                                          "rank_kneg": a.rank_kneg,
                                          "asl_gamma_neg": a.asl_gamma_neg, "asl_gamma_pos": a.asl_gamma_pos,
                                          "asl_clip": a.asl_clip})
        if dist_ctx is not None:
            # training is over: rank 0 alone runs test eval and export on its own GPU
            import torch.distributed as dist
            dist.barrier()
            dist.destroy_process_group()
            if dist_ctx[0] != 0:
                return
        per_set = {}
        for tname, trows in tests.items():
            ev = te if tname == head_test else EvalSet(data, torch.from_numpy(trows).to(a.device))
            aps, cov = eval_ap(model, data, ev), {}
            for j in range(data.T):
                s = score_token(model, data, ev.rows[j], j)
                cov[names[j]] = {k: round(v, 4) for k, v in coverage(s, ev.y[j], a.device).items()}
                del s
            per_set[tname] = {"test_ap_per_token": dict(zip(names, aps)),
                              "test_ap_mean_over_tokens": float(np.mean(aps)),
                              "test_coverage_per_token": cov, "n_rows": int(len(trows))}
            if a.full_labels or a.label_policy == "continuation":
                # the numbers above are ALWAYS accepted-only (EvalSet default), so they
                # stay comparable with every earlier run regardless of how this model was
                # trained; this adds the accepted / rejected / combined breakdown the user
                # asked for on top, without changing what "test_ap_mean_over_tokens" means
                by_acc = eval_by_acceptance(model, data, torch.from_numpy(trows).to(a.device), names)
                # tolerance, not equality: by_acc rounds to 4dp and per_set does not:
                # this is a sanity check that acc_mask selects the same rows as the default
                # EvalSet, not a bit-exactness requirement
                disagree = {k: (by_acc["accepted"]["test_ap_per_token"][k], per_set[tname]["test_ap_per_token"][k])
                           for k in names
                           if abs(by_acc["accepted"]["test_ap_per_token"][k] - per_set[tname]["test_ap_per_token"][k]) > 1e-3}
                assert not disagree, f"accepted-split eval disagrees with the default EvalSet -- acc_mask bug: {disagree}"
                per_set[tname]["by_acceptance"] = by_acc
                acc, rej, comb = (by_acc[w]["test_ap_mean_over_tokens"] for w in ("accepted", "rejected", "combined"))
                rej_s = f"{rej:.4f}" if rej is not None else "n/a"
                print(f"    [{tname}] accepted={acc:.4f} rejected={rej_s} combined={comb:.4f}", flush=True)
            if ev is not te:
                del ev
        t_aps = list(per_set[head_test]["test_ap_per_token"].values())
        cov = per_set[head_test]["test_coverage_per_token"]
        entry = {**hist, "features": sorted(feats),
                 **{k: v for k, v in per_set[head_test].items() if k != "n_rows"},
                 "test_sets": per_set, "headline_test_set": head_test}
        if "prior" in feats and getattr(data, "prior_hit", None) is not None:
            entry["prior_lookup_hit_frac"] = round(data.prior_hit, 4)
        res["runs"][variant] = entry
        if a.save_model:
            from stage9.export_model import export_joint
            res["export"] = export_joint(model, data, te.rows[0], a.save_model,
                                         model_card(a, names, variant, entry, res), PRIOR_PATH)
            print(f"  exported -> {a.save_model} (parity {res['export']})", flush=True)
        base = res["runs"].get("base", {}).get("test_ap_mean_over_tokens")
        d = f" delta_vs_base={float(np.mean(t_aps)) - base:+.4f}" if base is not None and variant != "base" else ""
        print("    " + "  ".join(f"{k}_ap={v['test_ap_mean_over_tokens']:.4f}" for k, v in per_set.items()), flush=True)
        print(f"==> [{variant}] val_ap={hist['best_val_ap']:.4f} test_ap={float(np.mean(t_aps)):.4f}{d} "
              f"hit@8={[cov[n]['coverage_at_8_mean'] for n in names]} "
              f"params={hist['n_params']/1e6:.1f}M", flush=True)
        del model, data, tr, va, te
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

    res["wall_time_s"] = time.time() - t_start
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"saved -> {a.out}")
    if a.save_model:
        (Path(a.save_model) / "training_results.json").write_text(json.dumps(res, indent=2))
        print(f"model folder -> {a.save_model}")


if __name__ == "__main__":
    main()

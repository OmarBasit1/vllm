"""Self-contained inference module for the JOINT MTP expert-routing predictor.

Successor to stage7's `token_predictor.py` (one MLP per horizon, format
`mtp_token_expert_predictor_v1`). One transformer covers the whole 1+K chunk:
its sequence is [ctx][bonus][d_1..d_H] and it emits per-token, per-layer expert
scores in a single call. Depends only on torch; a copy is placed next to each
saved model so it loads outside this repo.

    from token_predictor import load_predictor
    model = load_predictor("H8_.../model.pt")            # CPU; .to("cuda") if wanted
    logits = model(drafter_hidden, ctx_prob_ids, ctx_probs, draft_token_ids)
    ids = model.predict_topk(drafter_hidden, ctx_prob_ids, ctx_probs, draft_token_ids, k=16)

The empirical token->routing prior is bundled in the checkpoint as buffers, so
the caller never has to carry a side table: `draft_token_ids` in, scores out.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FORMAT = "mtp_joint_expert_predictor_v2"
NUM_LAYERS, NUM_EXPERTS, EMBED_DIM, TOP_M = 40, 256, 64, 32


class _DenseHead(nn.Module):
    """One dense layer to (40*256), applied to each token position separately."""

    def __init__(self, d: int):
        super().__init__()
        self.out = nn.Linear(d, NUM_LAYERS * NUM_EXPERTS)

    def forward(self, h):
        return self.out(h)


class GroupedDecoder(nn.Module):
    """A small nonlinear head per GROUP of contiguous target layers (user,
    2026-09-23). Group g covers layers g*L/G .. (g+1)*L/G - 1, so shallow and deep
    target layers get their own Linear -> GELU -> Linear on the shared token vector.

    Residual: its logits are ADDED to the linear head's, and the readout is
    zero-initialised, so at step 0 the model computes exactly the baseline
    function and anything it gains is attributable to the nonlinearity alone.
    All groups run as one batched einsum, not a Python loop over groups."""

    def __init__(self, d: int, hidden: int = 256, n_groups: int = 8):
        super().__init__()
        if NUM_LAYERS % n_groups:
            raise ValueError(f"n_groups={n_groups} must divide {NUM_LAYERS} target layers")
        self.G, self.lg = n_groups, NUM_LAYERS // n_groups
        bound = d ** -0.5                                   # nn.Linear's default fan-in init
        self.w1 = nn.Parameter(torch.empty(n_groups, d, hidden).uniform_(-bound, bound))
        self.b1 = nn.Parameter(torch.empty(n_groups, hidden).uniform_(-bound, bound))
        self.w2 = nn.Parameter(torch.zeros(n_groups, hidden, self.lg * NUM_EXPERTS))
        self.b2 = nn.Parameter(torch.zeros(n_groups, self.lg * NUM_EXPERTS))

    def forward(self, x: torch.Tensor, ctx_block: torch.Tensor, T: int) -> torch.Tensor:
        """x (b*T, d) -> (b, T, 40, 256). ctx_block unused: grouping alone is the test."""
        z = F.gelu(torch.einsum("nd,gdh->ngh", x, self.w1) + self.b1)
        out = torch.einsum("ngh,ghk->ngk", z, self.w2) + self.b2          # (n, G, lg*E)
        return out.reshape(x.shape[0] // T, T, NUM_LAYERS, NUM_EXPERTS)


class LayerCondDecoder(nn.Module):
    """ONE small decoder shared by all 40 target layers, conditioned on (a) the
    target layer's identity via FiLM, and (b) THAT layer's own routing context:
    the last accepted token's top-32 router probabilities at that layer (user,
    2026-09-23). The trunk squeezes all 40 layers of context into one 1024-d ctx
    slot; this hands each layer's decoder its own 256-wide slice back.

        pre_l = x_proj * (1 + gamma_l) + beta_l + ctx_proj(ctx_l)
        logits_l = v_l . GELU(pre_l) + b_l

    The hidden layer is shared; the readout v is PER LAYER, because expert e at
    layer 3 and expert e at layer 7 are unrelated weights (same reasoning as
    train_k8.LowRankHead). Residual on the linear head with v zero-initialised,
    exactly as GroupedDecoder."""

    def __init__(self, d: int, hidden: int = 256):
        super().__init__()
        self.x_in = nn.Linear(d, hidden)
        self.gamma = nn.Parameter(torch.zeros(NUM_LAYERS, hidden))       # FiLM scale, as 1+gamma
        self.beta = nn.Parameter(torch.zeros(NUM_LAYERS, hidden))        # FiLM shift
        self.ctx_proj = nn.Linear(NUM_EXPERTS, hidden, bias=False)
        self.v = nn.Parameter(torch.zeros(NUM_LAYERS, NUM_EXPERTS, hidden))
        self.b = nn.Parameter(torch.zeros(NUM_LAYERS, NUM_EXPERTS))

    def forward(self, x: torch.Tensor, ctx_block: torch.Tensor, T: int) -> torch.Tensor:
        """x (b*T, d), ctx_block (b, 40*256) -> (b, T, 40, 256)."""
        b = x.shape[0] // T
        xp = self.x_in(x).view(b, T, 1, -1)                                          # (b,T,1,h)
        c = self.ctx_proj(ctx_block.view(b, NUM_LAYERS, NUM_EXPERTS))[:, None]      # (b,1,L,h)
        z = F.gelu(xp * (1 + self.gamma) + self.beta + c)                           # (b,T,L,h)
        return torch.einsum("btlh,leh->btle", z, self.v) + self.b


BIGRAM_KEY_MUL = 1 << 18          # prev * MUL + tok; > vocab
BIGRAM_TABLE_MUL = 1 << 40        # table_id * MUL + pair key (training-only OOF tables)
PRIOR_SOURCES = ("bi", "uni", "glob")


class GatedPrior(nn.Module):
    """Context-conditioned routing prior (user, 2026-09-23; PLAN Decision 7V).

    Replaces the single token->routing prior block with a learned, per-layer blend
    of up to three training-derived priors, all looked up on the fly:
      bi    P(e | previous token, token, layer)   -- prev of d_1 is the bonus token
      uni   P(e | token, layer)                   -- the original prior
      glob  P(e | layer)                          -- smoothed global fallback
    A small gate reads the drafter hidden state, the encoded recent-routing
    context, and each prior's CONFIDENCE (log support count, found flag, top-8
    mass per layer) and emits softmax weights over the sources per (draft, layer).
    The confidence features are also returned so the trunk sees them.

    Unseen pairs fall back to that token's `uni` row; uncovered tokens to `glob`.
    Tables are buffers: persistent in the deployed model, non-persistent in the
    trainer (which also carries two out-of-fold bigram tables, selected by
    `table_id`, so a training sample never sees its own label inside its prior)."""

    def __init__(self, sources, drafter_dim: int, d_ctx: int, hidden: int = 128,
                 uni_rows: int = 2, lut_size: int = 2, bi_rows: int = 1, persistent: bool = True):
        super().__init__()
        sources = tuple(sources)
        if not sources or any(x not in PRIOR_SOURCES for x in sources) or "uni" not in sources:
            raise ValueError(f"prior sources must include 'uni' and come from {PRIOR_SOURCES}: {sources}")
        self.sources = tuple(x for x in PRIOR_SOURCES if x in sources)        # fixed order
        self.use_bi = "bi" in self.sources
        reg = lambda n, t: self.register_buffer(n, t, persistent=persistent)  # noqa: E731
        reg("uni_lut", torch.zeros(lut_size, dtype=torch.int64))
        reg("uni_topk", torch.zeros(uni_rows, NUM_LAYERS, 8, dtype=torch.uint8))
        reg("uni_freq", torch.zeros(uni_rows, NUM_LAYERS, 8, dtype=torch.float16))
        reg("uni_count", torch.zeros(uni_rows, dtype=torch.int32))
        reg("glob_topk", torch.zeros(NUM_LAYERS, 8, dtype=torch.uint8))
        reg("glob_freq", torch.zeros(NUM_LAYERS, 8, dtype=torch.float16))
        if self.use_bi:
            reg("bi_keys", torch.zeros(bi_rows, dtype=torch.int64))
            reg("bi_topk", torch.zeros(bi_rows, NUM_LAYERS, 8, dtype=torch.uint8))
            reg("bi_freq", torch.zeros(bi_rows, NUM_LAYERS, 8, dtype=torch.float16))
            reg("bi_count", torch.zeros(bi_rows, dtype=torch.int32))
        n_mass = sum(x != "glob" for x in self.sources)
        self.n_conf = 2 * n_mass                                             # log-count + found, per table
        self.gate = nn.Sequential(nn.Linear(drafter_dim + d_ctx + self.n_conf + n_mass * NUM_LAYERS, hidden),
                                  nn.GELU(), nn.Linear(hidden, NUM_LAYERS * len(self.sources)))

    def load_tables(self, tables: dict) -> None:
        for k, v in tables.items():
            getattr(self, k).resize_(v.shape).copy_(v)

    @staticmethod
    def _block(ids, vals):
        m = torch.zeros(*ids.shape[:-2], NUM_LAYERS, NUM_EXPERTS, device=ids.device)
        return m.scatter_(-1, ids.long(), vals.float())

    def lookup(self, dids: torch.Tensor, bid, table_id):
        """-> {source: (topk (B,H,40,8), freq)}, conf (B,H,n_conf), mass (B,H,n*40)."""
        t = dids.long()
        row = self.uni_lut[t.clamp(0, self.uni_lut.numel() - 1)]
        u_top, u_f = self.uni_topk[row], self.uni_freq[row].float()
        u_cnt = self.uni_count[row].float()
        out = {"uni": (u_top, u_f)}
        conf = [torch.log1p(u_cnt) / 10, (u_cnt > 0).float()]
        mass = [u_f.sum(-1)]
        if self.use_bi:
            if bid is None:
                raise ValueError("the bigram prior needs bonus_token_id (the previous token of draft 1)")
            prev = torch.cat([bid.long().view(-1, 1), t[:, :-1]], 1)
            key = prev * BIGRAM_KEY_MUL + t
            if table_id is not None:
                key = key + table_id.long().view(-1, 1) * BIGRAM_TABLE_MUL
            p = torch.searchsorted(self.bi_keys, key).clamp(max=self.bi_keys.numel() - 1)
            found = self.bi_keys[p] == key
            f4 = found[..., None, None]
            b_top = torch.where(f4, self.bi_topk[p], u_top)
            b_f = torch.where(f4, self.bi_freq[p].float(), u_f)
            b_cnt = torch.where(found, self.bi_count[p].float(), torch.zeros_like(u_cnt))
            out["bi"] = (b_top, b_f)
            conf += [torch.log1p(b_cnt) / 10, found.float()]
            mass.insert(0, b_f.sum(-1))
        if "glob" in self.sources:
            out["glob"] = (self.glob_topk.expand_as(u_top), self.glob_freq.float().expand_as(u_f))
        return out, torch.stack(conf, -1), torch.cat(mass, -1)

    def forward(self, h: torch.Tensor, ctx_vec: torch.Tensor, dids: torch.Tensor, bid=None, table_id=None):
        """h (B,H,drafter_dim) z-scored drafter hidden, ctx_vec (B,d_ctx) encoded
        routing context -> blended prior (B,H,40*256), confidence (B,H,n_conf)."""
        pri, conf, mass = self.lookup(dids, bid, table_id)
        b, H = dids.shape
        g_in = torch.cat([h, ctx_vec[:, None].expand(b, H, -1), conf, mass], -1)
        w = self.gate(g_in).view(b, H, NUM_LAYERS, len(self.sources)).softmax(-1)
        blend = sum(w[..., i, None] * self._block(*pri[src]) for i, src in enumerate(self.sources))
        return blend.flatten(-2), conf


HIST_OFFSET_CAP = 15              # stage9.build_history.OFFSET_CAP
HIST_ROLES = 3                    # 0 prompt, 1 model-sampled (bonus / correction), 2 accepted draft


class HistoryEncoder(nn.Module):
    """Decision 7W (user, 2026-09-24): the N real tokens BEFORE the ctx token, one
    input slot each. Slot k (k = 0..N-1) is the token at absolute position
    `bonus_pos - 2 - k`; the ctx slot keeps position `bonus_pos - 1`.

    Per slot, summed into one d_model vector:
      rout  that token's executed top-32 router probs at their expert ids (the
            ctx slot's own encoding), through ONE Linear shared by every slot
      tok   its token id, as the TARGET model's input embedding (2048-d; the
            serving loop already holds `embed_tokens`), LayerNorm -> Linear
      role  prompt / model-sampled / accepted draft
      off   verify iterations back (0 = committed by the previous iteration)
      dist  a learned per-slot vector: "k tokens before the ctx token"
    Slots are inputs only: they attend and are attended to, and their encoder
    outputs are dropped. Padded slots (`valid` False) are zeroed and masked out
    of attention as keys."""

    def __init__(self, n_hist: int, d_model: int, embed_dim: int = 2048):
        super().__init__()
        self.n = n_hist
        self.rout = nn.Linear(NUM_LAYERS * NUM_EXPERTS, d_model)
        self.tok_norm = nn.LayerNorm(embed_dim)
        self.tok = nn.Linear(embed_dim, d_model)
        self.role = nn.Embedding(HIST_ROLES, d_model)
        self.off = nn.Embedding(HIST_OFFSET_CAP + 1, d_model)
        self.dist = nn.Parameter(torch.randn(n_hist, d_model) * 0.02)

    def forward(self, prob_ids, probs, tok_emb, role, offset, valid):
        """prob_ids / probs (B,N,40,32), tok_emb (B,N,embed_dim), role / offset
        (B,N) int, valid (B,N) bool -> (B,N,d_model)."""
        blk = torch.zeros(*prob_ids.shape[:-2], NUM_LAYERS, NUM_EXPERTS, device=prob_ids.device)
        blk = blk.scatter_(-1, prob_ids.long(), probs.float()).flatten(-2)
        x = (self.rout(blk) + self.tok(self.tok_norm(tok_emb.float())) + self.role(role.long())
             + self.off(offset.long()) + self.dist)
        return x * valid[..., None].to(x.dtype)


def history_padding_mask(valid: torch.Tensor, n_before: int, n_after: int) -> torch.Tensor:
    """(B,N) valid history -> (B, n_before+N+n_after) key padding mask, True =
    ignore. Only history slots can be padding."""
    b = valid.shape[0]
    z = lambda n: torch.zeros(b, n, dtype=torch.bool, device=valid.device)  # noqa: E731
    return torch.cat([z(n_before), ~valid.bool(), z(n_after)], 1)


def build_decoder(kind: str, d: int, hidden: int, n_groups: int):
    """'none' -> None (the baseline: the linear head alone)."""
    if kind == "none":
        return None
    if kind == "grouped":
        return GroupedDecoder(d, hidden, n_groups)
    if kind == "layercond":
        return LayerCondDecoder(d, hidden)
    raise ValueError(f"unknown decoder {kind!r}")


class JointTokenExpertPredictor(nn.Module):
    """Predicts, before a K=H spec-decode chunk runs, which experts each of its
    1+H tokens routes to, per MoE layer.

    forward(drafter_hidden, ctx_prob_ids, ctx_probs, draft_token_ids)
        -> logits (B, 1+H, 40, 256), axis 1 = [bonus, draft_1 .. draft_H]

      drafter_hidden  (B, H, 2048) float -- row t-1 is the MTP drafter hidden
          state that produced draft_t: drafter step t's `input_hidden`. For
          row 0, taken from step 0's `output_hidden`, use index
          `num_accepted` (the last accepted position), NOT the last row.
          Raw values; the model z-scores internally.
      ctx_prob_ids    (B, 40, 32) int  -- expert ids of the target model's
          top-32 router probabilities for the LAST ACCEPTED real token
          (`prob_ids`; ranks 0..7 are its real top-8).
      ctx_probs       (B, 40, 32) float -- the matching probabilities.
      draft_token_ids (B, H) int -- the drafter's proposed token ids for this
          chunk, i.e. the ids about to be verified.

    Everything else (multi-hot scatter of the context, the token-id embedding,
    the empirical routing prior of each draft id) is built inside forward.
    """

    def __init__(self, horizon: int = 8, d_model: int = 1024, n_layers: int = 4, n_heads: int = 8,
                 dropout: float = 0.0, drafter_dim: int = 2048, vocab_size: int = 260_000,
                 mask: str = "full", ctx: str = "top32", n_ctx: int = 1, n_prior_rows: int = 20_001,
                 lut_size: int = 2, bonus_slot: str = "learned", drop_draft_embed: bool = False,
                 decoder: str = "none", dec_hidden: int = 256, dec_groups: int = 8,
                 prior_mode: str = "static", prior_sources=PRIOR_SOURCES, gate_hidden: int = 128,
                 gp_uni_rows: int = 2, gp_lut_size: int = 2, gp_bi_rows: int = 1,
                 n_hist: int = 0, hist_embed_dim: int = 2048):
        super().__init__()
        if ctx != "top32" or n_ctx != 1:
            raise ValueError("this module ships the deployed configuration: ctx='top32', n_ctx=1")
        if bonus_slot not in ("learned", "ctx"):
            raise ValueError(bonus_slot)
        # bonus_slot='ctx': no learned bonus vector -- the ctx slot is itself the bonus
        # prediction, so the sequence is [ctx, d_1..d_H] and every slot is an output.
        # drop_draft_embed: the draft slot is drafter hidden + routing prior only.
        self.bonus_slot, self.drop_draft_embed = bonus_slot, drop_draft_embed
        self.H, self.T, self.drafter_dim = horizon, 1 + horizon, drafter_dim
        self.register_buffer("hid_mean", torch.zeros(horizon * drafter_dim))
        self.register_buffer("hid_std", torch.ones(horizon * drafter_dim))
        if not drop_draft_embed:
            self.embed = nn.Embedding(vocab_size, EMBED_DIM)
        self.ctx_in = nn.Linear(NUM_LAYERS * NUM_EXPERTS, d_model)
        if prior_mode not in ("static", "gated"):
            raise ValueError(prior_mode)
        self.prior_mode = prior_mode
        self.gprior = (GatedPrior(prior_sources, drafter_dim, d_model, gate_hidden, gp_uni_rows,
                                  gp_lut_size, gp_bi_rows) if prior_mode == "gated" else None)
        n_conf = self.gprior.n_conf if self.gprior is not None else 0
        self.draft_in = nn.Linear(drafter_dim + (0 if drop_draft_embed else EMBED_DIM)
                                  + NUM_LAYERS * NUM_EXPERTS + n_conf, d_model)
        if bonus_slot == "learned":
            self.bonus = nn.Parameter(torch.zeros(d_model))
        else:
            self.register_parameter("bonus", None)
        self.pos = nn.Parameter(torch.zeros(n_ctx + (bonus_slot == "learned") + horizon, d_model))
        # Decision 7W: N history slots between ctx and the rest; n_hist=0 (the default)
        # builds nothing, so every earlier checkpoint loads unchanged
        self.n_hist = n_hist
        self.hist = HistoryEncoder(n_hist, d_model, hist_embed_dim) if n_hist else None
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = _DenseHead(d_model)
        # optional layer-specific nonlinear decoder, residual on `head`; the defaults
        # build none, so every checkpoint saved before it existed loads unchanged
        self.dec = build_decoder(decoder, d_model, dec_hidden, dec_groups)
        # history slots count as context slots for the mask
        self.register_buffer("mask", self.build_mask((1 if bonus_slot == "learned" else 0) + horizon,
                                                     mask, n_ctx + n_hist))
        # bundled token->routing prior (the model was trained with it as an input)
        self.register_buffer("prior_lut", torch.zeros(lut_size, dtype=torch.int64))
        self.register_buffer("prior_topk", torch.zeros(n_prior_rows, NUM_LAYERS, 8, dtype=torch.uint8))
        self.register_buffer("prior_freq", torch.zeros(n_prior_rows, NUM_LAYERS, 8, dtype=torch.float16))

    @staticmethod
    def build_mask(t: int, mode: str, n_ctx: int = 1) -> torch.Tensor:
        """(n_ctx+t, n_ctx+t) bool, True = blocked. With mode='full' the context
        slots see only context slots and every token slot sees every slot;
        with 'all' nothing is blocked at all."""
        if mode in ("full", "all"):
            tok = torch.zeros(t, t, dtype=torch.bool)
        elif mode == "lead":
            tok = torch.ones(t, t, dtype=torch.bool).triu(1)
            if t > 1:
                tok[0, 1] = False
        elif mode == "self":
            tok = ~torch.eye(t, dtype=torch.bool)
        else:
            raise ValueError(mode)
        m = torch.zeros(n_ctx + t, n_ctx + t, dtype=torch.bool)
        if mode != "all":
            m[:n_ctx, n_ctx:] = True          # 'all': ctx reads the drafts too
        m[n_ctx:, n_ctx:] = tok
        return m

    @staticmethod
    def _block(ids: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
        """(..., 40, k) ids+values -> (..., 40*256) scattered multi-hot."""
        m = torch.zeros(*ids.shape[:-2], NUM_LAYERS, NUM_EXPERTS, device=ids.device)
        return m.scatter_(-1, ids.long(), vals.float()).flatten(-2)

    def prior(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B,H) ids -> (B,H,40,8) expert ids and frequencies. Ids outside the
        prior's 20k covered tokens fall back to the corpus marginal (last row)."""
        row = self.prior_lut[token_ids.long().clamp(0, self.prior_lut.numel() - 1)]
        return self.prior_topk[row], self.prior_freq[row].float()

    def forward(self, drafter_hidden: torch.Tensor, ctx_prob_ids: torch.Tensor,
                ctx_probs: torch.Tensor, draft_token_ids: torch.Tensor,
                bonus_token_id: torch.Tensor | None = None, hist_prob_ids=None, hist_probs=None,
                hist_token_emb=None, hist_role=None, hist_offset=None, hist_valid=None) -> torch.Tensor:
        """bonus_token_id (B,) int: the chunk's bonus token, i.e. the token sampled
        at the end of the previous iteration. Needed only by prior_mode='gated'
        with the bigram source (it is draft 1's previous token).

        hist_* (only when n_hist > 0; see HistoryEncoder): the n_hist real tokens
        before the ctx token, most recent first --
          hist_prob_ids / hist_probs (B,N,40,32)  their top-32 router probs
          hist_token_emb (B,N,2048)  target-model embed_tokens(token id)
          hist_role (B,N) int   0 prompt, 1 model-sampled, 2 accepted draft
          hist_offset (B,N) int verify iterations back, 0 = previous iteration,
                                capped at 15; prompt tokens use 15
          hist_valid (B,N) bool False for padding (request shorter than N+1 tokens);
                                None = all valid"""
        b = drafter_hidden.shape[0]
        h = ((drafter_hidden.reshape(b, -1).float() - self.hid_mean) / self.hid_std).view(b, self.H, -1)
        ctx_block = self._block(ctx_prob_ids, ctx_probs)
        ctx = self.ctx_in(ctx_block)
        if self.gprior is not None:
            blend, conf = self.gprior(h, ctx, draft_token_ids, bonus_token_id)
            prior_parts = [blend, conf]
        else:
            p_ids, p_freq = self.prior(draft_token_ids)
            prior_parts = [self._block(p_ids, p_freq)]
        parts = ([h] + ([] if self.drop_draft_embed else [self.embed(draft_token_ids.long())])
                 + prior_parts)
        drafts = self.draft_in(torch.cat(parts, -1))
        slots = ([ctx[:, None]] + ([self.bonus.expand(b, 1, -1)] if self.bonus_slot == "learned" else [])
                 + [drafts])
        x = torch.cat(slots, 1) + self.pos
        pad = None
        if self.hist is not None:
            if hist_valid is None:
                hist_valid = torch.ones(hist_role.shape, dtype=torch.bool, device=hist_role.device)
            hv = self.hist(hist_prob_ids, hist_probs, hist_token_emb, hist_role, hist_offset, hist_valid)
            x = torch.cat([x[:, :1], hv, x[:, 1:]], 1)
            pad = history_padding_mask(hist_valid, 1, x.shape[1] - 1 - self.n_hist)
        # is_causal=False: skips a per-call mask==causal check that syncs with the host
        x = self.norm(self.enc(x, mask=self.mask, src_key_padding_mask=pad, is_causal=False))
        x = torch.cat([x[:, :1], x[:, 1 + self.n_hist:]], 1)      # history slots are inputs only
        x = x[:, 1:] if self.bonus_slot == "learned" else x   # 'ctx': the ctx slot IS an output
        x = x.reshape(b * self.T, -1)
        out = self.head(x).view(b, self.T, NUM_LAYERS, NUM_EXPERTS)
        if self.dec is not None:
            out = out + self.dec(x, ctx_block, self.T)
        return out

    @torch.no_grad()
    def predict_topk(self, drafter_hidden, ctx_prob_ids, ctx_probs, draft_token_ids, k: int = 8,
                     bonus_token_id=None, **hist):
        """(B, 1+H, 40, k) expert ids per token and layer, highest score first."""
        return self.forward(drafter_hidden, ctx_prob_ids, ctx_probs, draft_token_ids,
                            bonus_token_id, **hist).topk(k, -1).indices


def save_predictor(model: JointTokenExpertPredictor, init_kwargs: dict, path: str,
                   extra: dict | None = None) -> None:
    torch.save({"format": FORMAT, "init_kwargs": init_kwargs,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "extra": extra or {}}, path)


def load_predictor(path: str, map_location: str | torch.device = "cpu") -> JointTokenExpertPredictor:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if ckpt.get("format") != FORMAT:
        raise ValueError(f"unexpected checkpoint format: {ckpt.get('format')}")
    model = JointTokenExpertPredictor(**ckpt["init_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()

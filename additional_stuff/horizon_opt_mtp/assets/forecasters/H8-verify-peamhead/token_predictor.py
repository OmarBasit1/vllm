"""Self-contained inference module for the JOINT MTP expert-routing predictor,
plus the MoE-Infinity pEAM head (agents/paper_mlsys/moe-infinty PLAN Phase 6):
`forward_peam` also returns a 40 x 256 predicted EAM (softmax per layer) from
the frozen trunk's outputs for slots 0..n_slots-1. `load_predictor` attaches
the head when `peam_head.pt` sits next to `model.pt`.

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

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

FORMAT = "mtp_joint_expert_predictor_v2"
PEAM_FORMAT = "moe_infinity_peam_head_v1"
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


def build_decoder(kind: str, d: int, hidden: int, n_groups: int):
    """'none' -> None (the baseline: the linear head alone)."""
    if kind == "none":
        return None
    if kind == "grouped":
        return GroupedDecoder(d, hidden, n_groups)
    if kind == "layercond":
        return LayerCondDecoder(d, hidden)
    raise ValueError(f"unknown decoder {kind!r}")


class PEAMHead(nn.Module):
    """Trunk outputs of slots 0..n_slots-1 (B, n_slots, d) -> (B, 40, 256)
    logits; softmax over experts per layer = the predicted EAM."""

    def __init__(self, d_model: int = 1024, n_slots: int = 3, hidden: int = 2048,
                 dropout: float = 0.0):
        super().__init__()
        self.n_slots = n_slots
        self.norm = nn.LayerNorm(n_slots * d_model)
        self.fc1 = nn.Linear(n_slots * d_model, hidden)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, NUM_LAYERS * NUM_EXPERTS)

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        z = self.norm(slots[:, : self.n_slots].reshape(slots.shape[0], -1))
        return self.fc2(self.drop(F.gelu(self.fc1(z)))).view(-1, NUM_LAYERS, NUM_EXPERTS)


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
                 decoder: str = "none", dec_hidden: int = 256, dec_groups: int = 8):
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
        self.draft_in = nn.Linear(drafter_dim + (0 if drop_draft_embed else EMBED_DIM)
                                  + NUM_LAYERS * NUM_EXPERTS, d_model)
        if bonus_slot == "learned":
            self.bonus = nn.Parameter(torch.zeros(d_model))
        else:
            self.register_parameter("bonus", None)
        self.pos = nn.Parameter(torch.zeros(n_ctx + (bonus_slot == "learned") + horizon, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = _DenseHead(d_model)
        # optional layer-specific nonlinear decoder, residual on `head`; the defaults
        # build none, so every checkpoint saved before it existed loads unchanged
        self.dec = build_decoder(decoder, d_model, dec_hidden, dec_groups)
        self.register_buffer("mask", self.build_mask((1 if bonus_slot == "learned" else 0) + horizon,
                                                     mask, n_ctx))
        # bundled token->routing prior (the model was trained with it as an input)
        self.register_buffer("prior_lut", torch.zeros(lut_size, dtype=torch.int64))
        self.register_buffer("prior_topk", torch.zeros(n_prior_rows, NUM_LAYERS, 8, dtype=torch.uint8))
        self.register_buffer("prior_freq", torch.zeros(n_prior_rows, NUM_LAYERS, 8, dtype=torch.float16))
        self.peam_head: PEAMHead | None = None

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

    def trunk(self, drafter_hidden: torch.Tensor, ctx_prob_ids: torch.Tensor,
              ctx_probs: torch.Tensor, draft_token_ids: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encoder outputs per output slot (B, 1+H, d) and the context block."""
        b = drafter_hidden.shape[0]
        h = ((drafter_hidden.reshape(b, -1).float() - self.hid_mean) / self.hid_std).view(b, self.H, -1)
        ctx_block = self._block(ctx_prob_ids, ctx_probs)
        ctx = self.ctx_in(ctx_block)
        p_ids, p_freq = self.prior(draft_token_ids)
        parts = ([h] + ([] if self.drop_draft_embed else [self.embed(draft_token_ids.long())])
                 + [self._block(p_ids, p_freq)])
        drafts = self.draft_in(torch.cat(parts, -1))
        slots = ([ctx[:, None]] + ([self.bonus.expand(b, 1, -1)] if self.bonus_slot == "learned" else [])
                 + [drafts])
        x = torch.cat(slots, 1) + self.pos
        # is_causal=False: skips a per-call mask==causal check that syncs with the host
        x = self.norm(self.enc(x, mask=self.mask, is_causal=False))
        x = x[:, 1:] if self.bonus_slot == "learned" else x   # 'ctx': the ctx slot IS an output
        return x, ctx_block

    def _token_logits(self, x: torch.Tensor, ctx_block: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = x.reshape(b * self.T, -1)
        out = self.head(x).view(b, self.T, NUM_LAYERS, NUM_EXPERTS)
        if self.dec is not None:
            out = out + self.dec(x, ctx_block, self.T)
        return out

    def forward(self, drafter_hidden: torch.Tensor, ctx_prob_ids: torch.Tensor,
                ctx_probs: torch.Tensor, draft_token_ids: torch.Tensor) -> torch.Tensor:
        return self._token_logits(*self.trunk(drafter_hidden, ctx_prob_ids, ctx_probs,
                                              draft_token_ids))

    def forward_peam(self, drafter_hidden: torch.Tensor, ctx_prob_ids: torch.Tensor,
                     ctx_probs: torch.Tensor, draft_token_ids: torch.Tensor
                     ) -> tuple[torch.Tensor, torch.Tensor]:
        """(per-token logits (B, 1+H, 40, 256), pEAM (B, 40, 256) float32,
        each layer summing to 1)."""
        x, ctx_block = self.trunk(drafter_hidden, ctx_prob_ids, ctx_probs, draft_token_ids)
        assert self.peam_head is not None, "no peam_head.pt next to model.pt"
        peam = torch.softmax(self.peam_head(x).float(), dim=-1)
        return self._token_logits(x, ctx_block), peam

    @torch.no_grad()
    def predict_topk(self, drafter_hidden, ctx_prob_ids, ctx_probs, draft_token_ids, k: int = 8):
        """(B, 1+H, 40, k) expert ids per token and layer, highest score first."""
        return self.forward(drafter_hidden, ctx_prob_ids, ctx_probs, draft_token_ids).topk(k, -1).indices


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
    head_path = Path(path).with_name("peam_head.pt")
    if head_path.exists():
        model.peam_head = load_peam_head(str(head_path), map_location)
    return model.eval()


def save_peam_head(head: PEAMHead, init_kwargs: dict, path: str, extra: dict | None = None) -> None:
    torch.save({"format": PEAM_FORMAT, "init_kwargs": init_kwargs,
                "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                "extra": extra or {}}, path)


def load_peam_head(path: str, map_location: str | torch.device = "cpu") -> PEAMHead:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if ckpt.get("format") != PEAM_FORMAT:
        raise ValueError(f"unexpected pEAM head format: {ckpt.get('format')}")
    head = PEAMHead(**ckpt["init_kwargs"])
    head.load_state_dict(ckpt["state_dict"])
    return head.eval()

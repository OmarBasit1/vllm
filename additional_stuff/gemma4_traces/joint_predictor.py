"""Self-contained joint MTP expert-routing predictor, shape-parameterized
(Gemma-4 port of Stage 9 `joint_infer.py`). Depends only on torch; a copy is
placed next to each saved model as `token_predictor.py`.

    from token_predictor import load_predictor
    model = load_predictor("model.pt")
    logits = model(drafter_hidden, ctx_prob_ids, ctx_probs, draft_token_ids[, target_hidden])

One transformer over [ctx, d_1..d_H] (bonus_slot='ctx': the encoded ctx slot
is the bonus prediction) or [ctx, bonus, d_1..d_H] (bonus_slot='learned') emits
per-token, per-layer expert logits for the whole 1+H chunk in one call.

Kept from the Qwen deployed configuration: top-32 routing context, static
token->routing prior bundled as buffers, optional draft-token embedding,
grouped nonlinear decoder residual on a dense head. Dropped (screened negative
or never deployed on Qwen): gated prior, history slots, layer-conditioned
decoder, n_ctx > 1.

Gemma additions:
  num_layers / num_experts  constructor arguments (Gemma 30 x 128, Qwen 40 x 256)
  target_dim > 0            `target_hidden` (B, target_dim): the target model's
                            final hidden state at the last accepted token (what the
                            drafter chain starts from), z-scored and ADDED to the
                            ctx slot -- the slot that already describes that token.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FORMAT = "mtp_joint_expert_predictor_v3"
EMBED_DIM = 64


class GroupedDecoder(nn.Module):
    """Linear -> GELU -> Linear per group of contiguous target layers, residual
    on the dense head with a zero-initialised readout (Qwen Decision 7T)."""

    def __init__(self, d: int, num_layers: int, num_experts: int, hidden: int = 256, n_groups: int = 6):
        super().__init__()
        if num_layers % n_groups:
            raise ValueError(f"n_groups={n_groups} must divide {num_layers} target layers")
        self.L, self.E, self.G, self.lg = num_layers, num_experts, n_groups, num_layers // n_groups
        bound = d ** -0.5
        self.w1 = nn.Parameter(torch.empty(n_groups, d, hidden).uniform_(-bound, bound))
        self.b1 = nn.Parameter(torch.empty(n_groups, hidden).uniform_(-bound, bound))
        self.w2 = nn.Parameter(torch.zeros(n_groups, hidden, self.lg * num_experts))
        self.b2 = nn.Parameter(torch.zeros(n_groups, self.lg * num_experts))

    def forward(self, x: torch.Tensor, T: int) -> torch.Tensor:
        """x (b*T, d) -> (b, T, L, E)."""
        z = F.gelu(torch.einsum("nd,gdh->ngh", x, self.w1) + self.b1)
        out = torch.einsum("ngh,ghk->ngk", z, self.w2) + self.b2
        return out.reshape(x.shape[0] // T, T, self.L, self.E)


class JointTokenExpertPredictor(nn.Module):
    """forward(drafter_hidden, ctx_prob_ids, ctx_probs, draft_token_ids, target_hidden=None)
        -> logits (B, 1+H, L, E), axis 1 = [bonus, draft_1 .. draft_H]

      drafter_hidden  (B, H, drafter_dim) float. Gemma: row i = the drafter's
          output_hidden (1024) of draft step i at the carried row (step 0: row
          num_accepted, or the last prompt row after a prefill; steps >= 1: row 0)
          -- the state whose logits picked draft i+1. Raw; z-scored inside.
      ctx_prob_ids    (B, L, 32) int: expert ids of the target's top-32 router
          probabilities for the LAST ACCEPTED real token (ranks 0..7 = its top-8).
      ctx_probs       (B, L, 32) float: the matching probabilities.
      draft_token_ids (B, H) int: the drafts about to be verified.
      target_hidden   (B, target_dim) float, only when target_dim > 0: the
          target's final hidden state at the last accepted token. Raw.
    """

    def __init__(self, horizon: int = 8, d_model: int = 1024, n_layers: int = 4, n_heads: int = 8,
                 dropout: float = 0.0, drafter_dim: int = 1024, num_layers: int = 30,
                 num_experts: int = 128, vocab_size: int = 2, mask: str = "all",
                 n_prior_rows: int = 2, lut_size: int = 2, bonus_slot: str = "ctx",
                 drop_draft_embed: bool = True, decoder: str = "grouped", dec_hidden: int = 256,
                 dec_groups: int = 6, target_dim: int = 0):
        super().__init__()
        if bonus_slot not in ("learned", "ctx"):
            raise ValueError(bonus_slot)
        if bonus_slot == "ctx" and mask != "all":
            raise ValueError("bonus_slot='ctx' needs mask='all' so the bonus output can read the drafts")
        if decoder not in ("none", "grouped"):
            raise ValueError(decoder)
        self.H, self.T, self.L, self.E = horizon, 1 + horizon, num_layers, num_experts
        self.bonus_slot, self.drop_draft_embed, self.target_dim = bonus_slot, drop_draft_embed, target_dim
        self.register_buffer("hid_mean", torch.zeros(horizon * drafter_dim))
        self.register_buffer("hid_std", torch.ones(horizon * drafter_dim))
        if not drop_draft_embed:
            self.embed = nn.Embedding(vocab_size, EMBED_DIM)
        LE = num_layers * num_experts
        self.ctx_in = nn.Linear(LE, d_model)
        self.draft_in = nn.Linear(drafter_dim + (0 if drop_draft_embed else EMBED_DIM) + LE, d_model)
        if bonus_slot == "learned":
            self.bonus = nn.Parameter(torch.zeros(d_model))
        else:
            self.register_parameter("bonus", None)
        self.pos = nn.Parameter(torch.randn(1 + (bonus_slot == "learned") + horizon, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, LE)
        self.dec = (GroupedDecoder(d_model, num_layers, num_experts, dec_hidden, dec_groups)
                    if decoder == "grouped" else None)
        # built last so target_dim=0 draws the same init stream as without it
        if target_dim:
            self.register_buffer("tgt_mean", torch.zeros(target_dim))
            self.register_buffer("tgt_std", torch.ones(target_dim))
            self.tgt_in = nn.Linear(target_dim, d_model)
        self.register_buffer("mask", self.build_mask((bonus_slot == "learned") + horizon, mask))
        self.register_buffer("prior_lut", torch.zeros(lut_size, dtype=torch.int64))
        self.register_buffer("prior_topk", torch.zeros(n_prior_rows, num_layers, 8, dtype=torch.uint8))
        self.register_buffer("prior_freq", torch.zeros(n_prior_rows, num_layers, 8, dtype=torch.float16))

    @staticmethod
    def build_mask(t: int, mode: str) -> torch.Tensor:
        """(1+t, 1+t) bool, True = blocked. 'all': nothing blocked; 'full': the
        ctx slot sees only itself, token slots see everything."""
        if mode not in ("all", "full"):
            raise ValueError(mode)
        m = torch.zeros(1 + t, 1 + t, dtype=torch.bool)
        if mode == "full":
            m[:1, 1:] = True
        return m

    def _block(self, ids: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
        """(..., L, k) ids + values -> (..., L*E) scattered multi-hot."""
        m = torch.zeros(*ids.shape[:-2], self.L, self.E, device=ids.device)
        return m.scatter_(-1, ids.long(), vals.float()).flatten(-2)

    def prior(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B,H) ids -> (B,H,L,8) expert ids and frequencies; uncovered ids map
        to the last row (corpus marginal)."""
        row = self.prior_lut[token_ids.long().clamp(0, self.prior_lut.numel() - 1)]
        return self.prior_topk[row], self.prior_freq[row].float()

    def forward(self, drafter_hidden: torch.Tensor, ctx_prob_ids: torch.Tensor, ctx_probs: torch.Tensor,
                draft_token_ids: torch.Tensor, target_hidden: torch.Tensor | None = None) -> torch.Tensor:
        b = drafter_hidden.shape[0]
        h = ((drafter_hidden.reshape(b, -1).float() - self.hid_mean) / self.hid_std).view(b, self.H, -1)
        ctx = self.ctx_in(self._block(ctx_prob_ids, ctx_probs))
        if self.target_dim:
            ctx = ctx + self.tgt_in((target_hidden.float() - self.tgt_mean) / self.tgt_std)
        p_ids, p_freq = self.prior(draft_token_ids)
        parts = [h] + ([] if self.drop_draft_embed else [self.embed(draft_token_ids.long())])
        drafts = self.draft_in(torch.cat(parts + [self._block(p_ids, p_freq)], -1))
        slots = [ctx[:, None]] + ([self.bonus.expand(b, 1, -1)] if self.bonus_slot == "learned" else [])
        x = torch.cat(slots + [drafts], 1) + self.pos
        # is_causal=False: skips a per-call mask==causal check that syncs with the host
        x = self.norm(self.enc(x, mask=self.mask, is_causal=False))
        x = x[:, 1:] if self.bonus_slot == "learned" else x
        x = x.reshape(b * self.T, -1)
        out = self.head(x).view(b, self.T, self.L, self.E)
        if self.dec is not None:
            out = out + self.dec(x, self.T)
        return out

    @torch.no_grad()
    def predict_topk(self, *args, k: int = 8, **kw):
        """(B, 1+H, L, k) expert ids per token and layer, highest score first."""
        return self.forward(*args, **kw).topk(k, -1).indices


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

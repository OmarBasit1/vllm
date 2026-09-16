"""Self-contained inference module for the per-H, per-token expert-routing
predictors (PLAN.md Decision 7j). Depends only on torch. A copy of this file
is placed next to each saved model so it can be loaded outside this repo.

    from token_predictor import load_predictor
    model = load_predictor("H2_.../model.pt")
    logits = model(drafter_hidden, current_topk)      # (B, 1+H, 40, 256)
    ids = model.predict_topk(drafter_hidden, current_topk, k=8)   # (B, 1+H, 40, 8)
"""
from __future__ import annotations

import torch
import torch.nn as nn

FORMAT = "mtp_token_expert_predictor_v1"


class TokenExpertPredictor(nn.Module):
    """For the NEXT spec-decode iteration (a K=H chunk), predicts each token's
    own expert routing separately: token 0 = bonus token (ROLE_DECODE),
    token i = draft_i, i = 1..H.

    forward(drafter_hidden, current_topk) -> logits (B, 1+H, num_layers, num_experts)
      drafter_hidden: (B, n_hidden_steps, drafter_dim) float -- row i is the MTP
          drafter hidden state that produced draft_{i+1} in the previous
          iteration (drafter step i's output at the last ACCEPTED position,
          i.e. the state passed to step i+1 as its input_hidden)
      current_topk:   (B, num_layers, topk) int -- target model's top-k expert
          ids for the previous iteration's ROLE_DECODE (bonus) token, per layer
    drafter_hidden normalization and current_topk multi-hot encoding happen
    inside the model.
    """

    def __init__(self, horizon: int, n_hidden_steps: int, hidden: int, depth: int,
                 dropout: float = 0.0, drafter_dim: int = 2048, num_layers: int = 40,
                 num_experts: int = 256, topk: int = 8):
        super().__init__()
        self.horizon = horizon
        self.n_tokens = 1 + horizon
        self.n_hidden_steps = n_hidden_steps
        self.drafter_dim = drafter_dim
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.topk = topk
        self.register_buffer("hid_mean", torch.zeros(n_hidden_steps * drafter_dim))
        self.register_buffer("hid_std", torch.ones(n_hidden_steps * drafter_dim))
        d = n_hidden_steps * drafter_dim + num_layers * num_experts
        layers: list[nn.Module] = []
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, self.n_tokens * num_layers * num_experts))
        self.net = nn.Sequential(*layers)

    def forward(self, drafter_hidden: torch.Tensor, current_topk: torch.Tensor) -> torch.Tensor:
        b = drafter_hidden.shape[0]
        h = (drafter_hidden.reshape(b, -1).float() - self.hid_mean) / self.hid_std
        mh = torch.zeros(b, self.num_layers, self.num_experts, device=h.device, dtype=h.dtype)
        mh.scatter_(2, current_topk.long(), 1.0)
        out = self.net(torch.cat([h, mh.reshape(b, -1)], dim=1))
        return out.view(b, self.n_tokens, self.num_layers, self.num_experts)

    @torch.no_grad()
    def predict_topk(self, drafter_hidden: torch.Tensor, current_topk: torch.Tensor, k: int = 8) -> torch.Tensor:
        """(B, 1+H, num_layers, k) expert ids per token, highest score first."""
        return self.forward(drafter_hidden, current_topk).topk(k, dim=-1).indices


def save_predictor(model: TokenExpertPredictor, init_kwargs: dict, path: str, extra: dict | None = None) -> None:
    torch.save({"format": FORMAT, "init_kwargs": init_kwargs,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "extra": extra or {}}, path)


def load_predictor(path: str, map_location: str | torch.device = "cpu") -> TokenExpertPredictor:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if ckpt.get("format") != FORMAT:
        raise ValueError(f"unexpected checkpoint format: {ckpt.get('format')}")
    model = TokenExpertPredictor(**ckpt["init_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()

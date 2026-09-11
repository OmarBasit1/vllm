"""Stage 6 model helpers: re-exports stage4.models' catalog primitives
(MultiLayerHead, hit_rate, multihot_from_topk, topk_from_scores, train_model,
predict_topk are unchanged and reused directly) plus two new model shapes
needed for the draft-token-id feature (an embedding lookup, which
MultiLayerHead's plain-float-vector interface can't express) and a
matching mini training/prediction loop for it.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from stage4.models import (  # noqa: F401  (re-exported for convenience)
    NUM_EXPERTS,
    NUM_LAYERS,
    TOPK,
    MultiLayerHead,
    hit_rate,
    multihot_from_topk,
    topk_from_scores,
    train_model,
    predict_topk,
)

# Qwen3.5's declared special-token ids go up to ~248046; pad generously so any
# real token id in the trace is a valid embedding index without querying the
# tokenizer at feature-build time.
VOCAB_SIZE = 260_000


class EmbedHead(nn.Module):
    """Token-id embedding -> MultiLayerHead. For draft_token_id alone."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden: int | None,
                 num_layers: int = NUM_LAYERS, num_experts: int = NUM_EXPERTS):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.head = MultiLayerHead(embed_dim, hidden, num_layers, num_experts)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(token_ids))


class CombinedHead(nn.Module):
    """Continuous feature vector concatenated with a token-id embedding ->
    MultiLayerHead. For the "everything, including draft token id" model."""

    def __init__(self, cont_dim: int, vocab_size: int, embed_dim: int, hidden: int | None,
                 num_layers: int = NUM_LAYERS, num_experts: int = NUM_EXPERTS):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.head = MultiLayerHead(cont_dim + embed_dim, hidden, num_layers, num_experts)

    def forward(self, cont: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        e = self.embed(token_ids)
        return self.head(torch.cat([cont, e], dim=-1))


def train_embed_model(
    model: nn.Module,
    ids_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 4,
    lr: float = 1e-3,
    batch_size: int = 512,
    device: str = "cpu",
    cont_train: np.ndarray | None = None,
) -> nn.Module:
    """Trains EmbedHead (cont_train=None) or CombinedHead (cont_train given)."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    ids_t = torch.from_numpy(ids_train).long()
    yt = torch.from_numpy(y_train).float()
    cont_t = None if cont_train is None else torch.from_numpy(cont_train).float()
    n = ids_t.shape[0]
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            ib, yb = ids_t[idx].to(device), yt[idx].to(device)
            opt.zero_grad()
            if cont_t is None:
                logits = model(ib)
            else:
                cb = cont_t[idx].to(device)
                logits = model(cb, ib)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * ib.shape[0]
        print(f"  epoch {epoch + 1}/{epochs} train_loss={total_loss / n:.4f}", flush=True)
    return model


def predict_embed_topk(
    model: nn.Module,
    ids: np.ndarray,
    k: int = TOPK,
    device: str = "cpu",
    batch_size: int = 1024,
    cont: np.ndarray | None = None,
) -> np.ndarray:
    model.eval()
    ids_t = torch.from_numpy(ids).long()
    cont_t = None if cont is None else torch.from_numpy(cont).float()
    outs = []
    with torch.no_grad():
        for start in range(0, ids_t.shape[0], batch_size):
            ib = ids_t[start : start + batch_size].to(device)
            if cont_t is None:
                logits = model(ib).cpu().numpy()
            else:
                cb = cont_t[start : start + batch_size].to(device)
                logits = model(cb, ib).cpu().numpy()
            outs.append(topk_from_scores(logits, k))
    return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# Stage 6 tuning support: configurable-depth/dropout head + a real
# validation-driven training loop (early stopping, best-epoch checkpointing).
# stage4/models.py's train_model() ignores x_val/y_val entirely -- see
# PLAN.md Decision 6b, this is what fixes that.
# ---------------------------------------------------------------------------
import copy


class TunableHead(nn.Module):
    """depth=0 -> plain linear probe (matches MultiLayerHead(hidden=None)).
    depth>=1 -> `depth` (Linear -> ReLU -> Dropout) blocks then a linear
    output head, width `hidden` throughout.
    """

    def __init__(self, in_dim: int, hidden: int | None, depth: int, dropout: float,
                 num_layers: int = NUM_LAYERS, num_experts: int = NUM_EXPERTS):
        super().__init__()
        self.num_layers = num_layers
        self.num_experts = num_experts
        if depth <= 0 or hidden is None:
            self.net = nn.Linear(in_dim, num_layers * num_experts)
        else:
            layers: list[nn.Module] = []
            d = in_dim
            for _ in range(depth):
                layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
                d = hidden
            layers.append(nn.Linear(d, num_layers * num_experts))
            self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1, self.num_layers, self.num_experts)


def _batched_hit_rate(model: nn.Module, X: np.ndarray, true_topk: np.ndarray,
                       device: str, batch_size: int = 4096) -> float:
    model.eval()
    xt = torch.from_numpy(X).float()
    preds = []
    with torch.no_grad():
        for start in range(0, xt.shape[0], batch_size):
            xb = xt[start:start + batch_size].to(device)
            logits = model(xb).cpu().numpy()
            preds.append(topk_from_scores(logits, TOPK))
    pred = np.concatenate(preds, axis=0)
    return float(hit_rate(pred, true_topk).mean())


def train_with_early_stopping(
    in_dim: int,
    hidden: int | None,
    depth: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    batch_size: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    true_topk_val: np.ndarray,
    max_epochs: int = 40,
    patience: int = 5,
    device: str = "cuda",
    seed: int = 0,
    verbose: bool = True,
) -> tuple[nn.Module, dict]:
    """Real validation-driven training: tracks val hit-rate every epoch,
    keeps the best-val-hit-rate state dict, stops early after `patience`
    epochs with no improvement. Returns (best_model, history).
    """
    torch.manual_seed(seed)
    model = TunableHead(in_dim, hidden, depth, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    xt = torch.from_numpy(x_train).float()
    yt = torch.from_numpy(y_train).float()
    n = xt.shape[0]

    best_val_hit = -1.0
    best_state = None
    best_epoch = -1
    epochs_since_improve = 0
    history = {"train_loss": [], "val_hit_rate": []}

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.shape[0]
        train_loss = total_loss / n
        val_hit = _batched_hit_rate(model, x_val, true_topk_val, device)
        history["train_loss"].append(train_loss)
        history["val_hit_rate"].append(val_hit)
        if verbose:
            print(f"    epoch {epoch+1}/{max_epochs} train_loss={train_loss:.4f} val_hit={val_hit:.4f}", flush=True)

        if val_hit > best_val_hit:
            best_val_hit = val_hit
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= patience:
                if verbose:
                    print(f"    early stop at epoch {epoch+1} (best epoch {best_epoch+1}, val_hit={best_val_hit:.4f})", flush=True)
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_hit_rate"] = best_val_hit
    history["n_epochs_run"] = len(history["train_loss"])
    return model, history

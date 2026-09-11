"""Model catalog + metrics for the Stage 4 expert-prediction ablation.

All models predict, for a given sample, a (40, 256) multi-hot "would this
expert be in the top-8" score per layer; we then take the per-layer top-k
(k=8 to match true_topk's width, or top-m for recall@m) as the prediction.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

NUM_LAYERS = 40
NUM_EXPERTS = 256
TOPK = 8


def multihot_from_topk(topk_ids: np.ndarray, num_experts: int = NUM_EXPERTS) -> np.ndarray:
    """topk_ids: (N, num_layers, k) int -> (N, num_layers, num_experts) float32 multi-hot."""
    n, layers, k = topk_ids.shape
    out = np.zeros((n, layers, num_experts), dtype=np.float32)
    layer_idx = np.arange(layers)[None, :, None]
    sample_idx = np.arange(n)[:, None, None]
    out[sample_idx, layer_idx, topk_ids] = 1.0
    return out


def topk_from_scores(scores: np.ndarray, k: int) -> np.ndarray:
    """scores: (N, layers, num_experts) -> (N, layers, k) top-k expert ids."""
    return np.argsort(-scores, axis=-1)[..., :k]


def hit_rate(pred_topk: np.ndarray, true_topk: np.ndarray) -> np.ndarray:
    """Per-sample, per-layer top-k set overlap fraction.

    pred_topk: (N, layers, m); true_topk: (N, layers, k). Returns (N, layers)
    array of |pred ∩ true| / k. Vectorized (chunked over samples to bound
    peak memory: (chunk, layers, k, m) booleans).
    """
    n, layers, k = true_topk.shape
    m = pred_topk.shape[-1]
    rates = np.empty((n, layers), dtype=np.float32)
    chunk = max(1, min(n, (1 << 22) // max(1, layers * k * m)))
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        true_c = true_topk[start:end]  # (c, layers, k)
        pred_c = pred_topk[start:end]  # (c, layers, m)
        in_pred = (true_c[..., :, None] == pred_c[..., None, :]).any(axis=-1)  # (c, layers, k)
        rates[start:end] = in_pred.sum(axis=-1) / k
    return rates


class MultiLayerHead(nn.Module):
    """Shared trunk (optional) -> (layers * num_experts) logits, reshaped."""

    def __init__(self, in_dim: int, hidden: int | None, num_layers: int = NUM_LAYERS, num_experts: int = NUM_EXPERTS):
        super().__init__()
        self.num_layers = num_layers
        self.num_experts = num_experts
        if hidden is None:
            self.net = nn.Linear(in_dim, num_layers * num_experts)
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, num_layers * num_experts),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.view(-1, self.num_layers, self.num_experts)


def train_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 8,
    lr: float = 1e-3,
    batch_size: int = 512,
    device: str = "cpu",
) -> nn.Module:
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(x_train).float()
    yt = torch.from_numpy(y_train).float()
    n = xt.shape[0]
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.shape[0]
        avg_loss = total_loss / n
        print(f"  epoch {epoch + 1}/{epochs} train_loss={avg_loss:.4f}", flush=True)
    return model


def predict_topk(model: nn.Module, x: np.ndarray, k: int = TOPK, device: str = "cpu", batch_size: int = 1024) -> np.ndarray:
    model.eval()
    xt = torch.from_numpy(x).float()
    outs = []
    with torch.no_grad():
        for start in range(0, xt.shape[0], batch_size):
            xb = xt[start : start + batch_size].to(device)
            logits = model(xb).cpu().numpy()
            outs.append(topk_from_scores(logits, k))
    return np.concatenate(outs, axis=0)

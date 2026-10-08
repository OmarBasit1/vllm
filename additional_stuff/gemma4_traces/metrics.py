"""AP / coverage metrics, copied verbatim from Qwen Stage 9 `training_utils.py`
(shape-agnostic: layers and experts come from the tensors), so Gemma and Qwen
numbers mean the same thing."""

from __future__ import annotations

import numpy as np
import torch

TOKEN_M = (8, 16, 24, 32)


def ap_per_layer(scores: torch.Tensor, labels: torch.Tensor, device: str) -> np.ndarray:
    """Micro-average precision per layer, including tie handling."""
    out = np.empty(scores.shape[1])
    for layer in range(scores.shape[1]):
        score = scores[:, layer, :].reshape(-1).to(device, torch.float32)
        label = labels[:, layer, :].reshape(-1).to(device)
        order = torch.argsort(score, descending=True)
        score, label = score[order], label[order].long()
        true_pos = torch.cumsum(label, 0)
        distinct = torch.ones_like(score, dtype=torch.bool)
        distinct[:-1] = score[1:] != score[:-1]
        pos_idx = torch.nonzero(distinct).squeeze(1)
        true_pos_distinct = true_pos[pos_idx].double()
        precision = true_pos_distinct / (pos_idx + 1).double()
        recall = true_pos_distinct / true_pos[-1].double()
        recall_prev = torch.cat([recall.new_zeros(1), recall[:-1]])
        out[layer] = float(((recall - recall_prev) * precision).sum())
    return out


def coverage(scores: torch.Tensor, labels: torch.Tensor, device: str,
             chunk: int = 8192) -> dict:
    """Mean true-expert coverage at the deployment candidate set sizes."""
    sums = {m: 0.0 for m in TOKEN_M}
    n = scores.shape[0]
    for start in range(0, n, chunk):
        score = scores[start:start + chunk].to(device, torch.float32)
        label = labels[start:start + chunk].to(device)
        cardinality = label.sum(-1).clamp(min=1).float()
        top = score.topk(max(TOKEN_M), dim=-1).indices
        hits = label.gather(-1, top).float().cumsum(-1)
        for m in TOKEN_M:
            sums[m] += float((hits[..., m - 1] / cardinality).mean(-1).sum())
    return {f"coverage_at_{m}_mean": sums[m] / n for m in TOKEN_M}

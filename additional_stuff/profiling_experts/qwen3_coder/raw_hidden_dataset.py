"""PyTorch Dataset for the raw-hidden-state (k=1) expert-predictor variant.

Mirrors expert_predictor/expert_predictor_dataset.py's ExpertProbDataset, but
for raw_hidden_dataset_builder.py's plain (features, targets) NPZ layout —
no offset axis (this variant is fixed to offset m=1, the locked k=1 lookahead).

Each sample is (x, y):
  x : (hidden_size,)   float32  — raw layer (i-1) gate-input hidden state
  y : (num_experts,)   float32  — actual softmax probs at layer i
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = ("train", "val", "test")


class RawHiddenDataset(Dataset):
    """Load features/targets for a single (layer, split) cell."""

    def __init__(
        self,
        layer_idx: int,
        split: str,
        data_dir: str | Path,
        missing_ok: bool = False,
    ) -> None:
        data_dir = Path(data_dir)
        assert split in SPLITS, f"split must be one of {SPLITS}"

        npz_path = data_dir / f"layer_{layer_idx:02d}_{split}.npz"
        if not npz_path.exists():
            if missing_ok:
                self.x = torch.empty(0, 0)
                self.y = torch.empty(0, 0)
                self.input_dim = 0
                self.num_experts = 0
                self.layer_idx = layer_idx
                self.split = split
                self.n_samples = 0
                return
            raise FileNotFoundError(npz_path)

        data = np.load(npz_path)
        features = data["features"]  # (N, H)
        targets = data["targets"]  # (N, E)

        self.x = torch.from_numpy(features)
        self.y = torch.from_numpy(targets)
        self.input_dim = features.shape[1]
        self.num_experts = targets.shape[1]
        self.layer_idx = layer_idx
        self.split = split
        self.n_samples = features.shape[0]

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]

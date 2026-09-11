#!/usr/bin/env python
"""Train ONE shared MLP across all layers (1..47), with the layer index fed
in as a one-hot feature appended to the raw hidden state, and compare it
against the per-layer (47 separate models) approach already trained by
train_raw_hidden.py.

Same architecture (ExpertPredictorMLP, h1/h2/dropout), same KL-divergence
training objective and early-stopping discipline as the per-layer models,
so the comparison isolates "one shared model + layer-id feature" vs
"47 independent models" rather than differences in model family. Batch
size and LR are increased from the per-layer defaults (512 / 5e-4) because
the combined dataset is ~47x larger per epoch -- this is a standard
large-batch training adaptation, not a capacity change (input_dim grows by
47 for the one-hot, not h1/h2).

Usage:
  python train_unified.py --force-retrain
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "expert_predictor"))
from expert_predictor_model import ExpertPredictorMLP, kl_loss, topk_overlap, topk_iou  # noqa: E402

DATA_DIR_DEFAULT = "/export3/obasit/ClusterMoE/qwen3_coder/datasets/raw_hidden"
CKPT_PATH_DEFAULT = "/export3/obasit/ClusterMoE/qwen3_coder/mlp_ckpts/unified/model.pt"
LOG_PATH_DEFAULT = "/export3/obasit/ClusterMoE/qwen3_coder/mlp_ckpts/unified/train_log.json"
MAX_EPOCHS = 200
EARLY_STOP_PATIENCE = 15


def load_layer(data_dir: str, layer: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(Path(data_dir) / f"layer_{layer:02d}_{split}.npz")
    return d["features"], d["targets"]


def build_concat(data_dir: str, split: str, num_layers: int) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate all layers (1..num_layers-1) for one split, appending a
    one-hot layer-id feature. Returns (X, Y) with X: (N_total, H+num_onehot)."""
    layers = list(range(1, num_layers))
    n_onehot = len(layers)
    feat_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    for oh_idx, layer in enumerate(layers):
        feat, tgt = load_layer(data_dir, layer, split)
        n = feat.shape[0]
        onehot = np.zeros((n, n_onehot), dtype=np.float32)
        onehot[:, oh_idx] = 1.0
        feat_chunks.append(np.concatenate([feat, onehot], axis=1))
        tgt_chunks.append(tgt)
        print(f"  [{split}] loaded layer {layer:02d}: {n} rows", flush=True)
    X = np.concatenate(feat_chunks, axis=0).astype(np.float32)
    Y = np.concatenate(tgt_chunks, axis=0).astype(np.float32)
    del feat_chunks, tgt_chunks
    return X, Y


def evaluate(model, loader, device, topk: int) -> dict:
    model.eval()
    total_kl, total_overlap, total_iou, n_batches = 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_kl += kl_loss(logits, y).item()
            probs = F.softmax(logits, dim=-1)
            total_overlap += topk_overlap(probs, y, k=topk).item()
            total_iou += topk_iou(probs, y, k=topk).item()
            n_batches += 1
    return {
        "val_kl": total_kl / max(n_batches, 1),
        "val_topk_overlap": total_overlap / max(n_batches, 1),
        "val_topk_iou": total_iou / max(n_batches, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=DATA_DIR_DEFAULT)
    ap.add_argument("--ckpt-path", default=CKPT_PATH_DEFAULT)
    ap.add_argument("--log-path", default=LOG_PATH_DEFAULT)
    ap.add_argument("--num-layers", type=int, default=48, help="model's total layer count (1..num_layers-1 trained)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force-retrain", action="store_true")
    ap.add_argument("--h1", type=int, default=256)
    ap.add_argument("--h2", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3, help="raised from the per-layer 5e-4 for the larger batch size")
    ap.add_argument("--batch-size", type=int, default=4096, help="raised from the per-layer 512 given ~47x more rows/epoch")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--topk", type=int, default=8)
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt_path)
    if ckpt_path.exists() and not args.force_retrain:
        print(f"checkpoint already exists at {ckpt_path}, skipping (use --force-retrain)", flush=True)
        return
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    print(f"device={device}", flush=True)

    print("loading train...", flush=True)
    X_train, Y_train = build_concat(args.data_dir, "train", args.num_layers)
    print(f"train: X={X_train.shape} Y={Y_train.shape}", flush=True)
    print("loading val...", flush=True)
    X_val, Y_val = build_concat(args.data_dir, "val", args.num_layers)
    print(f"val: X={X_val.shape} Y={Y_val.shape}", flush=True)

    input_dim = X_train.shape[1]
    num_experts = Y_train.shape[1]

    train_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train)),
        batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True,
    )
    val_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(Y_val)),
        batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )

    model = ExpertPredictorMLP(input_dim, args.h1, args.h2, num_experts, dropout=args.dropout).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    best_val_kl = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    log: list[dict] = []
    start = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(x)
            loss = kl_loss(logits, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        scheduler.step()
        train_kl = epoch_loss / max(n_batches, 1)

        val_metrics = evaluate(model, val_dl, device, args.topk)
        log.append({"epoch": epoch, "train_loss": train_kl, **val_metrics})
        elapsed = time.time() - start
        print(
            f"epoch {epoch:3d}  train_kl={train_kl:.4f}  val_kl={val_metrics['val_kl']:.4f} "
            f"val_overlap@{args.topk}={val_metrics['val_topk_overlap']:.4f}  t={elapsed:.0f}s",
            flush=True,
        )

        if val_metrics["val_kl"] < best_val_kl:
            best_val_kl = val_metrics["val_kl"]
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= EARLY_STOP_PATIENCE:
            print(f"early stop at epoch {epoch}, best epoch={best_epoch}", flush=True)
            break

    torch.save(
        {
            "input_dim": input_dim, "h1": args.h1, "h2": args.h2,
            "num_experts": num_experts, "dropout": args.dropout,
            "num_layers_onehot": args.num_layers - 1,
            "batch_size": args.batch_size, "lr": args.lr,
            "best_epoch": best_epoch, "best_val_kl": best_val_kl,
            "state_dict": best_state,
        },
        ckpt_path,
    )
    Path(args.log_path).write_text(json.dumps(log, indent=2))
    print(f"Done. best_epoch={best_epoch} best_val_kl={best_val_kl:.4f} -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()

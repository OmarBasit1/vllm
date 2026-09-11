"""Train an ExpertPredictorMLP for the raw-hidden-state (k=1) variant.

Mirrors expert_predictor/train_expert_predictor.py's train/early-stop/checkpoint
loop (same MLP class, same KL loss), but reads directly from the raw_hidden
dataset (no offset combo — this variant is fixed to the locked k=1 lookahead)
via raw_hidden_dataset.RawHiddenDataset.

Usage:
  python train_raw_hidden.py --all-layers
  python train_raw_hidden.py --layer 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "expert_predictor"))
from expert_predictor_model import ExpertPredictorMLP, kl_loss, topk_overlap, topk_iou  # noqa: E402

from raw_hidden_dataset import RawHiddenDataset  # noqa: E402

DATA_DIR_DEFAULT = "/export3/obasit/ClusterMoE/qwen3_coder/datasets/raw_hidden"
CKPT_BASE_DEFAULT = "/export3/obasit/ClusterMoE/qwen3_coder/mlp_ckpts/raw_hidden"

MAX_EPOCHS = 200
EARLY_STOP_PATIENCE = 15


def make_loaders(
    layer: int, data_dir: str, batch_size: int, num_workers: int = 2
) -> tuple[DataLoader, DataLoader, DataLoader, int, int]:
    train_ds = RawHiddenDataset(layer, "train", data_dir)
    val_ds = RawHiddenDataset(layer, "val", data_dir, missing_ok=True)
    test_ds = RawHiddenDataset(layer, "test", data_dir, missing_ok=True)

    def _dl(ds, shuffle):
        return DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, pin_memory=True, drop_last=False,
        )

    return (
        _dl(train_ds, True), _dl(val_ds, False), _dl(test_ds, False),
        train_ds.input_dim, train_ds.num_experts,
    )


def evaluate(
    model: ExpertPredictorMLP, loader: DataLoader, device: torch.device, topk: int = 8
) -> dict:
    model.eval()
    total_kl = 0.0
    total_ov = 0.0
    total_iou = 0.0
    n_batches = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_kl += kl_loss(logits, y).item()
            probs = F.softmax(logits, dim=-1)
            total_ov += topk_overlap(probs, y, k=topk).item()
            total_iou += topk_iou(probs, y, k=topk).item()
            n_batches += 1
    if n_batches == 0:
        return {"kl": float("nan"), "overlap": float("nan"), "iou": float("nan")}
    return {
        "kl": total_kl / n_batches,
        "overlap": total_ov / n_batches,
        "iou": total_iou / n_batches,
    }


def train_model(
    layer: int,
    h1: int,
    h2: int,
    lr: float,
    batch_size: int,
    dropout: float,
    data_dir: str,
    device: torch.device,
    max_epochs: int = MAX_EPOCHS,
    patience: int = EARLY_STOP_PATIENCE,
    ckpt_path: Path | None = None,
    verbose: bool = True,
    topk: int = 8,
) -> dict[str, Any]:
    train_dl, val_dl, _, input_dim, num_experts = make_loaders(layer, data_dir, batch_size)

    model = ExpertPredictorMLP(input_dim, h1, h2, num_experts, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_val_kl = float("inf")
    best_epoch = 0
    best_state = None
    log: list[dict] = []
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = kl_loss(model(x), y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        train_kl = epoch_loss / max(len(train_dl), 1)
        if len(val_dl.dataset) > 0:
            val_metrics = evaluate(model, val_dl, device, topk=topk)
            val_kl = val_metrics["kl"]
        else:
            val_metrics = {"kl": train_kl, "overlap": float("nan"), "iou": float("nan")}
            val_kl = train_kl

        log.append({"epoch": epoch, "train_loss": train_kl, **val_metrics})

        if val_kl < best_val_kl:
            best_val_kl = val_kl
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose and epoch % 20 == 0:
            print(
                f"  epoch {epoch:3d}  train_loss={train_kl:.4f}"
                f"  val_kl={val_kl:.4f}  val_overlap={val_metrics['overlap']:.4f}",
                flush=True,
            )

        if no_improve >= patience:
            if verbose:
                print(f"  early stop at epoch {epoch}, best epoch={best_epoch}", flush=True)
            break

    if best_state is not None and ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "input_dim": input_dim,
                "h1": h1,
                "h2": h2,
                "dropout": dropout,
                "num_experts": num_experts,
                "layer": layer,
                "best_epoch": best_epoch,
                "best_val_kl": best_val_kl,
            },
            ckpt_path,
        )

    return {"best_val_kl": best_val_kl, "best_epoch": best_epoch, "log": log}


def ckpt_dir_for(layer: int, base: str) -> Path:
    return Path(base) / f"layer_{layer:02d}"


def run_one(args: argparse.Namespace, layer: int) -> None:
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    ckpt_dir = ckpt_dir_for(layer, args.ckpt_base)

    if layer < 1:
        print(f"  skip layer {layer} (raw-hidden variant needs layer >= 1)", flush=True)
        return

    print(f"\n{'='*60}\nlayer={layer}  device={device}", flush=True)

    ckpt_path = ckpt_dir / "best_model.pt"
    if ckpt_path.exists() and not args.force_retrain:
        print(f"  checkpoint already exists: {ckpt_path} — skip (use --force-retrain to override)", flush=True)
        return

    t0 = time.time()
    result = train_model(
        layer=layer,
        h1=args.h1, h2=args.h2, lr=args.lr,
        batch_size=args.batch_size, dropout=args.dropout,
        data_dir=args.data_dir,
        device=device,
        max_epochs=MAX_EPOCHS,
        patience=EARLY_STOP_PATIENCE,
        ckpt_path=ckpt_path,
        verbose=True,
        topk=args.topk,
    )
    elapsed = time.time() - t0

    train_log = {
        "layer": layer,
        "h1": args.h1, "h2": args.h2, "lr": args.lr,
        "batch_size": args.batch_size, "dropout": args.dropout,
        "best_val_kl": result["best_val_kl"],
        "best_epoch": result["best_epoch"],
        "elapsed_s": elapsed,
        "epochs": result["log"],
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "train_log.json").write_text(json.dumps(train_log, indent=2))
    print(
        f"  done  best_val_kl={result['best_val_kl']:.4f}  "
        f"epoch={result['best_epoch']}  t={elapsed:.0f}s",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", type=int, default=None, help="Target layer (required unless --all-layers)")
    ap.add_argument("--all-layers", action="store_true", help="Train all valid layers (1..num_layers-1)")
    ap.add_argument("--data-dir", default=DATA_DIR_DEFAULT)
    ap.add_argument("--ckpt-base", default=CKPT_BASE_DEFAULT)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force-retrain", action="store_true")
    ap.add_argument("--h1", type=int, default=256)
    ap.add_argument("--h2", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--topk", type=int, default=8, help="k for the overlap/IoU progress metrics")
    ap.add_argument("--num-layers", type=int, default=48, help="Model's total layer count (for --all-layers range)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.all_layers:
        for layer in range(1, args.num_layers):
            run_one(args, layer)
    elif args.layer is not None:
        run_one(args, args.layer)
    else:
        print("ERROR: specify --layer <i> or --all-layers", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Evaluate the single unified MLP (all layers, layer id as one-hot input
feature) on the test split, layer by layer -- directly comparable to
evaluate_hybrid.py's "layers_1_47_raw_hidden_mlp" summary (47 separate
per-layer models).

Usage:
  python evaluate_unified.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "expert_predictor"))
from expert_predictor_model import ExpertPredictorMLP  # noqa: E402

DATA_DIR_DEFAULT = "/export3/obasit/ClusterMoE/qwen3_coder/datasets/raw_hidden"
CKPT_PATH_DEFAULT = "/export3/obasit/ClusterMoE/qwen3_coder/mlp_ckpts/unified/model.pt"


def topk_set_mask(idx: np.ndarray, num_experts: int) -> np.ndarray:
    N, K = idx.shape
    mask = np.zeros((N, num_experts), dtype=bool)
    rows = np.repeat(np.arange(N), K)
    cols = idx.reshape(-1)
    valid = cols >= 0
    mask[rows[valid], cols[valid]] = True
    return mask


def recall_at_k(pred_mask: np.ndarray, true_mask: np.ndarray, k: int) -> float:
    inter = (pred_mask & true_mask).sum(axis=1)
    return float((inter / k).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=DATA_DIR_DEFAULT)
    ap.add_argument("--ckpt-path", default=CKPT_PATH_DEFAULT)
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--out-dir", default="/export3/obasit/ClusterMoE/qwen3_coder/eval")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
    n_onehot = ckpt["num_layers_onehot"]
    model = ExpertPredictorMLP(
        ckpt["input_dim"], ckpt["h1"], ckpt["h2"], ckpt["num_experts"], dropout=0.0
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"loaded unified model: input_dim={ckpt['input_dim']} best_epoch={ckpt['best_epoch']} "
          f"best_val_kl={ckpt['best_val_kl']:.4f}", flush=True)

    markov_store = "/export3/obasit/ClusterMoE/qwen3_coder/datasets/markov_store"
    aux_test = np.load(Path(markov_store) / "seq_test_aux.npz")
    topk_idx_all = aux_test["topk_idx"]

    rows: list[dict] = []
    layers = list(range(1, args.num_layers))
    for oh_idx, layer in enumerate(layers):
        npz_path = Path(args.data_dir) / f"layer_{layer:02d}_test.npz"
        if not npz_path.exists():
            continue
        data = np.load(npz_path)
        feat = data["features"]
        N = feat.shape[0]
        if N == 0:
            continue

        onehot = np.zeros((N, n_onehot), dtype=np.float32)
        onehot[:, oh_idx] = 1.0
        x_np = np.concatenate([feat.astype(np.float32), onehot], axis=1)

        with torch.no_grad():
            x = torch.from_numpy(x_np).to(device)
            probs = F.softmax(model(x), dim=-1).cpu().numpy()

        E = probs.shape[1]
        k = 8
        pred_top8 = np.argsort(-probs, axis=1)[:, :k]
        pred_mask = topk_set_mask(pred_top8, E)

        true_top8 = topk_idx_all[:N, layer, :].astype(np.int64)
        true_mask = topk_set_mask(true_top8, E)
        true_top1 = true_top8[:, 0]
        pred_top1 = pred_top8[:, 0]

        top1_acc = float((pred_top1 == true_top1).mean())
        recall8 = recall_at_k(pred_mask, true_mask, k)

        dummy_mask = np.zeros((N, E), dtype=bool)
        dummy_mask[:, :k] = True
        dummy_recall8 = recall_at_k(dummy_mask, true_mask, k)

        rows.append({
            "variant": "unified", "layer": layer, "n": int(N),
            "top1_acc": top1_acc, "recall8": recall8, "dummy_recall8": dummy_recall8,
        })
        print(f"layer {layer:02d}: top1_acc={top1_acc:.4f} recall8={recall8:.4f}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "unified_eval.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "layer", "n", "top1_acc", "recall8", "dummy_recall8"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {csv_path}", flush=True)

    summary = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("top1_acc", "recall8", "dummy_recall8")
    }
    (out_dir / "unified_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

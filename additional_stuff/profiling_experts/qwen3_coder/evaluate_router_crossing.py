"""Compare two layer-L expert predictors, both conditioned on layer L-1's
gate-input hidden state (1-layer lookahead, k=1):

  (A) trained MLP  (`raw_hidden` variant, the current production predictor;
      already reported by evaluate_hybrid.py) -- ExpertPredictorMLP fit by
      gradient descent (KL loss) on (layer L-1 hidden -> layer L prob dist).
  (B) router-crossing (no training) -- feed layer L-1's hidden directly
      through layer L's *own* gate/router weight matrix:
          crossed_logits = hidden_{L-1} @ W_gate[L]^T
          crossed_probs  = softmax(crossed_logits)
      i.e. "what would layer L's router have picked if it had seen layer
      L-1's input instead of its own". No learned parameters beyond the
      model's existing router.

Both are evaluated identically on the same held-out test split and the same
ground-truth top-8 routed IDs (from markov_store's topk_idx), so the two
numbers are directly comparable to each other and to hybrid_eval.csv's
raw_hidden row.

Usage:
  python evaluate_router_crossing.py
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cross_layer_gate_analysis import load_gate_weights  # noqa: E402

RAW_HIDDEN_DATA = "/export3/obasit/ClusterMoE/qwen3_coder/datasets/raw_hidden"
MARKOV_STORE = "/export3/obasit/ClusterMoE/qwen3_coder/datasets/markov_store"
RAW_HIDDEN_CKPT = "/export3/obasit/ClusterMoE/qwen3_coder/mlp_ckpts/raw_hidden"
MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"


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


def load_mlp(ckpt_path: Path, device: torch.device) -> ExpertPredictorMLP | None:
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ExpertPredictorMLP(
        ckpt["input_dim"], ckpt["h1"], ckpt["h2"], ckpt["num_experts"], dropout=0.0
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--out-dir", default="/export3/obasit/ClusterMoE/qwen3_coder/eval")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    k = args.k

    print(f"device={device}; loading gate weights for {MODEL}...", flush=True)
    W, cfg = load_gate_weights(MODEL, device)  # (L, E, H) fp32
    print(f"gate weights: {tuple(W.shape)}", flush=True)

    aux_test = np.load(Path(MARKOV_STORE) / "seq_test_aux.npz")
    topk_idx_all = aux_test["topk_idx"]  # (N, L, K)

    rows: list[dict] = []
    for layer in range(1, args.num_layers):
        npz_path = Path(RAW_HIDDEN_DATA) / f"layer_{layer:02d}_test.npz"
        ckpt_path = Path(RAW_HIDDEN_CKPT) / f"layer_{layer:02d}" / "best_model.pt"
        if not npz_path.exists():
            continue

        data = np.load(npz_path)
        feat = data["features"]  # (N, H) raw hidden at layer-1 (input to both methods)
        N = feat.shape[0]
        if N == 0:
            continue

        true_top8 = topk_idx_all[:N, layer, :].astype(np.int64)
        true_mask = topk_set_mask(true_top8, W.shape[1])
        true_top1 = true_top8[:, 0]

        x = torch.from_numpy(feat.astype(np.float32)).to(device)

        # (B) router-crossing: layer L's own gate weights applied to layer L-1's hidden.
        with torch.no_grad():
            crossed_logits = x @ W[layer].T  # (N, E)
            crossed_probs = F.softmax(crossed_logits, dim=-1).cpu().numpy()
        router_top8 = np.argsort(-crossed_probs, axis=1)[:, :k]
        router_mask = topk_set_mask(router_top8, W.shape[1])
        router_top1_acc = float((router_top8[:, 0] == true_top1).mean())
        router_recall8 = recall_at_k(router_mask, true_mask, k)

        # (A) trained MLP, for the same rows -- direct head-to-head.
        mlp = load_mlp(ckpt_path, device)
        if mlp is not None:
            with torch.no_grad():
                mlp_probs = F.softmax(mlp(x), dim=-1).cpu().numpy()
            mlp_top8 = np.argsort(-mlp_probs, axis=1)[:, :k]
            mlp_mask = topk_set_mask(mlp_top8, W.shape[1])
            mlp_top1_acc = float((mlp_top8[:, 0] == true_top1).mean())
            mlp_recall8 = recall_at_k(mlp_mask, true_mask, k)
        else:
            mlp_top1_acc = None
            mlp_recall8 = None

        rows.append({
            "layer": layer,
            "n": int(N),
            "router_top1_acc": router_top1_acc,
            "router_recall8": router_recall8,
            "mlp_top1_acc": mlp_top1_acc,
            "mlp_recall8": mlp_recall8,
        })
        print(
            f"layer {layer:02d}: router recall8={router_recall8:.4f} top1={router_top1_acc:.4f} "
            f"| mlp recall8={mlp_recall8:.4f} top1={mlp_top1_acc:.4f}",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "router_crossing_vs_mlp.csv"
    with open(csv_path, "w", newline="") as f:
        fieldnames = ["layer", "n", "router_top1_acc", "router_recall8", "mlp_top1_acc", "mlp_recall8"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {csv_path}", flush=True)

    summary = {
        "router_crossing": {
            "top1_acc": float(np.mean([r["router_top1_acc"] for r in rows])),
            "recall8": float(np.mean([r["router_recall8"] for r in rows])),
        },
        "trained_mlp": {
            "top1_acc": float(np.mean([r["mlp_top1_acc"] for r in rows if r["mlp_top1_acc"] is not None])),
            "recall8": float(np.mean([r["mlp_recall8"] for r in rows if r["mlp_recall8"] is not None])),
        },
        "num_layers_compared": len(rows),
    }
    (out_dir / "router_crossing_vs_mlp_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

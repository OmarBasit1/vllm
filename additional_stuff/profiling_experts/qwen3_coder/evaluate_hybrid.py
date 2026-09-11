"""Evaluate the hybrid predictor (Markov layer-0 marginal + MLP layers 1-47)
on the test split.

Simplified dispatch (2026-07-23): no tau/confidence gate. Layer 0 has no
predecessor, so it always uses the Markov table's per-layer marginal
(unconditional expert frequency). Every other layer (1..47) always uses the
`raw_hidden` MLP's top-8, unconditionally. `cross_gated` is no longer trained
or evaluated here (raw_hidden was confirmed the stronger AND faster variant
once run GPU-resident -- see PROGRESS.md).

For each layer, computes on the test split:
  - top-1 accuracy        : argmax(pred) == true top-1 routed expert
  - recall@8              : |top8(pred) ∩ true top-8 routed set| / 8
  - markov_recall8        : Markov table's *conditional* top-8 (diagnostic
                             comparison only -- not part of the dispatch past
                             layer 0)
  - dummy_recall8         : static experts [0..7], the current cache's
                             placeholder predictor -- the floor this should beat

Ground-truth routed expert IDs come from the markov_store's topk_idx (exact
selections), not from re-argsorting the logged probability vector.

Usage:
  python evaluate_hybrid.py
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

RAW_HIDDEN_DATA = "/export3/obasit/ClusterMoE/qwen3_coder/datasets/raw_hidden"
MARKOV_STORE = "/export3/obasit/ClusterMoE/qwen3_coder/datasets/markov_store"
RAW_HIDDEN_CKPT = "/export3/obasit/ClusterMoE/qwen3_coder/mlp_ckpts/raw_hidden"
MARKOV_TABLE = "/export3/obasit/ClusterMoE/qwen3_coder/markov_table.npz"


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


def topk_set_mask(idx: np.ndarray, num_experts: int) -> np.ndarray:
    """idx: (N, K) int -> (N, num_experts) bool one-hot-union mask."""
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


def markov_topk(
    counts_layer: np.ndarray, marginal_layer: np.ndarray, src_ids: np.ndarray, k: int
) -> np.ndarray:
    """For each row of src_ids (K_src experts observed at L-1), sum the
    counts[L] rows for those sources and take the top-k target experts.
    Falls back to the layer marginal when the summed row is all-zero
    (src combo never observed in training)."""
    N = src_ids.shape[0]
    out = np.zeros((N, k), dtype=np.int64)
    valid_src = np.clip(src_ids, 0, counts_layer.shape[0] - 1)
    summed = counts_layer[valid_src].sum(axis=1)  # (N, E)
    zero_rows = summed.sum(axis=1) == 0
    if zero_rows.any():
        summed[zero_rows] = marginal_layer
    out[:] = np.argsort(-summed, axis=1)[:, :k]
    return out


def evaluate_layer0(markov: dict, num_experts: int, k: int) -> dict:
    """Layer 0: no predecessor exists, so the predicted set is always the
    Markov marginal for layer 0 -- a single fixed top-8, applied to every
    token."""
    aux_test = np.load(Path(MARKOV_STORE) / "seq_test_aux.npz")
    topk_idx_all = aux_test["topk_idx"]  # (N, L, K)
    true_top8 = topk_idx_all[:, 0, :].astype(np.int64)
    N = true_top8.shape[0]
    true_mask = topk_set_mask(true_top8, num_experts)

    marginal_top8 = np.argsort(-markov["marginal"][0])[:k]
    pred_mask = np.tile(topk_set_mask(marginal_top8[None, :], num_experts), (N, 1))

    true_top1 = true_top8[:, 0]
    top1_acc = float((marginal_top8[0] == true_top1).mean())
    recall8 = recall_at_k(pred_mask, true_mask, k)

    dummy_mask = np.zeros((N, num_experts), dtype=bool)
    dummy_mask[:, :k] = True
    dummy_recall8 = recall_at_k(dummy_mask, true_mask, k)

    return {
        "variant": "markov_marginal",
        "layer": 0,
        "n": int(N),
        "top1_acc": top1_acc,
        "recall8": recall8,
        "markov_recall8": recall8,  # layer 0's dispatch IS the markov marginal
        "dummy_recall8": dummy_recall8,
    }


def evaluate_mlp_layers(
    data_dir: str,
    ckpt_base: str,
    num_layers: int,
    device: torch.device,
    markov: dict,
) -> list[dict]:
    rows: list[dict] = []
    aux_test = np.load(Path(MARKOV_STORE) / "seq_test_aux.npz")
    topk_idx_all = aux_test["topk_idx"]  # (N, L, K)

    for layer in range(1, num_layers):
        npz_path = Path(data_dir) / f"layer_{layer:02d}_test.npz"
        ckpt_path = Path(ckpt_base) / f"layer_{layer:02d}" / "best_model.pt"
        if not npz_path.exists() or not ckpt_path.exists():
            continue

        data = np.load(npz_path)
        feat = data["features"]
        N = feat.shape[0]
        if N == 0:
            continue

        model = load_mlp(ckpt_path, device)
        with torch.no_grad():
            x = torch.from_numpy(feat.astype(np.float32)).to(device)
            probs = F.softmax(model(x), dim=-1).cpu().numpy()  # (N, E)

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

        # Markov conditional top-8, diagnostic only (not used past layer 0).
        src_ids = topk_idx_all[:N, layer - 1, :].astype(np.int64)
        markov_top8 = markov_topk(
            markov["counts"][layer], markov["marginal"][layer], src_ids, k
        )
        markov_mask = topk_set_mask(markov_top8, E)
        markov_recall8 = recall_at_k(markov_mask, true_mask, k)

        dummy_mask = np.zeros((N, E), dtype=bool)
        dummy_mask[:, :k] = True
        dummy_recall8 = recall_at_k(dummy_mask, true_mask, k)

        rows.append({
            "variant": "raw_hidden",
            "layer": layer,
            "n": int(N),
            "top1_acc": top1_acc,
            "recall8": recall8,
            "markov_recall8": markov_recall8,
            "dummy_recall8": dummy_recall8,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--out-dir", default="/export3/obasit/ClusterMoE/qwen3_coder/eval")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    markov = np.load(MARKOV_TABLE)

    num_experts = int(markov["num_experts"])
    all_rows: list[dict] = [evaluate_layer0(markov, num_experts, k=8)]
    all_rows.extend(
        evaluate_mlp_layers(RAW_HIDDEN_DATA, RAW_HIDDEN_CKPT, args.num_layers, device, markov)
    )
    print(f"evaluated {len(all_rows)} layers (layer 0 = markov marginal, 1-47 = raw_hidden MLP)", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "hybrid_eval.csv"
    with open(csv_path, "w", newline="") as f:
        fieldnames = ["variant", "layer", "n", "top1_acc", "recall8", "markov_recall8", "dummy_recall8"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"wrote {csv_path}", flush=True)

    # Headline: mean over the MLP layers (1-47) plus the layer-0 marginal separately.
    mlp_rows = [r for r in all_rows if r["variant"] == "raw_hidden"]
    layer0_row = next(r for r in all_rows if r["variant"] == "markov_marginal")
    summary = {
        "layer0_markov_marginal": {
            k: layer0_row[k] for k in ("top1_acc", "recall8", "dummy_recall8")
        },
        "layers_1_47_raw_hidden_mlp": {
            k: float(np.mean([r[k] for r in mlp_rows]))
            for k in ("top1_acc", "recall8", "markov_recall8", "dummy_recall8")
        },
    }
    (out_dir / "hybrid_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

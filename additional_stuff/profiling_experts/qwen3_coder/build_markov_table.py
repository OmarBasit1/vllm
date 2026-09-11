"""Build the Method-A Markov correlation table from the markov_store's topk_idx.

For each layer transition L-1 -> L, tallies how often each of layer L-1's
routed (top-k) experts co-occurs with each of layer L's routed experts, plus
a per-layer marginal (unconditional expert frequency) used for the cold-start
case (layer 0, which has no L-1 to condition on).

Trained only on the train split (matching the MLP variants).

Output: a single npz at --out-path with:
  counts       : (num_layers, num_experts, num_experts) int64 —
                 counts[L, src, tgt] = how many times tgt was routed at layer L
                 given src was routed at layer L-1. Layer 0's slice is unused
                 (no predecessor).
  marginal     : (num_layers, num_experts) int64 — unconditional per-layer
                 expert routing frequency (used for layer 0 / cold-start, and
                 as a fallback wherever a given src was never observed).
  num_layers, num_experts, topk : scalars, for sanity checking at query time.

Usage:
  python build_markov_table.py --store-dir .../datasets/markov_store \
                                --out-path .../markov_table.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def build(store_dir: Path, split: str = "train") -> tuple[np.ndarray, np.ndarray, int, int, int]:
    aux = np.load(store_dir / f"seq_{split}_aux.npz")
    topk_idx = aux["topk_idx"]  # (Ntok, L, K) int16
    Ntok, L, K = topk_idx.shape

    import json
    meta = json.loads((store_dir / "metadata.json").read_text())
    num_experts = meta["num_experts"]

    counts = np.zeros((L, num_experts, num_experts), dtype=np.int64)
    marginal = np.zeros((L, num_experts), dtype=np.int64)

    for layer in range(L):
        ids = topk_idx[:, layer, :].astype(np.int64)  # (Ntok, K)
        flat = ids.reshape(-1)
        valid = flat >= 0
        np.add.at(marginal[layer], flat[valid], 1)

        if layer == 0:
            continue
        src_ids = topk_idx[:, layer - 1, :].astype(np.int64)  # (Ntok, K)
        # Every (src, tgt) pair within a token's two routed sets is one
        # co-occurrence observation.
        for k_src in range(K):
            src = src_ids[:, k_src]
            src_valid = src >= 0
            for k_tgt in range(K):
                tgt = ids[:, k_tgt]
                pair_valid = src_valid & (tgt >= 0)
                if not pair_valid.any():
                    continue
                np.add.at(
                    counts[layer],
                    (src[pair_valid], tgt[pair_valid]),
                    1,
                )

    return counts, marginal, L, num_experts, K


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store-dir", default="/export3/obasit/ClusterMoE/qwen3_coder/datasets/markov_store")
    ap.add_argument("--out-path", default="/export3/obasit/ClusterMoE/qwen3_coder/markov_table.npz")
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    store_dir = Path(args.store_dir)
    print(f"building Markov table from {store_dir} (split={args.split})", flush=True)
    counts, marginal, num_layers, num_experts, topk = build(store_dir, args.split)
    print(f"num_layers={num_layers} num_experts={num_experts} topk={topk}", flush=True)

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        counts=counts,
        marginal=marginal,
        num_layers=num_layers,
        num_experts=num_experts,
        topk=topk,
    )
    print(f"Done. Markov table written to {out_path}", flush=True)


if __name__ == "__main__":
    main()

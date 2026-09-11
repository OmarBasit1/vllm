#!/usr/bin/env python
"""Build the raw-hidden-state (k=1) expert-predictor dataset from MoE routing logs.

Unlike dataset_builder.py's cross-gated feature (layer i-1's gate input pushed
through layer i's gate weights), this stores the RAW layer (i-1) gate-input
hidden state directly as the feature for predicting layer i's routing. This is
the second MLP input variant to compare against the cross-gated one (locked
k=1 lookahead).

Outputs per-layer NPZ files (split into train/val/test by request/file):
  {out_dir}/layer_{i:02d}_{split}.npz  with keys:
    features  : (N, H) float32 — raw gate input at layer i-1 (layer 0 has none)
    targets   : (N, E) float32 — actual expert softmax probs at layer i
  {out_dir}/metadata.json
  {out_dir}/split_info.json           — filename -> "train"/"val"/"test"

Usage:
  python raw_hidden_dataset_builder.py [--logs-dir ...] [--out-dir ...]
                                        [--max-files N] [--token-chunk 256]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cross_layer_gate_analysis import _decode, request_decode_batch  # noqa: E402

SPLIT_FRACS = {"train": 0.70, "val": 0.15, "test": 0.15}
RANDOM_SEED = 42
SPLITS = ("train", "val", "test")


def assign_splits(files: list[str]) -> dict[str, str]:
    rng = random.Random(RANDOM_SEED)
    shuffled = sorted(files)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * SPLIT_FRACS["train"])
    n_val = int(n * SPLIT_FRACS["val"])
    splits = (
        ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
    )
    return {f: s for f, s in zip(shuffled, splits)}


def process_file(path: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (G, P) for one request file: G (T,L,H) gate inputs, P (T,L,E) probs."""
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        record = _decode(zlib.decompress(raw))
    except Exception as e:
        print(f"  WARNING: failed to decode {path}: {e}", flush=True)
        return None
    batch = request_decode_batch(record)
    del record
    return batch


def build_dataset(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.logs_dir, "*.msgpack.zlib")))
    if args.max_files:
        files = files[: args.max_files]
    print(f"files to process: {len(files)}", flush=True)

    split_map = assign_splits(files)
    (out_dir / "split_info.json").write_text(json.dumps(split_map, indent=2))

    L = H = E = None
    feat_acc: list[dict[str, list[np.ndarray]]] | None = None
    tgt_acc: list[dict[str, list[np.ndarray]]] | None = None
    token_counts: dict[str, int] = defaultdict(int)

    for fi, path in enumerate(files):
        split = split_map[path]
        result = process_file(path)
        if result is None:
            print(f"  [{fi+1}/{len(files)}] skip: {os.path.basename(path)}", flush=True)
            continue
        G_np, P_np = result  # (T,L,H), (T,L,E)
        T, L, H = G_np.shape
        E = P_np.shape[2]
        if T == 0:
            continue

        if feat_acc is None:
            feat_acc = [{s: [] for s in SPLITS} for _ in range(L)]
            tgt_acc = [{s: [] for s in SPLITS} for _ in range(L)]

        # feature for target layer i (i>=1) is raw gate input at layer i-1.
        for i in range(1, L):
            feat_acc[i][split].append(G_np[:, i - 1, :])  # (T, H)
            tgt_acc[i][split].append(P_np[:, i, :])  # (T, E)
        token_counts[split] += T

        if (fi + 1) % 50 == 0 or fi == len(files) - 1:
            print(
                f"[{fi+1}/{len(files)}] tokens — "
                + ", ".join(f"{s}:{token_counts[s]}" for s in SPLITS),
                flush=True,
            )

    if feat_acc is None:
        print("ERROR: no files produced usable data.", file=sys.stderr)
        sys.exit(1)

    print("Saving per-layer NPZ files...", flush=True)
    for i in range(1, L):
        for split in SPLITS:
            chunks_f = feat_acc[i][split]
            chunks_t = tgt_acc[i][split]
            if not chunks_f:
                continue
            feat_arr = np.concatenate(chunks_f, axis=0).astype(np.float32)  # (N, H)
            tgt_arr = np.concatenate(chunks_t, axis=0).astype(np.float32)  # (N, E)
            np.savez_compressed(
                out_dir / f"layer_{i:02d}_{split}.npz",
                features=feat_arr,
                targets=tgt_arr,
            )
        if i % 6 == 0 or i == L - 1:
            print(f"  saved layers 1..{i}", flush=True)

    metadata = {
        "num_layers": L,
        "num_experts": E,
        "hidden_size": H,
        "offset": 1,
        "token_counts": dict(token_counts),
        "note": "layer 0 has no predecessor; use Markov marginal for cold-start.",
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Done. Dataset written to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-files", type=int, default=0, help="0 = all files")
    args = ap.parse_args()
    build_dataset(args)


if __name__ == "__main__":
    main()

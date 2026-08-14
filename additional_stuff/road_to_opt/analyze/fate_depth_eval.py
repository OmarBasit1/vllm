#!/usr/bin/env python
"""agents_road_to_OPT "PIECE A" gate -- does the Fate-style router-reuse
probe survive to FULL-PASS depth?

The joint A+B accuracy map (`PROGRESS.md`) says a combined predictor at
recall >=0.75 with fp <=0.30 is worth +2.3 to +4.4pp, and that the horizon
must cover most of a pass (H=24 is worth +0.55pp, H=47 +5.82pp). Piece A is
the cross-layer half: standing at layer `L`, which experts will layers
`L+1 .. L+47` need for THIS token?

The Fate-style probe answers it with no training: push layer `L`'s gate
input through layer `L+j`'s gate weights. Existing work measured only j=1
(recall@8 0.8605). This script measures the DECAY to j=47, which is the
number that decides whether a GPU re-capture is worth running -- because a
re-capture only buys an aligned trace, it cannot improve the probe itself.

Reads the already-captured per-request logs (141 GB, 747 requests, this
exact model) via the gate-logging branch's own helpers, so the probe here is
the same computation `dataset_builder.py` does, just unrolled past m=4.

Reports, per offset j: recall of the true top-8 within the predicted top-k,
and the implied false-positive rate ((k - hits) / (num_experts - 8)), which
is the second axis of the operating map.

Usage:
    python analyze/fate_depth_eval.py [--max-requests 20] [--k 8 16 32]
"""

import argparse
import glob
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

_GL = "/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts"
sys.path.insert(0, _GL)
from cross_layer_gate_analysis import (  # noqa: E402
    _decode,
    load_gate_weights,
    request_decode_batch,
)

LOGS = "/export3/obasit/ClusterMoE/qwen3_coder/pre_gating_logs"
MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
TOPK = 8  # experts routed per token per layer for this model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", default=LOGS)
    ap.add_argument("--max-requests", type=int, default=20)
    ap.add_argument("--max-tokens-per-request", type=int, default=64)
    ap.add_argument("--k", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    W, cfg = load_gate_weights(MODEL, dev)  # (L, E, H) fp32
    num_layers, num_experts, _ = W.shape
    print(f"gate weights: {tuple(W.shape)} on {dev}")

    files = sorted(glob.glob(f"{args.logs_dir}/*.msgpack.zlib"))[: args.max_requests * 3]
    max_off = num_layers - 1

    # hits[k_idx, j-1], tot[k_idx, j-1]
    hits = np.zeros((len(args.k), max_off), dtype=np.float64)
    tot = np.zeros((len(args.k), max_off), dtype=np.float64)
    n_req = 0

    for fp_ in files:
        if n_req >= args.max_requests:
            break
        try:
            rec = _decode(zlib.decompress(Path(fp_).read_bytes()))
        except Exception:
            continue
        got = request_decode_batch(rec)
        if got is None:
            continue
        G, P = got  # G (T, L, H), P (T, L, E)
        if G.ndim != 3 or G.shape[1] != num_layers:
            continue
        T = min(G.shape[0], args.max_tokens_per_request)
        G = torch.from_numpy(np.ascontiguousarray(G[:T])).to(dev)
        true_top = torch.from_numpy(
            np.ascontiguousarray(P[:T])
        ).to(dev).topk(TOPK, dim=-1).indices  # (T, L, TOPK)
        n_req += 1

        for L in range(num_layers):
            src = G[:, L, :]                       # (T, H)
            hi = min(num_layers, L + 1 + max_off)
            if hi <= L + 1:
                continue
            # logits for every target layer at once: (T, n_tgt, E)
            logits = torch.einsum("th,neh->tne", src, W[L + 1 : hi])
            for ki, k in enumerate(args.k):
                pred = logits.topk(k, dim=-1).indices          # (T, n_tgt, k)
                tgt = true_top[:, L + 1 : hi, :]               # (T, n_tgt, TOPK)
                m = (tgt.unsqueeze(-1) == pred.unsqueeze(-2)).any(-1)  # (T,n_tgt,TOPK)
                h = m.sum(dim=(0, 2)).double().cpu().numpy()   # per target layer
                n = float(m.shape[0] * TOPK)
                j0 = 0
                nj = hi - (L + 1)
                hits[ki, j0 : j0 + nj] += h
                tot[ki, j0 : j0 + nj] += n
        print(f"  request {n_req}/{args.max_requests} ({T} decode tokens)")

    print(f"\nevaluated {n_req} requests")
    print(f"{'j':>4} | " + " | ".join(f"k={k}: recall / fp" for k in args.k))
    for j in (1, 2, 4, 8, 16, 24, 32, 40, 47):
        if j > max_off or tot[0, j - 1] == 0:
            continue
        cells = []
        for ki, k in enumerate(args.k):
            r = hits[ki, j - 1] / tot[ki, j - 1]
            fp = (k - r * TOPK) / (num_experts - TOPK)
            cells.append(f"{r:.4f} / {fp:.4f}")
        print(f"{j:>4} | " + " | ".join(cells))

    print("\nTARGET (from the joint A+B operating map): recall >= 0.75 at fp <= 0.30, "
          "sustained out to j ~ 47.")


if __name__ == "__main__":
    main()

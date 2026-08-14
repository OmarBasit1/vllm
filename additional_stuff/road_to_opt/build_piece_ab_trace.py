#!/usr/bin/env python
"""agents_road_to_OPT ROUND 2 -- turn the Piece-A capture into an ALIGNED
(demand trace, prediction table) pair so the combined A+B policy can be
MEASURED instead of projected.

The capture gives, per request, per decode token, per layer: gate inputs and
routing probabilities. Two artifacts come out of it, from the SAME tokens --
which is the entire reason a new capture was needed:

TRACE (`trace.jsonl`, replay_sim format). Batch-4 decode is RECONSTRUCTED by
grouping requests into fours and stepping them in lockstep: pass `p` is token
`p` of each of 4 requests, and `needed[L]` is the union of their top-8 at
layer `L`. This is a faithful MODEL of batch-4 decode, not the engine's exact
schedule (the per-request logs do not record co-scheduling). State that in
any write-up: absolute hit rates are therefore comparable to the exp53
baselines only up to workload reconstruction, which is why the sweep re-runs
every baseline on THIS trace rather than quoting exp53's numbers.

PREDICTIONS (`predictions.npz`), both causal:
  ahead[p, L']  -- top-32 experts predicted for layer `L'` in pass `p`, from
                   layer 0's gate input pushed through layer L's gate weights
                   (the Fate probe). One prediction per pass covering the
                   whole pass, made at pass start when layer 0's gate input is
                   the only thing available -- the cheapest causal design, and
                   the one whose accuracy-vs-distance curve was already
                   measured (0.997 at j=1 decaying to 0.664 at j=47, k=32).
  behind[p, L'] -- top-32 experts predicted for layer `L'` in pass `p+1`,
                   which is simply layer `L'`'s OWN router top-32 in pass `p`.
                   Free: the engine computes those scores anyway and discards
                   everything below the top-8.

Usage:
    python build_piece_ab_trace.py --out-dir /export3/.../piece_ab
"""

import argparse
import glob
import json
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

CAP = "/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/piece_a_capture/gate_logs"
MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
TOPK = 8


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", default=CAP)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--pred-k", type=int, default=32)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    W, _ = load_gate_weights(MODEL, dev)
    NL, NE, _ = W.shape
    print(f"gate weights {tuple(W.shape)} on {dev}")

    files = sorted(glob.glob(f"{args.logs_dir}/*.msgpack.zlib"))
    reqs = []
    for f in files:
        try:
            got = request_decode_batch(_decode(zlib.decompress(Path(f).read_bytes())))
        except Exception:
            continue
        if got is None:
            continue
        G, P = got
        if G.ndim == 3 and G.shape[1] == NL and G.shape[0] >= 2:
            reqs.append((G, P))
    print(f"usable requests: {len(reqs)}")

    ahead_l, behind_l, steps = [], [], []
    n_pass = 0
    for gi in range(0, len(reqs) - args.batch + 1, args.batch):
        grp = reqs[gi : gi + args.batch]
        T = min(g[0].shape[0] for g in grp)
        for t in range(T):
            # ---- demand: union of the 4 tokens' top-8, per layer ----
            tops = [np.argpartition(-g[1][t], TOPK, axis=-1)[:, :TOPK] for g in grp]
            needed = [
                sorted({int(e) for r in tops for e in r[L]}) for L in range(NL)
            ]
            for L in range(NL):
                steps.append({"type": "step", "layer_idx": L,
                              "needed": needed[L], "btype": "decode_only"})

            # ---- Piece A (ahead): Fate probe from layer 0's gate input ----
            src = torch.from_numpy(
                np.ascontiguousarray(np.stack([g[0][t, 0, :] for g in grp]))
            ).to(dev)                                   # (B, H)
            logits = torch.einsum("bh,leh->ble", src, W)  # (B, L, E)
            a = logits.sum(0).topk(args.pred_k, dim=-1).indices.cpu().numpy()
            ahead_l.append(a.astype(np.int16))          # (L, k)

            # ---- Piece B (behind): layer L's OWN router top-32 this pass ----
            pr = torch.from_numpy(
                np.ascontiguousarray(np.stack([g[1][t] for g in grp]))
            ).to(dev).sum(0)                            # (L, E)
            b = pr.topk(args.pred_k, dim=-1).indices.cpu().numpy()
            behind_l.append(b.astype(np.int16))
            n_pass += 1
        print(f"  group {gi // args.batch + 1}: +{T} passes (total {n_pass})")

    with open(out / "trace.jsonl", "w") as fh:
        for s in steps:
            fh.write(json.dumps(s) + "\n")
    np.savez(out / "predictions.npz",
             ahead=np.stack(ahead_l), behind=np.stack(behind_l),
             num_layers=NL, num_experts=NE, pred_k=args.pred_k)
    print(f"\n{n_pass} passes, {len(steps)} steps -> {out}/trace.jsonl")
    print(f"predictions {np.stack(ahead_l).shape} -> {out}/predictions.npz")


if __name__ == "__main__":
    main()

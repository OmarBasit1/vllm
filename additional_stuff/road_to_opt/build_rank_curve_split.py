#!/usr/bin/env python
"""agents_road_to_OPT ROUND 3, idea #8 refinement -- proper held-out split
of the piece_ab capture so a calibrated rank->P(recur) curve can be FIT on
one half and the resulting policy EVALUATED on the other, avoiding the
leakage `analyze/router_nearmiss_check.py`'s in-sample check has (it fit
and "evaluated" on the same 993 passes -- fine for a quick theory check,
not for a policy comparison).

Splits at pass 500 (of 993): FIT half [0, 500) used only to build the rank
curve; EVAL half [500, 993) reconstructed as its own trace.jsonl +
predictions.npz (re-indexed to start at pass 0) so the existing
`run_piece_ab_sweep.sh` machinery can sweep it unmodified.

Usage:
    python build_rank_curve_split.py --out-dir .../piece_ab_heldout
"""

import argparse
import json
from pathlib import Path

import numpy as np

PAB = "/export3/obasit/ClusterMoE/experiments/exp_road_to_opt/piece_ab"
NUM_LAYERS = 48
NUM_EXPERTS = 128
SPLIT_PASS = 500


def load_needed(trace_path: str) -> np.ndarray:
    rows = []
    cur = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
    prev_layer = -1
    seen_any = False
    with open(trace_path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") != "step" or "needed" not in rec:
                continue
            L = rec["layer_idx"]
            if L <= prev_layer and seen_any:
                rows.append(cur.copy())
                cur = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
            prev_layer = L
            seen_any = True
            if L < NUM_LAYERS:
                idx = np.fromiter(rec["needed"], dtype=np.int64, count=len(rec["needed"]))
                cur[L, idx] = True
    if seen_any:
        rows.append(cur)
    return np.stack(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split-pass", type=int, default=SPLIT_PASS)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(f"{PAB}/predictions.npz")
    behind = d["behind"]
    ahead = d["ahead"]
    P = behind.shape[0]
    split = args.split_pass
    print(f"total passes: {P}, split at {split} -> fit [0,{split}) eval [{split},{P})")

    needed = load_needed(f"{PAB}/trace.jsonl")
    print(f"needed ground truth: {needed.shape[0]} passes")

    # --- FIT: rank -> P(hit) curve on passes [0, split) --------------------
    n_pass_fit = min(split, needed.shape[0] - 1)
    K = behind.shape[2]
    hits = np.zeros(K, dtype=np.int64)
    tot = np.zeros(K, dtype=np.int64)
    for p in range(n_pass_fit):
        gt = needed[p + 1]
        for ly in range(NUM_LAYERS):
            ranked = behind[p, ly].astype(np.int64)
            hit = gt[ly, ranked]
            hits += hit
            tot += 1
    rank_curve = hits / np.maximum(tot, 1)
    np.savez(out / "rank_curve.npz", p_hit_by_rank=rank_curve, n_fit_passes=n_pass_fit)
    print(f"fit rank curve on {n_pass_fit} passes: {rank_curve[:8].round(3)} ... "
          f"{rank_curve[-4:].round(3)} -> {out}/rank_curve.npz")

    # --- EVAL split: reconstruct trace.jsonl + predictions.npz for passes
    # [split, P), re-indexed to start at 0 ------------------------------
    eval_ahead = ahead[split:]
    eval_behind = behind[split:]
    np.savez(out / "predictions.npz", ahead=eval_ahead, behind=eval_behind,
              num_layers=d["num_layers"], num_experts=d["num_experts"], pred_k=d["pred_k"])
    print(f"eval predictions: {eval_behind.shape[0]} passes -> {out}/predictions.npz")

    # Slice trace.jsonl: keep only "step" records whose PASS index >= split.
    n_written = 0
    pass_idx = -1
    prev_layer = -1
    seen_any = False
    with open(f"{PAB}/trace.jsonl") as fin, open(out / "trace.jsonl", "w") as fout:
        for line in fin:
            rec = json.loads(line)
            if rec.get("type") != "step" or "needed" not in rec:
                continue
            L = rec["layer_idx"]
            if L <= prev_layer and seen_any:
                pass_idx += 1
            elif not seen_any:
                pass_idx = 0
            prev_layer = L
            seen_any = True
            if pass_idx >= split:
                fout.write(json.dumps(rec) + "\n")
                n_written += 1
    print(f"eval trace: {n_written} steps -> {out}/trace.jsonl")


if __name__ == "__main__":
    main()

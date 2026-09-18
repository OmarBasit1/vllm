"""PLAN Decision 7M / TODO 4b.1 -- cross-layer cascade ORACLE.

Question: for one token, how much does layer l-1's (and l-2's) REALIZED top-8
tell you about layer l's top-8? Run before any training, to decide whether a
cascade feature is worth the deployment complexity at all.

No model is trained. Expert ids are per-layer, so raw set overlap across
layers is meaningless; instead this counts co-occurrence on the TRAIN split
and ranks layer l's experts by summed PMI against layer l-1's actual top-8,
then measures how much of layer l's true top-8 that recovers on TEST rows.

  marginal   rank by P(e at layer l)                 -- knows nothing
  cascade1   + PMI against layer l-1's realized top-8
  cascade2   + PMI against layers l-1 and l-2
  shuffled   cascade1 with a DIFFERENT token's l-1   -- control; any lift
             over marginal here is an artifact, not signal

Only committed (tok_real==1) rows are used -- those are genuine tokens.

**Reading the result**: this measures cross-layer predictability in
ISOLATION. The deployed predictor already reaches hit@8 ~0.67 (bonus) /
~0.60 (draft_1) from the drafter hidden state, so cascade only matters if it
beats that, AND only if prefetch lead time is under one layer -- see the trap
recorded in PLAN Decision 7M.

  python -m stage9.cascade_oracle --workloads codegen sharegpt wildchat
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.tune import request_grouped_split  # noqa: E402

COMPACT = Path("/export3/obasit/ClusterMoE/simulator_for_caching/compact/stage9")
L, E, TOPK = 40, 256, 8


def load_real_rows(workload: str, max_rows: int | None):
    z = np.load(COMPACT / f"verify_{workload}.npz")
    real = z["tok_real"].astype(bool)
    ptr, iter_req = z["iter_tok_ptr"], z["iter_req"]
    row_req = np.repeat(iter_req, np.diff(ptr))
    topk = z["tok_topk"][real].astype(np.int64)
    req = row_req[real]
    if max_rows and len(topk) > max_rows:
        sel = np.linspace(0, len(topk) - 1, max_rows).astype(np.int64)
        topk, req = topk[sel], req[sel]
    return topk, req


def hit_at_8(scores: np.ndarray, truth: np.ndarray) -> float:
    """scores (n,E) float, truth (n,8) ids -> mean |top8(scores) ∩ truth| / 8."""
    pred = np.argpartition(-scores, TOPK, axis=1)[:, :TOPK]
    m = np.zeros((len(truth), E), bool)
    np.put_along_axis(m, truth, True, axis=1)
    return float(np.take_along_axis(m, pred, axis=1).sum(1).mean() / TOPK)


def run(workload: str, max_rows: int | None, alpha: float = 1.0) -> dict:
    topk, req = load_real_rows(workload, max_rows)
    tr, _, te = request_grouped_split(req.astype(str), seed=0)
    n = len(topk)
    # multi-hot per layer, train split only, as counts
    def onehot(rows, l):
        m = np.zeros((len(rows), E), np.float32)
        np.put_along_axis(m, topk[rows, l], 1.0, axis=1)
        return m

    marg = np.zeros((L, E), np.float64)
    for l in range(L):
        marg[l] = np.bincount(topk[tr, l].ravel(), minlength=E)
    marg = (marg + alpha) / (marg + alpha).sum(1, keepdims=True)

    rng = np.random.default_rng(0)
    shuf = rng.permutation(len(te))
    out = {"workload": workload, "rows_total": int(n), "train_rows": int(len(tr)),
           "test_rows": int(len(te)), "per_layer": []}
    for l in range(1, L):
        # co-occurrence P(e at l | f at l-1), and l-2 when available
        co1 = onehot(tr, l - 1).T @ onehot(tr, l)          # (E,E) counts
        p1 = (co1 + alpha) / (co1 + alpha).sum(1, keepdims=True)
        pmi1 = np.log(p1 / marg[l][None, :])
        s_marg = np.repeat(np.log(marg[l])[None, :], len(te), 0)
        prev = onehot(te, l - 1)
        s_c1 = prev @ pmi1
        s_shuf = prev[shuf] @ pmi1
        row = {"layer": l,
               "marginal": hit_at_8(s_marg, topk[te, l]),
               "cascade1": hit_at_8(s_c1, topk[te, l]),
               "shuffled_control": hit_at_8(s_shuf, topk[te, l])}
        if l >= 2:
            co2 = onehot(tr, l - 2).T @ onehot(tr, l)
            p2 = (co2 + alpha) / (co2 + alpha).sum(1, keepdims=True)
            row["cascade2"] = hit_at_8(s_c1 + onehot(te, l - 2) @ np.log(p2 / marg[l][None, :]),
                                       topk[te, l])
        out["per_layer"].append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        print(f"[{workload}] layer {l:2d} marginal={row['marginal']:.4f} "
              f"cascade1={row['cascade1']:.4f} "
              f"cascade2={row.get('cascade2', float('nan')):.4f} "
              f"shuffled={row['shuffled_control']:.4f}", flush=True)
    for k in ("marginal", "cascade1", "cascade2", "shuffled_control"):
        vals = [r[k] for r in out["per_layer"] if k in r]
        out[f"mean_{k}"] = round(float(np.mean(vals)), 4)
    out["lift_cascade1_over_marginal"] = round(out["mean_cascade1"] - out["mean_marginal"], 4)
    out["lift_cascade2_over_marginal"] = round(out["mean_cascade2"] - out["mean_marginal"], 4)
    out["control_lift_should_be_zero"] = round(out["mean_shuffled_control"] - out["mean_marginal"], 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workloads", nargs="+", default=["codegen"])
    ap.add_argument("--max-rows", type=int, default=400_000)
    ap.add_argument("--out", default="/export3/obasit/ClusterMoE/mtp_pred/stage9_summaries/cascade_oracle.json")
    a = ap.parse_args()
    res = [run(w, a.max_rows) for w in a.workloads]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("\n=== SUMMARY (mean hit@8 over layers 1..39) ===")
    for r in res:
        print(f"{r['workload']:9s} marginal={r['mean_marginal']:.4f} cascade1={r['mean_cascade1']:.4f} "
              f"(+{r['lift_cascade1_over_marginal']:.4f})  cascade2={r['mean_cascade2']:.4f} "
              f"(+{r['lift_cascade2_over_marginal']:.4f})  control_lift={r['control_lift_should_be_zero']:+.4f}")
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()

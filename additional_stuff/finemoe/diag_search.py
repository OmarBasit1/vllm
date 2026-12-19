#!/usr/bin/env python3
"""FineMoE search diagnostics on captured decode steps (no cache): per
predicted layer, the similarity score, the prefetch-set size (Eqs. 6-8) and
its recall of the routed experts, for the semantic search (layers 0..d-1)
and the trajectory search (layers d..L-1). Frozen store (no inserts), so each
step is scored against the same store.

    python diag_search.py --capture <dir> --store <npz> --out <json>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from build_store import MEASURED, load_embedding_table  # noqa: E402

from vllm.model_executor.offloader import finemoe as fm  # noqa: E402
from vllm.model_executor.offloader.finemoe_runtime import load_capture  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cap = load_capture(a.capture)
    store = fm.ExpertMapStore.load(a.store)
    emb = load_embedding_table()
    rows = [i for i, r in enumerate(cap.req_id)
            if MEASURED.match(str(r)) and cap.kind[i] == 0 and cap.token_id[i] >= 0]
    rng = np.random.default_rng(a.seed)
    rows = sorted(rng.choice(rows, min(a.max_steps, len(rows)), replace=False).tolist())
    pred = fm.FineMoEPredictor(store)
    L, d = store.num_layers, store.distance
    score = np.zeros((len(rows), L))
    size = np.zeros((len(rows), L))
    recall = np.zeros((len(rows), L))
    top8_recall = np.zeros((len(rows), L))
    for n, i in enumerate(rows):
        probs = np.asarray(cap.probs[i])
        routed = np.asarray(cap.topk[i]).astype(np.int64)
        preds = pred.begin(emb[cap.token_id[i]][None])
        for m in range(L):
            lp = pred.observe(m, probs[m])
            if lp is not None:
                preds.append(lp)
        for lp in preds:
            hit = lp.mask[routed[lp.layer]]
            score[n, lp.layer] = lp.scores[0]
            size[n, lp.layer] = lp.mask.sum()
            recall[n, lp.layer] = hit.mean()
            top8 = np.argsort(-lp.p, kind="stable")[:8]
            top8_recall[n, lp.layer] = np.isin(routed[lp.layer], top8).mean()

    def summ(sl: slice) -> dict:
        return {"score_mean": float(score[:, sl].mean()),
                "score_p10_p50_p90": np.percentile(score[:, sl], [10, 50, 90]).round(3).tolist(),
                "set_size_mean": float(size[:, sl].mean()),
                "set_size_p50_p90": np.percentile(size[:, sl], [50, 90]).tolist(),
                "recall_of_routed": float(recall[:, sl].mean()),
                "top8_recall": float(top8_recall[:, sl].mean())}

    res = {"steps": len(rows), "store": a.store, "capture": str(a.capture),
           "semantic_layers_0_to_d-1": summ(slice(0, d)),
           "trajectory_layers_d_to_L-1": summ(slice(d, L)),
           "per_layer_recall": recall.mean(0).round(3).tolist(),
           "per_layer_set_size": size.mean(0).round(1).tolist()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("per_layer")}, indent=2))


if __name__ == "__main__":
    main()

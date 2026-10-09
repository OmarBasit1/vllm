#!/usr/bin/env python3
"""Does a larger Expert Map Store make FineMoE's trajectory search accurate?

Stores of N random training-capture rows (decode + prompt-end, as
build_store.py inserts; appended, no RDY) and the real RDY-built store are
scored on validation decode steps with `FineMoEPredictor` (frozen store):
recall of the routed experts by the Eqs. 6-8 prefetch set and by its top-8,
for the trajectory layers d..L-1. Also, on the real store: the best and the
mean cosine over all entries of the full 40-layer trajectory (how far the
best match stands above an unrelated stored iteration).

    python diag_store_size.py --train <capture> --val <capture> --store <npz> --out <json>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from build_store import MEASURED, load_embedding_table  # noqa: E402

from vllm.model_executor.offloader import finemoe as fm  # noqa: E402
from vllm.model_executor.offloader.finemoe_runtime import load_capture  # noqa: E402


def score(store: fm.ExpertMapStore, val, rows: list[int], emb: np.ndarray) -> dict:
    pred = fm.FineMoEPredictor(store)
    L, d = store.num_layers, store.distance
    rec, rec8, size, sc = [], [], [], []
    for i in rows:
        probs = np.asarray(val.probs[i])
        routed = np.asarray(val.topk[i]).astype(np.int64)
        pred.begin(emb[val.token_id[i]][None])
        for m in range(L):
            lp = pred.observe(m, probs[m])
            if lp is None:
                continue
            r = routed[lp.layer]
            rec.append(lp.mask[r].mean())
            rec8.append(np.isin(r, np.argsort(-lp.p, kind="stable")[:8]).mean())
            size.append(lp.mask.sum())
            sc.append(lp.scores[0])
    return {"recall": float(np.mean(rec)), "top8_recall": float(np.mean(rec8)),
            "set_size": float(np.mean(size)), "score_mean": float(np.mean(sc))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--sizes", default="1000,10000,40000")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    emb = load_embedding_table()
    tr, val = load_capture(a.train), load_capture(a.val)
    pool = [i for i, r in enumerate(tr.req_id)
            if MEASURED.match(str(r)) and tr.kind[i] in (0, 1) and tr.token_id[i] >= 0]
    vrows = [i for i, r in enumerate(val.req_id)
             if MEASURED.match(str(r)) and val.kind[i] == 0 and val.token_id[i] >= 0]
    vrows = sorted(rng.choice(vrows, min(a.steps, len(vrows)), replace=False).tolist())
    res: dict = {"train_rows": len(pool), "val_steps": len(vrows), "stores": {}}

    real = fm.ExpertMapStore.load(a.store)
    t = time.time()
    res["stores"]["real_rdy_1000"] = score(real, val, vrows, emb)
    print("real", res["stores"]["real_rdy_1000"], f"{time.time() - t:.0f}s", flush=True)

    # best vs mean cosine of the full trajectory (all L layers) over the real store
    flat = real.maps.reshape(real.size, -1).astype(np.float64)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    best, mean, p99 = [], [], []
    for i in vrows:
        q = np.asarray(val.probs[i], np.float64).reshape(-1)
        c = flat @ (q / np.linalg.norm(q))
        best.append(c.max())
        mean.append(c.mean())
        p99.append(np.percentile(c, 99))
    res["full_trajectory_cosine_real_store"] = {
        "best_mean": float(np.mean(best)), "p99_mean": float(np.mean(p99)),
        "all_entries_mean": float(np.mean(mean))}
    print("cosine", res["full_trajectory_cosine_real_store"], flush=True)

    for n in [int(x) for x in a.sizes.split(",")]:
        pick = np.sort(rng.choice(pool, min(n, len(pool)), replace=False))
        s = fm.ExpertMapStore(len(pick), fm.NUM_LAYERS, fm.NUM_EXPERTS, emb.shape[1],
                              fm.PREFETCH_DISTANCE)
        for j in range(0, len(pick), 2000):
            idx = pick[j : j + 2000]
            s.insert_batch(emb[tr.token_id[idx]], np.asarray(tr.probs[idx]))
        t = time.time()
        res["stores"][f"random_{len(pick)}"] = score(s, val, vrows, emb)
        print(n, res["stores"][f"random_{len(pick)}"], f"{time.time() - t:.0f}s", flush=True)
        del s
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""MoE-Infinity PLAN Gate 5b checks over the cells of `gate5b.sh`:

1. bs=1 text: <arm> == V1-lru (K=2) per request.
2. Forecast dump (<arm> bs=1): each live probability table equals
   `depth_probs` of the live logits (slots 0..2) for MI-fc, or the exported
   model's `forward_peam` rerun on the dumped inputs for MI-L (`--model`);
   row sums 1; graph == eager.
3. Counters (absolute, basic_stats.json): Algorithm 1 self-check calls and
   failures, table installs, bad row sums, forecast installs, prefetch.

    python gate5b_check.py OUT_ROOT [--arm MI-L --model <peam folder>] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "horizon_opt_mtp"))


def texts(cell: Path) -> dict[str, str]:
    d = json.loads((cell / "cell.json").read_text())
    return {r["id"]: r["text"] for r in d["requests"]}


def dump_check(prefix: Path, model_dir: Path | None = None) -> dict:
    import gate3b
    import torch

    from vllm.model_executor.offloader import mtp_forecast as mf

    recs = [r for r in gate3b.load_dump(str(prefix)) if r.get("dec")]
    model = None
    if model_dir is not None:
        card = mf.ForecastCard.load(model_dir, h_use=3)
        model = mf.load_predictor_for(card, "cuda").to(torch.bfloat16)
    worst, rows, ge = 0.0, 0, 0.0
    row_err = 0.0
    for r in recs:
        if model is None:
            want = mf.depth_probs(r["logits_live"], 3).numpy()
        else:  # rerun as deployed: the forecast program's inputs, bf16 autocast
            dec = torch.tensor(r["dec"])
            nd = len(dec)
            inp = {k: v[:nd].cuda() for k, v in r["inputs"].items()}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                _, pe = model.forward_peam(r["drafter_hidden"][dec].cuda(), inp["ctx_prob_ids"],
                                           inp["ctx_probs"], r["draft_ids"][dec].cuda(),
                                           **mf.predictor_kwargs(inp))
            want = pe.reshape(nd, -1).cpu().numpy()
        got = r["probs_live"].numpy()
        worst = max(worst, float(np.abs(got - want).max()))
        row_err = max(row_err, float(np.abs(got.reshape(len(got), 40, 256).sum(-1) - 1).max()))
        rows += len(got)
        ge = max(ge, r.get("graph_vs_eager_max_abs", 0.0))
    return {"forecasts": len(recs), "rows": rows, "probs_max_abs_err": worst,
            "row_sum_max_err": row_err, "graph_vs_eager_max_abs": ge}


def counters(cell: Path) -> dict:
    b = json.loads((cell / "basic_stats.json").read_text())
    fc = b.get("forecast", {})
    pf = b.get("fc_prefetch", {})
    return {
        "mi_fc": b.get("moe_infinity_fc"),
        "forecast": {k: fc.get(k) for k in ("published", "installed", "dropped", "rebuilds",
                                             "schedule_violations", "install_lag_median")},
        "prefetch": {k: pf.get(k) for k in ("issued", "candidates", "truncated", "wasted",
                                             "evict_alg1", "stop_no_victim", "zero_budget")},
        "errors": b.get("errors"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--arm", default="MI-fc")
    ap.add_argument("--model", type=Path, help="MI-L: the pEAM model folder")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    out: dict = {}
    ref, mi = a.root / "V1-lru-k2-b1", a.root / f"{a.arm}-b1"
    if (ref / "cell.json").exists() and (mi / "cell.json").exists():
        t0, t1 = texts(ref), texts(mi)
        same = [k for k in t0 if t1.get(k) == t0[k]]
        out["text_b1"] = {"requests": len(t0), "identical": len(same),
                          "differ": sorted(set(t0) - set(same))}
    if list(mi.glob("fcdump.part*.pt")):
        out["dump_b1"] = dump_check(mi / "fcdump", a.model)
    for cell in sorted(a.root.glob(f"{a.arm}-b*")):
        if (cell / "basic_stats.json").exists():
            out[cell.name] = counters(cell)
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

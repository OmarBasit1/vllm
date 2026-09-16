"""Decision 7k Phase 2 reference row: GPU cost profile of the 4 shipped v1
models, for comparison against the Phase 2 bigger-model candidates.

Usage: python -m stage7.profile_v1 --models-root DIR --device cuda:0 --out OUT.json
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage7.gpu_profile import profile_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    results = {}
    for d in sorted(glob.glob(os.path.join(args.models_root, "H*"))):
        name = os.path.basename(d)
        sys.path.insert(0, d)
        import importlib
        tp = importlib.import_module("token_predictor")
        model = tp.load_predictor(os.path.join(d, "model.pt"))
        prof = profile_model(model, model.n_hidden_steps, args.device)
        prof["horizon"] = model.horizon
        prof["n_hidden_steps"] = model.n_hidden_steps
        results[name] = prof
        print(f"{name}: params={prof['n_params']/1e6:.1f}M "
              f"mem_bs1={prof['inference_memory_mb_fp32']['1']}MB "
              f"mem_bs32={prof['inference_memory_mb_fp32']['32']}MB "
              f"latency={prof['latency_ms']['batch1_fp32_median']}ms", flush=True)
        sys.path.remove(d)
        del sys.modules["token_predictor"]
        del model
        gc.collect()
        torch.cuda.empty_cache()

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

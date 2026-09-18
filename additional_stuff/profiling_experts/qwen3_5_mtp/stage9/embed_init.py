"""TODO 4a.2 -- initialise the predictor's token-embedding table from the
TARGET model's own input embedding instead of learning 260Kx64 from scratch.

`draft_token_ids` (+0.0166, the largest single gain in this project) learns a
64-d row per token id from the routing labels alone, so rare ids barely
receive gradient. The target model already holds a trained 2048-d vector per
token; projecting it to 64 dims gives every id -- however rare -- a
meaningful starting point.

Projection is a randomized PCA fit on the frequency-weighted rows, so the
components follow the tokens the predictor will actually look up rather than
the long tail of ids that never appear. Output rows are standardized so the
table enters the trunk at unit scale, matching how the learned table behaves
after a few epochs.

    python -m stage9.embed_init --dim 64

Writes token_embed_init_s9/embed_init.npz:
    weight  float16 [V, dim]  drop-in for nn.Embedding(V, dim).weight
    explained_variance_ratio, mean, components  (provenance / reuse)

Two ways to use it in stage9/train_k8.py:
  init   -- copy into .weight and keep training it (default intent)
  frozen -- copy in, set requires_grad=False, and let a small adapter learn on
            top; that is the variant that would claw back the +17M params.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

OUT = Path("/export3/obasit/ClusterMoE/mtp_pred/token_embed_init_s9")
SNAP = "/export3/obasit/hf_home/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/*"
EMBED_KEY = "model.language_model.embed_tokens.weight"
PRIOR = Path("/export3/obasit/ClusterMoE/mtp_pred/token_prior_s9/prior.npz")


def load_embed() -> np.ndarray:
    """The checkpoint is bf16, which numpy cannot represent, so read through
    torch and cast to fp32."""
    import torch  # noqa: F401  (safetensors needs the framework importable)
    from safetensors import safe_open
    idx_path = glob.glob(f"{SNAP}/model.safetensors.index.json")
    if not idx_path:
        raise SystemExit(f"no checkpoint index under {SNAP}")
    root = Path(idx_path[0]).parent
    shard = json.load(open(idx_path[0]))["weight_map"][EMBED_KEY]
    with safe_open(root / shard, framework="pt") as f:
        return f.get_tensor(EMBED_KEY).float().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--fit-rows", type=int, default=60_000,
                    help="rows sampled to fit the projection (weighted toward frequent ids)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    t0 = time.time()

    w = load_embed()
    print(f"embed_tokens {w.shape} {w.dtype}, {time.time()-t0:.0f}s", flush=True)
    V, D = w.shape
    wf = w.astype(np.float32)

    # Fit on ids the predictor actually sees, sampled by occurrence, so the
    # components describe live vocabulary rather than the unused tail.
    rng = np.random.default_rng(0)
    if PRIOR.exists():
        z = np.load(PRIOR)
        ids, cnt = z["ids"].astype(np.int64), z["count"].astype(np.float64)
        p = cnt / cnt.sum()
        take = min(a.fit_rows, len(ids))
        fit_ids = rng.choice(ids, size=take, replace=False, p=p / p.sum() if take < len(ids) else None)
        src = "token_prior occurrence-weighted"
    else:
        fit_ids = rng.choice(V, size=min(a.fit_rows, V), replace=False)
        src = "uniform over vocab (prior not built)"
    X = wf[np.sort(fit_ids)]
    print(f"fitting PCA on {X.shape[0]} rows ({src})", flush=True)

    mean = X.mean(0)
    Xc = X - mean
    # randomized SVD: 2048 dims down to `dim`, cheap at this row count
    G = rng.standard_normal((D, a.dim + 16), dtype=np.float32)
    Y = Xc @ G
    for _ in range(2):                       # power iterations sharpen the subspace
        Y = Xc @ (Xc.T @ Y)
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ Xc
    Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
    comps = Vt[:a.dim]                        # (dim, D)
    evr = (S[:a.dim] ** 2) / max(float((Xc ** 2).sum()), 1e-9)

    proj = (wf - mean) @ comps.T              # (V, dim)
    scale = proj[np.sort(fit_ids)].std(0)
    proj = proj / np.maximum(scale, 1e-6)     # unit scale per component

    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "embed_init.npz", weight=proj.astype(np.float16),
             components=comps.astype(np.float32), mean=mean.astype(np.float32),
             scale=scale.astype(np.float32), explained_variance_ratio=evr.astype(np.float32))
    meta = {"vocab": int(V), "source_dim": int(D), "dim": a.dim, "fit_rows": int(X.shape[0]),
            "fit_sample": src, "explained_variance_ratio_sum": round(float(evr.sum()), 4),
            "proj_std_mean": round(float(proj.std(0).mean()), 4),
            "proj_abs_max": round(float(np.abs(proj).max()), 3),
            "built_s": round(time.time() - t0, 1)}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"saved -> {a.out}/embed_init.npz")


if __name__ == "__main__":
    main()

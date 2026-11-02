"""Extract the target model's 40 router matrices for the `router` output head.

The router at layer l scores experts as W_gate[l] @ RMSNorm(x) * g[l], where g is
post_attention_layernorm's weight. We fold g into W so the head only has to
predict a unit-RMS vector: W_eff[l] = W_gate[l] * g_eff[l] (broadcast over the
hidden dim). Qwen3.5's RMSNorm is zero-centred (scale = 1 + w) when its stored
weights sit near 0 rather than near 1; that is detected, not assumed.

  python -m stage9.router_weights
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

SNAP = "/export3/obasit/hf_home/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/*"
OUT = Path("/export3/obasit/ClusterMoE/mtp_pred/router_weights_s9")
N_LAYERS = 40


def main() -> None:
    import torch  # noqa: F401  (safetensors needs the framework importable)
    from safetensors import safe_open
    idx_path = glob.glob(f"{SNAP}/model.safetensors.index.json")[0]
    snap = Path(idx_path).parent
    wm = json.load(open(idx_path))["weight_map"]
    pre = "model.language_model.layers"

    def get(key):
        with safe_open(str(snap / wm[key]), framework="pt") as f:
            return f.get_tensor(key).float().numpy()

    gates = np.stack([get(f"{pre}.{l}.mlp.gate.weight") for l in range(N_LAYERS)])       # (40,256,2048)
    norms = np.stack([get(f"{pre}.{l}.post_attention_layernorm.weight") for l in range(N_LAYERS)])
    centred = bool(abs(norms.mean()) < 0.5)
    g_eff = 1.0 + norms if centred else norms
    w_eff = gates * g_eff[:, None, :]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "router.npz", w_gate=gates.astype(np.float32), norm_weight=norms.astype(np.float32),
             w_eff=w_eff.astype(np.float32))
    meta = {"shape": list(w_eff.shape), "norm_zero_centred": centred,
            "norm_weight_mean": float(norms.mean()), "norm_weight_std": float(norms.std()),
            "w_eff_row_norm_mean": float(np.linalg.norm(w_eff, axis=2).mean())}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

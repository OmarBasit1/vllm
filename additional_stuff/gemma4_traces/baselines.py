"""Zero-parameter baselines for the K=8 chunk-routing task (plan G4 step 1),
scored with the trainer's metrics (`metrics.py` = Qwen's) on Stage 9 test
ACCEPTED rows, for Gemma and -- on the same footing -- Qwen, because the two
tasks have different base rates (8 of 128 experts vs 8 of 256 positive), so
raw AP is not comparable across models but the lift over these baselines is.

  frequency    per-layer expert frequency over train-split executed rows
  last_token   the last accepted token's top-32 router probs, for every slot
  token_prior  draft slots: P(expert | draft token id) from the train-split
               prior; bonus slot (token id unknown): last_token
  prior+last   sum of the two score maps (each in probability units)

  # 1. bundle the test rows (+ train marginal) of either cache
  python -m gemma4_traces.baselines bundle-gemma --cache-root DIR/horizon_cache_g4 --out g4.npz
  python -m gemma4_traces.baselines bundle-qwen  --cache-root /export3/.../horizon_cache_s9 --out q.npz
  # 2. score
  python -m gemma4_traces.baselines score --bundle g4.npz --prior prior.npz --out g4_baselines.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .metrics import ap_per_layer, coverage

FIELDS = ("last_accepted_prob_ids", "last_accepted_probs", "draft_token_ids", "bonus_topk",
          "draft_topk", "label_num_accepted")


def _marginal(parts, L: int, E: int) -> np.ndarray:
    c = np.zeros((L, E), np.int64)
    for b, d in parts:
        for t in (b[:, None], d):
            t = t.reshape(-1, L, t.shape[-1]).astype(np.int64)
            c += np.bincount((np.arange(L)[None, :, None] * E + t).ravel(), minlength=L * E).reshape(L, E)
    return c / np.maximum(c.sum(1, keepdims=True), 1)


def _save(out: Path, cols: dict, marg: np.ndarray, meta: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{k: np.concatenate(v) for k, v in cols.items()}, marginal=marg.astype(np.float32),
             meta=json.dumps(meta))
    print(f"wrote {out}: {meta}")


def bundle_gemma(a) -> None:
    sets = [s for s in ("s9-codegen", "s9-sharegpt", "s9-wildchat")]
    cols = {k: [] for k in FIELDS}
    train_parts = []
    E = 128
    for s in sets:
        d = a.cache_root / s
        sp = np.load(d / "split.npy")
        te, tr = np.nonzero(sp == 2)[0], np.nonzero(sp == 0)[0]
        for k in FIELDS:
            cols[k].append(np.asarray(np.load(d / f"{k}.npy", mmap_mode="r")[te]))
        train_parts.append((np.load(d / "bonus_topk.npy", mmap_mode="r")[tr],
                            np.load(d / "draft_topk.npy", mmap_mode="r")[tr]))
    L = cols["bonus_topk"][0].shape[1]
    _save(a.out, cols, _marginal(train_parts, L, E),
          {"model": "gemma-4-26B-A4B-it", "test": "s9 split==2", "L": L, "E": E,
           "n_test": int(sum(len(x) for x in cols["bonus_topk"])),
           "marginal_from": "S9 train split executed rows"})


def _qwen_split(rid: np.ndarray, seed: int = 0):
    """Qwen stage9.training_utils.request_grouped_split (70/15/15 by request)."""
    uniq = sorted(set(rid.tolist()))
    random.Random(seed).shuffle(uniq)
    n = len(uniq)
    tr = set(uniq[:int(n * 0.7)])
    te = set(uniq[int(n * 0.7) + int(n * 0.15):])
    return (np.array([r in tr for r in rid]), np.array([r in te for r in rid]))


def bundle_qwen(a) -> None:
    wls = ("codegen", "sharegpt", "wildchat")
    rid = np.concatenate([np.load(a.cache_root / w / "request_id.npy") for w in wls])
    is_tr, is_te = _qwen_split(rid)
    n = np.cumsum([0] + [len(np.load(a.cache_root / w / "request_id.npy", mmap_mode="r")) for w in wls])
    cols = {k: [] for k in FIELDS}
    train_parts = []
    E = 256
    for i, w in enumerate(wls):
        d = a.cache_root / w
        te, tr = np.nonzero(is_te[n[i]:n[i + 1]])[0], np.nonzero(is_tr[n[i]:n[i + 1]])[0]
        for k in FIELDS:
            cols[k].append(np.asarray(np.load(d / f"{k}.npy", mmap_mode="r")[te]))
        train_parts.append((np.load(d / "bonus_topk.npy", mmap_mode="r")[tr],
                            np.load(d / "draft_topk.npy", mmap_mode="r")[tr]))
    L = cols["bonus_topk"][0].shape[1]
    _save(a.out, cols, _marginal(train_parts, L, E),
          {"model": "Qwen3.5-35B-A3B", "test": "S9 request_grouped_split seed 0 test", "L": L, "E": E,
           "n_test": int(sum(len(x) for x in cols["bonus_topk"])),
           "n_test_requests": int(len(np.unique(rid[is_te]))),
           "marginal_from": "S9 train split executed rows"})


def score(a) -> None:
    z = np.load(a.bundle)
    meta = json.loads(str(z["meta"]))
    L, E = meta["L"], meta["E"]
    dev = a.device
    ctx_ids = torch.from_numpy(z["last_accepted_prob_ids"].astype(np.int64))
    ctx_p = torch.from_numpy(z["last_accepted_probs"].astype(np.float32))
    dids = z["draft_token_ids"].astype(np.int64)
    lab = np.concatenate([z["bonus_topk"][:, None], z["draft_topk"]], 1).astype(np.int64)  # (N,T,L,8)
    acc = z["label_num_accepted"].astype(np.int64)
    N, T = lab.shape[:2]
    pz = np.load(a.prior)
    lut = np.full(max(int(pz["ids"].max()), int(dids.max())) + 2, len(pz["ids"]), np.int64)
    lut[pz["ids"]] = np.arange(len(pz["ids"]))
    p_top = np.concatenate([pz["topk"], pz["fallback_ids"][None]]).astype(np.int64)
    p_freq = np.concatenate([pz["freq"], pz["fallback"][None]]).astype(np.float32)
    marg = torch.from_numpy(z["marginal"])
    last = torch.zeros(N, L, E).scatter_(-1, ctx_ids, ctx_p)
    names = ["bonus"] + [f"draft_{i}" for i in range(1, T)]
    res = {"bundle": meta, "prior": str(a.prior), "baselines": {}}
    for bl in ("frequency", "last_token", "token_prior", "prior+last"):
        aps, hit8 = {}, {}
        for j in range(T):
            rows = np.nonzero(acc >= j)[0]                      # accepted rows (bonus: all)
            y = torch.zeros(len(rows), L, E, dtype=torch.bool).scatter_(-1, torch.from_numpy(lab[rows, j]), True)
            if bl == "frequency":
                s = marg[None].expand(len(rows), L, E)
            elif bl == "last_token" or j == 0:
                s = last[rows]
            else:
                r = lut[dids[rows, j - 1]]
                pr = torch.zeros(len(rows), L, E).scatter_(-1, torch.from_numpy(p_top[r]), torch.from_numpy(p_freq[r]))
                s = pr if bl == "token_prior" else pr + last[rows]
            aps[names[j]] = float(np.mean(ap_per_layer(s, y, dev)))
            hit8[names[j]] = round(coverage(s, y, dev)["coverage_at_8_mean"], 4)
        res["baselines"][bl] = {"ap_per_token": aps, "ap_mean_over_tokens": float(np.mean(list(aps.values()))),
                                "hit_at_8_per_token": hit8}
        print(f"{meta['model']:>22} {bl:>12}: mean AP {np.mean(list(aps.values())):.4f}  "
              f"AP {[round(v, 3) for v in aps.values()]}  hit@8 {list(hit8.values())}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("bundle-gemma", "bundle-qwen"):
        p = sub.add_parser(c)
        p.add_argument("--cache-root", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = ap.parse_args()
    {"bundle-gemma": bundle_gemma, "bundle-qwen": bundle_qwen, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()

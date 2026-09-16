"""Code-review follow-up (2026-09-15): screen the two fixes the user approved
together --
  (1) feature: last_accepted_topk (freshest real token) vs current_topk (stale)
  (2) loss: listwise softmax-CE (hard uniform-1/8 or soft router-weight targets)
      vs the deployed independent-BCE loss
-- at the deployed winning recipe (4096x3, dropout 0.1, lr 3e-4, bs 512), for
H=1 and H=4, on the rebuilt (horizon_cache_v2) cache. Reuses horizon_models.py's
data plumbing / metrics so the numbers are directly comparable to the deployed
models' reported test AP.

Usage:
  python -m stage7.phase_review_screen --cache-root DIR --H 1 --device cuda:0 \
      --out results.json [--smoke]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.tune import request_grouped_split  # noqa: E402
from stage7.horizon_models import (  # noqa: E402
    L, E, WORKLOADS, ap_per_layer, coverage, metrics, token_names,
)
from stage7.token_predictor import TokenExpertPredictor  # noqa: E402

WIN_CFG = {"hidden": 4096, "depth": 3, "dropout": 0.1, "lr": 3e-4, "batch_size": 512, "weight_decay": 0.0}


def load_cache(cache_root: str, H: int, max_per_workload: int | None) -> dict:
    keys = ("bonus", "draft", "nrows", "hid", "cur", "lastacc", "bw", "dw", "rid", "wl", "lacc")
    parts: dict[str, list] = {k: [] for k in keys}
    for wl in WORKLOADS:
        d = os.path.join(cache_root, wl)
        sl = slice(None, max_per_workload)
        parts["bonus"].append(np.load(os.path.join(d, "bonus_topk.npy"), mmap_mode="r")[sl])
        parts["draft"].append(np.load(os.path.join(d, "draft_topk.npy"), mmap_mode="r")[sl, :H])
        parts["nrows"].append(np.load(os.path.join(d, "n_draft_rows.npy"))[sl])
        parts["hid"].append(np.load(os.path.join(d, "drafter_hidden.npy"), mmap_mode="r")[sl, :H])
        parts["cur"].append(np.load(os.path.join(d, "current_topk.npy"), mmap_mode="r")[sl])
        parts["lastacc"].append(np.load(os.path.join(d, "last_accepted_topk.npy"), mmap_mode="r")[sl])
        parts["bw"].append(np.load(os.path.join(d, "bonus_weights.npy"), mmap_mode="r")[sl])
        parts["dw"].append(np.load(os.path.join(d, "draft_weights.npy"), mmap_mode="r")[sl, :H])
        rid = np.load(os.path.join(d, "request_id.npy"))[sl]
        parts["rid"].append(rid)
        parts["wl"].append(np.full(len(rid), wl))
        parts["lacc"].append(np.load(os.path.join(d, "label_num_accepted.npy"))[sl])
    return {k: np.concatenate(v) for k, v in parts.items()}


class Data:
    """Like horizon_models.Data, plus last_accepted_topk and cached router
    weights so both the feature and the loss can be ablated."""

    def __init__(self, arrays: dict, H: int, device: str):
        self.H, self.T, self.device = H, 1 + H, device
        self.hid = torch.from_numpy(np.ascontiguousarray(arrays["hid"])).to(device)
        self.cur = torch.from_numpy(np.ascontiguousarray(arrays["cur"])).to(device)
        self.lastacc = torch.from_numpy(np.ascontiguousarray(arrays["lastacc"])).to(device)
        lab = np.concatenate([arrays["bonus"][:, None], arrays["draft"]], axis=1)
        self.lab = torch.from_numpy(np.ascontiguousarray(lab)).to(device)
        w = np.concatenate([arrays["bw"][:, None], arrays["dw"]], axis=1).astype(np.float32)
        self.w = torch.from_numpy(np.ascontiguousarray(w)).to(device)  # (N,T,40,8), rows sum to 1
        lacc = torch.from_numpy(arrays["lacc"].astype(np.int64)).to(device)
        self.mask = lacc[:, None] >= torch.arange(self.T, device=device)[None, :]

    def feat(self, idx: torch.Tensor, feature: str) -> torch.Tensor:
        if feature == "current":
            return self.cur[idx]
        if feature == "lastacc":
            return self.lastacc[idx]
        if feature == "both":
            return torch.cat([self.cur[idx], self.lastacc[idx]], dim=-1)
        raise ValueError(feature)

    def x(self, idx: torch.Tensor, n_steps: int, feature: str):
        return self.hid[idx, :n_steps], self.feat(idx, feature)

    def y(self, idx: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(len(idx), self.T, L, E, device=self.device)
        return out.scatter_(3, self.lab[idx].long(), 1.0)

    def y_soft(self, idx: torch.Tensor, hard: bool) -> torch.Tensor:
        """Listwise target distribution per (token,layer): sums to 1 over E."""
        out = torch.zeros(len(idx), self.T, L, E, device=self.device)
        val = torch.full_like(self.w[idx], 1.0 / 8) if hard else self.w[idx]
        return out.scatter_(3, self.lab[idx].long(), val)

    def token_rows(self, idx: torch.Tensor, j: int) -> torch.Tensor:
        return idx[self.mask[idx, j]]

    def y_token(self, idx: torch.Tensor, j: int, chunk: int = 32768) -> torch.Tensor:
        parts = []
        for i in range(0, len(idx), chunk):
            b = idx[i:i + chunk]
            parts.append(torch.zeros(len(b), L, E, dtype=torch.bool, device=self.device)
                         .scatter_(2, self.lab[b, j].long(), True).cpu())
        return torch.cat(parts)

    def hid_stats(self, idx: torch.Tensor, n_steps: int, chunk: int = 65536):
        s = torch.zeros(n_steps * 2048, dtype=torch.float64, device=self.device)
        s2 = torch.zeros_like(s)
        for i in range(0, len(idx), chunk):
            h = self.hid[idx[i:i + chunk], :n_steps].reshape(-1, n_steps * 2048).double()
            s += h.sum(0)
            s2 += (h * h).sum(0)
        mean = s / len(idx)
        std = (s2 / len(idx) - mean * mean).clamp(min=0).sqrt().clamp(min=1e-6)
        return mean.float(), std.float()


class EvalSet:
    def __init__(self, data: Data, idx: torch.Tensor):
        self.idx = idx
        self.rows = [data.token_rows(idx, j) for j in range(data.T)]
        self.y = [data.y_token(self.rows[j], j) for j in range(data.T)]


@torch.no_grad()
def score_token(model, data: Data, rows: torch.Tensor, j: int, n_steps: int, feature: str, bs: int = 4096) -> torch.Tensor:
    model.eval()
    return torch.cat([model(*data.x(rows[i:i + bs], n_steps, feature))[:, j].cpu() for i in range(0, len(rows), bs)])


def eval_ap(model, data: Data, ev: EvalSet, n_steps: int, feature: str) -> list[float]:
    return [float(np.mean(ap_per_layer(score_token(model, data, ev.rows[j], j, n_steps, feature), ev.y[j], data.device)))
            for j in range(data.T)]


def loss_fn(logits: torch.Tensor, data: Data, b: torch.Tensor, loss: str) -> torch.Tensor:
    m = data.mask[b].float()
    if loss == "bce":
        per_tok = F.binary_cross_entropy_with_logits(logits, data.y(b), reduction="none").mean((2, 3))
    else:
        hard = loss == "listwise_hard"
        target = data.y_soft(b, hard=hard)
        logp = F.log_softmax(logits, dim=-1)
        per_tok = (-(target * logp).sum(-1)).mean(2)
    return (per_tok * m).sum() / m.sum()


def train_one(data: Data, feature: str, loss: str, n_steps: int, tr: torch.Tensor, va: EvalSet,
              max_epochs: int, patience: int, seed: int, tag: str):
    torch.manual_seed(seed)
    cfg = WIN_CFG
    n_feat_ids = 16 if feature == "both" else 8
    init_kwargs = {"horizon": data.H, "n_hidden_steps": n_steps, "hidden": cfg["hidden"],
                   "depth": cfg["depth"], "dropout": cfg["dropout"], "topk": n_feat_ids}
    model = TokenExpertPredictor(**init_kwargs).to(data.device)
    mean, std = data.hid_stats(tr, n_steps)
    model.hid_mean.copy_(mean)
    model.hid_std.copy_(std)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    gen = torch.Generator(device=data.device).manual_seed(seed)
    best_ap, best_state, best_epoch, best_tok, since = -1.0, None, -1, None, 0
    hist = {"train_loss": [], "val_ap_mean_over_tokens": [], "epoch_time_s": []}
    for epoch in range(max_epochs):
        model.train()
        t0 = time.time()
        perm = tr[torch.randperm(len(tr), device=data.device, generator=gen)]
        tot = torch.zeros((), device=data.device)
        bs = cfg["batch_size"]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            logits = model(*data.x(b, n_steps, feature))
            l = loss_fn(logits, data, b, loss)
            l.backward()
            opt.step()
            tot += l.detach() * len(b)
        aps = eval_ap(model, data, va, n_steps, feature)
        ap = float(np.mean(aps))
        dt = time.time() - t0
        hist["train_loss"].append(float(tot) / len(tr))
        hist["val_ap_mean_over_tokens"].append(ap)
        hist["epoch_time_s"].append(dt)
        print(f"  [{tag}] epoch {epoch+1} loss={hist['train_loss'][-1]:.4f} val_ap={ap:.4f} "
              f"per_token={[round(a, 3) for a in aps]} ({dt:.0f}s)", flush=True)
        if ap > best_ap:
            best_ap, best_state, best_epoch, best_tok, since = ap, copy.deepcopy(model.state_dict()), epoch, aps, 0
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(best_state)
    hist.update(best_epoch=best_epoch + 1, n_epochs_run=len(hist["train_loss"]), best_val_ap=best_ap,
                best_val_ap_per_token=best_tok, n_params=sum(p.numel() for p in model.parameters()))
    return model, hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-workload", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--val-select-n", type=int, default=60000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    H, dev = args.H, args.device
    names = token_names(H)
    t_start = time.time()

    arrays = load_cache(args.cache_root, H, args.max_per_workload)
    tr_np, va_np, te_np = request_grouped_split(arrays["rid"], seed=0)
    keep = arrays["nrows"] >= H
    tr_np, va_np, te_np = tr_np[keep[tr_np]], va_np[keep[va_np]], te_np[keep[te_np]]
    print(f"H={H} train={len(tr_np)} val={len(va_np)} test={len(te_np)}", flush=True)
    data = Data(arrays, H, dev)
    del arrays

    tr = torch.from_numpy(tr_np).to(dev)
    te_idx = torch.from_numpy(te_np).to(dev)
    rng = np.random.RandomState(0)
    va_sel = torch.from_numpy(np.sort(rng.choice(va_np, size=min(args.val_select_n, len(va_np)), replace=False))).to(dev)
    va = EvalSet(data, va_sel)
    te = EvalSet(data, te_idx)

    # n_hidden_steps: same choice already made for the deployed model (1 for
    # H=1, H for H>=2) -- not re-screened here, only feature/loss.
    n_steps = 1 if H == 1 else H
    max_epochs = 2 if args.smoke else args.max_epochs

    variants = [
        ("current_bce", "current", "bce"),      # reproduces the deployed recipe on the fixed cache
        ("lastacc_bce", "lastacc", "bce"),       # fix #1 alone
        ("lastacc_listwise_hard", "lastacc", "listwise_hard"),   # fix #1 + #2 (uniform target)
        ("lastacc_listwise_soft", "lastacc", "listwise_soft"),   # fix #1 + #2 (router-weight target)
        ("both_bce", "both", "bce"),             # current+lastacc concatenated, in case they're complementary
    ]
    if args.smoke:
        variants = variants[:2]

    res: dict = {"H": H, "tokens": names, "n_steps": n_steps, "config": WIN_CFG, "runs": {}}
    for tag, feature, loss in variants:
        model, hist = train_one(data, feature, loss, n_steps, tr, va, max_epochs, args.patience, 0, tag)
        t_aps = eval_ap(model, data, te, n_steps, feature)
        res["runs"][tag] = {"feature": feature, "loss": loss, **{k: v for k, v in hist.items() if k not in
                            ("train_loss", "val_ap_mean_over_tokens", "epoch_time_s")},
                            "test_ap_per_token": dict(zip(names, t_aps)),
                            "test_ap_mean_over_tokens": float(np.mean(t_aps))}
        print(f"==> [{tag}] val_ap={hist['best_val_ap']:.4f} test_ap={float(np.mean(t_aps)):.4f} "
              f"test_per_token={[round(a,4) for a in t_aps]}", flush=True)
        del model
        torch.cuda.empty_cache()

    res["wall_time_s"] = time.time() - t_start
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

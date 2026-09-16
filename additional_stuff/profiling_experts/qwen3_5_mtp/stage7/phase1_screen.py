"""Decision 7k Phase 1: cheap-extras screening for the per-token models.

Variants, each screened on H=1 and H=4 against the v1 baseline (no extras,
constant lr, no label smoothing):
  1a extra inputs (added alone, then combined if more than one helps):
     history   -- prior 3 iterations' bonus-token routing, multi-hot
     draft_ids -- the proposed draft token ids, embedded
     drafter_topk -- the drafter's own top-8 guess per step, multi-hot
  1b training tweaks (applied on top of the 1a winner):
     --lr-schedule cosine (1-epoch linear warmup then cosine decay to 0)
     --label-smoothing 0.1
  1c ensemble: pass --seeds 0,1,2 with no extras/constant lr/no smoothing to
     train the v1 config 3x and report the ensemble (mean-logit) test AP
     alongside each individual seed's -- an upper-bound check, not adopted
     as a shipped model.

Reuses stage7.horizon_models for the label mask, GPU AP (cross-checked
against sklearn there), coverage, and the request-grouped split so results
are directly comparable to the v1 numbers. Does not modify horizon_models.py
or token_predictor.py -- this is a screening tool, not the production
training path.

Usage:
  python -m stage7.phase1_screen --cache-root DIR --H 1 --device cuda:0 \
      --out OUT.json [--extras history,draft_ids,drafter_topk]
      [--lr-schedule cosine] [--label-smoothing 0.1] [--seeds 0,1,2]
      [--max-per-workload N] [--max-epochs 30] [--patience 3]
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.tune import request_grouped_split  # noqa: E402
from stage7.horizon_models import (  # noqa: E402
    L,
    E,
    TOKEN_M,
    WORKLOADS,
    ap_per_layer,
    coverage,
    metrics,
    token_names,
)

V1_CFG = {"hidden": 4096, "depth": 3, "dropout": 0.1, "lr": 3e-4, "batch_size": 512, "weight_decay": 0.0}
HISTORY_WINDOW = 3
VOCAB_SIZE = 260_000
EMBED_DIM = 64


def load_cache_ext(cache_root: str, H: int, max_per_workload: int | None) -> dict:
    keys = ("bonus", "draft", "nrows", "hid", "cur", "rid", "wl", "lacc",
            "hist", "hist_len", "dids", "dtopk")
    parts: dict[str, list] = {k: [] for k in keys}
    for wl in WORKLOADS:
        d = os.path.join(cache_root, wl)
        sl = slice(None, max_per_workload)
        parts["bonus"].append(np.load(os.path.join(d, "bonus_topk.npy"), mmap_mode="r")[sl])
        parts["draft"].append(np.load(os.path.join(d, "draft_topk.npy"), mmap_mode="r")[sl, :H])
        parts["nrows"].append(np.load(os.path.join(d, "n_draft_rows.npy"))[sl])
        parts["hid"].append(np.load(os.path.join(d, "drafter_hidden.npy"), mmap_mode="r")[sl, :H])
        parts["cur"].append(np.load(os.path.join(d, "current_topk.npy"), mmap_mode="r")[sl])
        rid = np.load(os.path.join(d, "request_id.npy"))[sl]
        parts["rid"].append(rid)
        parts["wl"].append(np.full(len(rid), wl))
        parts["lacc"].append(np.load(os.path.join(d, "label_num_accepted.npy"))[sl])
        parts["hist"].append(np.load(os.path.join(d, "history_topk.npy"), mmap_mode="r")[sl])
        parts["hist_len"].append(np.load(os.path.join(d, "history_len.npy"))[sl])
        parts["dids"].append(np.load(os.path.join(d, "draft_token_ids.npy"), mmap_mode="r")[sl, :H])
        parts["dtopk"].append(np.load(os.path.join(d, "drafter_topk.npy"), mmap_mode="r")[sl, :H])
    return {k: np.concatenate(v) for k, v in parts.items()}


class ExtendedPredictor(nn.Module):
    def __init__(self, horizon: int, n_hidden_steps: int, hidden: int, depth: int, dropout: float,
                 use_history: bool, use_draft_ids: bool, use_drafter_topk: bool,
                 drafter_dim: int = 2048, num_layers: int = L, num_experts: int = E, topk: int = 8):
        super().__init__()
        self.horizon = horizon
        self.n_tokens = 1 + horizon
        self.n_hidden_steps = n_hidden_steps
        self.num_layers, self.num_experts = num_layers, num_experts
        self.use_history, self.use_draft_ids, self.use_drafter_topk = use_history, use_draft_ids, use_drafter_topk
        self.register_buffer("hid_mean", torch.zeros(n_hidden_steps * drafter_dim))
        self.register_buffer("hid_std", torch.ones(n_hidden_steps * drafter_dim))
        in_dim = n_hidden_steps * drafter_dim + num_layers * num_experts
        if use_history:
            in_dim += HISTORY_WINDOW * num_layers * num_experts
        if use_draft_ids:
            self.embed = nn.Embedding(VOCAB_SIZE, EMBED_DIM)
            in_dim += horizon * EMBED_DIM
        if use_drafter_topk:
            in_dim += horizon * num_experts
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, self.n_tokens * num_layers * num_experts))
        self.net = nn.Sequential(*layers)

    def forward(self, drafter_hidden, current_topk, history_topk=None, draft_ids=None, drafter_topk=None):
        b = drafter_hidden.shape[0]
        parts = [(drafter_hidden.reshape(b, -1).float() - self.hid_mean) / self.hid_std]
        mh = torch.zeros(b, self.num_layers, self.num_experts, device=drafter_hidden.device)
        mh.scatter_(2, current_topk.long(), 1.0)
        parts.append(mh.reshape(b, -1))
        if self.use_history:
            n, w, l, k = history_topk.shape
            hmh = torch.zeros(n, w, l, self.num_experts, device=drafter_hidden.device)
            hmh.scatter_(3, history_topk.long(), 1.0)
            parts.append(hmh.reshape(n, -1))
        if self.use_draft_ids:
            parts.append(self.embed(draft_ids.long()).reshape(b, -1))
        if self.use_drafter_topk:
            n, h, k = drafter_topk.shape
            dmh = torch.zeros(n, h, self.num_experts, device=drafter_hidden.device)
            dmh.scatter_(2, drafter_topk.long(), 1.0)
            parts.append(dmh.reshape(n, -1))
        out = self.net(torch.cat(parts, dim=1))
        return out.view(b, self.n_tokens, self.num_layers, self.num_experts)


class Data:
    def __init__(self, arrays: dict, H: int, device: str):
        self.H, self.T, self.device = H, 1 + H, device
        self.hid = torch.from_numpy(np.ascontiguousarray(arrays["hid"])).to(device)
        self.cur = torch.from_numpy(np.ascontiguousarray(arrays["cur"])).to(device)
        lab = np.concatenate([arrays["bonus"][:, None], arrays["draft"]], axis=1)
        self.lab = torch.from_numpy(np.ascontiguousarray(lab)).to(device)
        lacc = torch.from_numpy(arrays["lacc"].astype(np.int64)).to(device)
        self.mask = lacc[:, None] >= torch.arange(self.T, device=device)[None, :]
        self.hist = torch.from_numpy(np.ascontiguousarray(arrays["hist"])).to(device)
        self.dids = torch.from_numpy(np.ascontiguousarray(arrays["dids"])).to(device)
        # uint16 (drafter_topk's on-disk dtype) has no CUDA indexing kernel; widen at load.
        self.dtopk = torch.from_numpy(np.ascontiguousarray(arrays["dtopk"]).astype(np.int64)).to(device)

    def x(self, idx, n_steps, use_history, use_draft_ids, use_drafter_topk):
        h = self.hid[idx, :n_steps]
        c = self.cur[idx]
        hist = self.hist[idx] if use_history else None
        dids = self.dids[idx, :self.H] if use_draft_ids else None
        dtopk = self.dtopk[idx, :self.H] if use_drafter_topk else None
        return h, c, hist, dids, dtopk

    def y(self, idx):
        out = torch.zeros(len(idx), self.T, L, E, device=self.device)
        return out.scatter_(3, self.lab[idx].long(), 1.0)

    def token_rows(self, idx, j):
        return idx[self.mask[idx, j]]

    def y_token(self, idx, j, chunk=32768):
        parts = []
        for i in range(0, len(idx), chunk):
            b = idx[i:i + chunk]
            parts.append(torch.zeros(len(b), L, E, dtype=torch.bool, device=self.device)
                         .scatter_(2, self.lab[b, j].long(), True).cpu())
        return torch.cat(parts)

    def hid_stats(self, idx, n_steps, chunk=65536):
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
def score_token(model, data: Data, rows, j, n_steps, extras, bs=4096):
    model.eval()
    outs = []
    for i in range(0, len(rows), bs):
        b = rows[i:i + bs]
        h, c, hist, dids, dtopk = data.x(b, n_steps, *extras)
        outs.append(model(h, c, hist, dids, dtopk)[:, j].cpu())
    return torch.cat(outs)


def eval_ap(model, data: Data, ev: EvalSet, n_steps, extras):
    return [float(np.mean(ap_per_layer(score_token(model, data, ev.rows[j], j, n_steps, extras), ev.y[j], data.device)))
            for j in range(data.T)]


def train_one(data: Data, cfg: dict, n_steps: int, extras: tuple, tr, va: EvalSet,
              max_epochs: int, patience: int, seed: int, lr_schedule: str, label_smoothing: float, tag: str):
    torch.manual_seed(seed)
    init_kwargs = {"horizon": data.H, "n_hidden_steps": n_steps, "hidden": cfg["hidden"], "depth": cfg["depth"],
                   "dropout": cfg["dropout"], "use_history": extras[0], "use_draft_ids": extras[1],
                   "use_drafter_topk": extras[2]}
    model = ExtendedPredictor(**init_kwargs).to(data.device)
    mean, std = data.hid_stats(tr, n_steps)
    model.hid_mean.copy_(mean)
    model.hid_std.copy_(std)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = None
    if lr_schedule == "cosine":
        warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=1)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs - 1, eta_min=0.0)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [warmup, cosine], milestones=[1])
    gen = torch.Generator(device=data.device).manual_seed(seed)
    best_ap, best_state, best_epoch, best_tok, since = -1.0, None, -1, None, 0
    hist_out = {"train_loss": [], "val_ap_mean_over_tokens": [], "epoch_time_s": [], "lr": []}
    for epoch in range(max_epochs):
        model.train()
        t0 = time.time()
        perm = tr[torch.randperm(len(tr), device=data.device, generator=gen)]
        tot = torch.zeros((), device=data.device)
        bs = cfg["batch_size"]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            m = data.mask[b].float()
            opt.zero_grad(set_to_none=True)
            h, c, hi, di, dt = data.x(b, n_steps, *extras)
            logits = model(h, c, hi, di, dt)
            y = data.y(b)
            if label_smoothing > 0:
                y = y * (1 - label_smoothing) + 0.5 * label_smoothing
            per_tok = F.binary_cross_entropy_with_logits(logits, y, reduction="none").mean((2, 3))
            loss = (per_tok * m).sum() / m.sum()
            loss.backward()
            opt.step()
            tot += loss.detach() * len(b)
        if sched is not None:
            sched.step()
        aps = eval_ap(model, data, va, n_steps, extras)
        ap = float(np.mean(aps))
        dt_s = time.time() - t0
        hist_out["train_loss"].append(float(tot) / len(tr))
        hist_out["val_ap_mean_over_tokens"].append(ap)
        hist_out["epoch_time_s"].append(dt_s)
        hist_out["lr"].append(opt.param_groups[0]["lr"])
        print(f"  [{tag}] epoch {epoch+1} loss={hist_out['train_loss'][-1]:.4f} val_ap={ap:.4f} "
              f"lr={opt.param_groups[0]['lr']:.2e} per_token={[round(a, 3) for a in aps]} ({dt_s:.0f}s)", flush=True)
        if ap > best_ap:
            best_ap, best_state, best_epoch, best_tok, since = ap, copy.deepcopy(model.state_dict()), epoch, aps, 0
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(best_state)
    hist_out.update(best_epoch=best_epoch + 1, n_epochs_run=len(hist_out["train_loss"]), best_val_ap=best_ap,
                    best_val_ap_per_token=best_tok, n_params=sum(p.numel() for p in model.parameters()))
    return model, init_kwargs, hist_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extras", default="", help="comma list of: history,draft_ids,drafter_topk")
    ap.add_argument("--lr-schedule", default="constant", choices=["constant", "cosine"])
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--max-per-workload", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--val-select-n", type=int, default=60000)
    args = ap.parse_args()
    H, dev = args.H, args.device
    names = token_names(H)
    extra_set = set(x for x in args.extras.split(",") if x)
    extras = ("history" in extra_set, "draft_ids" in extra_set, "drafter_topk" in extra_set)
    seeds = [int(s) for s in args.seeds.split(",")]
    tag = f"H{H}_extras={args.extras or 'none'}_lr={args.lr_schedule}_ls={args.label_smoothing}"
    t_start = time.time()

    arrays = load_cache_ext(args.cache_root, H, args.max_per_workload)
    n_all = len(arrays["rid"])
    tr_np, va_np, te_np = request_grouped_split(arrays["rid"], seed=0)
    keep = arrays["nrows"] >= H
    tr_np, va_np, te_np = tr_np[keep[tr_np]], va_np[keep[va_np]], te_np[keep[te_np]]
    print(f"{tag}: n_all={n_all} kept={int(keep.sum())} train={len(tr_np)} val={len(va_np)} test={len(te_np)}", flush=True)
    data = Data(arrays, H, dev)
    del arrays

    tr = torch.from_numpy(tr_np).to(dev)
    te_idx = torch.from_numpy(te_np).to(dev)
    rng = np.random.RandomState(0)
    va_sel = torch.from_numpy(np.sort(rng.choice(va_np, size=min(args.val_select_n, len(va_np)), replace=False))).to(dev)
    va = EvalSet(data, va_sel)
    te = EvalSet(data, te_idx)

    res = {"tag": tag, "H": H, "extras": list(extra_set), "lr_schedule": args.lr_schedule,
           "label_smoothing": args.label_smoothing, "seeds": seeds, "runs": []}
    seed_models = []
    for s in seeds:
        model, kw, h = train_one(data, V1_CFG, H, extras, tr, va, args.max_epochs, args.patience, s,
                                  args.lr_schedule, args.label_smoothing, f"{tag}_seed{s}")
        res["runs"].append({"seed": s, **{k: v for k, v in h.items() if k != "lr"}})
        seed_models.append(model)
        print(f"==> [{tag}] seed={s} best_val_ap={h['best_val_ap']:.4f} params={h['n_params']/1e6:.1f}M "
              f"epoch {h['best_epoch']}/{h['n_epochs_run']}", flush=True)

    per_seed_test = []
    per_token_scores = [[] for _ in range(data.T)]
    for model in seed_models:
        aps = eval_ap(model, data, te, H, extras)
        # recompute using full test rows (eval_ap already uses te, fine) -- but we also need raw
        # scores per token for the ensemble; reuse score_token here.
        scores = [score_token(model, data, te.rows[j], j, H, extras) for j in range(data.T)]
        for j in range(data.T):
            per_token_scores[j].append(scores[j])
        per_seed_test.append(aps)
    res["per_seed_test_ap_per_token"] = {f"seed{s}": dict(zip(names, aps)) for s, aps in zip(seeds, per_seed_test)}
    res["per_seed_test_ap_mean"] = {f"seed{s}": float(np.mean(aps)) for s, aps in zip(seeds, per_seed_test)}

    ens_per_token = {}
    if len(seeds) > 1:
        for j in range(data.T):
            avg = torch.stack(per_token_scores[j], dim=0).mean(0)
            ens_per_token[names[j]] = float(np.mean(ap_per_layer(avg, te.y[j], dev)))
        res["ensemble_test_ap_per_token"] = ens_per_token
        res["ensemble_test_ap_mean"] = float(np.mean(list(ens_per_token.values())))
        print(f"[{tag}] ENSEMBLE test AP mean={res['ensemble_test_ap_mean']:.4f} per_token={ens_per_token}", flush=True)

    # primary reported model = last-trained seed (seeds[0] if single-seed screening)
    main_scores = {names[j]: metrics(per_token_scores[j][-1], te.y[j], dev) for j in range(data.T)}
    res["main_seed"] = seeds[-1]
    res["main_test"] = {"per_token": {k: {kk: vv for kk, vv in v.items() if kk != "ap_per_layer"} for k, v in main_scores.items()},
                        "ap_mean_over_tokens": float(np.mean([v["ap_mean"] for v in main_scores.values()]))}
    print(f"[{tag}] MAIN (seed {seeds[-1]}) test per-token AP={[round(main_scores[n]['ap_mean'], 4) for n in names]} "
          f"mean={res['main_test']['ap_mean_over_tokens']:.4f}", flush=True)

    res["wall_time_s"] = time.time() - t_start
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"wrote -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

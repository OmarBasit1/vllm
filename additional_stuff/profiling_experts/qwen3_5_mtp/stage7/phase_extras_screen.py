"""Code-review follow-up round 2 (2026-09-16): re-test the extra input
features that Phase 1 screened against STALE data, plus the "all accepted
rows" idea, against the NEW adopted baseline (`last_accepted_topk` + BCE).

Why re-test at all -- Phase 1's negative results are not trustworthy:
  * draft_ids  -- Phase 1 fed it `draft_token_ids` read one iteration too
                  early; those ids matched the real drafts 0.35% of the time.
                  Effectively it screened noise.
  * history    -- Phase 1's `history_topk` was built from bonus rows only,
                  i.e. carried the same staleness that `last_accepted_topk`
                  just fixed (-0.0056 at H=1 may have been measuring that).
Both are corrected in horizon_cache_v3. The third variant is new:
  * allacc     -- use EVERY real token of iteration t-1 (bonus + all accepted
                  drafts, up to 5 rows) instead of only the last one. The
                  adopted fix uses a single row; this asks whether the rest
                  of the chunk's routing adds anything.

  * target_hidden -- the TARGET model's final-layer (post-norm) hidden state
                  for the last real token of iteration t-1. This is the very
                  tensor the drafter consumes (`target_hidden_states`), so it
                  is free at inference. NOT the same thing as the `gate_input`
                  Session 12 rejected: that was layer 39's ROUTER INPUT
                  (mid-layer), this is the model's final output. Measured
                  correlation with the drafter's own step-0 state is 0.57, so
                  it carries substantial independent signal.

Baseline here is `lastacc` (the ADOPTED feature), not `current_topk`, so a
"+x" in this screen is a gain on top of the fix already accepted. Same
recipe, split, masking and metric as phase_review_screen.py, so numbers are
directly comparable to that run's table.

Variants are '+'-joined feature sets, e.g. `draft_ids+target_hidden`, so a
combination that has only been screened one-feature-at-a-time can be
confirmed jointly rather than assumed additive. `lastacc` alone is the
baseline and must always be included.

Usage:
  python -m stage7.phase_extras_screen --cache-root DIR --H 1 --device cuda:0 \
      --out OUT.json [--variants lastacc,draft_ids,draft_ids+target_hidden] [--smoke]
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
    L, E, WORKLOADS, ap_per_layer, token_names,
)

WIN_CFG = {"hidden": 4096, "depth": 3, "dropout": 0.1, "lr": 3e-4, "batch_size": 512, "weight_decay": 0.0}
HISTORY_WINDOW = 3
PREV_ROWS = 5           # bonus + up to 4 accepted drafts
VOCAB_SIZE = 260_000
EMBED_DIM = 64
ALL_FEATURES = ("draft_ids", "history", "allacc", "target_hidden", "soft_w", "tail32")
TAIL_RANKS = 24      # probs ranks 9..32; ids for these are NOT in the corpus


def load_cache(cache_root: str, H: int, max_per_workload: int | None) -> dict:
    keys = ("bonus", "draft", "nrows", "hid", "lastacc", "prevacc", "n_prevacc",
            "hist", "dids", "thid", "lastw", "lastp", "rid", "wl", "lacc")
    parts: dict[str, list] = {k: [] for k in keys}
    for wl in WORKLOADS:
        d = os.path.join(cache_root, wl)
        sl = slice(None, max_per_workload)
        g = lambda n, mm=True: np.load(os.path.join(d, n), mmap_mode="r" if mm else None)  # noqa: E731
        parts["bonus"].append(g("bonus_topk.npy")[sl])
        parts["draft"].append(g("draft_topk.npy")[sl, :H])
        parts["nrows"].append(g("n_draft_rows.npy", False)[sl])
        parts["hid"].append(g("drafter_hidden.npy")[sl, :H])
        parts["lastacc"].append(g("last_accepted_topk.npy")[sl])
        parts["prevacc"].append(g("prev_accepted_topk.npy")[sl])
        parts["n_prevacc"].append(g("n_prev_accepted.npy", False)[sl])
        parts["hist"].append(g("history_topk.npy")[sl])
        parts["dids"].append(g("draft_token_ids.npy")[sl, :H])
        parts["thid"].append(g("target_hidden.npy")[sl])
        parts["lastw"].append(g("last_accepted_weights.npy")[sl])
        parts["lastp"].append(g("last_accepted_probs.npy")[sl])
        rid = g("request_id.npy", False)[sl]
        parts["rid"].append(rid)
        parts["wl"].append(np.full(len(rid), wl))
        parts["lacc"].append(g("label_num_accepted.npy", False)[sl])
    return {k: np.concatenate(v) for k, v in parts.items()}


class ExtrasPredictor(nn.Module):
    """v1 trunk + one optional extra feature. `routing_rows` is how many
    (40,8) routing blocks feed the multi-hot input: 1 for the adopted
    last_accepted_topk, PREV_ROWS for the all-accepted variant."""

    def __init__(self, horizon: int, n_hidden_steps: int, hidden: int, depth: int, dropout: float,
                 routing_rows: int = 1, use_history: bool = False, use_draft_ids: bool = False,
                 use_target_hidden: bool = False, use_soft_w: bool = False,
                 use_tail32: bool = False,
                 drafter_dim: int = 2048, num_layers: int = L, num_experts: int = E):
        super().__init__()
        self.horizon, self.n_tokens = horizon, 1 + horizon
        self.n_hidden_steps = n_hidden_steps
        self.num_layers, self.num_experts = num_layers, num_experts
        self.routing_rows = routing_rows
        self.use_history, self.use_draft_ids = use_history, use_draft_ids
        self.use_target_hidden = use_target_hidden
        self.use_soft_w, self.use_tail32 = use_soft_w, use_tail32
        self.register_buffer("hid_mean", torch.zeros(n_hidden_steps * drafter_dim))
        self.register_buffer("hid_std", torch.ones(n_hidden_steps * drafter_dim))
        # target_hidden gets its own z-score buffers: it is a different tensor
        # from the drafter state (corr ~0.57) with its own scale.
        self.register_buffer("thid_mean", torch.zeros(drafter_dim))
        self.register_buffer("thid_std", torch.ones(drafter_dim))
        self.register_buffer("tail_mean", torch.zeros(num_layers * TAIL_RANKS))
        self.register_buffer("tail_std", torch.ones(num_layers * TAIL_RANKS))
        in_dim = n_hidden_steps * drafter_dim + routing_rows * num_layers * num_experts
        if use_target_hidden:
            in_dim += drafter_dim
        if use_tail32:
            in_dim += num_layers * TAIL_RANKS
        if use_history:
            in_dim += HISTORY_WINDOW * num_layers * num_experts
        if use_draft_ids:
            self.embed = nn.Embedding(VOCAB_SIZE, EMBED_DIM)
            in_dim += horizon * EMBED_DIM
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, self.n_tokens * num_layers * num_experts))
        self.net = nn.Sequential(*layers)

    def forward(self, drafter_hidden, routing, history=None, draft_ids=None, target_hidden=None,
                soft_w=None, tail32=None):
        b = drafter_hidden.shape[0]
        parts = [(drafter_hidden.reshape(b, -1).float() - self.hid_mean) / self.hid_std]
        if self.use_target_hidden:
            parts.append((target_hidden.float() - self.thid_mean) / self.thid_std)
        # routing: (B, rows, 40, 8) ids -> (B, rows, 40, 256) multi-hot.
        # Padding rows are all-zero ids, which set expert 0; mask them out so
        # a short chunk is not indistinguishable from one routed to expert 0.
        r = routing if routing.dim() == 4 else routing[:, None]
        mh = torch.zeros(b, r.shape[1], self.num_layers, self.num_experts, device=r.device)
        if self.use_soft_w:
            # Soft: place the router's actual top-8 weights instead of 1.0, so
            # the model sees how confident that routing was, not just which
            # experts won.
            w = soft_w if soft_w.dim() == 4 else soft_w[:, None]
            mh.scatter_(3, r.long(), w.float())
        else:
            mh.scatter_(3, r.long(), 1.0)
        parts.append(mh.reshape(b, -1))
        if self.use_tail32:
            parts.append((tail32.reshape(b, -1).float() - self.tail_mean) / self.tail_std)
        if self.use_history:
            hmh = torch.zeros(b, history.shape[1], self.num_layers, self.num_experts, device=r.device)
            hmh.scatter_(3, history.long(), 1.0)
            parts.append(hmh.reshape(b, -1))
        if self.use_draft_ids:
            parts.append(self.embed(draft_ids.long()).reshape(b, -1))
        return self.net(torch.cat(parts, dim=1)).view(b, self.n_tokens, self.num_layers, self.num_experts)


class Data:
    def __init__(self, arrays: dict, H: int, device: str):
        self.H, self.T, self.device = H, 1 + H, device
        self.hid = torch.from_numpy(np.ascontiguousarray(arrays["hid"])).to(device)
        self.lastacc = torch.from_numpy(np.ascontiguousarray(arrays["lastacc"])).to(device)
        self.hist = torch.from_numpy(np.ascontiguousarray(arrays["hist"])).to(device)
        self.dids = torch.from_numpy(np.ascontiguousarray(arrays["dids"])).to(device)
        self.thid = torch.from_numpy(np.ascontiguousarray(arrays["thid"])).to(device)
        self.lastw = torch.from_numpy(np.ascontiguousarray(arrays["lastw"])).to(device)
        # ranks 9..32 only: ranks 1-8 are already represented by lastw/lastacc
        self.tail = torch.from_numpy(np.ascontiguousarray(arrays["lastp"][:, :, 8:])).to(device)
        lab = np.concatenate([arrays["bonus"][:, None], arrays["draft"]], axis=1)
        self.lab = torch.from_numpy(np.ascontiguousarray(lab)).to(device)
        lacc = torch.from_numpy(arrays["lacc"].astype(np.int64)).to(device)
        self.mask = lacc[:, None] >= torch.arange(self.T, device=device)[None, :]
        # prev_accepted: zero out padding rows' ids so they contribute an
        # all-zero multi-hot block rather than a spurious expert-0 hit.
        pa = np.ascontiguousarray(arrays["prevacc"])
        npa = arrays["n_prevacc"].astype(np.int64)
        row_ok = np.arange(PREV_ROWS)[None, :] < npa[:, None]
        self.prevacc = torch.from_numpy(pa).to(device)
        self.prev_row_ok = torch.from_numpy(row_ok).to(device)

    def routing(self, idx: torch.Tensor, feats: frozenset) -> torch.Tensor:
        if "allacc" in feats:
            r = self.prevacc[idx].long()
            return r * self.prev_row_ok[idx][:, :, None, None].long()
        return self.lastacc[idx]

    def x(self, idx: torch.Tensor, n_steps: int, feats: frozenset):
        hist = self.hist[idx] if "history" in feats else None
        dids = self.dids[idx, :self.H] if "draft_ids" in feats else None
        thid = self.thid[idx] if "target_hidden" in feats else None
        sw = self.lastw[idx] if "soft_w" in feats else None
        tail = self.tail[idx] if "tail32" in feats else None
        return self.hid[idx, :n_steps], self.routing(idx, feats), hist, dids, thid, sw, tail

    def tail_stats(self, idx: torch.Tensor, chunk: int = 65536):
        d = self.tail.shape[1] * self.tail.shape[2]
        s = torch.zeros(d, dtype=torch.float64, device=self.device)
        s2 = torch.zeros_like(s)
        for i in range(0, len(idx), chunk):
            h = self.tail[idx[i:i + chunk]].reshape(-1, d).double()
            s += h.sum(0)
            s2 += (h * h).sum(0)
        mean = s / len(idx)
        std = (s2 / len(idx) - mean * mean).clamp(min=0).sqrt().clamp(min=1e-6)
        return mean.float(), std.float()

    def thid_stats(self, idx: torch.Tensor, chunk: int = 65536):
        s = torch.zeros(self.thid.shape[1], dtype=torch.float64, device=self.device)
        s2 = torch.zeros_like(s)
        for i in range(0, len(idx), chunk):
            h = self.thid[idx[i:i + chunk]].double()
            s += h.sum(0)
            s2 += (h * h).sum(0)
        mean = s / len(idx)
        std = (s2 / len(idx) - mean * mean).clamp(min=0).sqrt().clamp(min=1e-6)
        return mean.float(), std.float()

    def y(self, idx: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(len(idx), self.T, L, E, device=self.device)
        return out.scatter_(3, self.lab[idx].long(), 1.0)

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
def score_token(model, data: Data, rows, j, n_steps, feats, bs=4096):
    model.eval()
    return torch.cat([model(*data.x(rows[i:i + bs], n_steps, feats))[:, j].cpu()
                      for i in range(0, len(rows), bs)])


def eval_ap(model, data: Data, ev: EvalSet, n_steps, feats) -> list[float]:
    return [float(np.mean(ap_per_layer(score_token(model, data, ev.rows[j], j, n_steps, feats),
                                       ev.y[j], data.device))) for j in range(data.T)]


def train_one(data: Data, feats: frozenset, n_steps: int, tr, va: EvalSet,
              max_epochs: int, patience: int, seed: int, tag: str):
    torch.manual_seed(seed)
    model = ExtrasPredictor(horizon=data.H, n_hidden_steps=n_steps, hidden=WIN_CFG["hidden"],
                            depth=WIN_CFG["depth"], dropout=WIN_CFG["dropout"],
                            routing_rows=PREV_ROWS if "allacc" in feats else 1,
                            use_history="history" in feats,
                            use_draft_ids="draft_ids" in feats,
                            use_target_hidden="target_hidden" in feats,
                            use_soft_w="soft_w" in feats,
                            use_tail32="tail32" in feats).to(data.device)
    mean, std = data.hid_stats(tr, n_steps)
    model.hid_mean.copy_(mean)
    model.hid_std.copy_(std)
    if "target_hidden" in feats:
        tmean, tstd = data.thid_stats(tr)
        model.thid_mean.copy_(tmean)
        model.thid_std.copy_(tstd)
    if "tail32" in feats:
        tlm, tls = data.tail_stats(tr)
        model.tail_mean.copy_(tlm)
        model.tail_std.copy_(tls)
    opt = torch.optim.Adam(model.parameters(), lr=WIN_CFG["lr"], weight_decay=WIN_CFG["weight_decay"])
    gen = torch.Generator(device=data.device).manual_seed(seed)
    best_ap, best_state, best_epoch, best_tok, since = -1.0, None, -1, None, 0
    hist = {"val_ap_mean_over_tokens": []}
    for epoch in range(max_epochs):
        model.train()
        t0 = time.time()
        perm = tr[torch.randperm(len(tr), device=data.device, generator=gen)]
        tot = torch.zeros((), device=data.device)
        bs = WIN_CFG["batch_size"]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            m = data.mask[b].float()
            opt.zero_grad(set_to_none=True)
            per_tok = F.binary_cross_entropy_with_logits(
                model(*data.x(b, n_steps, feats)), data.y(b), reduction="none").mean((2, 3))
            loss = (per_tok * m).sum() / m.sum()
            loss.backward()
            opt.step()
            tot += loss.detach() * len(b)
        aps = eval_ap(model, data, va, n_steps, feats)
        ap = float(np.mean(aps))
        hist["val_ap_mean_over_tokens"].append(ap)
        print(f"  [{tag}] epoch {epoch+1} loss={float(tot)/len(tr):.4f} val_ap={ap:.4f} "
              f"per_token={[round(a, 3) for a in aps]} ({time.time()-t0:.0f}s)", flush=True)
        if ap > best_ap:
            best_ap, best_state, best_epoch, best_tok, since = ap, copy.deepcopy(model.state_dict()), epoch, aps, 0
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(best_state)
    hist.update(best_epoch=best_epoch + 1, n_epochs_run=len(hist["val_ap_mean_over_tokens"]),
                best_val_ap=best_ap, best_val_ap_per_token=best_tok,
                n_params=sum(p.numel() for p in model.parameters()))
    return model, hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="lastacc,soft_w,soft_w+tail32,draft_ids+soft_w")
    ap.add_argument("--max-per-workload", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--val-select-n", type=int, default=60000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    H, dev = args.H, args.device
    names = token_names(H)
    t_start = time.time()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    # Each variant is a '+'-joined feature set; "lastacc" means the baseline
    # (no extra features on top of the adopted last_accepted_topk routing).
    parsed: dict[str, frozenset] = {}
    for v in variants:
        feats = frozenset(f for f in v.split("+") if f and f != "lastacc")
        bad = feats - set(ALL_FEATURES)
        if bad:
            raise SystemExit(f"unknown features {sorted(bad)} in '{v}'; valid: {ALL_FEATURES}")
        parsed[v] = feats
    if "lastacc" not in parsed:
        # Allowed so variants can be split across GPUs. The H=1 baseline has
        # reproduced at exactly 0.7097 test AP on three independent runs
        # (caches v3/v4/v5), so a run without it reports absolute numbers and
        # the delta is taken against that constant offline.
        print("NOTE: no 'lastacc' in this run -- absolute test AP only, no deltas", flush=True)

    arrays = load_cache(args.cache_root, H, args.max_per_workload)
    tr_np, va_np, te_np = request_grouped_split(arrays["rid"], seed=0)
    keep = arrays["nrows"] >= H
    tr_np, va_np, te_np = tr_np[keep[tr_np]], va_np[keep[va_np]], te_np[keep[te_np]]
    print(f"H={H} train={len(tr_np)} val={len(va_np)} test={len(te_np)} variants={variants}", flush=True)
    data = Data(arrays, H, dev)
    del arrays

    tr = torch.from_numpy(tr_np).to(dev)
    rng = np.random.RandomState(0)
    va_sel = torch.from_numpy(np.sort(rng.choice(va_np, size=min(args.val_select_n, len(va_np)),
                                                 replace=False))).to(dev)
    va = EvalSet(data, va_sel)
    te = EvalSet(data, torch.from_numpy(te_np).to(dev))

    n_steps = 1 if H == 1 else H
    max_epochs = 2 if args.smoke else args.max_epochs
    res: dict = {"H": H, "tokens": names, "n_steps": n_steps, "config": WIN_CFG,
                 "baseline": "lastacc", "runs": {}}
    for variant, feats in parsed.items():
        model, hist = train_one(data, feats, n_steps, tr, va, max_epochs, args.patience, 0, variant)
        t_aps = eval_ap(model, data, te, n_steps, feats)
        res["runs"][variant] = {**{k: v for k, v in hist.items() if k != "val_ap_mean_over_tokens"},
                                "features": sorted(feats),
                                "test_ap_per_token": dict(zip(names, t_aps)),
                                "test_ap_mean_over_tokens": float(np.mean(t_aps))}
        base = res["runs"].get("lastacc", {}).get("test_ap_mean_over_tokens")
        delta = f" delta_vs_lastacc={float(np.mean(t_aps)) - base:+.4f}" if base is not None else ""
        print(f"==> [{variant}] val_ap={hist['best_val_ap']:.4f} test_ap={float(np.mean(t_aps)):.4f}{delta} "
              f"params={hist['n_params']/1e6:.1f}M", flush=True)
        del model
        torch.cuda.empty_cache()

    res["wall_time_s"] = time.time() - t_start
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

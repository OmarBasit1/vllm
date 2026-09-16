"""Decision 7j: build, lightly tune, and save the per-token expert-routing
predictor for one H.

Model H outputs a separate (40, 256) prediction for each of the 1+H tokens of
the next K=H spec-decode chunk: [bonus, draft_1..draft_H]; each output is
trained on that token's own top-8 routing. Ground truth exists only for real
tokens: the bonus token always, draft_i only if it was accepted in the
iteration that verified it -- rejected positions are masked out of the loss
and every metric.
Features: drafter hidden (step 1, or steps 1..H -- checked) + current_topk.
All data lives on the GPU; features/labels are built per batch there.

Usage:
  python -m stage7.horizon_models --cache-root DIR --H 2 --device cuda:0 \
      --models-root DIR --results-dir DIR [--max-per-workload N] [--smoke]
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.tune import request_grouped_split  # noqa: E402
from stage7.token_predictor import TokenExpertPredictor, save_predictor  # noqa: E402

L, E = 40, 256
TOKEN_M = (8, 16, 24, 32)
WORKLOADS = ("codegen", "sharegpt", "wildchat")

BASE_CFG = {"hidden": 2048, "depth": 2, "dropout": 0.0, "lr": 4.64e-4, "batch_size": 256, "weight_decay": 0.0}
TUNE_CFGS = [
    {"hidden": 1024, "depth": 2, "dropout": 0.0, "lr": 4.64e-4, "batch_size": 256, "weight_decay": 0.0},
    {"hidden": 4096, "depth": 2, "dropout": 0.0, "lr": 3e-4, "batch_size": 256, "weight_decay": 0.0},
    {"hidden": 2048, "depth": 1, "dropout": 0.0, "lr": 4.64e-4, "batch_size": 256, "weight_decay": 0.0},
    {"hidden": 2048, "depth": 3, "dropout": 0.0, "lr": 4.64e-4, "batch_size": 256, "weight_decay": 0.0},
    {"hidden": 2048, "depth": 2, "dropout": 0.1, "lr": 4.64e-4, "batch_size": 256, "weight_decay": 0.0},
    {"hidden": 4096, "depth": 2, "dropout": 0.1, "lr": 3e-4, "batch_size": 256, "weight_decay": 0.0},
    {"hidden": 4096, "depth": 3, "dropout": 0.1, "lr": 3e-4, "batch_size": 512, "weight_decay": 0.0},
    {"hidden": 2048, "depth": 2, "dropout": 0.0, "lr": 1e-3, "batch_size": 1024, "weight_decay": 0.0},
    {"hidden": 2048, "depth": 2, "dropout": 0.0, "lr": 2e-4, "batch_size": 256, "weight_decay": 1e-5},
]


def token_names(H: int) -> list[str]:
    return ["bonus"] + [f"draft_{i}" for i in range(1, H + 1)]


# ---------------------------------------------------------------- data
def load_cache(cache_root: str, H: int, max_per_workload: int | None) -> dict:
    keys = ("bonus", "draft", "nrows", "hid", "cur", "rid", "wl", "lacc")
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
    return {k: np.concatenate(v) for k, v in parts.items()}


def ap_per_layer(scores: torch.Tensor, labels: torch.Tensor, device: str) -> np.ndarray:
    """Micro-AP per layer, identical to sklearn.average_precision_score
    (tie-aware). scores (N,L,E) float, labels (N,L,E) bool; either device."""
    out = np.empty(scores.shape[1])
    for l in range(scores.shape[1]):
        s = scores[:, l, :].reshape(-1).to(device, torch.float32)
        y = labels[:, l, :].reshape(-1).to(device)
        order = torch.argsort(s, descending=True)
        s, y = s[order], y[order].long()
        tp = torch.cumsum(y, 0)
        npos = tp[-1].double()
        distinct = torch.ones_like(s, dtype=torch.bool)
        distinct[:-1] = s[1:] != s[:-1]
        pos_idx = torch.nonzero(distinct).squeeze(1)
        tp_d = tp[pos_idx].double()
        prec = tp_d / (pos_idx + 1).double()
        rec = tp_d / npos
        rec_prev = torch.cat([rec.new_zeros(1), rec[:-1]])
        out[l] = float(((rec - rec_prev) * prec).sum())
        del s, y, order, tp, distinct, pos_idx
    return out


def coverage(scores: torch.Tensor, labels: torch.Tensor, device: str, chunk: int = 8192) -> dict:
    sums = {m: 0.0 for m in TOKEN_M}
    n = scores.shape[0]
    for st in range(0, n, chunk):
        s = scores[st:st + chunk].to(device, torch.float32)
        y = labels[st:st + chunk].to(device)
        card = y.sum(-1).clamp(min=1).float()
        top = s.topk(max(TOKEN_M), dim=-1).indices
        hits = y.gather(-1, top).float().cumsum(-1)
        for m in TOKEN_M:
            sums[m] += float((hits[..., m - 1] / card).mean(-1).sum())
    return {f"coverage_at_{m}_mean": sums[m] / n for m in TOKEN_M}


def metrics(scores: torch.Tensor, labels: torch.Tensor, device: str) -> dict:
    ap = ap_per_layer(scores, labels, device)
    out = {"n_labeled": int(scores.shape[0]), "ap_mean": float(ap.mean()), "ap_per_layer": ap.tolist()}
    out.update(coverage(scores, labels, device))
    out["hit_rate_at_8"] = out["coverage_at_8_mean"]
    return out


class Data:
    def __init__(self, arrays: dict, H: int, device: str):
        self.H, self.T, self.device = H, 1 + H, device
        self.hid = torch.from_numpy(np.ascontiguousarray(arrays["hid"])).to(device)  # (N,H,2048) f16
        self.cur = torch.from_numpy(np.ascontiguousarray(arrays["cur"])).to(device)  # (N,40,8) u8
        lab = np.concatenate([arrays["bonus"][:, None], arrays["draft"]], axis=1)  # (N,1+H,40,8)
        self.lab = torch.from_numpy(np.ascontiguousarray(lab)).to(device)
        lacc = torch.from_numpy(arrays["lacc"].astype(np.int64)).to(device)
        self.mask = lacc[:, None] >= torch.arange(self.T, device=device)[None, :]  # (N,1+H) bool

    def x(self, idx: torch.Tensor, n_steps: int):
        return self.hid[idx, :n_steps], self.cur[idx]

    def y(self, idx: torch.Tensor) -> torch.Tensor:
        """(B, 1+H, 40, 256) per-token multi-hot (rejected positions included; mask separately)."""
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
    """Per-token labeled rows + labels for a split: only real (accepted) tokens."""

    def __init__(self, data: Data, idx: torch.Tensor):
        self.idx = idx
        self.rows = [data.token_rows(idx, j) for j in range(data.T)]
        self.y = [data.y_token(self.rows[j], j) for j in range(data.T)]


@torch.no_grad()
def score_token(model: nn.Module, data: Data, rows: torch.Tensor, j: int, n_steps: int, bs: int = 4096) -> torch.Tensor:
    model.eval()
    return torch.cat([model(*data.x(rows[i:i + bs], n_steps))[:, j].cpu() for i in range(0, len(rows), bs)])


def eval_ap(model, data: Data, ev: EvalSet, n_steps: int) -> list[float]:
    return [float(np.mean(ap_per_layer(score_token(model, data, ev.rows[j], j, n_steps), ev.y[j], data.device)))
            for j in range(data.T)]


def train_one(data: Data, cfg: dict, n_steps: int, normalize: bool, tr: torch.Tensor,
              va: EvalSet, max_epochs: int, patience: int, seed: int, tag: str):
    torch.manual_seed(seed)
    init_kwargs = {"horizon": data.H, "n_hidden_steps": n_steps, "hidden": cfg["hidden"],
                   "depth": cfg["depth"], "dropout": cfg["dropout"]}
    model = TokenExpertPredictor(**init_kwargs).to(data.device)
    if normalize:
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
            m = data.mask[b].float()
            opt.zero_grad(set_to_none=True)
            per_tok = F.binary_cross_entropy_with_logits(model(*data.x(b, n_steps)), data.y(b),
                                                         reduction="none").mean((2, 3))
            loss = (per_tok * m).sum() / m.sum()
            loss.backward()
            opt.step()
            tot += loss.detach() * len(b)
        aps = eval_ap(model, data, va, n_steps)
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
    return model, init_kwargs, hist


def baseline(data: Data, tr: torch.Tensor, te: EvalSet) -> dict:
    """Zero-cost persistence + frequency: experts in current_topk rank first,
    then by per-layer training-set frequency of that token's (real) routing."""
    freq = torch.zeros(data.T, L, E, device=data.device)
    for i in range(0, len(tr), 8192):
        b = tr[i:i + 8192]
        freq += (data.y(b) * data.mask[b].float()[:, :, None, None]).sum(0)
    freq = freq / freq.amax() * 0.5
    names = token_names(data.H)
    out = {}
    for j in range(data.T):
        rows = te.rows[j]
        s = torch.cat([(torch.zeros(len(rows[i:i + 16384]), L, E, device=data.device)
                        .scatter_(2, data.cur[rows[i:i + 16384]].long(), 1.0) + freq[j]).cpu()
                       for i in range(0, len(rows), 16384)])
        m = metrics(s, te.y[j], data.device)
        m.pop("ap_per_layer")
        out[names[j]] = m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--models-root", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--max-per-workload", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--val-select-n", type=int, default=60000)
    ap.add_argument("--smoke", action="store_true", help="1 tuning config, 2 epochs, no extra seeds")
    args = ap.parse_args()
    H, dev = args.H, args.device
    names = token_names(H)
    t_start = time.time()
    os.makedirs(args.results_dir, exist_ok=True)

    arrays = load_cache(args.cache_root, H, args.max_per_workload)
    n_all = len(arrays["rid"])
    tr_np, va_np, te_np = request_grouped_split(arrays["rid"], seed=0)
    keep = arrays["nrows"] >= H
    tr_np, va_np, te_np = tr_np[keep[tr_np]], va_np[keep[va_np]], te_np[keep[te_np]]
    lacc_te = arrays["lacc"][te_np]
    print(f"H={H} n_all={n_all} kept={int(keep.sum())} train={len(tr_np)} val={len(va_np)} test={len(te_np)} "
          f"requests={len(set(arrays['rid'][keep].tolist()))}", flush=True)
    wl_arr = arrays["wl"]
    data = Data(arrays, H, dev)
    del arrays

    tr = torch.from_numpy(tr_np).to(dev)
    te_idx = torch.from_numpy(te_np).to(dev)
    rng = np.random.RandomState(0)
    va_sel = torch.from_numpy(np.sort(rng.choice(va_np, size=min(args.val_select_n, len(va_np)), replace=False))).to(dev)
    va = EvalSet(data, va_sel)
    te = EvalSet(data, te_idx)
    label_counts = {"train": [int(data.mask[tr, j].sum()) for j in range(data.T)],
                    "val_select": [len(r) for r in va.rows], "test": [len(r) for r in te.rows]}
    print(f"labeled (accepted) rows per token {names}: {label_counts}", flush=True)

    from sklearn.metrics import average_precision_score
    chk = torch.randn(2000, L, E)
    chk_y = va.y[0][:2000]
    ref = np.mean([average_precision_score(chk_y[:, l].reshape(-1).numpy(), chk[:, l].reshape(-1).numpy())
                   for l in range(L)])
    mine = float(np.mean(ap_per_layer(chk, chk_y, dev)))
    print(f"AP cross-check sklearn={ref:.6f} gpu={mine:.6f}", flush=True)
    assert abs(ref - mine) < 1e-4

    max_epochs = 2 if args.smoke else args.max_epochs
    res: dict = {"H": H, "tokens": names, "n_samples": int(len(tr_np) + len(va_np) + len(te_np)),
                 "split_sizes": {"train": len(tr_np), "val": len(va_np), "test": len(te_np)},
                 "labeled_rows_per_token": {k: dict(zip(names, v)) for k, v in label_counts.items()},
                 "test_draft_accept_rate": {f"draft_{i}": float((lacc_te >= i).mean()) for i in range(1, H + 1)},
                 "runs": []}

    res["baseline_persistence_plus_frequency_test"] = baseline(data, tr, te)
    print(f"baseline test per-token AP="
          f"{[round(v['ap_mean'], 4) for v in res['baseline_persistence_plus_frequency_test'].values()]}", flush=True)

    def run(cfg, n_steps, normalize, seed, tag):
        m, kw, h = train_one(data, cfg, n_steps, normalize, tr, va, max_epochs, args.patience, seed, tag)
        res["runs"].append({"tag": tag, "config": cfg, "n_hidden_steps": n_steps, "normalize": normalize,
                            "seed": seed, **h})
        print(f"==> [{tag}] best_val_ap={h['best_val_ap']:.4f} per_token={[round(a, 4) for a in h['best_val_ap_per_token']]} "
              f"epoch {h['best_epoch']}/{h['n_epochs_run']} params={h['n_params']/1e6:.1f}M", flush=True)
        return m, kw, h

    # 1) feature variant check at the H=1 union winner's config. Normalization:
    #    z-scored drafter hidden beat raw in both H=1 checks run earlier on this
    #    corpus (0.4779 vs 0.4737 and 0.6739 vs 0.6705 val AP), so it is fixed.
    m, kw, h = run(BASE_CFG, 1, True, 0, "feat:hidden1step")
    best = (h["best_val_ap"], m, kw, BASE_CFG, 1, True, 0)
    if H >= 2:
        m, kw, h = run(BASE_CFG, H, True, 0, f"feat:hidden{H}steps")
        if h["best_val_ap"] > best[0]:
            best = (h["best_val_ap"], m, kw, BASE_CFG, H, True, 0)
    del m
    n_steps, normalize = best[4], best[5]
    res["chosen_features"] = {"n_hidden_steps": n_steps, "normalize": normalize}
    print(f"chosen features: n_hidden_steps={n_steps} normalize={normalize}", flush=True)
    torch.cuda.empty_cache()

    # 2) small architecture / optimizer search
    for i, cfg in enumerate(TUNE_CFGS[:1] if args.smoke else TUNE_CFGS):
        m, kw, h = run(cfg, n_steps, normalize, 0, f"tune{i+1}")
        if h["best_val_ap"] > best[0]:
            best = (h["best_val_ap"], m, kw, cfg, n_steps, normalize, 0)
        del m
        torch.cuda.empty_cache()
    win_cfg = best[3]
    res["winning_config"] = win_cfg
    print(f"winning config: {win_cfg} val_ap={best[0]:.4f}", flush=True)

    # 3) extra seeds of the winner; keep the best-val seed as the saved model
    seed_models = [best]
    if not args.smoke:
        for seed in (1, 2):
            m, kw, h = run(win_cfg, n_steps, normalize, seed, f"winner_seed{seed}")
            seed_models.append((h["best_val_ap"], m, kw, win_cfg, n_steps, normalize, seed))
    res["winner_seeds"] = []
    for c in seed_models:
        t_aps = eval_ap(c[1], data, te, n_steps)
        res["winner_seeds"].append({"seed": c[6], "val_ap_mean_over_tokens": c[0],
                                    "test_ap_per_token": dict(zip(names, t_aps)),
                                    "test_ap_mean_over_tokens": float(np.mean(t_aps))})
    saved = max(seed_models, key=lambda c: c[0])
    model, init_kwargs = saved[1], saved[2]
    del seed_models

    per_token = {}
    by_wl = {w: [] for w in WORKLOADS}
    for j in range(data.T):
        s = score_token(model, data, te.rows[j], j, n_steps)
        per_token[names[j]] = metrics(s, te.y[j], dev)
        wl_rows = wl_arr[te.rows[j].cpu().numpy()]
        for w in WORKLOADS:
            sel = torch.from_numpy(wl_rows == w)
            if sel.any():
                by_wl[w].append(float(np.mean(ap_per_layer(s[sel], te.y[j][sel], dev))))
        del s
    res["saved_model_seed"] = saved[6]
    res["saved_model_test"] = {"per_token": per_token,
                               "ap_mean_over_tokens": float(np.mean([per_token[n]["ap_mean"] for n in names])),
                               "ap_by_workload_mean_over_tokens": {w: float(np.mean(v)) for w, v in by_wl.items() if v}}
    print(f"SAVED MODEL test per-token AP={[round(per_token[n]['ap_mean'], 4) for n in names]} "
          f"hit@8={[round(per_token[n]['hit_rate_at_8'], 4) for n in names]}", flush=True)

    with torch.no_grad():
        model.eval()
        ex_hid, ex_cur = data.x(te_idx[:4], n_steps)
        ex_out = model(ex_hid, ex_cur).cpu()
    res["wall_time_s"] = time.time() - t_start
    tag = "smoke" if args.smoke else "final"
    with open(os.path.join(args.results_dir, f"H{H}_{tag}.json"), "w") as f:
        json.dump(res, f, indent=2)

    tok_label = "bonus+draft1" if H == 1 else f"bonus+draft1-{H}"
    name = (f"H{H}_per-token-routing_{1+H}-tokens-{tok_label}"
            f"__in-drafterhidden-{n_steps}step{'s' if n_steps > 1 else ''}-plus-currenttopk"
            f"__mlp-{win_cfg['hidden']}x{win_cfg['depth']}")
    out_dir = os.path.join(args.models_root, name)
    for old in glob.glob(os.path.join(args.models_root, f"H{H}_*")):
        if os.path.isdir(old) and old != out_dir:
            shutil.rmtree(old)
    os.makedirs(out_dir, exist_ok=True)
    save_predictor(model, init_kwargs, os.path.join(out_dir, "model.pt"),
                   extra={"train_config": win_cfg, "seed": saved[6], "tokens": names})
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "token_predictor.py"), out_dir)
    torch.save({"drafter_hidden": ex_hid.float().cpu(), "current_topk": ex_cur.long().cpu(),
                "expected_logits": ex_out}, os.path.join(out_dir, "example_io.pt"))
    card = {
        "name": name, "H": H, "tokens": names,
        "task": f"separate top-8 expert-routing prediction for each of the {1+H} tokens of the next "
                f"K={H} spec-decode chunk {names} (per token: multi-label over 40 layers x 256 experts)",
        "ground_truth": "bonus token always; draft_i only when accepted in the iteration that verified it "
                        "(rejected drafts masked out of training loss and all metrics)",
        "inputs": {
            "drafter_hidden": f"float (B, {n_steps}, 2048): row i = MTP drafter hidden state that produced "
                              f"draft_(i+1) in the previous iteration (raw; z-scored inside the model)",
            "current_topk": "int (B, 40, 8): target model top-8 expert ids of the previous iteration's "
                            "ROLE_DECODE (bonus) token, per MoE layer",
        },
        "output": f"logits (B, {1+H}, 40, 256); axis 1 = {names}. sigmoid -> per-expert probability "
                  "(uncalibrated). topk(8) per token/layer = predicted routing.",
        "init_kwargs": init_kwargs, "train_config": win_cfg, "seed": saved[6],
        "test_ap_per_token": {n: per_token[n]["ap_mean"] for n in names},
        "test_hit_rate_at_8_per_token": {n: per_token[n]["hit_rate_at_8"] for n in names},
        "baseline_test_ap_per_token": {n: v["ap_mean"] for n, v in res["baseline_persistence_plus_frequency_test"].items()},
        "data": {"corpus": "Stage 5 traces (Qwen3.5-35B-A3B, K=4 MTP, bs=1; codegen/sharegpt/wildchat)",
                 "split": "request-grouped 70/15/15, seed 0", **res["split_sizes"],
                 "test_labeled_rows_per_token": res["labeled_rows_per_token"]["test"]},
    }
    with open(os.path.join(out_dir, "model_card.json"), "w") as f:
        json.dump(card, f, indent=2)
    with open(os.path.join(out_dir, "training_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

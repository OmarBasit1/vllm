"""K=8 predictor training / feature screening on horizon_cache_s9.

The K=4 trainers (stage7/horizon_models.py, phase_*_screen.py) are hardwired
to the K=4 caches and their 1+4 label tokens, so nothing could read the Stage 9
dataset. This is their K=8 successor: 1+H label tokens for H up to 8, the new
top-32-with-ids routing input, the token-identity features of PLAN Decision 7M,
and the from-prefill samples the K=4 cache always dropped.

Reused unchanged from the K=4 code so numbers stay comparable: the trunk shape,
masked BCE, the request-grouped 70/15/15 seed-0 split, and `ap_per_layer` /
`coverage` from stage7.horizon_models.

Variants are '+'-joined feature sets; `base` alone is drafter_hidden +
last_accepted_topk (the adopted Session 14 stack minus its extras).

  base        drafter_hidden[:H] + last_accepted_topk            (always on)
  soft_w      router weights in the multi-hot instead of 1.0     [adopted S14]
  draft_ids   embedded d_1..d_H                                  [adopted S14]
  prior       empirical P(expert | token id, layer) of d_1..d_H  [4a.1]
  prev_ids    embedded ids of the last 3 real tokens             [4a.3]
  top32       last accepted token's top-32 probs scattered at their REAL
              expert ids -- untestable on the K=4 corpus, which stored the
              tail's values without ids. `tail32` (values only) was rejected
              at -0.0014; this is the version with identity.        [7M]
  curr        the stale current_topk, kept only for A/B
  nacc        num_accepted_prev / from_prefill as scalars        [4a.5]
  decay       decayed expert-frequency window over this request's recent real
              tokens (half-life 64). NOT the rejected `history`, which was a
              3-iteration binary multi-hot.                        [4b.3]
  scalars     per-layer top1-top8 weight margin of the last real token, and the
              stickiness overlap between the last two real tokens. Entropy is
              deliberately absent -- top-32 holds only ~34% of this router's
              softmax mass, so a trace-derived entropy is a truncated
              estimate, while the margin is exact.                   [4c]

--embed-init {none,init,frozen} seeds the token-embedding table from the target
model's own input embedding (stage9/embed_init.py); `frozen` also stops its
gradient, which is the variant that would claw back the +17M params.

  python -m stage9.train_k8 --H 1 --device cuda:0 --out OUT.json \\
      --variants base,base+prior,base+draft_ids+soft_w

MEMORY: drafter_hidden is sliced to H steps at load, so H=1 holds ~3 GB of
features on the GPU but H=8 holds ~23 GB. Use --max-per-workload to trim.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.tune import request_grouped_split  # noqa: E402
from stage7.horizon_models import L, E, ap_per_layer, coverage  # noqa: E402

CACHE_ROOT = Path("/export3/obasit/ClusterMoE/mtp_pred/horizon_cache_s9")
PRIOR_PATH = Path("/export3/obasit/ClusterMoE/mtp_pred/token_prior_s9/prior.npz")
WORKLOADS = ("codegen", "sharegpt", "wildchat")
WIN_CFG = {"hidden": 4096, "depth": 3, "dropout": 0.1, "lr": 3e-4, "batch_size": 512, "weight_decay": 0.0}
VOCAB_SIZE, EMBED_DIM, TOP_M = 260_000, 64, 32
ALL_FEATURES = ("soft_w", "draft_ids", "prior", "prev_ids", "top32", "curr", "nacc",
                "decay", "scalars")
EMBED_INIT = Path("/export3/obasit/ClusterMoE/mtp_pred/token_embed_init_s9/embed_init.npz")


def token_names(H: int) -> list[str]:
    return ["bonus"] + [f"draft_{i}" for i in range(1, H + 1)]


def load_cache(H: int, max_per_workload: int | None, drop_from_prefill: bool) -> dict:
    flat = ("label_num_accepted", "request_id", "num_accepted_prev", "from_prefill", "n_prev_token_ids")
    per = ("bonus_topk", "draft_topk", "drafter_hidden", "last_accepted_topk", "last_accepted_weights",
           "last_accepted_prob_ids", "last_accepted_probs", "draft_token_ids", "current_topk",
           "prev_token_ids", "prev_real_topk", "decay_ids", "decay_vals")
    parts: dict[str, list] = {k: [] for k in flat + per + ("wl",)}
    for wl in WORKLOADS:
        d = CACHE_ROOT / wl
        if not d.exists():
            raise SystemExit(f"missing {d} -- run stage9.build_horizon_cache first")
        sl = slice(None, max_per_workload)
        keep = None
        if drop_from_prefill:
            keep = np.load(d / "from_prefill.npy")[sl] == 0
        for k in flat + per:
            a = np.load(d / f"{k}.npy", mmap_mode="r")[sl]
            if k in ("draft_topk", "drafter_hidden", "draft_token_ids"):
                a = a[:, :H]
            a = np.asarray(a)
            parts[k].append(a[keep] if keep is not None else a)
        n = len(parts["request_id"][-1])
        parts["wl"].append(np.full(n, wl))
    return {k: np.concatenate(v) for k, v in parts.items()}


def load_prior(draft_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(N,H) token ids -> (N,H,40,8) expert ids, (N,H,40,8) frequencies, and the
    fraction of lookups that hit a covered id rather than the marginal fallback."""
    if not PRIOR_PATH.exists():
        raise SystemExit(f"missing {PRIOR_PATH} -- run stage9.build_token_prior first")
    z = np.load(PRIOR_PATH)
    ids, topk, freq = z["ids"], z["topk"], z["freq"]
    lut = np.full(int(ids.max()) + 2, -1, np.int64)
    lut[ids] = np.arange(len(ids))
    flat = np.clip(draft_ids.reshape(-1).astype(np.int64), 0, len(lut) - 1)
    pos = lut[flat]
    hit = pos >= 0
    out_t = np.broadcast_to(z["fallback_ids"], (len(flat), L, 8)).copy()
    out_f = np.broadcast_to(z["fallback"], (len(flat), L, 8)).copy()
    out_t[hit], out_f[hit] = topk[pos[hit]], freq[pos[hit]]
    sh = draft_ids.shape + (L, 8)
    return out_t.reshape(sh), out_f.reshape(sh), float(hit.mean())


class Predictor(nn.Module):
    """v1 trunk; every routing-style feature is one (40,256) scatter block."""

    def __init__(self, H: int, n_steps: int, hidden: int, depth: int, dropout: float,
                 feats: frozenset, drafter_dim: int = 2048):
        super().__init__()
        self.H, self.T, self.n_steps, self.feats = H, 1 + H, n_steps, feats
        self.register_buffer("hid_mean", torch.zeros(n_steps * drafter_dim))
        self.register_buffer("hid_std", torch.ones(n_steps * drafter_dim))
        n_blocks = (1 + ("curr" in feats) + ("top32" in feats) + ("decay" in feats)
                    + (H if "prior" in feats else 0))
        in_dim = n_steps * drafter_dim + n_blocks * L * E
        if "scalars" in feats:
            in_dim += 2 * L
        n_embed = (H if "draft_ids" in feats else 0) + (3 if "prev_ids" in feats else 0)
        if n_embed:
            self.embed = nn.Embedding(VOCAB_SIZE, EMBED_DIM)
            in_dim += n_embed * EMBED_DIM
        if "nacc" in feats:
            in_dim += 2
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, self.T * L * E))
        self.net = nn.Sequential(*layers)
        self.in_dim = in_dim

    def _block(self, ids, vals, b):
        m = torch.zeros(b, L, E, device=ids.device)
        return m.scatter_(2, ids.long(), vals.float() if vals is not None else
                          torch.ones_like(ids, dtype=torch.float32)).reshape(b, -1)

    def forward(self, hid, lacc, lacc_w, curr=None, t32_ids=None, t32_p=None,
                prior_ids=None, prior_f=None, dids=None, pids=None, nacc=None,
                dec_ids=None, dec_v=None, scal=None):
        b = hid.shape[0]
        parts = [(hid.reshape(b, -1).float() - self.hid_mean) / self.hid_std,
                 self._block(lacc, lacc_w if "soft_w" in self.feats else None, b)]
        if "curr" in self.feats:
            parts.append(self._block(curr, None, b))
        if "top32" in self.feats:
            parts.append(self._block(t32_ids, t32_p, b))
        if "decay" in self.feats:
            parts.append(self._block(dec_ids, dec_v, b))
        if "scalars" in self.feats:
            parts.append(scal.reshape(b, -1).float())
        if "prior" in self.feats:
            for j in range(self.H):
                parts.append(self._block(prior_ids[:, j], prior_f[:, j], b))
        emb = []
        if "draft_ids" in self.feats:
            emb.append(self.embed(dids.long()).reshape(b, -1))
        if "prev_ids" in self.feats:
            emb.append(self.embed(pids.long()).reshape(b, -1))
        parts += emb
        if "nacc" in self.feats:
            parts.append(nacc.float())
        return self.net(torch.cat(parts, 1)).view(b, self.T, L, E)


class Data:
    def __init__(self, arr: dict, H: int, device: str, feats: frozenset):
        self.H, self.T, self.device, self.feats = H, 1 + H, device, feats
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)  # noqa: E731
        self.hid = t(arr["drafter_hidden"])
        self.lacc, self.lacc_w = t(arr["last_accepted_topk"]), t(arr["last_accepted_weights"])
        self.curr = t(arr["current_topk"]) if "curr" in feats else None
        self.t32_ids = t(arr["last_accepted_prob_ids"]) if "top32" in feats else None
        self.t32_p = t(arr["last_accepted_probs"]) if "top32" in feats else None
        self.dids = t(arr["draft_token_ids"]) if "draft_ids" in feats else None
        self.pids = t(arr["prev_token_ids"]) if "prev_ids" in feats else None
        self.prior_ids = self.prior_f = None
        if "prior" in feats:
            pi, pf, hit = load_prior(arr["draft_token_ids"])
            self.prior_ids, self.prior_f, self.prior_hit = t(pi), t(pf), hit
        self.dec_ids = t(arr["decay_ids"]) if "decay" in feats else None
        self.dec_v = t(arr["decay_vals"]) if "decay" in feats else None
        self.scal = None
        if "scalars" in feats:
            w = arr["last_accepted_weights"].astype(np.float32)
            margin = w[:, :, 0] - w[:, :, 7]                      # exact; entropy is not
            la, pr = arr["last_accepted_topk"], arr["prev_real_topk"]
            stick = np.empty(la.shape[:2], np.float32)
            for s in range(0, len(la), 50_000):
                a_, b_ = la[s:s + 50_000].astype(np.int16), pr[s:s + 50_000].astype(np.int16)
                stick[s:s + 50_000] = (a_[:, :, :, None] == b_[:, :, None, :]).any(-1).sum(-1) / 8.0
            self.scal = t(np.stack([margin, stick], 1))           # (N, 2, 40)
        self.nacc = None
        if "nacc" in feats:
            self.nacc = t(np.stack([arr["num_accepted_prev"], arr["from_prefill"]], 1).astype(np.float32))
        lab = np.concatenate([arr["bonus_topk"][:, None], arr["draft_topk"]], 1)
        self.lab = t(lab)
        lacc_n = torch.from_numpy(arr["label_num_accepted"].astype(np.int64)).to(device)
        self.mask = lacc_n[:, None] >= torch.arange(self.T, device=device)[None, :]

    def x(self, idx):
        g = lambda a: None if a is None else a[idx]  # noqa: E731
        return (self.hid[idx], self.lacc[idx], self.lacc_w[idx], g(self.curr), g(self.t32_ids),
                g(self.t32_p), g(self.prior_ids), g(self.prior_f), g(self.dids), g(self.pids),
                g(self.nacc), g(self.dec_ids), g(self.dec_v), g(self.scal))

    def y(self, idx):
        return torch.zeros(len(idx), self.T, L, E, device=self.device).scatter_(3, self.lab[idx].long(), 1.0)

    def token_rows(self, idx, j):
        return idx[self.mask[idx, j]]

    def y_token(self, idx, j, chunk=32768):
        return torch.cat([torch.zeros(len(idx[i:i + chunk]), L, E, dtype=torch.bool, device=self.device)
                          .scatter_(2, self.lab[idx[i:i + chunk], j].long(), True).cpu()
                          for i in range(0, len(idx), chunk)])

    def hid_stats(self, idx, chunk=65536):
        d = self.hid.shape[1] * self.hid.shape[2]
        s = torch.zeros(d, dtype=torch.float64, device=self.device)
        s2 = torch.zeros_like(s)
        for i in range(0, len(idx), chunk):
            h = self.hid[idx[i:i + chunk]].reshape(-1, d).double()
            s += h.sum(0)
            s2 += (h * h).sum(0)
        mean = s / len(idx)
        return mean.float(), (s2 / len(idx) - mean * mean).clamp(min=0).sqrt().clamp(min=1e-6).float()


class EvalSet:
    def __init__(self, data: Data, idx):
        self.rows = [data.token_rows(idx, j) for j in range(data.T)]
        self.y = [data.y_token(self.rows[j], j) for j in range(data.T)]


@torch.no_grad()
def score_token(model, data, rows, j, bs=4096):
    model.eval()
    return torch.cat([model(*data.x(rows[i:i + bs]))[:, j].cpu() for i in range(0, len(rows), bs)])


def eval_ap(model, data, ev):
    return [float(np.mean(ap_per_layer(score_token(model, data, ev.rows[j], j), ev.y[j], data.device)))
            for j in range(data.T)]


def apply_embed_init(model, mode: str) -> dict:
    """Seed the token table from the target model's own input embedding."""
    if mode == "none" or not hasattr(model, "embed"):
        return {"embed_init": "none"}
    if not EMBED_INIT.exists():
        raise SystemExit(f"missing {EMBED_INIT} -- run stage9.embed_init first")
    w = np.load(EMBED_INIT)["weight"].astype(np.float32)
    n = min(w.shape[0], model.embed.weight.shape[0])
    with torch.no_grad():
        model.embed.weight[:n].copy_(torch.from_numpy(w[:n]).to(model.embed.weight.device))
    if mode == "frozen":
        model.embed.weight.requires_grad_(False)
    return {"embed_init": mode, "embed_rows_initialised": int(n)}


def train_one(data, feats, tr, va, max_epochs, patience, seed, tag, embed_init="none"):
    torch.manual_seed(seed)
    model = Predictor(data.H, data.hid.shape[1], WIN_CFG["hidden"], WIN_CFG["depth"],
                      WIN_CFG["dropout"], feats).to(data.device)
    einfo = apply_embed_init(model, embed_init)
    mean, std = data.hid_stats(tr)
    model.hid_mean.copy_(mean)
    model.hid_std.copy_(std)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=WIN_CFG["lr"], weight_decay=WIN_CFG["weight_decay"])
    gen = torch.Generator(device=data.device).manual_seed(seed)
    best, best_state, best_ep, best_tok, since = -1.0, None, -1, None, 0
    for epoch in range(max_epochs):
        model.train()
        t0 = time.time()
        perm = tr[torch.randperm(len(tr), device=data.device, generator=gen)]
        tot = torch.zeros((), device=data.device)
        for i in range(0, len(perm), WIN_CFG["batch_size"]):
            b = perm[i:i + WIN_CFG["batch_size"]]
            m = data.mask[b].float()
            opt.zero_grad(set_to_none=True)
            per_tok = F.binary_cross_entropy_with_logits(model(*data.x(b)), data.y(b),
                                                        reduction="none").mean((2, 3))
            loss = (per_tok * m).sum() / m.sum()
            loss.backward()
            opt.step()
            tot += loss.detach() * len(b)
        aps = eval_ap(model, data, va)
        ap = float(np.mean(aps))
        print(f"  [{tag}] epoch {epoch+1} loss={float(tot)/len(tr):.4f} val_ap={ap:.4f} "
              f"per_token={[round(a,3) for a in aps]} ({time.time()-t0:.0f}s)", flush=True)
        if ap > best:
            best, best_state, best_ep, best_tok, since = ap, copy.deepcopy(model.state_dict()), epoch, aps, 0
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_ep + 1, "n_epochs_run": epoch + 1, "best_val_ap": best,
                   "best_val_ap_per_token": best_tok, "in_dim": model.in_dim, **einfo,
                   "n_params": sum(p.numel() for p in model.parameters()),
                   "n_params_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--H", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="base,base+draft_ids+soft_w")
    ap.add_argument("--max-per-workload", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--val-select-n", type=int, default=60000)
    ap.add_argument("--embed-init", choices=["none", "init", "frozen"], default="none",
                    help="seed the token table from the target model's input embedding (TODO 4a.2)")
    ap.add_argument("--drop-from-prefill", action="store_true",
                    help="A/B the samples the K=4 cache always dropped")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if not 1 <= a.H <= 8:
        raise SystemExit("H must be 1..8")
    names = token_names(a.H)
    t_start = time.time()

    parsed: dict[str, frozenset] = {}
    for v in [s.strip() for s in a.variants.split(",") if s.strip()]:
        feats = frozenset(f for f in v.split("+") if f and f != "base")
        bad = feats - set(ALL_FEATURES)
        if bad:
            raise SystemExit(f"unknown features {sorted(bad)} in '{v}'; valid: {ALL_FEATURES}")
        parsed[v] = feats

    arrays = load_cache(a.H, a.max_per_workload, a.drop_from_prefill)
    tr_np, va_np, te_np = request_grouped_split(arrays["request_id"], seed=0)
    print(f"H={a.H} samples={len(arrays['request_id'])} train={len(tr_np)} val={len(va_np)} "
          f"test={len(te_np)} from_prefill={int(arrays['from_prefill'].sum())} variants={list(parsed)}", flush=True)

    res: dict = {"H": a.H, "tokens": names, "config": WIN_CFG, "cache": str(CACHE_ROOT),
                 "drop_from_prefill": a.drop_from_prefill, "embed_init": a.embed_init,
                 "n_samples": int(len(arrays["request_id"])),
                 "split_sizes": {"train": len(tr_np), "val": len(va_np), "test": len(te_np)}, "runs": {}}
    rng = np.random.RandomState(0)
    va_sel = np.sort(rng.choice(va_np, size=min(a.val_select_n, len(va_np)), replace=False))
    max_epochs = 2 if a.smoke else a.max_epochs

    for variant, feats in parsed.items():
        data = Data(arrays, a.H, a.device, feats)
        tr = torch.from_numpy(tr_np).to(a.device)
        va, te = EvalSet(data, torch.from_numpy(va_sel).to(a.device)), EvalSet(data, torch.from_numpy(te_np).to(a.device))
        model, hist = train_one(data, feats, tr, va, max_epochs, a.patience, 0, variant, a.embed_init)
        t_aps, cov = eval_ap(model, data, te), {}
        for j in range(data.T):
            s = score_token(model, data, te.rows[j], j)
            cov[names[j]] = {k: round(v, 4) for k, v in coverage(s, te.y[j], a.device).items()}
            del s
        entry = {**hist, "features": sorted(feats),
                 "test_ap_per_token": dict(zip(names, t_aps)),
                 "test_ap_mean_over_tokens": float(np.mean(t_aps)),
                 "test_coverage_per_token": cov}
        if "prior" in feats:
            entry["prior_lookup_hit_frac"] = round(data.prior_hit, 4)
        res["runs"][variant] = entry
        base = res["runs"].get("base", {}).get("test_ap_mean_over_tokens")
        d = f" delta_vs_base={float(np.mean(t_aps)) - base:+.4f}" if base is not None and variant != "base" else ""
        print(f"==> [{variant}] val_ap={hist['best_val_ap']:.4f} test_ap={float(np.mean(t_aps)):.4f}{d} "
              f"hit@8={[cov[n]['coverage_at_8_mean'] for n in names]} "
              f"params={hist['n_params']/1e6:.1f}M", flush=True)
        del model, data, tr, va, te
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

    res["wall_time_s"] = time.time() - t_start
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()

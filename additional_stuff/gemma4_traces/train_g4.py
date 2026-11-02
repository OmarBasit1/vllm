"""Train the Gemma-4 joint expert-routing forecaster (plan G4) on
`build_horizon_cache` output -- the lean port of Qwen Stage 9 `train_k8.py`
restricted to its deployed recipe:

  joint transformer d1024 x 4 (8 heads) over [ctx, d_1..d_H], ctx = last accepted
  token's top-32 router probs, bonus predicted from the encoded ctx slot
  (mask 'all'), no draft-token embedding, static token->routing prior, grouped
  nonlinear decoder (6 groups of 5 layers; Qwen 8 x 5), full labels (every
  executed row, accepted or not), BCE, Adam lr 3e-4, batch 512, dropout 0.1,
  early stop on accepted-row val AP (patience 3, 60k val samples).

The training model IS the deployable `joint_predictor.JointTokenExpertPredictor`
(prior buffers loaded from prior.npz), so export is a save plus a reload check.

Split: the cache's `split` field (the Qwen forecaster's split of the same
prompts). Test sets reported: s9 (the 450 held-out Stage 9 prompts -- the
headline, comparable to Qwen's S9 test), s10, all; each as accepted-only AP
(Qwen's headline definition) plus the accepted / rejected / combined breakdown.

Gemma screens (plan G4 step 4, H=1 per the screening rule):
  --target-hidden   add the target's final hidden state (2816) to the ctx slot
  --soft-labels     Qwen's soft_bce: true top-8 = 1, teacher ranks 9..T get
                    lam * (p / p_8) ** tau (Qwen: lam 0.25 / T 16 tied BCE)

    python -m gemma4_traces.train_g4 --cache-root DIR/horizon_cache_g4 \
        --prior DIR/token_prior_g4/prior.npz --H 8 --out OUT.json [--save-model DIR]
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .build_horizon_cache import SETS
from .joint_predictor import JointTokenExpertPredictor, load_predictor, save_predictor
from .metrics import ap_per_layer, coverage
from .tracefmt import BACKBONE_HIDDEN, HIDDEN, NUM_EXPERTS, NUM_LAYERS

HERE = Path(__file__).resolve().parent
VOCAB_SIZE = 262_144
SPLIT_NAMES = ("train", "val", "test")


def token_names(H: int) -> list[str]:
    return ["bonus"] + [f"draft_{i}" for i in range(1, H + 1)]


class Data:
    """Every per-sample tensor on `device` (all six sets at H=8: ~40 GB, ~51 GB
    with target_hidden), rows in SETS order."""

    def __init__(self, root: Path, sets: list[str], H: int, device: str, target: bool,
                 max_per_set: int | None, soft: bool = False):
        self.H, self.T, self.device = H, 1 + H, device
        sl = slice(None, max_per_set)
        ld = lambda s, k: np.load(root / s / f"{k}.npy", mmap_mode="r")[sl]  # noqa: E731
        n = [len(ld(s, "split")) for s in sets]
        N = sum(n)
        off = np.cumsum([0] + n)
        self.hid = torch.empty((N, H, HIDDEN), dtype=torch.float16, device=device)
        self.tgt = torch.empty((N, BACKBONE_HIDDEN), dtype=torch.float16, device=device) if target else None
        cols = {k: [] for k in ("last_accepted_prob_ids", "last_accepted_probs", "draft_token_ids",
                                "bonus_topk", "draft_topk", "label_num_accepted", "split", "request_row")}
        if soft:
            cols.update({k: [] for k in ("bonus_prob_ids", "bonus_probs", "draft_prob_ids", "draft_probs")})
        for i, s in enumerate(sets):
            self.hid[off[i]:off[i + 1]] = torch.from_numpy(np.ascontiguousarray(ld(s, "drafter_hidden")[:, :H])).to(device)
            if target:
                self.tgt[off[i]:off[i + 1]] = torch.from_numpy(np.ascontiguousarray(ld(s, "target_hidden"))).to(device)
            for k in cols:
                a = ld(s, k)
                cols[k].append(np.asarray(a[:, :H] if k.startswith("draft_") else a))
            print(f"  loaded {s}: {n[i]:,} samples", flush=True)
        c = {k: np.concatenate(v) for k, v in cols.items()}
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)  # noqa: E731
        self.ctx_ids, self.ctx_p = t(c["last_accepted_prob_ids"]), t(c["last_accepted_probs"])
        self.dids = t(c["draft_token_ids"])
        self.lab = t(np.concatenate([c["bonus_topk"][:, None], c["draft_topk"]], 1))     # (N,T,L,8)
        self.t_ids = self.t_p = None
        if soft:                                                                    # (N,T,L,32)
            self.t_ids = t(np.concatenate([c["bonus_prob_ids"][:, None], c["draft_prob_ids"]], 1))
            self.t_p = t(np.concatenate([c["bonus_probs"][:, None], c["draft_probs"]], 1))
        acc = torch.from_numpy(c["label_num_accepted"].astype(np.int64)).to(device)
        self.acc_mask = acc[:, None] >= torch.arange(self.T, device=device)[None, :]
        self.split = c["split"]
        self.set_idx = np.repeat(np.arange(len(sets)), n)
        self.req_keys = np.char.add(np.char.add(np.array(sets)[self.set_idx], ":"),
                                    c["request_row"].astype(str))
        self.sets = sets

    def x(self, idx):
        return (self.hid[idx], self.ctx_ids[idx], self.ctx_p[idx], self.dids[idx],
                None if self.tgt is None else self.tgt[idx])

    def y(self, idx):
        b = len(idx)
        return torch.zeros(b, self.T, NUM_LAYERS, NUM_EXPERTS, device=self.device).scatter_(
            3, self.lab[idx].long(), 1.0)

    def y_soft(self, idx, T: int, lam: float, tau: float):
        """Qwen Data.y_soft: hard top-8 = 1; teacher ranks 9..T (disjoint from
        the top-8) get lam * (p / p_8) ** tau, capped at 1."""
        y = self.y(idx)
        p = self.t_p[idx].float()
        v = (p[..., 8:T] / p[..., 7:8].clamp(min=1e-8)).clamp(max=1.0).pow(tau) * lam
        return y.scatter_(3, self.t_ids[idx][..., 8:T].long(), v)

    @staticmethod
    def stats(a: torch.Tensor, idx: torch.Tensor):
        d = a[0].numel()
        s = torch.zeros(d, dtype=torch.float64, device=a.device)
        s2 = torch.zeros_like(s)
        for i in range(0, len(idx), 65536):
            h = a[idx[i:i + 65536]].reshape(-1, d).double()
            s += h.sum(0)
            s2 += (h * h).sum(0)
        mean = s / len(idx)
        return mean.float(), (s2 / len(idx) - mean * mean).clamp(min=0).sqrt().clamp(min=1e-6).float()


def prior_buffers(prior_path: Path) -> dict:
    """Train-time and deploy-time lookup tables: covered ids map to their own
    row, everything else to the appended fallback row (the corpus marginal)."""
    z = np.load(prior_path)
    ids, topk, freq = z["ids"], z["topk"], z["freq"]
    lut = np.full(int(ids.max()) + 2, len(ids), np.int64)
    lut[ids] = np.arange(len(ids))
    return {"prior_lut": torch.from_numpy(lut),
            "prior_topk": torch.from_numpy(np.concatenate([topk, z["fallback_ids"][None]])),
            "prior_freq": torch.from_numpy(np.concatenate([freq, z["fallback"][None]]))}


def check_prior_split(prior_path: Path, data: Data, partial: bool) -> str:
    """The prior is built from labels: it must contain no val/test request, and
    (full runs) exactly this run's train requests."""
    pr = set(np.load(prior_path)["train_requests"].tolist())
    held = set(data.req_keys[data.split != 0].tolist())
    leak = pr & held
    if leak:
        raise SystemExit(f"{prior_path}: {len(leak)} val/test requests are inside the prior "
                         f"(e.g. {sorted(leak)[:3]}) -- it would leak held-out routing")
    tr = set(data.req_keys[data.split == 0].tolist())
    if partial:
        return "no held-out request in the prior (partial run: train set not compared)"
    if not tr <= pr:
        raise SystemExit(f"{prior_path}: {len(tr - pr)} train requests of this run are missing from the prior")
    return f"verified: prior has 0 held-out requests; {len(tr)} train requests all inside ({len(pr)} in prior)"


@torch.no_grad()
def scores_by_token(model, data: Data, idx: torch.Tensor, bs: int = 2048):
    """One forward over idx -> per token j: (accepted scores, rejected scores),
    fp32 on the CPU, plus the matching sample indices."""
    model.eval()
    acc_s = [[] for _ in range(data.T)]
    rej_s = [[] for _ in range(data.T)]
    acc_i = [[] for _ in range(data.T)]
    rej_i = [[] for _ in range(data.T)]
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        out = model(*data.x(b))
        m = data.acc_mask[b]
        for j in range(data.T):
            acc_s[j].append(out[m[:, j], j].cpu())
            acc_i[j].append(b[m[:, j]])
            rej_s[j].append(out[~m[:, j], j].cpu())
            rej_i[j].append(b[~m[:, j]])
    cat = lambda v: [torch.cat(x) for x in v]  # noqa: E731
    return cat(acc_s), cat(acc_i), cat(rej_s), cat(rej_i)


def labels(data: Data, rows: torch.Tensor, j: int) -> torch.Tensor:
    if len(rows) == 0:
        return torch.zeros(0, NUM_LAYERS, NUM_EXPERTS, dtype=torch.bool)
    return torch.cat([torch.zeros(len(rows[i:i + 32768]), NUM_LAYERS, NUM_EXPERTS, dtype=torch.bool,
                                  device=data.device).scatter_(2, data.lab[rows[i:i + 32768], j].long(), True).cpu()
                      for i in range(0, len(rows), 32768)])


def val_ap(model, data: Data, idx) -> list[float]:
    s, r, _, _ = scores_by_token(model, data, idx)
    return [float(np.mean(ap_per_layer(s[j], labels(data, r[j], j), data.device))) for j in range(data.T)]


def evaluate(model, data: Data, idx, names: list[str]) -> dict:
    """Accepted rows (Qwen's headline definition), rejected rows, and both."""
    a_s, a_i, r_s, r_i = scores_by_token(model, data, idx)
    out = {}
    for which in ("accepted", "rejected", "combined"):
        aps, cov, nrows = {}, {}, {}
        for j, nm in enumerate(names):
            if which == "accepted":
                s, rows = a_s[j], a_i[j]
            elif which == "rejected":
                s, rows = r_s[j], r_i[j]
            else:
                s, rows = torch.cat([a_s[j], r_s[j]]), torch.cat([a_i[j], r_i[j]])
            nrows[nm] = int(len(rows))
            if len(rows) == 0:
                aps[nm] = cov[nm] = None
                continue
            y = labels(data, rows, j)
            aps[nm] = float(np.mean(ap_per_layer(s, y, data.device)))
            cov[nm] = {k: round(v, 4) for k, v in coverage(s, y, data.device).items()}
        valid = [v for v in aps.values() if v is not None]
        out[which] = {"ap_per_token": aps, "ap_mean_over_tokens": float(np.mean(valid)),
                      "coverage_per_token": cov, "n_rows_per_token": nrows}
    return out


def train(a, data: Data, tr: torch.Tensor, va: torch.Tensor, init_kwargs: dict, prior: dict):
    torch.manual_seed(a.seed)
    model = JointTokenExpertPredictor(**{**init_kwargs, "dropout": a.dropout}).to(data.device)
    model.load_state_dict({**model.state_dict(), **{k: v.to(data.device) for k, v in prior.items()}})
    mean, std = data.stats(data.hid, tr)
    model.hid_mean.copy_(mean.reshape(-1))
    model.hid_std.copy_(std.reshape(-1))
    if data.tgt is not None:
        mean, std = data.stats(data.tgt, tr)
        model.tgt_mean.copy_(mean)
        model.tgt_std.copy_(std)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    gen = torch.Generator(device=data.device).manual_seed(a.seed)
    torch.cuda.reset_peak_memory_stats(data.device)
    best, best_state, best_ep, best_tok, since, log = -1.0, None, -1, None, 0, []
    for epoch in range(a.max_epochs):
        model.train()
        t0 = time.time()
        perm = tr[torch.randperm(len(tr), device=data.device, generator=gen)]
        tot = torch.zeros((), device=data.device)
        for i in range(0, len(perm), a.batch_size):
            b = perm[i:i + a.batch_size]
            m = torch.ones(len(b), data.T, device=data.device) if a.full_labels else data.acc_mask[b].float()
            y = data.y_soft(b, a.soft_T, a.soft_lambda, a.soft_tau) if a.soft_labels else data.y(b)
            logits = model(*data.x(b))
            per_tok = F.binary_cross_entropy_with_logits(logits, y, reduction="none").mean((2, 3))
            if a.trunc_kd:
                # light forecaster tier option 2 (2026-10-29, Qwen winner): truncated distillation
                # -sum_{i in router top-32} q_i log softmax(z)_i, q renormalised over the 32, divided by
                # NUM_EXPERTS so trunc_lambda=1 matches BCE's per-logit gradient scale (= Qwen bce_trunc_kd)
                q = data.t_p[b].float()
                q = q / q.sum(-1, keepdim=True).clamp(min=1e-8)
                lsm = F.log_softmax(logits, -1).gather(-1, data.t_ids[b].long())
                per_tok = per_tok + a.trunc_lambda * (-(q * lsm).sum(-1).div(NUM_EXPERTS).mean(-1))
            loss = (per_tok * m).sum() / m.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach() * len(b)
        aps = val_ap(model, data, va)
        ap = float(np.mean(aps))
        log.append({"epoch": epoch + 1, "loss": float(tot) / len(tr), "val_ap": ap, "s": round(time.time() - t0)})
        print(f"  epoch {epoch+1} loss={float(tot)/len(tr):.4f} val_ap={ap:.4f} "
              f"per_token={[round(x, 3) for x in aps]} ({time.time()-t0:.0f}s)", flush=True)
        if ap > best:
            best, best_state, best_ep, best_tok, since = ap, copy.deepcopy(model.state_dict()), epoch, aps, 0
        else:
            since += 1
            if since >= a.patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_ep + 1, "n_epochs_run": epoch + 1, "best_val_ap": best,
                   "best_val_ap_per_token": best_tok, "epochs": log,
                   "n_params": sum(p.numel() for p in model.parameters()),
                   "gpu_peak_memory_bytes": torch.cuda.max_memory_allocated(data.device)}


def model_name(a) -> str:
    return (f"gemma4-26b-a4b_H{a.H}_per-token-routing_{1 + a.H}-tokens"
            f"__in-drafterhidden-{a.H}steps-plus-top32ctx-plus-prior"
            + ("-plus-targethidden" if a.target_hidden else "")
            + f"__joint-transformer-d{a.d_model}x{a.n_layers}-h{a.n_heads}-{a.mask}mask-ctxbonus"
            + ("-fulllabels" if a.full_labels else "")
            + (f"-softT{a.soft_T}l{a.soft_lambda}" if a.soft_labels else "")
            + (f"-trunckd{a.trunc_lambda:g}" if a.trunc_kd else "")
            + (f"-dec-grouped{a.dec_groups}x{a.dec_hidden}" if a.decoder == "grouped" else ""))


@torch.no_grad()
def export(a, model, data: Data, rows: torch.Tensor, init_kwargs: dict, card: dict, res: dict) -> dict:
    out = Path(a.save_model)
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    sel = rows[:4]
    x = data.x(sel)
    ref = model(*x)
    save_predictor(model, {**init_kwargs, "dropout": 0.0}, str(out / "model.pt"), extra={"card": card})
    dep = load_predictor(str(out / "model.pt")).to(data.device)
    got = dep(*x)
    dev = float((ref - got).abs().max())
    if not (dev < 1e-4 and torch.isfinite(got).all()):
        raise SystemExit(f"reloaded model disagrees: max|diff|={dev}")
    shutil.copy(HERE / "joint_predictor.py", out / "token_predictor.py")
    names = ("drafter_hidden", "ctx_prob_ids", "ctx_probs", "draft_token_ids", "target_hidden")
    torch.save({"inputs": {k: v.cpu() for k, v in zip(names, x) if v is not None},
                "expected_logits": got.cpu(), "tol": 1e-3}, out / "example_io.pt")
    (out / "model_card.json").write_text(json.dumps(card, indent=2))
    (out / "training_results.json").write_text(json.dumps(res, indent=2))
    return {"reload_max_abs_diff": dev, "dir": str(out)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--prior", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save-model", default=None, metavar="DIR")
    ap.add_argument("--seed", type=int, default=0, help="init + batch order; the split is the cache's")
    ap.add_argument("--max-epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--val-select-n", type=int, default=60_000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--mask", choices=["all", "full"], default="all")
    ap.add_argument("--bonus-slot", choices=["ctx", "learned"], default="ctx")
    ap.add_argument("--draft-embed", action="store_true", help="keep the draft-token embedding (Qwen dropped it)")
    ap.add_argument("--decoder", choices=["grouped", "none"], default="grouped")
    ap.add_argument("--dec-hidden", type=int, default=256)
    ap.add_argument("--dec-groups", type=int, default=6, help="must divide 30")
    ap.add_argument("--accepted-only", dest="full_labels", action="store_false",
                    help="mask rejected draft rows out of the loss (default: full labels, as deployed)")
    ap.add_argument("--target-hidden", action="store_true", help="screen 4a: target hidden state into ctx")
    ap.add_argument("--soft-labels", action="store_true", help="screen 4b: Qwen's soft_bce targets")
    ap.add_argument("--soft-T", type=int, default=16)
    ap.add_argument("--soft-lambda", type=float, default=0.25)
    ap.add_argument("--soft-tau", type=float, default=4.0)
    ap.add_argument("--trunc-kd", action="store_true", help="BCE + trunc_lambda * truncated top-32 CE (Qwen tier option 2)")
    ap.add_argument("--trunc-lambda", type=float, default=1.0)
    ap.add_argument("--max-per-set", type=int, default=None, help="smoke runs: first N samples per set")
    ap.add_argument("--smoke", action="store_true", help="2 epochs")
    a = ap.parse_args()
    if not 1 <= a.H <= 8:
        raise SystemExit("H must be 1..8")
    if a.smoke:
        a.max_epochs = 2
    t_start = time.time()
    names = token_names(a.H)
    print(f"loading {a.cache_root} sets={a.sets} H={a.H} target_hidden={a.target_hidden}", flush=True)
    data = Data(a.cache_root, a.sets, a.H, a.device, a.target_hidden, a.max_per_set, a.soft_labels or a.trunc_kd)
    prior_split = check_prior_split(a.prior, data, a.max_per_set is not None or a.sets != list(SETS))
    print(f"prior split: {prior_split}", flush=True)
    prior = prior_buffers(a.prior)
    idx = lambda m: torch.from_numpy(np.nonzero(m)[0]).to(a.device)  # noqa: E731
    is_s9 = np.char.startswith(np.array(a.sets)[data.set_idx], "s9-")
    tr, va_all = idx(data.split == 0), np.nonzero(data.split == 1)[0]
    va = torch.from_numpy(np.sort(np.random.RandomState(0).choice(
        va_all, size=min(a.val_select_n, len(va_all)), replace=False))).to(a.device)
    tests = {"s9": idx((data.split == 2) & is_s9), "s10": idx((data.split == 2) & ~is_s9),
             "all": idx(data.split == 2)}
    tests = {k: v for k, v in tests.items() if len(v)}
    sizes = {"train": len(tr), "val": len(va_all), "val_select": len(va),
             **{f"test_{k}": len(v) for k, v in tests.items()}}
    print(f"samples={len(data.split):,} {sizes}", flush=True)

    init_kwargs = {"horizon": a.H, "d_model": a.d_model, "n_layers": a.n_layers, "n_heads": a.n_heads,
                   "drafter_dim": HIDDEN, "num_layers": NUM_LAYERS, "num_experts": NUM_EXPERTS,
                   "vocab_size": VOCAB_SIZE if a.draft_embed else 2, "mask": a.mask,
                   "n_prior_rows": prior["prior_topk"].shape[0], "lut_size": prior["prior_lut"].numel(),
                   "bonus_slot": a.bonus_slot, "drop_draft_embed": not a.draft_embed,
                   "decoder": a.decoder, "dec_hidden": a.dec_hidden, "dec_groups": a.dec_groups,
                   "target_dim": BACKBONE_HIDDEN if a.target_hidden else 0}
    model, hist = train(a, data, tr, va, init_kwargs, prior)
    per_set = {}
    for k, rows in tests.items():
        per_set[k] = evaluate(model, data, rows, names)
        r = per_set[k]
        print(f"  test[{k}] accepted={r['accepted']['ap_mean_over_tokens']:.4f} "
              f"rejected={r['rejected']['ap_mean_over_tokens']:.4f} "
              f"combined={r['combined']['ap_mean_over_tokens']:.4f}", flush=True)
    head = per_set.get("s9") or next(iter(per_set.values()))
    res = {"name": model_name(a), "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
           "init_kwargs": init_kwargs, "prior": str(a.prior), "prior_split": prior_split,
           "split_sizes": sizes, "n_samples": int(len(data.split)), **hist, "test": per_set,
           "headline": {"test_set": "s9" if "s9" in per_set else next(iter(per_set)),
                        "accepted_ap_mean": head["accepted"]["ap_mean_over_tokens"],
                        "accepted_ap_per_token": head["accepted"]["ap_per_token"],
                        "hit_at_8_per_token": {n: head["accepted"]["coverage_per_token"][n]["coverage_at_8_mean"]
                                               for n in names}}}
    if a.save_model:
        card = {"name": res["name"], "model": "google/gemma-4-26B-A4B-it", "drafter": "google/gemma-4-26B-A4B-it-assistant",
                "H": a.H, "tokens": names, "num_layers": NUM_LAYERS, "num_experts": NUM_EXPERTS, "top_k": 8,
                # the trace logger took the router's fp32 logits; the live capture must match
                "router_logits_dtype": "float32",
                "task": f"per-token top-8 expert-routing prediction for the {1 + a.H} tokens of the next K={a.H} "
                        f"spec-decode chunk {names} (per token: multi-label over {NUM_LAYERS} layers x "
                        f"{NUM_EXPERTS} experts), one joint forward pass",
                "inputs": JointTokenExpertPredictor.__doc__, "init_kwargs": init_kwargs,
                "train_config": {k: getattr(a, k) for k in ("batch_size", "lr", "dropout", "max_epochs", "patience",
                                                             "full_labels", "seed", "soft_labels", "soft_T",
                                                             "soft_lambda", "soft_tau", "trunc_kd", "trunc_lambda")},
                "best_epoch": hist["best_epoch"], "val_ap_mean_over_tokens": hist["best_val_ap"],
                "test": per_set, "headline": res["headline"],
                "data": {"cache": str(a.cache_root), "sets": a.sets, "prior": str(a.prior),
                         "split": "Qwen forecaster split by prompt (split_by_line.json)", **sizes}}
        res["export"] = export(a, model, data, tests[res["headline"]["test_set"]], init_kwargs, card, res)
        print(f"  exported -> {a.save_model} {res['export']}", flush=True)
    res["wall_time_s"] = round(time.time() - t_start)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    print(f"==> val_ap={hist['best_val_ap']:.4f} headline test accepted AP={res['headline']['accepted_ap_mean']:.4f} "
          f"hit@8={list(res['headline']['hit_at_8_per_token'].values())} params={hist['n_params']/1e6:.1f}M "
          f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()

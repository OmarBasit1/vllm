#!/usr/bin/env python3
"""MoE-Infinity PLAN Phase 6 (L3/L4): train the pEAM head on V4p's frozen
forecaster (H8 verify predictor) and export the `MI-L` model folder.

Stages (one run):
  split    request_grouped_split(sorted S9 ids, seed=0) -> train / validation
           requests (the forecaster's and the EAMC's split); no manifest id in train
  labels   per request: its whole decode rEAM (bonus row + accepted draft rows,
           `build_eamc.request_reams`), each layer normalized to sum 1 (L1)
  features the frozen trunk's outputs for slots 0..2 (base token + 2 drafts), bf16
           autocast as deployed, drafter rows / draft ids >= 2 zero (draft 2)
  train    head = PEAMHead; loss = per-layer cross-entropy to the label
           distribution; Adam; early stop on validation loss
  eval     first 24 validation-manifest requests: recall@8 / @77 of each step's
           tokens (base + drafts 1-2), every layer, for the pEAM next to the
           MI-fc table (forecaster probs, slots 0-2), the EAMC average and the
           request's own final counts (hindsight = the label)
  export   <export>/peam_head.pt + model_card.json `peam_head`; checks that the
           exported module reproduces the forecaster's logits exactly and the
           trained head's pEAM on real rows

    python peam_train.py --cache ~/mi_l/peam_cache --stage9 ~/mi_l/qwen3_5_mtp \\
        --base-model <H8 folder> --export <H8-verify-peamhead folder> --out ~/mi_l/train
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_eamc as be  # noqa: E402

MANIFESTS = HERE.parent / "horizon_opt_mtp/manifests"
WORKLOADS = be.WORKLOADS
L, E = be.L, be.E
K = 2  # deployed draft depth (PLAN L8)
SLOTS = 3


def load_module(folder: Path):
    spec = importlib.util.spec_from_file_location(f"tp_{abs(hash(folder))}", folder / "token_predictor.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Rows:
    """The cache arrays of all workloads, rows concatenated in WORKLOADS order."""

    def __init__(self, root: Path):
        self.parts = []
        off = 0
        for wl in WORKLOADS:
            d = root / wl
            n = len(np.load(d / "label_num_accepted.npy", mmap_mode="r"))
            self.parts.append((wl, off, n, {
                "hid": np.load(d / f"drafter_hidden_k{K}.npy", mmap_mode="r"),
                "ids": np.load(d / f"draft_token_ids_k{K}.npy", mmap_mode="r"),
                "cid": np.load(d / "last_accepted_prob_ids.npy", mmap_mode="r"),
                "cpr": np.load(d / "last_accepted_probs.npy", mmap_mode="r"),
                "bonus": np.load(d / "bonus_topk.npy", mmap_mode="r"),
                "draft": np.load(d / "draft_topk.npy", mmap_mode="r"),
            }))
            off += n
        self.request_id = np.concatenate([np.load(root / wl / "request_id.npy") for wl in WORKLOADS])

    def gather(self, rows: np.ndarray, key: str) -> np.ndarray:
        out = []
        for _, off, n, arr in self.parts:
            m = (rows >= off) & (rows < off + n)
            if m.any():
                out.append((np.flatnonzero(m), np.asarray(arr[key][rows[m] - off])))
        res = np.empty((len(rows),) + out[0][1].shape[1:], out[0][1].dtype)
        for pos, v in out:
            res[pos] = v
        return res

    def inputs(self, rows: np.ndarray, dev: torch.device) -> tuple[torch.Tensor, ...]:
        b = len(rows)
        hid = torch.zeros(b, 8, 2048, dtype=torch.bfloat16, device=dev)
        hid[:, :K] = torch.from_numpy(self.gather(rows, "hid")).to(dev, torch.bfloat16)
        dids = torch.zeros(b, 8, dtype=torch.int64, device=dev)
        dids[:, :K] = torch.from_numpy(self.gather(rows, "ids").astype(np.int64)).to(dev)
        cid = torch.from_numpy(self.gather(rows, "cid")).to(dev)
        cpr = torch.from_numpy(self.gather(rows, "cpr")).to(dev)
        return hid, cid, cpr, dids


@torch.no_grad()
def trunk_slots(model, rows_obj: Rows, rows: np.ndarray, dev, bs: int = 1024) -> np.ndarray:
    out = np.empty((len(rows), SLOTS, model.norm.normalized_shape[0]), np.float16)
    for s in range(0, len(rows), bs):
        with torch.autocast(dev.type, dtype=torch.bfloat16, cache_enabled=False):
            x, _ = model.trunk(*rows_obj.inputs(rows[s:s + bs], dev))
        out[s:s + bs] = x[:, :SLOTS].float().cpu().numpy()
    return out


def step_tokens(rows_obj: Rows, rows: np.ndarray) -> np.ndarray:
    """Routing of each step's tokens: base (bonus) + drafts 1..K, [n, 1+K, L, 8]."""
    b: np.ndarray = rows_obj.gather(rows, "bonus").astype(np.int64)[:, None]
    d: np.ndarray = rows_obj.gather(rows, "draft")[:, :K].astype(np.int64)
    return np.concatenate([b, d], 1)


def recall(table: np.ndarray, toks: np.ndarray, k: int) -> float:
    """table [n, L, E] scores, toks [n, T, L, 8] -> mean share of each token's
    8 experts inside the table's top-k (per layer, ties to the lower id)."""
    top = np.argsort(-table, axis=-1, kind="stable")[..., :k]          # [n, L, k]
    inside = np.zeros(table.shape, bool)
    np.put_along_axis(inside, top, True, axis=-1)
    hit = np.take_along_axis(inside[:, None], toks, axis=-1)            # [n, T, L, 8]
    return float(hit.mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--stage9", type=Path, required=True, help="dir holding stage9/training_utils.py")
    ap.add_argument("--base-model", type=Path, required=True)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--eamc", type=Path, required=True, help="eamc_counts.npy (EAMC average baseline)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    log: dict = {"args": {k: str(v) for k, v in vars(a).items()}}
    t0 = time.time()

    # split (same rule and inputs as build_eamc.py)
    sys.path.insert(0, str(a.stage9))
    from stage9.training_utils import request_grouped_split
    R = Rows(a.cache)
    ids = R.request_id
    tr, va, _ = request_grouped_split(ids, seed=0)
    train_req, val_req = set(ids[tr].tolist()), set(ids[va].tolist())
    held = set()
    for name in ("validation.jsonl", "test.jsonl", "warmup.jsonl"):
        held |= {json.loads(x)["s9_request_id"] for x in open(MANIFESTS / name)}
    if train_req & held:
        raise SystemExit(f"{len(train_req & held)} manifest ids in train")
    print(f"[split] train {len(train_req)} req / {len(tr)} rows, validation {len(val_req)} req / "
          f"{len(va)} rows ({time.time() - t0:.0f}s)", flush=True)

    # labels
    be.S9 = a.cache
    reams: dict[str, np.ndarray] = {}
    for wl in WORKLOADS:
        rr, _ = be.request_reams(wl, train_req | val_req)
        reams.update(rr)
    req_list = sorted(reams)
    req_ix = {r: i for i, r in enumerate(req_list)}
    lab = np.stack([reams[r] for r in req_list])
    lab /= lab.sum(-1, keepdims=True)
    ent = -(lab * np.log(np.where(lab > 0, lab, 1))).sum(-1).mean(-1)   # per request
    print(f"[labels] {len(req_list)} requests ({time.time() - t0:.0f}s)", flush=True)

    # features from the frozen trunk
    tp = load_module(a.export)
    model = tp.load_predictor(str(a.base_model / "model.pt")).to(dev).to(torch.bfloat16).eval()
    rows = np.concatenate([tr, va])
    feats = trunk_slots(model, R, rows, dev)
    is_tr = np.r_[np.ones(len(tr), bool), np.zeros(len(va), bool)]
    row_lab = np.array([req_ix[r] for r in ids[rows]], np.int64)
    print(f"[features] {feats.shape} ({time.time() - t0:.0f}s)", flush=True)

    # train
    F = torch.from_numpy(feats).to(dev)
    Y = torch.from_numpy(lab.reshape(len(req_list), L, E)).to(dev)
    RL = torch.from_numpy(row_lab).to(dev)
    tr_ix = torch.from_numpy(np.flatnonzero(is_tr)).to(dev)
    va_ix = torch.from_numpy(np.flatnonzero(~is_tr)).to(dev)
    kw = {"d_model": feats.shape[2], "n_slots": SLOTS, "hidden": a.hidden, "dropout": a.dropout}
    head = tp.PEAMHead(**kw).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)

    def ce(ix: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(head(F[ix].float()), -1)
        return -(Y[RL[ix]] * logp).sum(-1).mean(-1)                  # [b] mean over layers

    @torch.no_grad()
    def val_loss() -> float:
        head.eval()
        tot = sum(float(ce(va_ix[s:s + 4096]).sum()) for s in range(0, len(va_ix), 4096))
        head.train()
        return tot / len(va_ix)

    best, best_ep, best_state, hist = float("inf"), -1, None, []
    for ep in range(a.max_epochs):
        perm = tr_ix[torch.randperm(len(tr_ix), device=dev)]
        run = 0.0
        for s in range(0, len(perm), a.batch):
            loss = ce(perm[s:s + a.batch]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += float(loss) * len(perm[s:s + a.batch])
        v = val_loss()
        hist.append({"epoch": ep, "train_ce": run / len(perm), "val_ce": v})
        print(f"[train] epoch {ep} train {run / len(perm):.4f} val {v:.4f} ({time.time() - t0:.0f}s)",
              flush=True)
        if v < best - 1e-5:
            best, best_ep = v, ep
            best_state = {k: t.detach().clone() for k, t in head.state_dict().items()}
        elif ep - best_ep >= a.patience:
            break
    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()
    val_ent = float(np.mean(ent[row_lab[~is_tr]]))
    log["train"] = {"history": hist, "best_epoch": best_ep, "val_ce": best,
                    "val_label_entropy": val_ent, "val_kl": best - val_ent}

    # eval on the first 24 validation-manifest requests
    man = [json.loads(x)["s9_request_id"] for x in open(MANIFESTS / "validation.jsonl")][:24]
    ev_rows = np.flatnonzero(np.isin(ids, man))
    toks = step_tokens(R, ev_rows)
    with torch.no_grad():
        inp = R.inputs(ev_rows, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, cache_enabled=False):
            x, cb = model.trunk(*inp)
            logits = model._token_logits(x, cb)
        peam = torch.softmax(head(x[:, :SLOTS].float()), -1).cpu().numpy()
        p = torch.sigmoid(logits[:, :SLOTS].float()).sum(1)
        mifc = (p / p.sum(-1, keepdim=True)).cpu().numpy()
    eamc = np.load(a.eamc).astype(np.float64)
    eamc /= np.maximum(eamc.sum(-1, keepdims=True), 1e-30)
    popular = np.broadcast_to(eamc.mean(0), peam.shape)
    own = lab[[req_ix[r] for r in ids[ev_rows]]].reshape(-1, L, E)
    log["eval_val24"] = {"rows": int(len(ev_rows)), "tokens_per_row": 1 + K}
    for name, t in (("mi_l_peam", peam), ("mi_fc_table", mifc), ("eamc_average", popular),
                    ("own_final_hindsight", own)):
        log["eval_val24"][name] = {f"recall@{k}": recall(np.asarray(t), toks, k) for k in (8, 77)}
    print("[eval]", json.dumps(log["eval_val24"]), flush=True)

    # export + checks
    a.export.mkdir(parents=True, exist_ok=True)
    if not (a.export / "model.pt").exists():
        shutil.copyfile(a.base_model / "model.pt", a.export / "model.pt")
    tp.save_peam_head(head.cpu(), kw, str(a.export / "peam_head.pt"),
                      extra={"split": "request_grouped_split(sorted S9 ids, seed=0)",
                             "train_requests": len(train_req), "val_requests": len(val_req),
                             "best_epoch": best_ep, "val_ce": best, "k": K, "slots": SLOTS})
    card = json.loads((a.base_model / "model_card.json").read_text())
    card["peam_head"] = {"file": "peam_head.pt", "slots": SLOTS, "deployed_drafts": K,
                         "target": "this request's whole decode rEAM, rows normalized (PLAN L1)",
                         "base_model": a.base_model.name, **log["train"], "eval_val24": log["eval_val24"]}
    card["peam_head"].pop("history")
    (a.export / "model_card.json").write_text(json.dumps(card, indent=1))
    exp = tp.load_predictor(str(a.export / "model.pt")).to(dev).to(torch.bfloat16).eval()
    base = load_module(a.base_model).load_predictor(str(a.base_model / "model.pt"))
    base = base.to(dev).to(torch.bfloat16).eval()
    chk = ev_rows[:256]
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, cache_enabled=False):
        inp = R.inputs(chk, dev)
        lg, pe = exp.forward_peam(*inp)
        lg0 = base(*inp)
    log["export_check"] = {
        "logits_max_abs_vs_base": float((lg.float() - lg0.float()).abs().max()),
        "peam_max_abs_vs_trained": float(np.abs(pe.cpu().numpy() - peam[:256]).max()),
        "peam_row_sum_max_err": float((pe.sum(-1) - 1).abs().max()),
    }
    print("[export]", json.dumps(log["export_check"]), f"({time.time() - t0:.0f}s)", flush=True)
    (a.out / "train_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()

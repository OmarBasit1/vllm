"""Package a trained joint predictor as a standalone model folder.

Same protocol as the Session 13 per-H MLPs in `agents_MTP_pred/models/`:
`model.pt` + `token_predictor.py` + `model_card.json` + `training_results.json`
+ `example_io.pt`, so the folder loads with nothing from this repo on the path.

The training model (`train_k8.JointPredictor`) takes the 16-tensor screening
input tuple and reads the routing prior from a cache-side array. The deployed
one (`joint_infer.JointTokenExpertPredictor`) takes the four tensors a serving
loop actually has and does the prior lookup itself from bundled buffers. The
weights are identical; `export_joint` copies them across and then asserts the
two models agree on real rows before writing anything.

Called from `train_k8.py --save-model DIR`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from stage9.joint_infer import JointTokenExpertPredictor, save_predictor

HERE = Path(__file__).resolve().parent


def _prior_buffers(prior_path: Path) -> dict:
    """The train-time lookup (train_k8.load_prior) as three tensors: ids that
    the prior covers map to their own row, everything else to the appended
    fallback row (the corpus marginal)."""
    z = np.load(prior_path)
    ids, topk, freq = z["ids"], z["topk"], z["freq"]
    n = len(ids)
    lut = np.full(int(ids.max()) + 2, n, np.int64)          # default = fallback row
    lut[ids] = np.arange(n)
    return {"prior_lut": torch.from_numpy(lut),
            "prior_topk": torch.from_numpy(np.concatenate([topk, z["fallback_ids"][None]])),
            "prior_freq": torch.from_numpy(np.concatenate([freq, z["fallback"][None]]))}


@torch.no_grad()
def export_joint(model, data, rows, out_dir: str | Path, card: dict, prior_path: Path,
                 n_example: int = 4, tol: float = 1e-3) -> dict:
    """model: a trained train_k8.JointPredictor. rows: test-row indices used for
    the parity check and `example_io.pt`. Returns the parity report."""
    out = Path(out_dir)
    # train_k8.model_card() nests the joint config under "arch"; older callers
    # passed it as "joint_cfg". Accept either, and fail loudly if neither is usable.
    jc = card.get("joint_cfg") or card.get("arch") or {}
    missing = [k for k in ("d_model", "n_layers", "mask", "ctx", "n_ctx") if k not in jc]
    if missing:
        raise SystemExit(f"card is missing joint config keys {missing}; got {sorted(jc)}")
    init_kwargs = {"horizon": model.H, "d_model": jc["d_model"], "n_layers": jc["n_layers"],
                   # head count is NOT in the state dict: attention reshapes by it, so a
                   # wrong value loads cleanly and computes something else
                   "n_heads": model.enc.layers[0].self_attn.num_heads,
                   "dropout": 0.0, "mask": jc["mask"], "ctx": jc["ctx"], "n_ctx": jc["n_ctx"],
                   "bonus_slot": getattr(model, "bonus_slot", "learned"),
                   "drop_draft_embed": getattr(model, "drop_draft_embed", False),
                   # the decoder's config is NOT recoverable from the state dict's key names
                   # alone (hidden width and group count shape it), so it travels explicitly;
                   # .get() defaults keep cards written before it existed exportable
                   "decoder": jc.get("decoder", "none"), "dec_hidden": jc.get("dec_hidden", 256),
                   "dec_groups": jc.get("dec_groups", 8),
                   "prior_mode": jc.get("prior_mode", "static"),
                   "prior_sources": list(jc.get("prior_sources", ("bi", "uni", "glob"))),
                   "gate_hidden": jc.get("gate_hidden", 128),
                   "n_hist": jc.get("n_hist", 0),
                   "vocab_size": (model.embed.weight.shape[0] if hasattr(model, "embed") else 2),
                   "drafter_dim": model.hid_mean.numel() // model.H}
    prior = _prior_buffers(prior_path)
    init_kwargs["n_prior_rows"] = prior["prior_topk"].shape[0]
    init_kwargs["lut_size"] = prior["prior_lut"].numel()
    gated = init_kwargs["prior_mode"] == "gated"
    if gated:
        # Decision 7V: the deployed model carries ONLY bigram table 0 (all train rows);
        # the out-of-fold tables 1/2 exist for training and never ship
        from stage9.gated_prior_tables import gated_tables
        gp = gated_tables(prior_path, init_kwargs["prior_sources"], tables=(0,))
        init_kwargs.update(gp_uni_rows=gp["uni_topk"].shape[0], gp_lut_size=gp["uni_lut"].numel(),
                           gp_bi_rows=gp["bi_keys"].numel() if "bi_keys" in gp else 1)
        prior.update({f"gprior.{k}": v for k, v in gp.items()})

    dep = JointTokenExpertPredictor(**init_kwargs)
    # `net` is a ModuleList alias of `head` kept for parameter counting; its
    # entries are the same tensors, so they are dropped, not re-loaded
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("net.")}
    missing, unexpected = dep.load_state_dict({**sd, **prior}, strict=False)
    if unexpected or [m for m in missing if not m.startswith("prior_")]:
        raise SystemExit(f"state_dict mismatch: missing={missing} unexpected={unexpected}")
    dep = dep.to(data.device).eval()
    model.eval()

    if gated and getattr(data, "tbl", None) is not None:
        # the deployed model ships only bigram table 0, so parity is only defined on
        # rows that read it. Every test row of a full run does; a truncated smoke run
        # re-splits requests and can hand out-of-fold "test" rows here
        rows = rows[data.tbl[rows] == 0]
        if len(rows) == 0:
            raise SystemExit("no table-0 rows to check export parity on")
    sel = rows[:n_example] if len(rows) >= n_example else rows
    x = data.x(sel)
    ref = model(*x)
    # x[16] = bonus_token_id, x[17] = bigram table id (0 on every test row)
    if gated and x[17] is not None and bool((x[17] != 0).any()):
        raise SystemExit("parity rows must read bigram table 0 -- got out-of-fold rows")
    # x[18:24] = history (h_pid, h_pp, h_emb, h_role, h_off, h_valid); empty without it
    hist = (dict(zip(("hist_prob_ids", "hist_probs", "hist_token_emb", "hist_role", "hist_offset",
                      "hist_valid"), x[18:24])) if init_kwargs["n_hist"] else {})
    got = dep(x[0], x[4], x[5], x[8], x[16] if gated else None, **hist)
    dev = float((ref - got).abs().max())
    if not (dev < tol and torch.isfinite(got).all()):
        raise SystemExit(f"exported model disagrees with the trained one: max|diff|={dev}")
    # top-8 agreement is what deployment consumes, so check it too, not only the logits
    same = float((ref.topk(8, -1).indices == got.topk(8, -1).indices).float().mean())

    out.mkdir(parents=True, exist_ok=True)
    save_predictor(dep.cpu(), init_kwargs, str(out / "model.pt"),
                   extra={"card": card, "parity_max_abs_diff": dev})
    shutil.copy(HERE / "joint_infer.py", out / "token_predictor.py")
    inputs = {"drafter_hidden": x[0].cpu(), "ctx_prob_ids": x[4].cpu(),
              "ctx_probs": x[5].cpu(), "draft_token_ids": x[8].cpu()}
    if gated:
        inputs["bonus_token_id"] = x[16].cpu()
    inputs.update({k: v.cpu() for k, v in hist.items()})
    torch.save({"inputs": inputs,
                "expected_logits": got.cpu(), "tol": tol},
               out / "example_io.pt")
    (out / "model_card.json").write_text(json.dumps(card, indent=2))
    return {"parity_max_abs_diff": dev, "parity_top8_agreement": same,
            "n_example_rows": int(len(sel)), "dir": str(out)}

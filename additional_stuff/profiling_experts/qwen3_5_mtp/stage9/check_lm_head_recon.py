"""TODO 4a.4 gate -- can the drafter's next-token distribution be recovered
OFFLINE from the logged hidden states?

The drafter's vocab candidates were never logged (`step.input_ids` is always
None, and the drafter's logged `topk_ids` is EXPERT routing, not vocab). But
the trace logger wraps `Qwen3_5MTP.forward` and stores its return value as
`output_hidden`, and that is exactly the tensor `compute_logits` hands to
`lm_head` (`qwen3_5_mtp.py`: forward -> logits_processor(self.lm_head, ...);
`speculator.py`: compute_logits(last_hidden_states)). So in principle

    draft distribution = softmax(lm_head @ output_hidden[row])

If that holds, the probability-weighted-candidate feature needs no
re-collection. This script PROVES or DISPROVES it cheaply, on a sample, before
anyone spends GPU time on the full 5.7M-row reconstruction.

The test: reconstruct the argmax for the row that produced each draft and
compare with the logged `req_draft_token_ids` of the COMPLETING iteration,
which stage9/verify_traces.py already checks against the draft rows' own
token_ids. Greedy decoding (temperature 0) means argmax must match ~100%.
A low rate means the norm placement or the logits scaling is wrong -- not
that the idea is dead.

    python -m stage9.check_lm_head_recon --chunks 6 --device cpu
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

from .tracefmt import TRACE_ROOT, chunk_jobs, decode_chunk, unpack

SNAP = "/export3/obasit/hf_home/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/*"
LM_HEAD_KEY = "lm_head.weight"
EMBED_KEY = "model.language_model.embed_tokens.weight"


def load_tensor(key: str):
    """Returns a torch tensor -- the checkpoint is bf16, which numpy cannot
    represent, so the read goes through torch and casts to fp32."""
    import torch  # noqa: F401  (safetensors needs the framework importable)
    from safetensors import safe_open
    idx = glob.glob(f"{SNAP}/model.safetensors.index.json")
    if not idx:
        raise SystemExit(f"no checkpoint index under {SNAP}")
    root = Path(idx[0]).parent
    wm = json.load(open(idx[0]))["weight_map"]
    if key not in wm:
        return None
    with safe_open(root / wm[key], framework="pt") as f:
        return f.get_tensor(key).float()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", default="codegen")
    ap.add_argument("--chunks", type=int, default=6)
    ap.add_argument("--max-rows", type=int, default=4000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="/export3/obasit/ClusterMoE/mtp_pred/stage9_summaries/lm_head_recon.json")
    a = ap.parse_args()
    t0 = time.time()
    import torch

    Wt = load_tensor(LM_HEAD_KEY)
    tied = Wt is None
    if tied:                      # some configs tie lm_head to the input embedding
        Wt = load_tensor(EMBED_KEY)
    print(f"lm_head {tuple(Wt.shape)} tied_to_embed={tied}, {time.time()-t0:.0f}s", flush=True)
    Wt = Wt.to(a.device)

    trace_dir = TRACE_ROOT / "verify" / a.workload
    jobs = chunk_jobs(trace_dir, a.chunks)
    # (iter_no -> per-step hidden that produced each draft), joined to the NEXT
    # iteration's req_draft_token_ids, which is the verified source of truth.
    reg: dict[int, np.ndarray] = {}
    truth: dict[int, np.ndarray] = {}
    for d, c in jobs:
        ch = decode_chunk(d, c)
        for it in ch["iterations"]:
            ino = int(it["iter_no"])
            steps = it.get("draft") or []
            acc = int(unpack(it["req_num_accepted"])[0])
            roles = unpack(it["token_role"])
            pre = bool((roles == 0).all())
            n = len(roles)
            if steps:
                K = len(steps)
                rows = []
                last = n - 1 if pre else acc
                for i in range(K):
                    if i == 0:
                        h = unpack(steps[0].get("output_hidden"))
                        rows.append(None if h is None else h[last])
                    else:
                        h = unpack(steps[i].get("output_hidden"))
                        rows.append(None if h is None or h.shape[0] < 1 else h[0])
                if all(r is not None for r in rows):
                    reg[ino] = np.stack(rows)
            if int(unpack(it["req_num_draft"])[0]) > 0:
                truth[ino] = np.asarray(it["req_draft_token_ids"][0], np.int64)

    pairs = [(t - 1, t) for t in truth if (t - 1) in reg]
    pairs = pairs[: max(1, a.max_rows // 8)]
    if not pairs:
        raise SystemExit("no register/complete pairs found")
    H = torch.from_numpy(np.concatenate([reg[p] for p, _ in pairs]).astype(np.float32)).to(a.device)
    T = np.concatenate([truth[t] for _, t in pairs])
    print(f"{len(pairs)} iteration pairs -> {H.shape[0]} drafter rows", flush=True)

    res = {"workload": a.workload, "pairs": len(pairs), "rows": int(H.shape[0]),
           "lm_head_tied_to_embed": bool(tied)}
    with torch.no_grad():
        logits = H @ Wt.T
        pred = logits.argmax(-1).cpu().numpy()
    res["argmax_match_frac"] = round(float((pred == T[: len(pred)]).mean()), 4)
    # per draft step, to see whether only step 0 works (row-indexing) or none
    K = reg[pairs[0][0]].shape[0]
    per = (pred == T[: len(pred)]).reshape(-1, K).mean(0)
    res["argmax_match_by_step"] = [round(float(x), 4) for x in per]
    with torch.no_grad():
        p = torch.softmax(logits, -1)
        top = p.topk(8, -1)
    res["mean_top1_prob"] = round(float(top.values[:, 0].mean()), 4)
    res["mean_top8_prob_mass"] = round(float(top.values.sum(-1).mean()), 4)
    res["verdict"] = ("RECOVERABLE -- no re-collection needed" if res["argmax_match_frac"] > 0.98
                      else "MISMATCH -- check norm placement / logits scaling before using this feature")
    print(json.dumps(res, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()

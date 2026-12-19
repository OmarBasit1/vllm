#!/usr/bin/env python3
"""MoE-Infinity PLAN Phase 1: pre-fill the EAMC from the training split.

Per training-split request, the decode rEAM (40 x 256 counts) is the sum of the
routing of every decode token the target processed. The source is the Stage 9
verify cache (one sample per MTP iteration): sample t's real tokens are its
bonus row plus the first `label_num_accepted` draft rows (`build_horizon_cache`
docstring; positions advance by exactly 1 + accepted, checked below). Routing
of a verified token does not depend on how it was proposed, so this equals the
autoregressive decode routing of the same text.

The rEAMs stream, in a seed-0 shuffled order, through an empty capacity-1,000
EAMC with the paper's rule (insert; when full, replace the most similar entry,
Appendix B.1), i.e. `moe_infinity.EAMC.insert`.

Splits re-derive the manifests' rule (`manifests/meta.json`):
`request_grouped_split(sorted S9 ids, seed=0)`; validation/test/warm-up ids
from the manifests must not appear in the source set.

    python build_eamc.py --out /export3/obasit/ClusterMoE/moe_infinity/eamc_train_c1000
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MI_PATH = REPO / "vllm/model_executor/offloader/moe_infinity.py"
_spec = importlib.util.spec_from_file_location("moe_infinity", MI_PATH)
assert _spec is not None and _spec.loader is not None
mi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mi)

S9 = Path("/export3/obasit/ClusterMoE/mtp_pred/horizon_cache_s9")
MANIFESTS = REPO / "additional_stuff/horizon_opt_mtp/manifests"
QWEN_MTP = Path("/export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/"
                "profiling_experts/qwen3_5_mtp")
WORKLOADS = ("codegen", "sharegpt", "wildchat")
L, E = mi.NUM_LAYERS, mi.NUM_EXPERTS


def request_reams(wl: str, keep: set[str]) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Decode rEAM and decode-token count of every request of `wl` in `keep`."""
    d = S9 / wl
    rid = np.load(d / "request_id.npy")
    acc = np.load(d / "label_num_accepted.npy").astype(np.int64)
    pos = np.load(d / "position.npy").astype(np.int64)
    bonus = np.load(d / "bonus_topk.npy", mmap_mode="r")
    draft = np.load(d / "draft_topk.npy", mmap_mode="r")
    k = draft.shape[1]
    if acc.min() < 0 or acc.max() > k:
        raise SystemExit(f"[{wl}] label_num_accepted outside [0, {k}]")
    starts = np.r_[0, np.flatnonzero(rid[1:] != rid[:-1]) + 1]
    ends = np.r_[starts[1:], len(rid)]
    if len(starts) != len(np.unique(rid)):
        raise SystemExit(f"[{wl}] request rows are not contiguous")
    layer_off = (np.arange(L, dtype=np.int64) * E)[:, None]  # [L, 1]
    reams, ntok = {}, {}
    for s, e in zip(starts, ends):
        r = str(rid[s])
        if r not in keep:
            continue
        a = acc[s:e]
        if not np.array_equal(pos[s + 1:e], pos[s:e - 1] + 1 + a[:-1]):
            raise SystemExit(f"[{wl}] {r}: positions do not advance by 1 + accepted")
        rows = [np.asarray(bonus[s:e], np.int64)]                         # [n, L, 8]
        dr = np.asarray(draft[s:e], np.int64)                             # [n, k, L, 8]
        rows.append(dr[np.arange(k)[None, :] < a[:, None]])               # accepted drafts
        rows = np.concatenate(rows)                                       # [T, L, 8]
        flat = (rows + layer_off[None]).reshape(-1)
        reams[r] = np.bincount(flat, minlength=L * E).reshape(L, E).astype(np.float32)
        ntok[r] = int(rows.shape[0])
        if ntok[r] != int(pos[e - 1] + 1 + a[-1] - pos[s]):
            raise SystemExit(f"[{wl}] {r}: token count disagrees with positions")
    return reams, ntok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--capacity", type=int, default=mi.EAMC_CAPACITY)
    ap.add_argument("--seed", type=int, default=0, help="stream-order shuffle seed")
    a = ap.parse_args()
    sys.path.insert(0, str(QWEN_MTP))
    from stage9.training_utils import request_grouped_split

    ids = np.concatenate([np.load(S9 / wl / "request_id.npy") for wl in WORKLOADS])
    tr, va, te = request_grouped_split(ids, seed=0)
    train, val, test = (set(ids[i].tolist()) for i in (tr, va, te))
    held_out = set()
    for name in ("validation.jsonl", "test.jsonl", "warmup.jsonl"):
        held_out |= {json.loads(x)["s9_request_id"] for x in open(MANIFESTS / name)}
    overlap = train & held_out
    if overlap or not held_out <= (val | test):
        raise SystemExit(f"split mismatch: {len(overlap)} train ids in manifests")
    print(f"train {len(train)}  validation {len(val)}  test {len(test)}  manifest ids {len(held_out)}")

    t0 = time.time()
    reams, ntok, wl_of = {}, {}, {}
    for wl in WORKLOADS:
        rr, nt = request_reams(wl, train)
        reams.update(rr)
        ntok.update(nt)
        wl_of.update({r: wl for r in rr})
        print(f"[{wl}] {len(rr)} train requests, {sum(nt.values())} decode tokens ({time.time() - t0:.0f}s)")
    if set(reams) != train:
        raise SystemExit(f"{len(train - set(reams))} train requests missing from the cache")
    for r, m in reams.items():
        if not np.array_equal(m.sum(axis=1), np.full(L, 8.0 * ntok[r])):
            raise SystemExit(f"{r}: a layer's counts do not sum to 8 x tokens")

    order = sorted(train)
    random.Random(a.seed).shuffle(order)
    eamc = mi.EAMC(a.capacity)
    slot_rid: list[str | None] = [None] * a.capacity
    for r in order:
        slot = eamc.insert(reams[r])
        if slot < 0:
            raise SystemExit(f"{r}: empty rEAM")
        slot_rid[slot] = r
    print(f"EAMC: {eamc.size} entries, {eamc.replacements} replacements ({time.time() - t0:.0f}s)")

    a.out.mkdir(parents=True, exist_ok=True)
    eamc.save(str(a.out / "eamc_counts.npy"))
    np.save(a.out / "train_reams.npy", np.stack([reams[r] for r in order]))
    kept = [r for r in slot_rid[: eamc.size] if r is not None]
    meta = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "paper": "arXiv:2401.14361 v3, Sec 4.5 + Appendix B.1",
        "source": str(S9),
        "tokens": "decode tokens processed by the target: bonus row + accepted draft rows per sample",
        "split_rule": "stage9.training_utils.request_grouped_split(sorted S9 ids, seed=0) -> train",
        "stream_order": f"sorted(train ids), random.Random({a.seed}).shuffle",
        "capacity": a.capacity,
        "size": eamc.size,
        "replacements": eamc.replacements,
        "similarity": "cosine of flattened row-normalized EAMs; replace the most similar (ties: lowest slot)",
        "files": {
            "eamc_counts.npy": "float32 [size, 40, 256] decode rEAM counts, slot order",
            "train_reams.npy": "float32 [n_train, 40, 256] every train request's decode rEAM, stream order",
        },
        "slot_request_ids": kept,
        "slot_workloads": [wl_of[r] for r in kept],
        "slot_decode_tokens": [ntok[r] for r in kept],
        "stream_request_ids": order,
        "checks": {
            "train_requests": len(train),
            "manifest_ids_in_train": len(overlap),
            "decode_tokens_train": int(sum(ntok.values())),
            "kept_per_workload": {wl: sum(wl_of[r] == wl for r in kept) for wl in WORKLOADS},
        },
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["checks"], indent=1))


if __name__ == "__main__":
    main()

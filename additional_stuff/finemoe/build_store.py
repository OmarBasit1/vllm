#!/usr/bin/env python3
"""FineMoE PLAN D3/D8/M2: build the pre-filled Expert Map Store from a
capture run (`VLLM_FINEMOE_CAPTURE_DIR`, `finemoe_runtime.FineMoECapture`).

Rows (`finemoe_runtime.load_capture`) are streamed in capture order through `ExpertMapStore` (capacity 1,000,
d = 6, RDY replacement), as the live store would have received them: decode
rows and prompt-end rows (C7, M1). Only measured requests of the capture
manifest are used (`chatcmpl-hopt-<i>-...`; the `hoptw-` warm-up requests
are validation-split and are dropped). Semantic embedding = the token's row
of the input embedding table (S2).

Checks (written to <out>.json): every used request is a manifest (training)
request; the top-k of each recorded distribution equals the routed ids.

    python build_store.py --capture <dir> --manifest manifests/train_capture.jsonl \
        --out /export3/obasit/ClusterMoE/finemoe/store_d6_c1000

Consolidated captures (request id = the request's `uid`, optionally with an
engine prefix such as `chatcmpl-` or a `-<suffix>`): pass `--requests
<dataset>/requests.jsonl` instead of `--manifest`; only `split=train` uids are
inserted, every other row is counted and dropped. `--model gemma` reads the
Gemma-4 embedding table; layer and expert counts come from the capture.
"""

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from vllm.model_executor.offloader import finemoe as fm  # noqa: E402
from vllm.model_executor.offloader.finemoe_runtime import load_capture  # noqa: E402

SNAP_GLOBS = {
    "qwen": "hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/*",
    "gemma": "hub/models--google--gemma-4-26B-A4B-it/snapshots/*",
}
HF_HOMES = [h for h in (os.environ.get("HF_HOME"), "/export3/obasit/hf_home") if h]
EMBED_KEY = "model.language_model.embed_tokens.weight"
MEASURED = re.compile(r"^chatcmpl-hopt-(\d+)-")


def load_embedding_table(model: str) -> np.ndarray:
    import torch
    from safetensors import safe_open

    snaps = [p for h in HF_HOMES for p in sorted(glob.glob(str(Path(h) / SNAP_GLOBS[model])))]
    if not snaps:
        raise SystemExit(f"no {model} snapshot under {HF_HOMES}")
    snap = snaps[0]
    index = json.load(open(Path(snap) / "model.safetensors.index.json"))
    with safe_open(str(Path(snap) / index["weight_map"][EMBED_KEY]), "pt") as f:
        return f.get_tensor(EMBED_KEY).to(torch.float32).numpy()


def topk_mismatch(probs: np.ndarray, topk: np.ndarray) -> np.ndarray:
    """Per (row, layer): True unless the routed ids are a valid top-k of the
    recorded distribution: k distinct experts, none with a lower probability
    than an unrouted one (ties at the k-th place are common, as the router's
    logits are bf16, and either side of a tie is a valid top-k)."""
    k = topk.shape[-1]
    routed = np.zeros(probs.shape, bool)
    np.put_along_axis(routed, topk.astype(np.int64), True, axis=-1)
    low = np.where(routed, probs, np.inf).min(-1)
    high = np.where(routed, -np.inf, probs).max(-1)
    return (routed.sum(-1) != k) | (high > low)


def manifest_index(rid: str, n: int) -> int | None:
    m = MEASURED.match(rid)
    if m is None:
        return None
    idx = int(m.group(1))
    if idx >= n:
        raise SystemExit(f"{rid}: index {idx} outside the manifest")
    return idx


def uid_of(rid: str, uid_index: dict[str, int]) -> int | None:
    """Index of the request whose uid `rid` carries: exact, after an engine
    prefix (`chatcmpl-`, `cmpl-`), and after dropping `-<suffix>` parts."""
    for pre in ("chatcmpl-", "cmpl-"):
        if rid.startswith(pre):
            rid = rid[len(pre):]
            break
    while rid:
        if rid in uid_index:
            return uid_index[rid]
        if "-" not in rid:
            return None
        rid = rid.rsplit("-", 1)[0]
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=HERE / "manifests/train_capture.jsonl")
    ap.add_argument("--requests", type=Path, default=None,
                    help="consolidated requests.jsonl: uid request ids, split=train only")
    ap.add_argument("--model", choices=sorted(SNAP_GLOBS), default="qwen")
    ap.add_argument("--out", type=Path, required=True, help="path without .npz")
    ap.add_argument("--capacity", type=int, default=fm.STORE_CAPACITY)
    ap.add_argument("--distance", type=int, default=fm.PREFETCH_DISTANCE)
    ap.add_argument("--kinds", default="0,1", help="row kinds to insert (0 decode, 1 prompt end)")
    a = ap.parse_args()

    if a.requests is not None:
        manifest = [json.loads(x) for x in open(a.requests)]
        group = "benchmark"
    else:
        manifest = [json.loads(x) for x in open(a.manifest)]
        group = "workload"
    uid_index = {r["uid"]: i for i, r in enumerate(manifest) if "uid" in r}
    kinds = {int(k) for k in a.kinds.split(",")}
    emb = load_embedding_table(a.model)
    cap = load_capture(a.capture)
    _, L, J = cap.probs.shape
    store = fm.ExpertMapStore(a.capacity, L, J, emb.shape[1], a.distance)
    c = {"rows_total": 0, "rows_warmup_or_other": 0, "rows_not_train": 0,
         "rows_kind_skipped": 0, "rows_no_token": 0, "rows_inserted": 0,
         "topk_rows_layers": 0, "topk_mismatch": 0, "replaced_rows_written_back": 0}
    used: set[int] = set()
    per_kind = {0: 0, 1: 0}
    t0 = time.time()
    req, kind, tok = cap.req_id, cap.kind, cap.token_id
    c["rows_total"] = len(req)
    for lo in range(0, len(req), 4096):
        mm = topk_mismatch(np.asarray(cap.probs[lo:lo + 4096]),
                           np.asarray(cap.topk[lo:lo + 4096]))
        c["topk_rows_layers"] += mm.size
        c["topk_mismatch"] += int(mm.sum())
    for i in range(len(req)):
        idx = (uid_of(str(req[i]), uid_index) if a.requests is not None
               else manifest_index(str(req[i]), len(manifest)))
        if idx is None:
            c["rows_warmup_or_other"] += 1
            continue
        if a.requests is not None and manifest[idx].get("split") != "train":
            c["rows_not_train"] += 1
            continue
        if int(kind[i]) not in kinds:
            c["rows_kind_skipped"] += 1
            continue
        if tok[i] < 0:
            c["rows_no_token"] += 1
            continue
        used.add(idx)
        per_kind[int(kind[i])] += 1
        before = store.size
        store.insert(emb[tok[i]], np.asarray(cap.probs[i]))
        c["rows_inserted"] += 1
        c["replaced_rows_written_back"] += store.size == before
        if c["rows_inserted"] % 5000 == 0:
            print(f"inserted {c['rows_inserted']}, {time.time() - t0:.0f}s", flush=True)
    frac = c["topk_mismatch"] / max(1, c["topk_rows_layers"])
    meta = {
        **c,
        "inserted_per_kind": per_kind,
        "topk_mismatch_fraction": frac,
        "requests_used": len(used),
        "requests_in_manifest": len(manifest),
        "workloads_used": {wl: sum(manifest[i][group] == wl for i in used)
                           for wl in sorted({r[group] for r in manifest})},
        "store_size": store.size, "capacity": a.capacity, "distance": a.distance,
        "num_layers": int(L), "num_experts": int(J), "model": a.model,
        "capture": str(a.capture),
        "manifest": str(a.requests if a.requests is not None else a.manifest),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    store.save(str(a.out) + ".npz")
    Path(str(a.out) + ".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    if frac > 1e-3:
        raise SystemExit(f"top-k check failed: {frac:.2%} of (row, layer) disagree")


if __name__ == "__main__":
    main()

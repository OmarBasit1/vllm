"""Buffers for joint_infer.GatedPrior, built from the prior files on disk.

Shared by the trainer (all three bigram tables: 0 = all train, 1/2 = out-of-fold)
and the exporter (table 0 only -- deployment never sees a fold table). The token
(`uni`) and global tables use exactly export_model._prior_buffers' conventions:
ids the prior covers map to their own row, everything else to one appended
fallback row holding the corpus marginal, whose support count is 0.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from stage9.joint_infer import BIGRAM_KEY_MUL, BIGRAM_TABLE_MUL

# token_prior_s9/bigram.npz (2026-09-23 morning) was built on the per-workload split
# that leaked trainer-test requests; only the _trainsplit build is valid
BIGRAM_PATH = Path(os.environ.get(
    "MTP_BIGRAM_PATH", "/export3/obasit/ClusterMoE/mtp_pred/token_prior_s9_trainsplit/bigram.npz"))


def gated_tables(prior_path: Path, sources, bigram_path: Path = BIGRAM_PATH,
                 tables=(0, 1, 2)) -> dict:
    z = np.load(prior_path)
    ids = z["ids"]
    n = len(ids)
    lut = np.full(int(ids.max()) + 2, n, np.int64)
    lut[ids] = np.arange(n)
    out = {"uni_lut": lut,
           "uni_topk": np.concatenate([z["topk"], z["fallback_ids"][None]]),
           "uni_freq": np.concatenate([z["freq"], z["fallback"][None]]),
           "uni_count": np.concatenate([z["count"].astype(np.int32), np.zeros(1, np.int32)]),
           "glob_topk": z["fallback_ids"], "glob_freq": z["fallback"]}
    if "bi" in sources:
        b = np.load(bigram_path)
        if int(b["key_mul"]) != BIGRAM_KEY_MUL:
            raise SystemExit(f"{bigram_path}: key_mul {int(b['key_mul'])} != {BIGRAM_KEY_MUL}")
        tables = sorted(tables)
        # each table's keys are ascending and the table id is the high part of the
        # key, so concatenating in table order keeps the whole array sorted
        out["bi_keys"] = np.concatenate([b[f"keys{t}"] + t * BIGRAM_TABLE_MUL for t in tables])
        out["bi_topk"] = np.concatenate([b[f"topk{t}"] for t in tables])
        out["bi_freq"] = np.concatenate([b[f"freq{t}"] for t in tables])
        out["bi_count"] = np.concatenate([b[f"count{t}"] for t in tables])
        if not (np.diff(out["bi_keys"]) > 0).all():
            raise SystemExit("bigram keys are not strictly ascending -- searchsorted would be wrong")
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}


def fold_assignment(bigram_path: Path = BIGRAM_PATH) -> tuple[set, set]:
    b = np.load(bigram_path)
    return set(b["fold_a"].tolist()), set(b["fold_b"].tolist())

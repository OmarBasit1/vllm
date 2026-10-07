"""Shared low-level access to Gemma-4 MTP trace directories (port of the
Qwen3.5 Stage 9 reader on branch mtp-expert-prediction).

Gemma-4-26B-A4B-it differences: 30 MoE layers x 128 experts (top-8); the
drafter (`-assistant`) is dense, so draft steps carry no routing; each draft
step logs `output_hidden` (draft dim 1024, produces the token) and
`output_backbone_hidden` (2816, fed to the next step as `input_hidden`);
`topk_weights` include a learned per-expert scale (`router_meta_pid*.npz`),
so `topk_weights / scale[layer, id]` is what sums to 1.

A trace directory holds `mtp_trace_pid*_chunkNNNNNNNN.msgpack.zst` files (64
engine iterations each) plus `index_pid*.jsonl` sidecars. Decoding is done
directly with zstandard + msgspec (no vllm import), so it runs in any env
that has numpy/zstandard/msgspec -- the `vllm-moe` conda env does.

Data model (verified against real K=8 traces by verify_traces.py -- read
that script's docstring for which invariants are actually checked):

* bs=1: every iteration carries exactly one request.
* Iteration roles: prefill rows are ROLE_PREFILL(0); a spec-decode chunk is
  [bonus(1), draft_1(2), ..., draft_K(1+K)].
* `req_num_accepted` of iteration t counts THAT iteration's chunk drafts.
  Rows 0..acc of chunk t are real tokens; rows acc+1..K were rejected (their
  target routing is still logged -- they were really executed).
* `req_draft_token_ids` of iteration t are the drafts BEING VERIFIED at t
  (proposed during t-1), and equal chunk t's draft-row `token_ids`.
* The drafter block of iteration t runs AFTER t's verify pass: step 0 covers
  every row of chunk t, and the state carried into step 1 (which proposes the
  drafts verified at t+1) is `step0.output_backbone_hidden[acc_t]`, i.e. row =
  this iteration's own accept count. Steps 1..K-1 are single-row.
* `prob_ids`/`probs` (prob_mode=topm_ids) ranks 0..7 are the model's real
  top-8 (spliced from topk_ids); ranks 8..31 come from an independent softmax
  with the real top-8 masked out, so they are a DIFFERENT basis from 0..7.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import msgspec
import numpy as np
import zstandard

NUM_LAYERS = 30
NUM_EXPERTS = 128
TOPK = 8
TOP_M = 32
HIDDEN = 1024           # drafter output_hidden (draft dim)
BACKBONE_HIDDEN = 2816  # target hidden; drafter input_hidden / output_backbone_hidden

ROLE_PREFILL = 0
ROLE_DECODE = 1
ROLE_DRAFT_BASE = 2

TRACE_ROOT = Path(os.environ.get("GEMMA4_TRACE_ROOT", str(Path.home() / "gemma4_traces")))
WORKLOADS = ("codegen", "sharegpt", "wildchat")
MODES = ("verify", "draft_only")


def unpack(packed):
    if packed is None:
        return None
    return np.frombuffer(packed["data"], dtype=np.dtype(packed["dtype"])).reshape(packed["shape"])


def load_index(trace_dir: str | Path) -> list[dict]:
    rows = []
    for p in sorted(Path(trace_dir).glob("index_pid*.jsonl")):
        with p.open() as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    # A live collector may be mid-append on the last line; its
                    # chunk is complete on disk but not yet indexed -- skip it.
                    continue
    rows.sort(key=lambda r: r["iter_start"])
    return rows


def decode_chunk(trace_dir: str | Path, chunk_name: str) -> dict:
    with open(os.path.join(trace_dir, chunk_name), "rb") as fp:
        payload = zstandard.ZstdDecompressor().decompress(fp.read())
    return msgspec.msgpack.Decoder().decode(payload)


def chunk_jobs(trace_dir: str | Path, limit: int | None = None) -> list[tuple[str, str]]:
    """(trace_dir, chunk_name) pairs in iteration order. Only chunks listed in
    the index are returned -- a chunk still being written by a live collector
    has no index row yet, so this is safe to run against an in-progress dir."""
    idx = load_index(trace_dir)
    if limit:
        idx = idx[:limit]
    return [(str(trace_dir), r["chunk"]) for r in idx]


def load_expert_scale(trace_dir: str | Path) -> np.ndarray | None:
    """[NUM_LAYERS, NUM_EXPERTS] per-expert routing scale, or None if absent.
    All servers writing into one dir load the same checkpoint; the first
    sidecar is used and the rest must match it."""
    paths = sorted(Path(trace_dir).glob("router_meta_pid*.npz"))
    if not paths:
        return None
    first = np.load(paths[0])["per_expert_scale"]
    for p in paths[1:]:
        if not np.array_equal(np.load(p)["per_expert_scale"], first):
            raise ValueError(f"{p}: per_expert_scale differs from {paths[0]}")
    return first

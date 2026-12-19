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
* `router_logits` (env VLLM_MTP_TRACE_ROUTER_LOGITS=1; header
  `router_logits_dtype` = float32): the router's raw fp32 logits over all
  128 experts. probs = softmax(router_logits); topk_ids = their top-8;
  topk_weights = renormalised top-8 probs x per_expert_scale (the scale is
  applied after the softmax and top-k only).

Request ids: the server's internal id is `chatcmpl-<X-Request-Id>-<8 hex>`
(OpenAI chat serving prepends `chatcmpl-`; the engine's input processor
appends `-` + 8 random hex chars). collect.py sends the workload
row's `uid` (`<benchmark>-<5-digit row>`) as X-Request-Id, so
`uid_from_req_id` recovers it. Older Gemma traces sent `<set>-<row>` (e.g. `s9-codegen-12`);
`row_from_uid` reads the row from either form. collect.py's end-of-run
request has uid `<tag>-flush` (`is_flush_uid`).

Consolidated-capture additions (absent in older traces; readers use .get):
* chunk header `prompt_tail`: 0/absent = every prompt row kept; N = only the
  last N prompt rows of each request were written (target rows and drafter
  step-0 rows; decode/verify rows are never dropped).
* per iteration `req_num_prompt_tokens` (prompt length P, -1 unknown) and,
  when prompt_tail > 0, `req_num_tail_dropped` (rows dropped from this
  iteration: `req_num_scheduled - req_num_tail_dropped == rows`) and
  `prompt_tail_skipped_iters_before` (prefill iterations dropped whole right
  before this record; `iter_no` jumps by exactly that much more than 1).
  Kept prompt rows keep their absolute `token_positions` (>= P - N).
* `iter_no` continues across server restarts into the same directory, so
  chunks of a resumed capture sort correctly by `iter_start`.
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
CONSOLIDATED_WORKLOADS = ("codegen", "sharegpt", "wildchat", "mmlu", "gsm8k", "longbench", "lmsys")
MODES = ("verify", "draft_only")
TOPM_IDS_MODES = ("topm_ids", "topm_ids_full")


def unpack(packed):
    if packed is None:
        return None
    return np.frombuffer(packed["data"], dtype=np.dtype(packed["dtype"])).reshape(packed["shape"])


def uid_from_req_id(req_id: str) -> str:
    """`chatcmpl-<uid>-<8 hex>` (or `cmpl-...`) -> `<uid>`; the id unchanged
    if it does not have that shape."""
    for prefix in ("chatcmpl-", "cmpl-"):
        if req_id.startswith(prefix):
            body = req_id[len(prefix):]
            head, sep, tail = body.rpartition("-")
            if sep and len(tail) == 8 and all(c in "0123456789abcdef" for c in tail):
                return head
            return body
    return req_id


def row_from_uid(uid: str) -> int | None:
    """`<benchmark>-<row>` -> row (the workload line), None if not numeric."""
    tail = uid.rpartition("-")[2]
    return int(tail) if tail.isdigit() else None


def tail_dropped(it: dict, i: int = 0) -> int:
    """Prompt rows prompt_tail dropped from request i of iteration `it`."""
    d = it.get("req_num_tail_dropped")
    return 0 if d is None else int(unpack(d)[i])


def prompt_len(it: dict, i: int = 0) -> int:
    """Prompt length of request i of iteration `it` (-1 unknown)."""
    p = it.get("req_num_prompt_tokens")
    return -1 if p is None else int(unpack(p)[i])


def is_flush_uid(uid: str) -> bool:
    """collect.py's end-of-run 1-token request (`<tag>-flush`)."""
    return uid.endswith("-flush")


def router_logits_f32(chunk: dict, tgt: dict) -> np.ndarray | None:
    """Iteration's raw router logits [rows, 30, 128] (float32), or None."""
    a = unpack(tgt.get("router_logits"))
    if a is None:
        return None
    if chunk.get("router_logits_dtype") == "bfloat16":
        return (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


def trace_k(trace_dir: str | Path, default: int = 8) -> int:
    """num_speculative_tokens from the first indexed chunk's header, else
    `default`."""
    jobs = chunk_jobs(trace_dir, 1)
    if not jobs:
        return default
    k = decode_chunk(*jobs[0]).get("num_speculative_tokens")
    return int(k) if k else default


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

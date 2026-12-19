"""Shared low-level access to Stage 9 MTP trace directories.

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
  drafts verified at t+1) is `step0.output_hidden[acc_t]`, i.e. row = this
  iteration's own accept count. Steps 1..K-1 are single-row.
* `prob_ids`/`probs` (prob_mode=topm_ids) ranks 0..7 are the model's real
  top-8 (spliced from topk_ids); ranks 8..31 come from an independent softmax
  with the real top-8 masked out, so they are a DIFFERENT basis from 0..7.

Request ids: the server's internal id is `chatcmpl-<X-Request-Id>-<8 hex>`
(OpenAI chat serving prepends `chatcmpl-`; the engine's input processor
appends `-` + 8 random hex chars). The consolidated capture sends the
workload row's `uid` (`<benchmark>-<5-digit row>`) as X-Request-Id, so
`uid_from_req_id` recovers it. Stage 9/10 traces sent no header: their ids
are `chatcmpl-<16 hex>-<8 hex>` and map to rows only by send order.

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
* chunk header `num_speculative_tokens` (K; `trace_k`), `model`, `spec_method`.
* prob_mode `topm_ids_full`: the topm_ids fields plus `target.router_logits`
  [rows, 40, 256], the raw router logits over all experts in the router's
  dtype (header `router_logits_dtype`, bfloat16 for Qwen3.5: stored as int16
  bit patterns; `router_logits_f32` decodes exactly). Router probabilities =
  softmax(router_logits.float()); topk_ids are their top-8. The stored top-32
  `probs` stay the router's bf16 softmax (agree to ~2**-8 relative). The
  drafter's MoE layer keeps top-32 only.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import msgspec
import numpy as np
import zstandard

NUM_LAYERS = 40
NUM_EXPERTS = 256
TOPK = 8
TOP_M = 32
HIDDEN = 2048

ROLE_PREFILL = 0
ROLE_DECODE = 1
ROLE_DRAFT_BASE = 2

TRACE_ROOT = Path("/export3/obasit/ClusterMoE/mtp_pred/traces/stage9")
# Default workload set of Stage 9/10 commands. Any directory name is accepted
# by the CLIs; the consolidated capture uses CONSOLIDATED_WORKLOADS.
WORKLOADS = ("codegen", "sharegpt", "wildchat")
CONSOLIDATED_WORKLOADS = ("codegen", "sharegpt", "wildchat", "mmlu", "gsm8k", "longbench", "lmsys")
MODES = ("verify", "draft_only")
# prob modes carrying top-32 probs with expert ids; "topm_ids_full" adds
# target.router_logits (all experts, see router_logits_f32)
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


def router_logits_f32(chunk: dict, tgt: dict) -> np.ndarray | None:
    """Iteration's raw router logits [rows, 40, 256] as float32 (exact), or
    None. Router probabilities = softmax over the last axis; topk_ids are the
    top-8 of each (row, layer). bfloat16 logits are stored as int16 bits."""
    a = unpack(tgt.get("router_logits"))
    if a is None:
        return None
    if chunk.get("router_logits_dtype") == "bfloat16":
        return (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


def trace_k(trace_dir: str | Path, default: int = 8) -> int:
    """num_speculative_tokens from the first indexed chunk's header (written
    by the consolidated capture), else `default`."""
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

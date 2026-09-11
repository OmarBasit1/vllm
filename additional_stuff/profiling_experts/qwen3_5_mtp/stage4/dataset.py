"""Stage 4 dataset builder: turn an MTP trace directory into
(features, label, horizon) samples for the future-expert-prediction task.

Join logic
----------
For a request R, consider consecutive iterations (t, t+1) where iteration t
scheduled a full drafter proposal (K chained draft steps) for R. Draft step
i (0-indexed) at iteration t predicts the token that gets *verified* at
iteration t+1, at horizon H = i + 1. The true expert routing for that
position is target.topk_ids at iteration t+1, at the token whose role is
ROLE_DRAFT_BASE + i for request R.

We only use iterations where R is the *sole* request with scheduled draft
tokens (draft-step rows aren't currently tagged by request when the drafter
batches multiple requests together, so multi-request draft iterations are
skipped for drafter-dependent features -- a known, documented scope limit,
see PROGRESS.md). This does not lose target-only signal: current_topk
(the persistence/expert-transition feature) and the label itself both come
from target blocks, which *are* correctly request-attributed via
token_req_index regardless of concurrency.
"""
from __future__ import annotations

import glob
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import zstandard
import msgspec

ROLE_PREFILL = 0
ROLE_DECODE = 1
ROLE_DRAFT_BASE = 2


def unpack(packed: dict[str, Any] | None) -> np.ndarray | None:
    if packed is None:
        return None
    return np.frombuffer(packed["data"], dtype=np.dtype(packed["dtype"])).reshape(
        packed["shape"]
    )


@dataclass
class Sample:
    workload: str
    request_id: str  # for request-grouped train/val/test splitting (Stage 6)
    horizon: int  # 1..K
    accepted: bool
    position: int
    true_topk: np.ndarray  # (num_layers, k) int
    drafter_hidden: np.ndarray | None  # (hidden,) float16
    drafter_topk: np.ndarray | None  # (k,) int
    drafter_probs: np.ndarray | None  # (m,) float16, top-m values
    current_topk: np.ndarray  # (num_layers, k) int -- "now" (bonus-token) routing


@dataclass
class _PendingDraft:
    iteration: dict
    req_idx: int
    draft: list[dict]
    current_topk: np.ndarray
    position: int
    num_accepted: int


def _decoder_and_decompressor():
    return msgspec.msgpack.Decoder(), zstandard.ZstdDecompressor()


def _iter_chunks(trace_dir: str) -> Iterator[dict]:
    decoder, decompressor = _decoder_and_decompressor()
    index_files = sorted(glob.glob(os.path.join(trace_dir, "index_pid*.jsonl")))
    for index_path in index_files:
        with open(index_path) as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                chunk_path = os.path.join(trace_dir, entry["chunk"])
                if not os.path.exists(chunk_path):
                    continue
                with open(chunk_path, "rb") as cf:
                    payload = decompressor.decompress(cf.read())
                yield decoder.decode(payload)


def stream_samples(trace_dir: str, workload: str, max_samples: int | None = None) -> Iterator[Sample]:
    pending: dict[str, _PendingDraft] = {}
    n_emitted = 0
    n_skipped_multireq = 0
    n_iterations = 0

    for chunk in _iter_chunks(trace_dir):
        for iteration in chunk["iterations"]:
            n_iterations += 1
            req_ids = iteration["req_ids"]
            roles = unpack(iteration["token_role"])
            tri = unpack(iteration["token_req_index"])
            topk_ids = unpack(iteration["target"]["topk_ids"])
            positions = unpack(iteration["token_positions"])
            req_num_accepted = unpack(iteration["req_num_accepted"])
            req_num_draft = unpack(iteration["req_num_draft"])

            # 1) Complete any pending drafts using this iteration's target block.
            for ridx, req_id in enumerate(req_ids):
                if req_id not in pending:
                    continue
                p = pending.pop(req_id)
                if topk_ids is None or roles is None or tri is None:
                    continue
                mask = tri == ridx
                my_roles = roles[mask]
                my_topk = topk_ids[mask]
                for i, step in enumerate(p.draft):
                    role_wanted = ROLE_DRAFT_BASE + i
                    hit = np.nonzero(my_roles == role_wanted)[0]
                    if hit.size == 0:
                        continue
                    true_topk = my_topk[hit[0]]
                    step_topk = unpack(step.get("topk_ids"))
                    step_probs = unpack(step.get("probs"))
                    step_hidden = unpack(step.get("output_hidden"))
                    drafter_topk = step_topk[-1] if step_topk is not None else None
                    drafter_probs = step_probs[-1] if step_probs is not None else None
                    drafter_hidden = step_hidden[-1] if step_hidden is not None else None
                    yield Sample(
                        workload=workload,
                        request_id=req_id,
                        horizon=i + 1,
                        accepted=(i < p.num_accepted),
                        position=p.position + 1 + i,
                        true_topk=true_topk.copy(),
                        drafter_hidden=None if drafter_hidden is None else drafter_hidden.copy(),
                        drafter_topk=None if drafter_topk is None else drafter_topk.copy(),
                        drafter_probs=None if drafter_probs is None else drafter_probs.copy(),
                        current_topk=p.current_topk.copy(),
                    )
                    n_emitted += 1
                if max_samples and n_emitted >= max_samples:
                    return

            # 2) Register this iteration's draft (if any) as pending, but only
            #    for iterations with a single request carrying draft data --
            #    draft-step rows aren't request-tagged, so we can't safely
            #    attribute them when >1 request drafts in the same iteration.
            if req_num_draft is None or not iteration.get("draft"):
                continue
            drafting_reqs = [i for i, v in enumerate(req_num_draft) if v > 0]
            if len(drafting_reqs) == 0:
                continue
            if len(drafting_reqs) > 1:
                n_skipped_multireq += 1
                continue
            ridx = drafting_reqs[0]
            req_id = req_ids[ridx]
            if topk_ids is None or roles is None or tri is None:
                continue
            mask = tri == ridx
            my_roles = roles[mask]
            my_topk = topk_ids[mask]
            my_positions = positions[mask] if positions is not None else None
            bonus_hit = np.nonzero(my_roles == ROLE_DECODE)[0]
            if bonus_hit.size == 0:
                # First-ever iteration for the request (pure prefill, no bonus
                # token yet) -- can't form a "current_topk" feature, skip.
                continue
            current_topk = my_topk[bonus_hit[0]]
            bonus_pos = int(my_positions[bonus_hit[0]]) if my_positions is not None else -1
            num_accepted = int(req_num_accepted[ridx]) if req_num_accepted is not None else 0
            pending[req_id] = _PendingDraft(
                iteration=iteration,
                req_idx=ridx,
                draft=iteration["draft"],
                current_topk=current_topk,
                position=bonus_pos,
                num_accepted=num_accepted,
            )

    if os.environ.get("STAGE4_DEBUG"):
        print(
            f"[{workload}] iterations={n_iterations} emitted={n_emitted} "
            f"skipped_multireq_iters={n_skipped_multireq}"
        )

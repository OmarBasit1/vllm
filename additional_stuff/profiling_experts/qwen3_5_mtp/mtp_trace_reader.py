"""Offline reader for MTP expert trace chunks written by MTPTraceCapturer.

Usage:
    reader = MTPTraceReader("/path/to/trace/dir")
    for it in reader.iterations():
        ...

    # or, to follow a single request across its lifetime:
    for it in reader.iterations_for_request("some-request-id"):
        ...
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import zstandard

# Token role codes -- kept in sync with vllm/model_executor/layers/fused_moe/
# mtp_trace_logger.py. Duplicated here rather than imported so this reader
# has no dependency on a vLLM install being importable.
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
class ChunkIndexEntry:
    chunk: str
    iter_start: int
    iter_end: int
    request_ids: list[str]


class MTPTraceReader:
    def __init__(self, trace_dir: str | Path) -> None:
        self.trace_dir = Path(trace_dir)
        self._decoder = msgspec.msgpack.Decoder()
        self._decompressor = zstandard.ZstdDecompressor()
        self._index = self._load_index()

    def _load_index(self) -> list[ChunkIndexEntry]:
        entries: list[ChunkIndexEntry] = []
        for index_path in sorted(self.trace_dir.glob("index_pid*.jsonl")):
            with index_path.open() as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    entries.append(
                        ChunkIndexEntry(
                            chunk=row["chunk"],
                            iter_start=row["iter_start"],
                            iter_end=row["iter_end"],
                            request_ids=row["request_ids"],
                        )
                    )
        entries.sort(key=lambda e: e.iter_start)
        return entries

    def _load_chunk(self, chunk_name: str) -> dict[str, Any]:
        path = self.trace_dir / chunk_name
        with path.open("rb") as fp:
            payload = self._decompressor.decompress(fp.read())
        return self._decoder.decode(payload)

    def chunks(self) -> Iterator[dict[str, Any]]:
        for entry in self._index:
            yield self._load_chunk(entry.chunk)

    def iterations(self) -> Iterator[dict[str, Any]]:
        for chunk in self.chunks():
            for iteration in chunk["iterations"]:
                yield self._with_chunk_context(iteration, chunk)

    def iterations_for_request(self, request_id: str) -> Iterator[dict[str, Any]]:
        for entry in self._index:
            if request_id not in entry.request_ids:
                continue
            chunk = self._load_chunk(entry.chunk)
            for iteration in chunk["iterations"]:
                if request_id in iteration["req_ids"]:
                    yield self._with_chunk_context(iteration, chunk)

    @staticmethod
    def _with_chunk_context(
        iteration: dict[str, Any], chunk: dict[str, Any]
    ) -> dict[str, Any]:
        iteration = dict(iteration)
        iteration["_target_layer_names"] = chunk["target_layer_names"]
        iteration["_draft_layer_names"] = chunk["draft_layer_names"]
        iteration["_num_experts"] = chunk["num_experts"]
        iteration["_hidden_size"] = chunk["hidden_size"]
        return iteration


def request_token_stream(iteration: dict[str, Any], request_id: str) -> dict[str, Any]:
    """Slice one iteration's per-token arrays down to a single request.

    Returns a dict with token_ids/positions/roles for just that request, plus
    the request-level scalars (num_draft, num_accepted, sampled ids).
    """
    req_ids = iteration["req_ids"]
    req_idx = req_ids.index(request_id)

    token_req_index = unpack(iteration["token_req_index"])
    mask = token_req_index == req_idx

    token_ids = unpack(iteration["token_ids"])[mask]
    positions = unpack(iteration["token_positions"])[mask]
    roles = unpack(iteration["token_role"])[mask]

    target = iteration["target"]
    topk_ids = unpack(target["topk_ids"])
    topk_ids = topk_ids[mask] if topk_ids is not None else None

    return {
        "token_ids": token_ids,
        "positions": positions,
        "roles": roles,
        "topk_ids": topk_ids,
        "num_draft": int(unpack(iteration["req_num_draft"])[req_idx]),
        "num_accepted": int(unpack(iteration["req_num_accepted"])[req_idx]),
        "draft_token_ids": iteration["req_draft_token_ids"][req_idx],
        "sampled_token_ids": iteration["req_sampled_token_ids"][req_idx],
    }


def replay_emitted_tokens(reader: MTPTraceReader, request_id: str) -> list[int]:
    """Reconstruct the full emitted-token sequence for a request from its
    trace, by concatenating `sampled_token_ids` across iterations in order.

    This is the Stage 2 validation primitive: for a greedy, single-request
    run, this must equal the actual output token IDs returned by the server.
    """
    emitted: list[int] = []
    for iteration in reader.iterations_for_request(request_id):
        stream = request_token_stream(iteration, request_id)
        emitted.extend(int(t) for t in stream["sampled_token_ids"])
    return emitted


def accepted_expert_sets(
    reader: MTPTraceReader, request_id: str
) -> list[tuple[int, np.ndarray]]:
    """For each iteration, return (absolute_position, topk_expert_ids) for
    every *accepted* token of this request (bonus token always included, plus
    accepted drafts). Rejected draft tokens are excluded.

    This is the Stage 2 validation primitive for checking that accepted-token
    routing matches a non-speculative run of the same prompt.
    """
    out: list[tuple[int, np.ndarray]] = []
    for iteration in reader.iterations_for_request(request_id):
        stream = request_token_stream(iteration, request_id)
        num_accepted = stream["num_accepted"]
        roles = stream["roles"]
        positions = stream["positions"]
        topk_ids = stream["topk_ids"]
        if topk_ids is None:
            continue
        for i, role in enumerate(roles):
            if role == ROLE_PREFILL:
                out.append((int(positions[i]), topk_ids[i]))
            elif role == ROLE_DECODE:
                out.append((int(positions[i]), topk_ids[i]))
            elif role >= ROLE_DRAFT_BASE:
                draft_pos = int(role) - ROLE_DRAFT_BASE
                if draft_pos < num_accepted:
                    out.append((int(positions[i]), topk_ids[i]))
    out.sort(key=lambda item: item[0])
    return out

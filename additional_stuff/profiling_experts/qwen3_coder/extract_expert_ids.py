#!/usr/bin/env python
"""Extract per-token top-k expert ids from qwen3_coder MoE profiling logs.

Reads every ``moe_request_profile_*.msgpack.zlib`` file under ``--log-dir``,
decodes only the ``expert_ids`` field of each layer (skips
``expert_probabilities`` / ``gate_input``, which dominate file size), and
concatenates per-request ``(T, num_layers, top_k) uint8`` arrays (row r =
sequence position r) into one corpus-wide array plus a request index.

Row r of a request is prefill iff it lies before the last ``n_decode`` rows,
where ``n_decode`` = number of iterations with ``token_count == 1`` (no
speculative decoding in this run, so that's an exact decode-step count).
This is robust to chunked prefill, unlike splitting off only ``iters[0]``.

Output (under --out-dir):
  expert_ids.u8.npy    (N_total_tokens, num_layers, top_k) uint8
  request_index.npz    one row per request: request_id, workload, pid,
                        session_ts, first_iter_no, row_start, row_end,
                        prompt_len, n_decode, has_dup_iterno
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import msgspec
import numpy as np


class Layer(msgspec.Struct):
    layer_no: int = -1
    expert_ids: list[list[int]] = []


class Iter(msgspec.Struct):
    iter_no: int = -1
    token_count: int = -1
    layers: list[Layer] = []


class Record(msgspec.Struct):
    request_id: str = ""
    moe_expert_activation: list[Iter] = []


_FNAME_RE = re.compile(
    r"^moe_request_profile_pid(?P<pid>\d+)_ts(?P<ts>[^_]+)_idx(?P<idx>\d+)_"
)

_decoder = None  # per-process, set in _init_worker


def _init_worker():
    global _decoder
    _decoder = msgspec.msgpack.Decoder(Record)


def _process_one(path: str):
    global _decoder
    if _decoder is None:
        _init_worker()
    fname = os.path.basename(path)
    m = _FNAME_RE.match(fname)
    pid = int(m.group("pid")) if m else -1
    ts = m.group("ts") if m else ""
    file_idx = int(m.group("idx")) if m else -1

    raw = open(path, "rb").read()
    rec = _decoder.decode(zlib.decompress(raw))

    iters = rec.moe_expert_activation
    if not iters:
        return None

    iter_nos = [it.iter_no for it in iters]
    has_dup = len(iter_nos) != len(set(iter_nos))

    segs = []
    n_decode = 0
    for it in iters:
        layers_sorted = sorted(it.layers, key=lambda L: L.layer_no)
        arr = np.asarray([L.expert_ids for L in layers_sorted], dtype=np.uint8)
        # arr: (num_layers, token_count, top_k) -> (token_count, num_layers, top_k)
        arr = arr.transpose(1, 0, 2)
        segs.append(arr)
        if it.token_count == 1:
            n_decode += 1

    ids = np.concatenate(segs, axis=0)
    total = ids.shape[0]
    prompt_len = total - n_decode

    return {
        "request_id": rec.request_id,
        "pid": pid,
        "session_ts": ts,
        "file_idx": file_idx,
        "first_iter_no": iter_nos[0],
        "prompt_len": prompt_len,
        "n_decode": n_decode,
        "has_dup_iterno": has_dup,
        "ids": ids,
    }


def _label_workload(request_id: str, prefix_map: dict[str, str]) -> str:
    if request_id.startswith("chatcmpl-"):
        return "mooncake"
    for prefix, name in prefix_map.items():
        if request_id.startswith("cmpl-" + prefix) or request_id.startswith(prefix):
            return name
    return "unknown"


def _build_prefix_map(traffic_log: str) -> dict[str, str]:
    """Parse `batched_run.log` for (dataset_name, dataset_path, request_id_prefix)
    triples, one per Namespace(...) line, and derive a short workload label."""
    prefix_map: dict[str, str] = {}
    if not os.path.isfile(traffic_log):
        return prefix_map
    pat = re.compile(
        r"dataset_name='(?P<name>[^']*)'.*?dataset_path='(?P<path>[^']*)'.*?"
        r"request_id_prefix='(?P<prefix>[^']*)'"
    )
    with open(traffic_log, "r", errors="ignore") as f:
        for line in f:
            if "request_id_prefix=" not in line:
                continue
            m = pat.search(line)
            if not m:
                continue
            name, path, prefix = m.group("name"), m.group("path"), m.group("prefix")
            if name != "custom":
                label = name
            else:
                stem = os.path.splitext(os.path.basename(path))[0].lower()
                stem = re.sub(r"_chunk_\d+$", "", stem)
                stem = re.sub(r"_\d+k?$", "", stem)
                if stem.startswith("longbench"):
                    label = "longbench"
                elif stem.startswith("mooncake"):
                    label = "mooncake"
                elif stem.startswith("wildchat"):
                    label = "wildchat"
                elif stem.startswith("coding"):
                    label = "coding"
                elif stem.startswith("reasoning"):
                    label = "reasoning"
                else:
                    label = stem
            prefix_map[prefix] = label
    return prefix_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--log-dir",
        default="/export3/obasit/ClusterMoE/qwen3_coder/pre_gating_logs",
    )
    ap.add_argument(
        "--out-dir",
        default="/export3/obasit/ClusterMoE/qwen3_coder/analysis/expert_coverage",
    )
    ap.add_argument(
        "--traffic-log",
        default="/export3/obasit/ClusterMoE/qwen3_coder/traffic/batched_run.log",
    )
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="debug: process only N files")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.log_dir, "*.msgpack.zlib")))
    if args.limit:
        files = files[: args.limit]
    print(f"[extract] {len(files)} files found under {args.log_dir}", flush=True)

    prefix_map = _build_prefix_map(args.traffic_log)
    print(f"[extract] {len(prefix_map)} workload prefixes parsed from traffic log", flush=True)

    t0 = time.time()
    id_chunks = []
    rows = []
    n_err = 0
    row_cursor = 0

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for i, result in enumerate(ex.map(_process_one, files, chunksize=1)):
            if result is None:
                n_err += 1
                continue
            ids = result["ids"]
            n = ids.shape[0]
            id_chunks.append(ids)
            rows.append(
                (
                    result["request_id"],
                    _label_workload(result["request_id"], prefix_map),
                    result["pid"],
                    result["session_ts"],
                    result["first_iter_no"],
                    row_cursor,
                    row_cursor + n,
                    result["prompt_len"],
                    result["n_decode"],
                    int(result["has_dup_iterno"]),
                )
            )
            row_cursor += n
            if (i + 1) % 50 == 0:
                dt = time.time() - t0
                print(
                    f"[extract] {i + 1}/{len(files)} files, {row_cursor} tokens, "
                    f"{dt:.0f}s elapsed",
                    flush=True,
                )

    print(f"[extract] done decoding: {row_cursor} tokens, {n_err} errors, "
          f"{time.time() - t0:.0f}s", flush=True)

    all_ids = np.concatenate(id_chunks, axis=0)
    del id_chunks
    assert all_ids.dtype == np.uint8
    assert all_ids.max() <= 127, f"unexpected expert id > 127: {all_ids.max()}"
    print(f"[extract] final array shape {all_ids.shape}, "
          f"{all_ids.nbytes / 1e6:.1f} MB", flush=True)

    out_ids = os.path.join(args.out_dir, "expert_ids.u8.npy")
    np.save(out_ids, all_ids)
    print(f"[extract] wrote {out_ids}", flush=True)

    dtype = np.dtype(
        [
            ("request_id", "U128"),
            ("workload", "U32"),
            ("pid", "i8"),
            ("session_ts", "U32"),
            ("first_iter_no", "i8"),
            ("row_start", "i8"),
            ("row_end", "i8"),
            ("prompt_len", "i8"),
            ("n_decode", "i8"),
            ("has_dup_iterno", "i8"),
        ]
    )
    idx_arr = np.array(rows, dtype=dtype)
    out_idx = os.path.join(args.out_dir, "request_index.npz")
    np.savez(out_idx, index=idx_arr)
    print(f"[extract] wrote {out_idx} ({len(idx_arr)} requests)", flush=True)

    total_prefill = int((idx_arr["prompt_len"]).sum())
    total_decode = int((idx_arr["n_decode"]).sum())
    print(f"[extract] totals: prefill_tokens={total_prefill} "
          f"decode_tokens={total_decode} sum={total_prefill + total_decode} "
          f"(array rows={all_ids.shape[0]})", flush=True)
    assert total_prefill + total_decode == all_ids.shape[0]


if __name__ == "__main__":
    main()

"""Stage 6 dataset builder: extends stage4/dataset.py's Sample/stream_samples
with the remaining candidate feature groups from PLAN.md's original list of
9, so a broader quick-scan can be run before narrowing down to a small set
of models for full tuning. stage4/dataset.py is left untouched (it's the
frozen record of exactly what Stage 4's published numbers were computed
from); this is a parallel, extended version for Stage 6 only.

New Sample fields, and what candidate feature group each backs (PLAN.md
numbering):
  draft_token_id     -> #3 draft token IDs (+ a learned embedding at model
                         time). NOTE: the trace logger's per-draft-step
                         `input_ids` field is never populated (checked
                         directly: 0/2048 non-null across a real trace) --
                         this uses `req_draft_token_ids` instead, which IS
                         populated and gives exactly the same information
                         (the K=4 proposed token ids per iteration).
  target_gate_input  -> #4 current-iteration target hidden state / gate
                         input. IMPORTANT CAVEAT: only ever captured for
                         every 4th layer (gate_input_mode=every_n,
                         every_n=4 -> layers [0,4,8,...,36], 10 of 40) for
                         disk-budget reasons in the original collection
                         design (both Stage 3 and Stage 5). This is a
                         SUBSAMPLE, not the full 40-layer signal -- a true
                         "full gate_input" test would need a new collection
                         at gate_input_mode=all. Labelled accordingly in
                         run_quick_scan.py's model names.
  gate_input_layers  -> which of the 40 layers target_gate_input covers
                         (constant across a run; carried per-sample for
                         simplicity).
  history_topk       -> #6 a window of the last W iterations' expert sets
                         for the same request. Leak-free: built from the
                         request's current_topk at iterations strictly
                         BEFORE the one this sample's horizon-H draft was
                         issued from, oldest-first, zero-padded if fewer
                         than W are available yet.
  history_len        -> how many of history_topk's W slots are real
                         (vs zero-padding), so a model can mask/weight.

Feature group #7 (cross-layer, layer-l routing -> layer-l' routing at the
SAME position) is architecturally a different task (no horizon, no join
across iterations) and is handled by a separate lightweight streamer in
run_quick_scan.py rather than folded into Sample.
"""
from __future__ import annotations

import glob
import json
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np
import zstandard
import msgspec

ROLE_PREFILL = 0
ROLE_DECODE = 1
ROLE_DRAFT_BASE = 2

HISTORY_WINDOW = 3  # W: how many past iterations' current_topk to carry


def unpack(packed: dict[str, Any] | None) -> np.ndarray | None:
    if packed is None:
        return None
    return np.frombuffer(packed["data"], dtype=np.dtype(packed["dtype"])).reshape(
        packed["shape"]
    )


@dataclass
class Sample:
    workload: str
    request_id: str
    horizon: int  # 1..K
    accepted: bool
    position: int
    true_topk: np.ndarray  # (num_layers, k) int
    drafter_hidden: np.ndarray | None  # (hidden,) float16
    drafter_topk: np.ndarray | None  # (k,) int
    drafter_probs: np.ndarray | None  # (m,) float16, top-m VALUES ONLY (no ids --
        # captured via .topk(m).values in the logger, not usable as a
        # per-expert weighting; kept for a "confidence shape" feature only)
    drafter_topk_weights: np.ndarray | None  # (k,) float16, weights PAIRED with
        # drafter_topk's ids (unlike drafter_probs) -- this is the correct
        # signal for feature #2's "own probabilities for its top-k"
    current_topk: np.ndarray  # (num_layers, k) int -- "now" (bonus-token) routing
    draft_token_id: int | None  # #3: the proposed token id for this draft step
    target_gate_input: np.ndarray | None  # (n_gate_layers, hidden) float16, SUBSAMPLED layers
    gate_input_layers: np.ndarray | None  # (n_gate_layers,) int -- which of the 40 layers
    history_topk: np.ndarray  # (W, num_layers, k) int, oldest-first, zero-padded
    history_len: int  # how many of the W slots are real (not padding)


@dataclass
class _PendingDraft:
    req_idx: int
    draft: list[dict]
    draft_token_ids: list[int]
    current_topk: np.ndarray
    position: int
    num_accepted: int
    target_gate_input: np.ndarray | None
    gate_input_layers: np.ndarray | None
    history_snapshot: np.ndarray  # (W, num_layers, k) at registration time
    history_len: int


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


def _history_array(hist: deque, num_layers: int, k: int) -> tuple[np.ndarray, int]:
    """(W, num_layers, k) int array, oldest-first, zero-padded at the front
    if fewer than W entries are available yet."""
    w = hist.maxlen
    out = np.zeros((w, num_layers, k), dtype=np.int16)
    n = len(hist)
    for i, arr in enumerate(hist):
        out[w - n + i] = arr
    return out, n


def stream_samples(trace_dir: str, workload: str, max_samples: int | None = None) -> Iterator[Sample]:
    pending: dict[str, _PendingDraft] = {}
    history: dict[str, deque] = {}  # req_id -> deque[current_topk], maxlen=HISTORY_WINDOW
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
            req_draft_token_ids = iteration.get("req_draft_token_ids")
            gate_input_all = unpack(iteration["target"].get("gate_input"))
            gate_input_layers = unpack(iteration["target"].get("gate_input_layers"))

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
                    step_topk_weights = unpack(step.get("topk_weights"))
                    drafter_topk = step_topk[-1] if step_topk is not None else None
                    drafter_topk_weights = (
                        step_topk_weights[-1] if step_topk_weights is not None else None
                    )
                    drafter_probs = step_probs[-1] if step_probs is not None else None
                    drafter_hidden = step_hidden[-1] if step_hidden is not None else None
                    draft_tok = (
                        p.draft_token_ids[i]
                        if p.draft_token_ids is not None and i < len(p.draft_token_ids)
                        else None
                    )
                    yield Sample(
                        workload=workload,
                        request_id=req_id,
                        horizon=i + 1,
                        accepted=(i < p.num_accepted),
                        position=p.position + 1 + i,
                        true_topk=true_topk.copy(),
                        drafter_hidden=None if drafter_hidden is None else drafter_hidden.copy(),
                        drafter_topk=None if drafter_topk is None else drafter_topk.copy(),
                        drafter_topk_weights=(
                            None if drafter_topk_weights is None else drafter_topk_weights.copy()
                        ),
                        drafter_probs=None if drafter_probs is None else drafter_probs.copy(),
                        current_topk=p.current_topk.copy(),
                        draft_token_id=draft_tok,
                        target_gate_input=(
                            None if p.target_gate_input is None else p.target_gate_input.copy()
                        ),
                        gate_input_layers=(
                            None if p.gate_input_layers is None else p.gate_input_layers.copy()
                        ),
                        history_topk=p.history_snapshot.copy(),
                        history_len=p.history_len,
                    )
                    n_emitted += 1
                if max_samples and n_emitted >= max_samples:
                    return

            # 2) Update every request's history buffer with this iteration's
            #    bonus-token current_topk, BEFORE registering a new pending
            #    draft (so the snapshot used below reflects strictly prior
            #    iterations -- no leakage of "now" into the history window).
            #    Done for every request with a decode/bonus token this
            #    iteration, not just the one that ends up drafting, so the
            #    window stays a true per-request iteration history.
            if topk_ids is not None and roles is not None and tri is not None:
                for ridx2, req_id2 in enumerate(req_ids):
                    mask2 = tri == ridx2
                    my_roles2 = roles[mask2]
                    bonus_hit2 = np.nonzero(my_roles2 == ROLE_DECODE)[0]
                    if bonus_hit2.size == 0:
                        continue
                    cur2 = topk_ids[mask2][bonus_hit2[0]]
                    h = history.setdefault(req_id2, deque(maxlen=HISTORY_WINDOW))
                    h.append(cur2.astype(np.int16))

            # 3) Register this iteration's draft (if any) as pending, but only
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
                continue
            current_topk = my_topk[bonus_hit[0]]
            bonus_pos = int(my_positions[bonus_hit[0]]) if my_positions is not None else -1
            num_accepted = int(req_num_accepted[ridx]) if req_num_accepted is not None else 0

            draft_token_ids = None
            if req_draft_token_ids is not None and ridx < len(req_draft_token_ids):
                draft_token_ids = list(req_draft_token_ids[ridx])

            tgi = None
            if gate_input_all is not None and gate_input_layers is not None:
                tgi = gate_input_all[mask][bonus_hit[0]]  # (n_gate_layers, hidden)

            # History snapshot: the deque for this request was already
            # updated with THIS iteration's current_topk in step 2 above, so
            # exclude the most recent entry (index -1) to keep the window
            # strictly prior to "now".
            h = history.get(req_id)
            if h is not None and len(h) > 0:
                prior = deque(list(h)[:-1], maxlen=HISTORY_WINDOW)
            else:
                prior = deque(maxlen=HISTORY_WINDOW)
            num_layers, k = current_topk.shape
            hist_snap, hist_len = _history_array(prior, num_layers, k)

            pending[req_id] = _PendingDraft(
                req_idx=ridx,
                draft=iteration["draft"],
                draft_token_ids=draft_token_ids,
                current_topk=current_topk,
                position=bonus_pos,
                num_accepted=num_accepted,
                target_gate_input=tgi,
                gate_input_layers=gate_input_layers,
                history_snapshot=hist_snap,
                history_len=hist_len,
            )

    if os.environ.get("STAGE4_DEBUG") or os.environ.get("STAGE6_DEBUG"):
        print(
            f"[{workload}] iterations={n_iterations} emitted={n_emitted} "
            f"skipped_multireq_iters={n_skipped_multireq}"
        )

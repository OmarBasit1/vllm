"""Stage 7 dataset builder: union-of-experts LABEL, restricted (per user
instruction, 2026-09-11) to horizon<=1 -- i.e. the union covers exactly the
two positions that occupy a K=1 spec-decode chunk: the ROLE_DECODE ("bonus")
token and the single ROLE_DRAFT_BASE+0 ("draft_1") token. See PLAN.md
Decision 7i. This is a scope reduction from the full 1+K union (Decision
7a/7c) -- the existing K=4 Stage 5 traces are reused unchanged, draft steps
2-4 are simply not read. `max_horizon` is a real parameter (not a hardcoded
constant), so lifting this restriction later is a one-line change, not a
rewrite.

Input features are UNCHANGED from stage6/dataset.py -- this module imports
its join/history machinery directly rather than re-implementing it, so the
leak-free history window, the "current_topk is the pre-registration bonus
routing" semantics, etc. all carry over exactly. The only thing that differs
is the LABEL: instead of stage6's single draft step's true_topk (a fixed-8
id list), Stage 7 emits the two SEPARATE id lists needed to build a
variable-cardinality (8 to 16 of 256) union multi-hot per layer -- that
union is assembled at array-build time (see union_arrays()), not per-sample,
since it's cheap to vectorize across the whole corpus at this scale (~1M
samples, uint8 -> ~10GB, unlike stage6's full 1+K version which would need
the lazy per-batch approach used in stage6/full_train.py).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Iterator

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.dataset import (  # noqa: E402
    ROLE_DECODE,
    ROLE_DRAFT_BASE,
    _history_array,
    _iter_chunks,
    _PendingDraft,
    unpack,
)
from stage6.models import NUM_EXPERTS, NUM_LAYERS  # noqa: E402
from collections import deque  # noqa: E402

HISTORY_WINDOW = 3


@dataclass
class UnionSample:
    workload: str
    request_id: str
    position: int
    accepted: bool  # was draft_1 (this sample's only unioned draft step) accepted
    bonus_topk: np.ndarray  # (num_layers, k) int -- ROLE_DECODE routing, LABEL component
    draft1_topk: np.ndarray  # (num_layers, k) int -- ROLE_DRAFT_BASE+0 routing, LABEL component
    drafter_hidden: np.ndarray | None  # (hidden,) float16 -- draft_1's drafter hidden state, INPUT
    drafter_topk: np.ndarray | None  # (k,) int -- draft_1's own top-k guess, INPUT
    drafter_topk_weights: np.ndarray | None
    drafter_probs: np.ndarray | None
    current_topk: np.ndarray  # (num_layers, k) -- bonus routing AT REGISTRATION time (t-1). INPUT, NOT the label.
    draft_token_id: int | None
    history_topk: np.ndarray  # (W, num_layers, k)
    history_len: int
    target_gate_input: np.ndarray | None  # (n_gate_layers, hidden) float16 -- gate input AT
        # REGISTRATION time (t-1), same timing as current_topk (it's literally the hidden
        # state that produced current_topk's routing for the subsampled layers). SUBSAMPLED:
        # only every_n=4 layers (10 of 40) were captured in collection. INPUT, not the label.
    gate_input_layers: np.ndarray | None  # (n_gate_layers,) int -- which of the 40 layers


def stream_union_samples(
    trace_dir: str, workload: str, max_horizon: int = 1, max_samples: int | None = None
) -> Iterator[UnionSample]:
    pending: dict[str, _PendingDraft] = {}
    history: dict[str, deque] = {}
    n_emitted = 0
    n_skipped_multireq = 0
    n_skipped_no_bonus = 0
    n_skipped_no_draft = 0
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
            gate_input_layers_this = unpack(iteration["target"].get("gate_input_layers"))

            # 1) Complete any pending drafts: the LABEL is the union of THIS
            #    iteration's ROLE_DECODE row (the bonus token -- the position
            #    that actually continues the sequence) with its first
            #    `max_horizon` ROLE_DRAFT_BASE rows. Both come from the SAME
            #    completing iteration's target block, since both positions
            #    are verified/computed in that one forward pass.
            for ridx, req_id in enumerate(req_ids):
                if req_id not in pending:
                    continue
                p = pending.pop(req_id)
                if topk_ids is None or roles is None or tri is None:
                    continue
                mask = tri == ridx
                my_roles = roles[mask]
                my_topk = topk_ids[mask]

                bonus_hit = np.nonzero(my_roles == ROLE_DECODE)[0]
                if bonus_hit.size == 0:
                    n_skipped_no_bonus += 1
                    continue
                bonus_topk = my_topk[bonus_hit[0]]

                n_steps = min(max_horizon, len(p.draft))
                if n_steps == 0:
                    n_skipped_no_draft += 1
                    continue
                hit0 = np.nonzero(my_roles == ROLE_DRAFT_BASE)[0]
                if hit0.size == 0:
                    n_skipped_no_draft += 1
                    continue
                draft1_topk = my_topk[hit0[0]]

                step = p.draft[0]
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
                    p.draft_token_ids[0]
                    if p.draft_token_ids is not None and len(p.draft_token_ids) > 0
                    else None
                )

                yield UnionSample(
                    workload=workload,
                    request_id=req_id,
                    position=p.position + 1,
                    accepted=(p.num_accepted >= 1),
                    bonus_topk=bonus_topk.copy(),
                    draft1_topk=draft1_topk.copy(),
                    drafter_hidden=None if drafter_hidden is None else drafter_hidden.copy(),
                    drafter_topk=None if drafter_topk is None else drafter_topk.copy(),
                    drafter_topk_weights=(
                        None if drafter_topk_weights is None else drafter_topk_weights.copy()
                    ),
                    drafter_probs=None if drafter_probs is None else drafter_probs.copy(),
                    current_topk=p.current_topk.copy(),
                    draft_token_id=draft_tok,
                    history_topk=p.history_snapshot.copy(),
                    history_len=p.history_len,
                    target_gate_input=(
                        None if p.target_gate_input is None else p.target_gate_input.copy()
                    ),
                    gate_input_layers=(
                        None if p.gate_input_layers is None else p.gate_input_layers.copy()
                    ),
                )
                n_emitted += 1
                if max_samples and n_emitted >= max_samples:
                    return

            # 2) Update every request's history buffer with this iteration's
            #    bonus-token current_topk -- identical to stage6/dataset.py.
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

            # 3) Register this iteration's draft (if any) as pending -- same
            #    single-drafting-request restriction as stage6/dataset.py.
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

            h = history.get(req_id)
            if h is not None and len(h) > 0:
                prior = deque(list(h)[:-1], maxlen=HISTORY_WINDOW)
            else:
                prior = deque(maxlen=HISTORY_WINDOW)
            num_layers, k = current_topk.shape
            hist_snap, hist_len = _history_array(prior, num_layers, k)

            tgi = None
            if gate_input_all is not None and gate_input_layers_this is not None:
                tgi = gate_input_all[mask][bonus_hit[0]]  # (n_gate_layers, hidden)

            pending[req_id] = _PendingDraft(
                req_idx=ridx,
                draft=iteration["draft"],
                draft_token_ids=draft_token_ids,
                current_topk=current_topk,
                position=bonus_pos,
                num_accepted=num_accepted,
                target_gate_input=tgi,
                gate_input_layers=gate_input_layers_this,
                history_snapshot=hist_snap,
                history_len=hist_len,
            )

    if os.environ.get("STAGE7_DEBUG"):
        print(
            f"[{workload}] iterations={n_iterations} emitted={n_emitted} "
            f"skipped_multireq_iters={n_skipped_multireq} "
            f"skipped_no_bonus={n_skipped_no_bonus} skipped_no_draft={n_skipped_no_draft}"
        )


def union_multihot(bonus_topk: np.ndarray, draft_topk: np.ndarray, num_experts: int = NUM_EXPERTS) -> np.ndarray:
    """bonus_topk, draft_topk: (N, num_layers, k) int -> (N, num_layers, num_experts)
    uint8 multi-hot union. Vectorized across the whole corpus at once --
    cheap at Stage 7's K=1 scale (~1M samples x 40 x 256 x 1 byte = ~10GB),
    unlike stage6's full 1+K union which needed lazy per-batch expansion.
    """
    n, layers, k = bonus_topk.shape
    out = np.zeros((n, layers, num_experts), dtype=np.uint8)
    sample_idx = np.arange(n)[:, None, None]
    layer_idx = np.arange(layers)[None, :, None]
    out[sample_idx, layer_idx, bonus_topk] = 1
    out[sample_idx, layer_idx, draft_topk] = 1
    return out

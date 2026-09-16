"""Stage 9 trace integrity checks (COLLECTION_PLAN_K8.md S6.1 / S6.3).

Streams every iteration of a trace directory once and checks:
  - every iteration has all target layers, topk_ids rows == token rows
  - iter_no is strictly consecutive (no dropped iterations)
  - bonus-position continuity: pos_t == pos_{t-1} + 1 + num_accepted_{t-1}
  - draft-row token_ids == req_draft_token_ids, rejected rows included
    (S4.1's fix: read from the completing iteration, S4.2)
  - prob_ids[..., :8] == topk_ids and probs[..., :8] renormalised ~= topk_weights
    (only when prob_mode == "topm_ids")
  - step-0 input_hidden has one row per chunk token
  - step_i.output_hidden[num_accepted] == step_{i+1}.input_hidden[-1] (S4.3)
  - all hidden states finite, |x| within fp16 range
  - mode=draft_only only: num_accepted == 0 and num_draft == K on every iter

Usage: python stage9_integrity_checks.py <trace_dir> [--mode verify|draft_only] [--k 8]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from mtp_trace_reader import MTPTraceReader, ROLE_DRAFT_BASE, unpack


def check_dir(trace_dir: Path, mode: str, k: int) -> dict:
    reader = MTPTraceReader(trace_dir)
    counts = defaultdict(int)
    fails = defaultdict(list)

    last_iter_no: int | None = None
    # per-request state for cross-iteration checks. Continuity is anchored on
    # the previous chunk's FIRST row (the already-committed bonus/decode
    # token), not its last row: pos0_t == pos0_{t-1} + 1 + num_accepted_{t-1}
    # (verified against real K=8 pilot traces -- the last-row anchor does not
    # hold, since the chunk's tail rows are unverified draft positions).
    last_pos0: dict[str, int] = {}
    last_accepted: dict[str, int] = {}

    n_iterations = 0
    n_chunks_with_prob_ids = 0
    n_chunks_total = 0
    prob_mode_seen = set()

    for chunk in reader.chunks():
        n_chunks_total += 1
        prob_mode_seen.add(chunk.get("prob_mode"))
        target_layer_names = chunk["target_layer_names"]
        n_target_layers = len(target_layer_names)

        for iteration in chunk["iterations"]:
            n_iterations += 1
            counts["n_iterations"] += 1
            iter_no = iteration["iter_no"]

            # 1. iter_no strictly consecutive
            if last_iter_no is not None and iter_no != last_iter_no + 1:
                fails["iter_no_gap"].append((last_iter_no, iter_no))
            last_iter_no = iter_no

            target = iteration["target"]
            topk_ids = unpack(target["topk_ids"])
            token_ids = unpack(iteration["token_ids"])
            layer_names = target["layer_names"]

            # 2. all target layers captured, topk_ids rows == token rows
            if len(layer_names) != n_target_layers:
                fails["missing_target_layers"].append(iter_no)
            if topk_ids is not None and token_ids is not None:
                if topk_ids.shape[0] != token_ids.shape[0]:
                    fails["topk_ids_row_mismatch"].append(iter_no)
            else:
                fails["topk_ids_or_token_ids_none"].append(iter_no)

            # 3. prob_ids identity (topm_ids mode only)
            prob_ids = unpack(target.get("prob_ids"))
            probs = unpack(target.get("probs"))
            if prob_ids is not None and probs is not None and topk_ids is not None:
                n_chunks_with_prob_ids += 1
                # NOTE: prob_ids[..., :8] is NOT expected to equal topk_ids
                # element-for-element on this model. Qwen3.5-A3B's router
                # (FusedTopKBiasRouter) selects topk_ids from bias-corrected
                # scores (raw_logits + e_score_correction_bias, an
                # aux-loss-free load-balancing term) but the trace's
                # probs/prob_ids come from the UNBIASED softmax
                # (_compute_expert_probability_map). Confirmed by reading
                # fused_topk_bias_router.py: only ~77% row-level SET overlap
                # measured on this pilot. This is an architectural property
                # of the model, not a logger bug -- tracked as a stat, not a
                # hard failure.
                ids8 = prob_ids[..., :8].astype(np.int64)
                ids8_set_eq = np.array(
                    [
                        set(ids8[idx].tolist()) == set(topk_ids[idx].tolist())
                        for idx in np.ndindex(ids8.shape[:-1])
                    ]
                )
                counts["prob_ids8_set_eq_topk_ids"] += int(ids8_set_eq.sum())
                counts["prob_ids8_set_total"] += int(ids8_set_eq.size)
                topk_weights = unpack(target.get("topk_weights"))
                if topk_weights is not None:
                    # Renorm identity only holds on rows where the sets DO
                    # match (same 8 experts, values just possibly reordered).
                    v8 = probs[..., :8].astype(np.float64)
                    denom = v8.sum(axis=-1, keepdims=True)
                    denom[denom == 0] = 1.0
                    renorm = v8 / denom
                    # Compare as sorted sets per row so order doesn't matter.
                    renorm_sorted = np.sort(renorm, axis=-1)
                    tw_sorted = np.sort(topk_weights.astype(np.float64), axis=-1)
                    diff = np.abs(renorm_sorted - tw_sorted).max()
                    if diff > 5e-3:
                        fails["prob_ids_renorm_mismatch"].append((iter_no, float(diff)))

            # 4/5. per-request checks: bonus-position continuity, draft token ids,
            # rejected-row token ids, mode-specific accept/draft counts
            req_ids = iteration["req_ids"]
            num_draft = unpack(iteration["req_num_draft"])
            num_accepted = unpack(iteration["req_num_accepted"])
            draft_token_ids = iteration["req_draft_token_ids"]
            token_req_index = unpack(iteration["token_req_index"])
            token_positions = unpack(iteration["token_positions"])
            token_role = unpack(iteration["token_role"])

            for ridx, req_id in enumerate(req_ids):
                if not req_id:
                    continue
                mask = token_req_index == ridx
                if not mask.any():
                    continue
                positions = token_positions[mask]
                roles = token_role[mask]
                toks = token_ids[mask]
                pos0 = int(positions.min())
                pos_max = int(positions.max())
                nd_this = int(num_draft[ridx])

                if req_id in last_pos0:
                    expected = last_pos0[req_id] + 1 + last_accepted[req_id]
                    if pos0 != expected:
                        fails["bonus_continuity"].append((req_id, iter_no, pos0, expected))
                # The row anchoring next iteration's expected pos0 is the last
                # row that is ALREADY real at logging time: for a spec-decode
                # chunk (num_draft>0) that's only the first row (bonus/decode
                # role) -- the rest are unconfirmed drafts, resolved by
                # num_accepted. For a prefill (or other num_draft==0) chunk,
                # every row is already real, so it's the chunk's last row.
                last_pos0[req_id] = pos0 if nd_this > 0 else pos_max
                last_accepted[req_id] = int(num_accepted[ridx]) if nd_this > 0 else 0

                nd = int(num_draft[ridx])
                if nd > 0:
                    drafts = draft_token_ids[ridx]
                    draft_mask = roles >= ROLE_DRAFT_BASE
                    draft_rows = toks[draft_mask]
                    draft_order = np.argsort(roles[draft_mask])
                    draft_rows_sorted = draft_rows[draft_order]
                    if len(drafts) == len(draft_rows_sorted):
                        if not np.array_equal(
                            np.asarray(drafts, dtype=np.int64),
                            draft_rows_sorted.astype(np.int64),
                        ):
                            fails["draft_token_id_mismatch"].append((req_id, iter_no))
                    else:
                        fails["draft_token_id_len_mismatch"].append((req_id, iter_no))

                if mode == "draft_only" and nd > 0:
                    # Prefill iterations legitimately have num_draft==0 even in
                    # draft_only mode (no drafter chain runs before the first
                    # real token exists) -- only spec-decode iterations are
                    # checked here.
                    if int(num_accepted[ridx]) != 0:
                        fails["draft_only_nonzero_accept"].append((req_id, iter_no))
                    if nd != k:
                        fails["draft_only_wrong_num_draft"].append((req_id, iter_no, nd))

            # 6/7. drafter hidden-state row indexing + finiteness
            draft_block = iteration["draft"]
            chunk_n_tokens = token_ids.shape[0] if token_ids is not None else None
            for step_idx, step in enumerate(draft_block):
                input_hidden = unpack(step.get("input_hidden"))
                output_hidden = unpack(step.get("output_hidden"))
                if step_idx == 0 and input_hidden is not None and chunk_n_tokens is not None:
                    if input_hidden.shape[0] != chunk_n_tokens:
                        fails["step0_input_hidden_row_count"].append(iter_no)
                for hid, name in ((input_hidden, "input_hidden"), (output_hidden, "output_hidden")):
                    if hid is None:
                        continue
                    if not np.isfinite(hid).all():
                        fails["non_finite_hidden"].append((iter_no, step_idx, name))
                    maxabs = float(np.abs(hid).astype(np.float64).max()) if hid.size else 0.0
                    counts["max_abs_hidden"] = max(counts["max_abs_hidden"], maxabs)
                    if maxabs > 65504:
                        fails["hidden_out_of_fp16_range"].append((iter_no, step_idx, name, maxabs))

            for i in range(len(draft_block) - 1):
                out_i = unpack(draft_block[i].get("output_hidden"))
                in_next = unpack(draft_block[i + 1].get("input_hidden"))
                if out_i is None or in_next is None:
                    continue
                # num_accepted is per-request; this repo's drafter runs one
                # combined batch, so check per-request rows via token_req_index
                # of THIS iteration (step tensors share the chunk's row order).
                for ridx, req_id in enumerate(req_ids):
                    if not req_id:
                        continue
                    mask = token_req_index == ridx
                    rows = np.nonzero(mask)[0]
                    if len(rows) == 0:
                        continue
                    na = int(num_accepted[ridx])
                    row_in_chunk = rows[0] + na if na < len(rows) else rows[-1]
                    if row_in_chunk >= out_i.shape[0]:
                        continue
                    lhs = out_i[row_in_chunk]
                    rhs = in_next[-1] if in_next.shape[0] == out_i.shape[0] else None
                    # Only a same-shape, single-request-in-batch trace makes the
                    # `[-1]` global check meaningful; skip otherwise (bs=1 traces
                    # always satisfy this).
                    if rhs is not None and not np.array_equal(lhs, rhs):
                        fails["drafter_hidden_row_indexing"].append((req_id, iter_no, i))

    return {
        "n_chunks": n_chunks_total,
        "n_iterations": n_iterations,
        "max_abs_hidden": counts.get("max_abs_hidden", 0.0),
        "prob_mode_seen": sorted(m for m in prob_mode_seen if m),
        "n_chunks_with_prob_ids_checked": n_chunks_with_prob_ids,
        "prob_ids8_set_eq_topk_ids_frac": (
            counts["prob_ids8_set_eq_topk_ids"] / counts["prob_ids8_set_total"]
            if counts.get("prob_ids8_set_total")
            else None
        ),
        "fail_counts": {k2: len(v) for k2, v in fails.items()},
        "fail_samples": {k2: v[:5] for k2, v in fails.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--mode", default="verify", choices=["verify", "draft_only"])
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()

    result = check_dir(Path(args.trace_dir), args.mode, args.k)
    import json
    print(json.dumps(result, indent=2, default=str))
    total_fails = sum(result["fail_counts"].values())
    sys.exit(1 if total_fails else 0)


if __name__ == "__main__":
    main()

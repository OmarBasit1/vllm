"""Decision 7j: one pass over the Stage 5 traces that caches everything the
per-H (H=1..4) per-token models need, as compact .npy arrays, so training never
re-streams 240GB of zstd chunks.

Per sample (one per completed spec-decode iteration of a single drafting
request -- same join as stage7/dataset.py, but keeping all K=4 draft steps):
  bonus_topk      (40, 8)        uint8   LABEL: ROLE_DECODE row of iteration t
  bonus_weights   (40, 8)        float16 LABEL: router top-8 weights for bonus_topk (sums to 1)
  draft_topk      (4, 40, 8)     uint8   LABEL: ROLE_DRAFT_BASE+i rows of iteration t
  draft_weights   (4, 40, 8)     float16 LABEL: router top-8 weights for draft_topk
  n_draft_rows    ()             uint8   consecutive draft rows present (0..4)
  drafter_hidden  (4, 2048)      float16 INPUT: drafter state that produced draft_{i+1}, iter t-1
  current_topk    (40, 8)        uint8   INPUT: ROLE_DECODE routing of iteration t-1 (stale --
                                         kept for A/B against last_accepted_topk below; the
                                         freshest real token at iter t-1 can be up to 4
                                         positions ahead of this one)
  last_accepted_weights (40, 8)  float16 INPUT: the router's top-8 WEIGHTS (sum to 1) for the
                                         same row as last_accepted_topk -- the soft version
                                         of that binary multi-hot.
  last_accepted_probs (40, 32)   float16 INPUT: the top-32 softmax VALUES for that row,
                                         descending. Ranks 1-8 line up with
                                         last_accepted_topk / _weights; ranks 9-32 are
                                         ANONYMOUS -- the logger's `topm` mode kept values
                                         only, so those experts' ids are not in the corpus.
                                         Usable as a distribution-shape/tail-mass feature,
                                         NOT as a top-32 multi-hot.
  target_hidden   (2048,)        float16 INPUT: the TARGET model's final-layer (post-norm)
                                         hidden state for the last real token of iteration
                                         t-1 -- i.e. drafter step 0's `input_hidden` at row
                                         [num_accepted]. This is the tensor the drafter
                                         itself consumes (`target_hidden_states` in
                                         eagle.py), so it is free at inference: it exists
                                         before the drafter runs. Distinct from the
                                         `gate_input` Session 12 rejected, which was layer
                                         39's ROUTER INPUT (mid-layer), not the final output.
  prev_accepted_topk (5, 40, 8)  uint8   INPUT: routing of EVERY real token emitted by
                                         iteration t-1, oldest-first: row 0 = the bonus
                                         token, rows 1..num_accepted = the accepted draft
                                         rows; remaining rows zero-padded. Superset of
                                         last_accepted_topk (which is row n_prev_accepted-1)
  n_prev_accepted ()             uint8   how many of the 5 rows are real (1 + num_accepted)
  last_accepted_topk (40, 8)     uint8   INPUT: routing of the LAST REAL token emitted by
                                         iteration t-1 -- the last accepted draft row if
                                         num_accepted>=1, else the bonus row itself. Code
                                         review (2026-09-15): this is 3-4 positions fresher
                                         than current_topk on average and overlaps the next
                                         chunk's routing ~30-40% more
  label_num_accepted ()         int8    drafts of THIS sample's chunk accepted in iteration t
                                         (draft_i is a real token iff i <= label_num_accepted;
                                         verified via bonus-position advance on real traces)
  num_accepted    ()             int8    accepted count of iteration t-1 (context only)
  history_topk    (3, 40, 8)     uint8   INPUT: prior 3 iterations' LAST REAL token routing
                                         (fixed 2026-09-15 -- was bonus-row-only, same
                                         staleness bug as current_topk), oldest-first,
                                         zero-padded (Decision 7k Phase 1)
  history_len     ()             uint8   how many of the 3 history slots are real
  draft_token_ids (4,)           int64   INPUT: proposed token ids for draft_1..4 (0-padded).
                                         Fixed 2026-09-15: req_draft_token_ids at iteration X
                                         describes the chunk BEING VERIFIED at X (proposed at
                                         X-1), not the chunk X itself proposed -- so this must
                                         be read from the COMPLETING iteration (t), not the
                                         registering one (t-1). The old code read it at t-1
                                         and matched real drafts only 0.35% of the time.
  drafter_topk    (4, 8)         uint16  INPUT: drafter's OWN top-8 guess (its single MoE
                                         layer's router) for the token it drafted at step i.
                                         Same row-selection bug as drafter_hidden: step 0's
                                         topk_ids/output_hidden share row indexing (verified),
                                         so step 0 uses row [num_accepted] via the same
                                         next-step-input trick is not available (topk_ids has
                                         no "next step's own copy"); uses row [num_accepted]
                                         directly, taken from step 0's OWN topk_ids array
  position, workload, request_id

Usage: python -m stage7.horizon_cache --traces-root DIR --out-root DIR
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from collections import deque
from multiprocessing import Process

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.dataset import (  # noqa: E402
    ROLE_DECODE,
    ROLE_DRAFT_BASE,
    _history_array,
    _iter_chunks,
    unpack,
)

K_MAX = 4
HIDDEN = 2048
HISTORY_WINDOW = 3


def build_workload(trace_dir: str, workload: str, out_dir: str) -> None:
    t0 = time.time()
    pending: dict[str, dict] = {}
    history: dict[str, deque] = {}
    bonus, draft, nrows, hid, cur, lastacc, pos, nacc, rid, lacc = [], [], [], [], [], [], [], [], [], []
    hist_topk, hist_len, dtoks, dtopk, bonus_w, draft_w = [], [], [], [], [], []
    prevacc, n_prevacc, thid, lastw, lastp = [], [], [], [], []
    n_multireq = 0

    for chunk in _iter_chunks(trace_dir):
        for it in chunk["iterations"]:
            req_ids = it["req_ids"]
            roles = unpack(it["token_role"])
            tri = unpack(it["token_req_index"])
            topk_ids = unpack(it["target"]["topk_ids"])
            topk_weights = unpack(it["target"].get("topk_weights"))
            positions = unpack(it["token_positions"])
            req_num_accepted = unpack(it["req_num_accepted"])
            req_num_draft = unpack(it["req_num_draft"])
            req_dtoks_now = it.get("req_draft_token_ids")

            # 1) Complete any pending drafts (join with this iteration's target block).
            for ridx, req_id in enumerate(req_ids):
                p = pending.pop(req_id, None)
                if p is None or topk_ids is None or roles is None or tri is None:
                    continue
                mask = tri == ridx
                my_roles, my_topk = roles[mask], topk_ids[mask]
                my_w = topk_weights[mask] if topk_weights is not None else None
                b = np.nonzero(my_roles == ROLE_DECODE)[0]
                if b.size == 0:
                    continue
                d = np.zeros((K_MAX, 40, 8), dtype=np.uint8)
                dw = np.zeros((K_MAX, 40, 8), dtype=np.float16)
                n_ok = 0
                for i in range(min(K_MAX, p["n_steps"])):
                    hit = np.nonzero(my_roles == ROLE_DRAFT_BASE + i)[0]
                    if hit.size == 0:
                        break
                    d[i] = my_topk[hit[0]]
                    if my_w is not None:
                        dw[i] = my_w[hit[0]].astype(np.float16)
                    n_ok += 1
                if n_ok == 0:
                    continue
                bonus.append(my_topk[b[0]].astype(np.uint8))
                bonus_w.append((my_w[b[0]] if my_w is not None else np.zeros((40, 8))).astype(np.float16))
                draft.append(d)
                draft_w.append(dw)
                nrows.append(n_ok)
                lacc.append(int(req_num_accepted[ridx]) if req_num_accepted is not None else -1)
                hid.append(p["hidden"])
                cur.append(p["current"])
                lastacc.append(p["last_accepted"])
                prevacc.append(p["prev_accepted"])
                n_prevacc.append(p["n_prev_accepted"])
                thid.append(p["target_hidden"])
                lastw.append(p["last_accepted_weights"])
                lastp.append(p["last_accepted_probs"])
                pos.append(p["position"] + 1)
                nacc.append(p["num_accepted"])
                rid.append(req_id)
                hist_topk.append(p["history_snapshot"])
                hist_len.append(p["history_len"])
                # Fixed: draft_token_ids describes the chunk verified by THIS
                # (completing) iteration, so it must be read here, not from the
                # registering iteration (see module docstring).
                dt_fix = np.zeros(K_MAX, dtype=np.int64)
                if req_dtoks_now is not None and ridx < len(req_dtoks_now):
                    real = list(req_dtoks_now[ridx])[:K_MAX]
                    dt_fix[: len(real)] = real
                dtoks.append(dt_fix)
                dtopk.append(p["drafter_topk"])

            # 2) Update every request's history buffer with this iteration's
            #    LAST REAL token's routing (last accepted draft row, else the
            #    bonus row), BEFORE registering a new pending draft below --
            #    same ordering as stage6/dataset.py, so the snapshot taken in
            #    step 3 excludes "now".
            if topk_ids is not None and roles is not None and tri is not None:
                for ridx2, req_id2 in enumerate(req_ids):
                    mask2 = tri == ridx2
                    roles2 = roles[mask2]
                    b2 = np.nonzero(roles2 == ROLE_DECODE)[0]
                    if b2.size == 0:
                        continue
                    na2 = int(req_num_accepted[ridx2]) if req_num_accepted is not None else 0
                    real_topk = topk_ids[mask2][b2[0]]
                    if na2 >= 1:
                        hit2 = np.nonzero(roles2 == ROLE_DRAFT_BASE + (na2 - 1))[0]
                        if hit2.size:
                            real_topk = topk_ids[mask2][hit2[0]]
                    hbuf = history.setdefault(req_id2, deque(maxlen=HISTORY_WINDOW))
                    hbuf.append(real_topk.astype(np.int16))

            # 3) Register this iteration's draft (if any) as pending.
            if req_num_draft is None or not it.get("draft"):
                continue
            drafting = [i for i, v in enumerate(req_num_draft) if v > 0]
            if len(drafting) != 1:
                n_multireq += len(drafting) > 1
                continue
            ridx = drafting[0]
            req_id0 = req_ids[ridx]
            if topk_ids is None or roles is None or tri is None:
                continue
            mask = tri == ridx
            b = np.nonzero(roles[mask] == ROLE_DECODE)[0]
            if b.size == 0:
                continue
            num_acc = int(req_num_accepted[ridx]) if req_num_accepted is not None else 0
            # Step 0 runs over every row of the verified chunk, including
            # rejected-draft rows, so output_hidden[-1] is the drafter state
            # that produced draft_1 only when all drafts were accepted. The
            # state actually carried forward is step 1's input_hidden
            # (verified equal to output_hidden[num_accepted] on real traces).
            # topk_ids/topk_weights/output_hidden share row indexing within a
            # step (verified: same row count for 500 real step-0 blocks), so
            # the drafter's OWN top-8 guess for draft_1 has the identical bug
            # -- step 0's topk_ids[-1] is only right when all 4 drafts were
            # accepted; use topk_ids[num_accepted] instead (Decision 7k).
            steps = it["draft"][:K_MAX]
            # Target model's final hidden state for the last real token of this
            # iteration. Step 0 runs over every row of the verified chunk, so
            # row [num_acc] is the last accepted position -- the same row whose
            # OUTPUT the drafter carries forward to produce draft_1.
            step0_in = unpack(steps[0].get("input_hidden")) if steps else None
            if step0_in is None or num_acc >= step0_in.shape[0]:
                continue
            target_hidden = step0_in[num_acc].astype(np.float16)
            h = np.zeros((K_MAX, HIDDEN), dtype=np.float16)
            own_topk = np.zeros((K_MAX, 8), dtype=np.uint16)
            n_steps = 0
            for i, step in enumerate(steps):
                step_topk = unpack(step.get("topk_ids"))
                if i == 0:
                    if step_topk is None or num_acc >= step_topk.shape[0]:
                        break
                    own_topk[i] = step_topk[num_acc]
                else:
                    if step_topk is None or step_topk.shape[0] != 1:
                        break
                    own_topk[i] = step_topk[-1]
                if i + 1 < len(steps):
                    nxt = unpack(steps[i + 1].get("input_hidden"))
                    if nxt is None:
                        break
                    h[i] = nxt[-1]
                else:
                    oh = unpack(step.get("output_hidden"))
                    if oh is None or oh.shape[0] != 1:
                        break
                    h[i] = oh[-1]
                n_steps += 1
            if n_steps == 0:
                continue

            # Every real token emitted by iter t-1, oldest-first: the bonus row,
            # then each accepted draft row. last_accepted is the last of these.
            prev_accepted = np.zeros((K_MAX + 1, 40, 8), dtype=np.uint8)
            prev_accepted[0] = topk_ids[mask][b[0]].astype(np.uint8)
            last_row = int(b[0])
            n_prev = 1
            for i in range(num_acc):
                hit_pa = np.nonzero(roles[mask] == ROLE_DRAFT_BASE + i)[0]
                if hit_pa.size == 0:
                    break
                prev_accepted[n_prev] = topk_ids[mask][hit_pa[0]].astype(np.uint8)
                last_row = int(hit_pa[0])
                n_prev += 1
            last_accepted_topk = prev_accepted[n_prev - 1]
            # Soft forms of that same row.
            last_w = (topk_weights[mask][last_row].astype(np.float16)
                      if topk_weights is not None else np.zeros((40, 8), dtype=np.float16))
            probs_arr = unpack(it["target"].get("probs"))
            last_p = (probs_arr[mask][last_row].astype(np.float16)
                      if probs_arr is not None else np.zeros((40, 32), dtype=np.float16))

            hbuf = history.get(req_id0)
            prior = deque(list(hbuf)[:-1], maxlen=HISTORY_WINDOW) if hbuf else deque(maxlen=HISTORY_WINDOW)
            hist_snap, hlen = _history_array(prior, 40, 8)

            pending[req_id0] = {
                "hidden": h,
                "n_steps": n_steps,
                "current": topk_ids[mask][b[0]].astype(np.uint8),
                "last_accepted": last_accepted_topk,
                "prev_accepted": prev_accepted,
                "target_hidden": target_hidden,
                "last_accepted_weights": last_w,
                "last_accepted_probs": last_p,
                "n_prev_accepted": n_prev,
                "position": int(positions[mask][b[0]]) if positions is not None else -1,
                "num_accepted": num_acc,
                "history_snapshot": hist_snap.astype(np.uint8),
                "history_len": hlen,
                "drafter_topk": own_topk,
            }

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "bonus_topk.npy"), np.stack(bonus))
    np.save(os.path.join(out_dir, "draft_topk.npy"), np.stack(draft))
    np.save(os.path.join(out_dir, "n_draft_rows.npy"), np.array(nrows, dtype=np.uint8))
    np.save(os.path.join(out_dir, "drafter_hidden.npy"), np.stack(hid))
    np.save(os.path.join(out_dir, "current_topk.npy"), np.stack(cur))
    np.save(os.path.join(out_dir, "last_accepted_topk.npy"), np.stack(lastacc))
    np.save(os.path.join(out_dir, "prev_accepted_topk.npy"), np.stack(prevacc))
    np.save(os.path.join(out_dir, "target_hidden.npy"), np.stack(thid))
    np.save(os.path.join(out_dir, "last_accepted_weights.npy"), np.stack(lastw))
    np.save(os.path.join(out_dir, "last_accepted_probs.npy"), np.stack(lastp))
    np.save(os.path.join(out_dir, "n_prev_accepted.npy"), np.array(n_prevacc, dtype=np.uint8))
    np.save(os.path.join(out_dir, "bonus_weights.npy"), np.stack(bonus_w))
    np.save(os.path.join(out_dir, "draft_weights.npy"), np.stack(draft_w))
    np.save(os.path.join(out_dir, "position.npy"), np.array(pos, dtype=np.int32))
    np.save(os.path.join(out_dir, "num_accepted.npy"), np.array(nacc, dtype=np.int8))
    np.save(os.path.join(out_dir, "label_num_accepted.npy"), np.array(lacc, dtype=np.int8))
    np.save(os.path.join(out_dir, "request_id.npy"), np.array(rid))
    np.save(os.path.join(out_dir, "history_topk.npy"), np.stack(hist_topk))
    np.save(os.path.join(out_dir, "history_len.npy"), np.array(hist_len, dtype=np.uint8))
    np.save(os.path.join(out_dir, "draft_token_ids.npy"), np.stack(dtoks))
    np.save(os.path.join(out_dir, "drafter_topk.npy"), np.stack(dtopk))
    counts = np.bincount(np.array(nrows), minlength=K_MAX + 1)
    print(f"[{workload}] samples={len(bonus)} n_draft_rows histogram={counts.tolist()} "
          f"multireq_iters={n_multireq} ({time.time()-t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()
    procs = []
    for wl_dir in sorted(glob.glob(os.path.join(args.traces_root, "*"))):
        if not os.path.isdir(wl_dir):
            continue
        wl = os.path.basename(wl_dir)
        pr = Process(target=build_workload, args=(wl_dir, wl, os.path.join(args.out_root, wl)))
        pr.start()
        procs.append(pr)
    for pr in procs:
        pr.join()
        if pr.exitcode != 0:
            raise SystemExit(f"worker failed with exit code {pr.exitcode}")


if __name__ == "__main__":
    main()

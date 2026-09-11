"""Stage 6 quick scan: every model family from Stage 4's ablation PLUS the
remaining candidate feature groups from PLAN.md's original list of 9,
trained fast (small epoch budget, capped sample count) on the Stage 5
corpus, to pick a short list for full tuning.

Feature-group coverage (PLAN.md numbering) and what carries each:
  1. MTP drafter hidden state          -> linear_drafter_hidden, mlp_drafter_hidden
  2. drafter's own router probs/topk   -> mlp_drafter_weighted_probs (NEW: uses
                                           drafter_topk ids PAIRED with
                                           drafter_topk_weights, not the
                                           unpaired top-32 `probs` field)
  3. draft token IDs (+ embedding)     -> draft_token_embed_only (NEW),
                                           mlp_everything_plus_embed (NEW)
  4. current-iter target gate_input    -> mlp_gate_input_subsampled (NEW).
                                           CAVEAT: only every 4th layer was
                                           ever captured (10/40) -- see
                                           stage6/dataset.py's module
                                           docstring. NOT "full gate_input".
  5. current-iter expert IDs           -> mlp_current_topk_only, mlp_kitchen_sink
  6. window of last W iterations       -> mlp_history_window (NEW, W=3,
                                           compact raw-id encoding -- see caveat
                                           in the printed report)
  7. cross-layer (same position)       -> run separately, see
                                           run_cross_layer_check() below;
                                           different task shape, not part of
                                           the main leaderboard
  8. static/frequency prior            -> static_freq_prior
  9. request-level context             -> workload onehot (in kitchen_sink /
                                           everything); mlp_position (NEW,
                                           decode position only)

Usage:
  python -m stage6.run_quick_scan --traces-root DIR --out results.json
      [--max-per-workload N] [--epochs N] [--seed 0]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stage6.dataset import HISTORY_WINDOW, Sample, stream_samples  # noqa: E402
from stage6.models import (  # noqa: E402
    NUM_EXPERTS,
    NUM_LAYERS,
    TOPK,
    CombinedHead,
    EmbedHead,
    MultiLayerHead,
    VOCAB_SIZE,
    hit_rate,
    multihot_from_topk,
    predict_embed_topk,
    predict_topk,
    topk_from_scores,
    train_embed_model,
    train_model,
)

EMBED_DIM = 48


def collect_all_samples(traces_root: str, max_per_workload: int) -> list[Sample]:
    samples: list[Sample] = []
    for wl_dir in sorted(glob.glob(os.path.join(traces_root, "*"))):
        if not os.path.isdir(wl_dir):
            continue
        workload = os.path.basename(wl_dir)
        t0 = time.time()
        n_before = len(samples)
        for s in stream_samples(wl_dir, workload, max_samples=max_per_workload):
            samples.append(s)
        print(
            f"[{workload}] collected {len(samples) - n_before} samples in {time.time() - t0:.1f}s",
            flush=True,
        )
    return samples


def build_arrays(samples: list[Sample]) -> dict:
    n = len(samples)
    true_topk = np.stack([s.true_topk.astype(np.int64) for s in samples])
    current_topk = np.stack([s.current_topk.astype(np.int64) for s in samples])
    drafter_hidden = np.stack(
        [
            s.drafter_hidden.astype(np.float32)
            if s.drafter_hidden is not None
            else np.zeros(2048, dtype=np.float32)
            for s in samples
        ]
    )
    drafter_topk = np.stack(
        [
            s.drafter_topk.astype(np.int64)
            if s.drafter_topk is not None
            else np.zeros(TOPK, dtype=np.int64)
            for s in samples
        ]
    )
    drafter_topk_weights = np.stack(
        [
            s.drafter_topk_weights.astype(np.float32)
            if s.drafter_topk_weights is not None
            else np.zeros(TOPK, dtype=np.float32)
            for s in samples
        ]
    )
    draft_token_id = np.array(
        [s.draft_token_id if s.draft_token_id is not None else 0 for s in samples],
        dtype=np.int64,
    )
    gate_dim = None
    for s in samples:
        if s.target_gate_input is not None:
            gate_dim = s.target_gate_input.shape
            break
    has_gate_input = np.array([s.target_gate_input is not None for s in samples], dtype=bool)
    target_gate_input = np.stack(
        [
            s.target_gate_input.astype(np.float32).reshape(-1)
            if s.target_gate_input is not None
            else np.zeros(int(np.prod(gate_dim)) if gate_dim else 0, dtype=np.float32)
            for s in samples
        ]
    )
    history_topk = np.stack([s.history_topk.astype(np.int64) for s in samples])  # (n,W,40,8)
    history_len = np.array([s.history_len for s in samples], dtype=np.int64)
    horizon = np.array([s.horizon for s in samples], dtype=np.int64)
    accepted = np.array([s.accepted for s in samples], dtype=bool)
    position = np.array([s.position for s in samples], dtype=np.float32)
    workload = np.array([s.workload for s in samples])
    request_id = np.array([s.request_id for s in samples])
    return {
        "true_topk": true_topk,
        "current_topk": current_topk,
        "drafter_hidden": drafter_hidden,
        "drafter_topk": drafter_topk,
        "drafter_topk_weights": drafter_topk_weights,
        "draft_token_id": draft_token_id,
        "target_gate_input": target_gate_input,
        "has_gate_input": has_gate_input,
        "history_topk": history_topk,
        "history_len": history_len,
        "horizon": horizon,
        "accepted": accepted,
        "position": position,
        "workload": workload,
        "request_id": request_id,
    }


def workload_onehot(workload: np.ndarray) -> np.ndarray:
    uniq = sorted(set(workload.tolist()))
    idx = {w: i for i, w in enumerate(uniq)}
    out = np.zeros((len(workload), len(uniq)), dtype=np.float32)
    for i, w in enumerate(workload):
        out[i, idx[w]] = 1.0
    return out


def weighted_multihot(topk_ids: np.ndarray, weights: np.ndarray, num_experts: int = NUM_EXPERTS) -> np.ndarray:
    """topk_ids: (n,k) int, weights: (n,k) float -> (n,num_experts) float,
    weight scattered into its expert's slot. Feature #2's properly-paired
    ids+weights encoding."""
    n, k = topk_ids.shape
    out = np.zeros((n, num_experts), dtype=np.float32)
    row_idx = np.arange(n)[:, None]
    out[row_idx, topk_ids] = weights
    return out


def history_raw_feature(history_topk: np.ndarray) -> np.ndarray:
    """(n,W,layers,k) int -> (n, W*layers*k) float, ids normalized to [0,1).
    Deliberately crude (no one-hot -- that blows up to
    n * W * 40 * 256 * 4 bytes, tens of GB at quick-scan sample counts) so
    this is a lower bound on what a history feature can do, not an upper
    one; worth revisiting with a proper per-layer frequency encoding if it
    shows promise here.
    """
    n = history_topk.shape[0]
    return (history_topk.reshape(n, -1).astype(np.float32)) / float(NUM_EXPERTS)


def sliced_metrics(rates: np.ndarray, arrays: dict, split_idx: np.ndarray) -> dict:
    horizon = arrays["horizon"][split_idx]

    def summarize(mask=None):
        r = rates if mask is None else rates[mask]
        if r.shape[0] == 0:
            return None
        return {"n": int(r.shape[0]), "overall": float(r.mean())}

    out = {"overall": summarize()}
    for h in sorted(set(horizon.tolist())):
        out[f"horizon_{h}"] = summarize(horizon == h)
    return out


def evaluate_static_features(name: str, pred_topk_full: np.ndarray, arrays: dict, test_idx: np.ndarray, results: dict, t0: float):
    rates = hit_rate(pred_topk_full[test_idx], arrays["true_topk"][test_idx])
    results[name] = sliced_metrics(rates, arrays, test_idx)
    results[name]["train_time_s"] = 0.0
    print(f"  {name}: overall hit-rate={results[name]['overall']['overall']:.3f} "
          f"(time={time.time()-t0:.1f}s)", flush=True)


def run_cross_layer_check(traces_root: str, workload: str, max_samples: int, epochs: int) -> dict:
    """Feature #7: does early-layer routing at token T predict a late
    layer's routing at the SAME token T (no horizon, intra-forward-pass)?
    Different task shape from the H-ahead predictors above -- single-layer
    output, same-position input -- so it's a standalone check, not folded
    into the main leaderboard.
    """
    import msgspec
    import zstandard

    EARLY_CUTOFF = 10  # layers [0:10) as input
    LATE_LAYER = 39  # predict this layer's topk

    def unpack(packed):
        if packed is None:
            return None
        return np.frombuffer(packed["data"], dtype=np.dtype(packed["dtype"])).reshape(packed["shape"])

    def iter_chunks(trace_dir):
        decoder, decompressor = msgspec.msgpack.Decoder(), zstandard.ZstdDecompressor()
        for index_path in sorted(glob.glob(os.path.join(trace_dir, "index_pid*.jsonl"))):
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

    early_rows = []
    late_rows = []
    trace_dir = os.path.join(traces_root, workload)
    for chunk in iter_chunks(trace_dir):
        for iteration in chunk["iterations"]:
            topk_ids = unpack(iteration["target"].get("topk_ids"))
            roles = unpack(iteration.get("token_role"))
            if topk_ids is None or roles is None:
                continue
            decode_mask = roles == 1  # ROLE_DECODE
            if not decode_mask.any():
                continue
            sub = topk_ids[decode_mask]  # (n_decode_tok, 40, 8)
            early_rows.append(sub[:, :EARLY_CUTOFF, :])
            late_rows.append(sub[:, LATE_LAYER, :])
            if sum(r.shape[0] for r in early_rows) >= max_samples:
                break
        if sum(r.shape[0] for r in early_rows) >= max_samples:
            break

    if not early_rows:
        return {"error": "no decode rows found"}
    early = np.concatenate(early_rows, axis=0)[:max_samples].astype(np.int64)
    late = np.concatenate(late_rows, axis=0)[:max_samples].astype(np.int64)
    n = early.shape[0]

    x = multihot_from_topk(early, NUM_EXPERTS).reshape(n, -1)  # (n, 10*256)
    y_ids = late  # (n, 8)
    y_full = np.zeros((n, NUM_EXPERTS), dtype=np.float32)
    row_idx = np.arange(n)[:, None]
    y_full[row_idx, y_ids] = 1.0

    perm = np.random.permutation(n)
    n_train = int(n * 0.7)
    n_val = int(n * 0.85)
    train_idx, val_idx, test_idx = perm[:n_train], perm[n_train:n_val], perm[n_val:]

    import torch
    import torch.nn as nn

    model = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Linear(256, NUM_EXPERTS))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(x[train_idx]).float()
    yt = torch.from_numpy(y_full[train_idx]).float()
    for epoch in range(epochs):
        perm2 = torch.randperm(xt.shape[0])
        total = 0.0
        for start in range(0, xt.shape[0], 512):
            idx = perm2[start : start + 512]
            opt.zero_grad()
            logits = model(xt[idx])
            loss = loss_fn(logits, yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * idx.shape[0]
        print(f"    [cross-layer] epoch {epoch+1}/{epochs} loss={total/xt.shape[0]:.4f}", flush=True)

    with torch.no_grad():
        logits = model(torch.from_numpy(x[test_idx]).float()).numpy()
    pred = topk_from_scores(logits, TOPK)[:, None, :]  # (n_test,1,8) to match hit_rate's (n,layers,k)
    true_test = y_ids[test_idx][:, None, :]
    rates = hit_rate(pred, true_test)

    # baseline: static frequency prior for layer 39 alone
    freq_counts = y_full[train_idx].sum(axis=0)
    freq_top8 = np.argsort(-freq_counts)[:TOPK]
    freq_pred = np.broadcast_to(freq_top8[None, None, :], (test_idx.shape[0], 1, TOPK))
    freq_rates = hit_rate(freq_pred, true_test)

    return {
        "workload": workload,
        "early_layers_used": list(range(EARLY_CUTOFF)),
        "predicted_layer": LATE_LAYER,
        "n_samples": n,
        "n_test": int(test_idx.shape[0]),
        "mlp_hit_rate": float(rates.mean()),
        "static_freq_baseline_hit_rate": float(freq_rates.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-workload", type=int, default=25000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--skip-cross-layer", action="store_true")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print("=== collecting samples (stage6, extended feature set) ===", flush=True)
    samples = collect_all_samples(args.traces_root, args.max_per_workload)
    print(f"total samples: {len(samples)}", flush=True)
    if len(samples) < 200:
        json.dump({"error": "insufficient_samples", "n": len(samples)}, open(args.out, "w"))
        return

    arrays = build_arrays(samples)
    n = len(samples)
    perm = np.random.permutation(n)
    n_train = int(n * 0.7)
    n_val = int(n * 0.85)
    train_idx, val_idx, test_idx = perm[:n_train], perm[n_train:n_val], perm[n_val:]
    print(f"split (sample-level, NOT request-grouped -- see report caveat): "
          f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)

    y_full = multihot_from_topk(arrays["true_topk"], NUM_EXPERTS)

    results: dict = {
        "n_samples": n,
        "max_per_workload": args.max_per_workload,
        "epochs": args.epochs,
        "history_window": HISTORY_WINDOW,
        "workload_counts": {w: int((arrays["workload"] == w).sum()) for w in sorted(set(arrays["workload"].tolist()))},
        "horizon_counts": {int(h): int((arrays["horizon"] == h).sum()) for h in sorted(set(arrays["horizon"].tolist()))},
        "accepted_frac": float(arrays["accepted"].mean()),
        "frac_has_gate_input": float(arrays["has_gate_input"].mean()),
        "models": {},
    }

    # ---- Baselines (no training) ----
    print("=== baselines ===", flush=True)
    t0 = time.time()
    train_freq_counts = y_full[train_idx].sum(axis=0)
    freq_top8 = np.argsort(-train_freq_counts, axis=-1)[:, :TOPK]
    freq_pred_full = np.broadcast_to(freq_top8[None, :, :], (n, NUM_LAYERS, TOPK))
    evaluate_static_features("static_freq_prior", freq_pred_full, arrays, test_idx, results["models"], t0)

    t0 = time.time()
    evaluate_static_features("persistence_current_topk", arrays["current_topk"], arrays, test_idx, results["models"], t0)

    t0 = time.time()
    drafter_bcast = np.broadcast_to(arrays["drafter_topk"][:, None, :], (n, NUM_LAYERS, TOPK))
    evaluate_static_features("drafter_topk_zeroshot", drafter_bcast, arrays, test_idx, results["models"], t0)

    # ---- Feature construction for learned models ----
    current_multihot = multihot_from_topk(arrays["current_topk"], NUM_EXPERTS).reshape(n, -1)
    drafter_multihot = multihot_from_topk(
        np.broadcast_to(arrays["drafter_topk"][:, None, :], (n, NUM_LAYERS, TOPK)), NUM_EXPERTS
    ).reshape(n, -1)
    wl_onehot = workload_onehot(arrays["workload"])
    weighted_probs = weighted_multihot(arrays["drafter_topk"], arrays["drafter_topk_weights"])  # (n,256)
    history_feat = history_raw_feature(arrays["history_topk"])  # (n, W*40*8)
    position_feat = np.stack(
        [arrays["position"] / 1000.0, np.log1p(np.maximum(arrays["position"], 0)) / 10.0], axis=1
    ).astype(np.float32)

    feature_variants = {
        "linear_drafter_hidden": (arrays["drafter_hidden"], None),
        "mlp_drafter_hidden": (arrays["drafter_hidden"], 512),
        "mlp_current_topk_only": (current_multihot, 256),
        "mlp_kitchen_sink": (
            np.concatenate([arrays["drafter_hidden"], current_multihot, drafter_multihot, wl_onehot], axis=1),
            512,
        ),
        "mlp_drafter_weighted_probs": (weighted_probs, 128),
        "mlp_gate_input_subsampled": (arrays["target_gate_input"], 512),
        "mlp_history_window": (history_feat, 256),
        "mlp_position": (position_feat, 32),
        "mlp_everything": (
            np.concatenate(
                [
                    arrays["drafter_hidden"], current_multihot, drafter_multihot,
                    weighted_probs, arrays["target_gate_input"], history_feat,
                    position_feat, wl_onehot,
                ],
                axis=1,
            ),
            512,
        ),
    }

    for name, (X, hidden) in feature_variants.items():
        print(f"=== model: {name} (hidden={hidden}, in_dim={X.shape[1]}) ===", flush=True)
        t0 = time.time()
        model = MultiLayerHead(in_dim=X.shape[1], hidden=hidden)
        train_model(model, X[train_idx], y_full[train_idx], X[val_idx], y_full[val_idx],
                    epochs=args.epochs, device=args.device)
        pred = predict_topk(model, X[test_idx], k=TOPK, device=args.device)
        rates = hit_rate(pred, arrays["true_topk"][test_idx])
        results["models"][name] = sliced_metrics(rates, arrays, test_idx)
        results["models"][name]["train_time_s"] = time.time() - t0
        results["models"][name]["in_dim"] = int(X.shape[1])
        print(f"  {name}: overall hit-rate={results['models'][name]['overall']['overall']:.3f} "
              f"(time={results['models'][name]['train_time_s']:.1f}s)", flush=True)

    # ---- Embedding-based models (draft token id) ----
    print("=== model: draft_token_embed_only ===", flush=True)
    t0 = time.time()
    embed_model = EmbedHead(VOCAB_SIZE, EMBED_DIM, hidden=256)
    train_embed_model(embed_model, arrays["draft_token_id"][train_idx], y_full[train_idx],
                       epochs=args.epochs, device=args.device)
    pred = predict_embed_topk(embed_model, arrays["draft_token_id"][test_idx], k=TOPK, device=args.device)
    rates = hit_rate(pred, arrays["true_topk"][test_idx])
    results["models"]["draft_token_embed_only"] = sliced_metrics(rates, arrays, test_idx)
    results["models"]["draft_token_embed_only"]["train_time_s"] = time.time() - t0
    print(f"  draft_token_embed_only: overall hit-rate="
          f"{results['models']['draft_token_embed_only']['overall']['overall']:.3f} "
          f"(time={results['models']['draft_token_embed_only']['train_time_s']:.1f}s)", flush=True)

    print("=== model: mlp_everything_plus_embed ===", flush=True)
    t0 = time.time()
    cont_all = feature_variants["mlp_everything"][0]
    combined_model = CombinedHead(cont_all.shape[1], VOCAB_SIZE, EMBED_DIM, hidden=512)
    train_embed_model(
        combined_model, arrays["draft_token_id"][train_idx], y_full[train_idx],
        epochs=args.epochs, cont_train=cont_all[train_idx], device=args.device,
    )
    pred = predict_embed_topk(
        combined_model, arrays["draft_token_id"][test_idx], k=TOPK, cont=cont_all[test_idx], device=args.device
    )
    rates = hit_rate(pred, arrays["true_topk"][test_idx])
    results["models"]["mlp_everything_plus_embed"] = sliced_metrics(rates, arrays, test_idx)
    results["models"]["mlp_everything_plus_embed"]["train_time_s"] = time.time() - t0
    print(f"  mlp_everything_plus_embed: overall hit-rate="
          f"{results['models']['mlp_everything_plus_embed']['overall']['overall']:.3f} "
          f"(time={results['models']['mlp_everything_plus_embed']['train_time_s']:.1f}s)", flush=True)

    # ---- Feature #7: cross-layer, same-position (separate task, not in the
    #      main leaderboard above) ----
    if not args.skip_cross_layer:
        print("=== cross-layer same-position check (feature #7) ===", flush=True)
        workloads_available = sorted(set(arrays["workload"].tolist()))
        cl_workload = workloads_available[0] if workloads_available else None
        if cl_workload:
            results["cross_layer_check"] = run_cross_layer_check(
                args.traces_root, cl_workload, max_samples=30000, epochs=args.epochs
            )
            print(f"  cross-layer ({cl_workload}): {results['cross_layer_check']}", flush=True)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

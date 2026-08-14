#!/usr/bin/env python
"""agents_road_to_OPT ROUND 4 -- overhead check for the LIVE Fate-probe
signal (`_LiveFateSignal`, `expert_cache.py`), separate from
`bench_score_overhead.py` (which times `score()` only -- unchanged by round
4). Two NEW costs this round adds, both off the O(capacity) per-eviction
`score()` hot path:

  - `new_pass()`: once per pass (cur_idx==0) -- one GEMM against the stored
    (num_layers, num_experts, hidden) gate-weight tensor, 48 `topk(k)` calls,
    ONE combined `.cpu()` sync.
  - `record_behind()`: once per layer-step -- one `topk(k)` over that step's
    router logits, stays GPU-resident, no sync.

Loads REAL gate weights via `_LiveFateSignal._load_gate_weights` (not a
synthetic stand-in) so the reported cost reflects the actual (48, 128, 2048)
GEMM this study's target model requires, and reports both raw call latency
and the amortized per-layer-step cost (`new_pass` is 1-per-48-steps).

Usage:
    python bench_live_fate_overhead.py --fate-model <hf id or snapshot dir>
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/export2/obasit/ClusterMoE")
sys.path.insert(0, "/export2/obasit/ClusterMoE/vllm-MoE")

from vllm.model_executor.offloader.expert_cache import _LiveFateSignal  # noqa: E402

NUM_LAYERS = 48
NUM_EXPERTS = 128
HIDDEN = 2048
K = 32
REPS = 200
BATCH = 4  # this study's fixed batch-4 decode config


def _percentiles(xs_ns: list[float]) -> dict[str, float]:
    a = np.array(xs_ns)
    return {"median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fate-model", required=True,
                     help="HF repo id (resolved via HF_HOME) or a local "
                          "snapshot directory containing config.json + "
                          "model.safetensors.index.json")
    ap.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    t0 = time.perf_counter()
    fate = _LiveFateSignal(
        args.fate_model, num_layers=NUM_LAYERS, num_experts=NUM_EXPERTS,
        k=K, device=device,
    )
    load_s = time.perf_counter() - t0
    print(f"gate-weight load (ONE-TIME, at engine startup): {load_s:.3f}s, "
          f"W.shape={tuple(fate.W.shape)}, W.dtype={fate.W.dtype}, "
          f"W bytes={fate.W.numel() * fate.W.element_size() / 1e6:.1f}MB")

    # --- correctness sanity: ahead/behind shapes and value ranges ---------
    hidden = torch.randn(BATCH, HIDDEN, device=device)
    fate.new_pass(hidden)
    ahead_np, behind_np, pass_idx = fate.predictions()
    assert ahead_np.shape == (NUM_LAYERS, K)
    assert behind_np.shape == (NUM_LAYERS, K)
    assert ahead_np.min() >= 0 and ahead_np.max() < NUM_EXPERTS
    assert pass_idx == 0
    for L in range(NUM_LAYERS):
        router_logits = torch.randn(BATCH, NUM_EXPERTS, device=device)
        fate.record_behind(L, router_logits)
    print("PASS: shapes/ranges correct against the real gate-weight tensor")

    # --- warm (first call pays any lazy CUDA context / kernel-selection
    # cost; excluded from the timed loop, same discipline as
    # bench_score_overhead.py) --------------------------------------------
    for _ in range(10):
        fate.new_pass(hidden)
        for L in range(NUM_LAYERS):
            fate.record_behind(L, torch.randn(BATCH, NUM_EXPERTS, device=device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    # --- time new_pass() (per-pass cost) -----------------------------------
    new_pass_ns = []
    for _ in range(args.reps):
        h = torch.randn(BATCH, HIDDEN, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fate.new_pass(h)
        _ = fate.predictions()  # forces the sync to actually complete
        if device.type == "cuda":
            torch.cuda.synchronize()
        new_pass_ns.append((time.perf_counter() - t) * 1e9)

    # --- time record_behind() two ways -------------------------------------
    # (a) ISOLATED/conservative: sync before+after every call, same
    #     methodology as `new_pass()` above -- an upper bound, since it
    #     forces the GPU to fully drain between calls, which production
    #     never does (record_behind's kernel just queues behind the much
    #     larger MoE forward-pass kernels already in flight on the same
    #     stream, no synchronize() of its own).
    logits_pool = [torch.randn(BATCH, NUM_EXPERTS, device=device) for _ in range(64)]
    record_ns_isolated = []
    for i in range(args.reps * NUM_LAYERS):
        rl = logits_pool[i % len(logits_pool)]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fate.record_behind(i % NUM_LAYERS, rl)
        if device.type == "cuda":
            torch.cuda.synchronize()
        record_ns_isolated.append((time.perf_counter() - t) * 1e9)

    # (b) PIPELINED/realistic: queue many calls back-to-back with NO sync in
    #     between (as production does -- record_behind never syncs itself),
    #     one synchronize() at the end, divide total elapsed by call count.
    n_pipelined = args.reps * NUM_LAYERS
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_pipe = time.perf_counter()
    for i in range(n_pipelined):
        fate.record_behind(i % NUM_LAYERS, logits_pool[i % len(logits_pool)])
    if device.type == "cuda":
        torch.cuda.synchronize()
    pipelined_ns_per_call = (time.perf_counter() - t_pipe) * 1e9 / n_pipelined

    np_stats = _percentiles(new_pass_ns)
    rb_stats = _percentiles(record_ns_isolated)
    print(f"\nnew_pass() [once per pass = once per {NUM_LAYERS} layer-steps; "
          f"this one DOES sync in production, so isolated timing = real cost]:")
    print(f"  median={np_stats['median']/1e3:.1f}us p90={np_stats['p90']/1e3:.1f}us "
          f"p99={np_stats['p99']/1e3:.1f}us")
    print(f"record_behind() [once per layer-step; NEVER syncs in production]:")
    print(f"  isolated (conservative upper bound, forced sync/call): "
          f"median={rb_stats['median']/1e3:.1f}us p90={rb_stats['p90']/1e3:.1f}us "
          f"p99={rb_stats['p99']/1e3:.1f}us")
    print(f"  pipelined (realistic, no forced sync -- matches production): "
          f"{pipelined_ns_per_call/1e3:.2f}us/call")

    amortized_new_pass = np_stats["median"] / NUM_LAYERS
    per_step_total = amortized_new_pass + pipelined_ns_per_call
    print(f"\nRealistic amortized per-layer-step cost: new_pass/{NUM_LAYERS}="
          f"{amortized_new_pass/1e3:.2f}us + record_behind(pipelined)="
          f"{pipelined_ns_per_call/1e3:.2f}us = {per_step_total/1e3:.2f}us/step")
    print("(bench_score_overhead.py: FusedContinuousEviction score() = "
          "160.0us/call, same-order-of-magnitude comparison point -- but "
          "score() runs once per EVICTION event, not once per layer-step, "
          "so these numbers are not directly additive; see PROGRESS.md.)")


if __name__ == "__main__":
    main()

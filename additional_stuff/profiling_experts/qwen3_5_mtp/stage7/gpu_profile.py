"""Decision 7k Phase 2: shared GPU cost profiling for the per-token models.
Used both to profile the shipped v1 models (`profile_v1.py`) and every
Phase 2 bigger-model candidate (`phase2_bigger.py`), so the two are
comparable.

Reports, for one model instance:
  n_params, weight bytes at fp32 (actual) and bf16 (storage estimate --
    `TokenExpertPredictor.forward` hardcodes `.float()` on the drafter
    hidden input and its z-score buffers are fp32, so the class always
    computes in fp32 regardless of the weights' on-disk dtype; there is no
    real bf16 forward path to time without editing that class, so bf16 is
    reported as a weight-size number only, not a runtime one)
  peak inference memory (torch.cuda.max_memory_allocated), fp32, at
    batch 1/8/32
  median forward latency at batch 1, fp32, 200 timed calls after 20
    warmup, CUDA-synchronized
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn


def _dummy_inputs(model, batch: int, n_steps: int, device: str):
    hid = torch.randn(batch, n_steps, model.drafter_dim, device=device, dtype=torch.float32)
    cur = torch.randint(0, model.num_experts, (batch, model.num_layers, 8), device=device)
    return hid, cur


@torch.no_grad()
def profile_model(model: nn.Module, n_steps: int, device: str,
                   batch_sizes: tuple[int, ...] = (1, 8, 32)) -> dict:
    n_params = sum(p.numel() for p in model.parameters())
    model = model.to(device).float().eval()
    out = {
        "n_params": n_params,
        "weight_bytes_fp32": n_params * 4,
        "weight_bytes_bf16_storage_only": n_params * 2,
        "inference_memory_mb_fp32": {},
        "latency_ms": {},
    }
    for b in batch_sizes:
        hid, cur = _dummy_inputs(model, b, n_steps, device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        model(hid, cur)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated(device) / 2**20
        out["inference_memory_mb_fp32"][str(b)] = round(peak, 1)

    hid, cur = _dummy_inputs(model, 1, n_steps, device)
    for _ in range(20):
        model(hid, cur)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_calls = 200
    for _ in range(n_calls):
        model(hid, cur)
    torch.cuda.synchronize()
    out["latency_ms"]["batch1_fp32_median"] = round((time.perf_counter() - t0) / n_calls * 1000, 3)
    return out

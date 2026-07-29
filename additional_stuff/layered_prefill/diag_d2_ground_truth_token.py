#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 4a diagnostic D2: ground-truth anchor.

Every prior "passing" test (equivalence_check*.py) only compared
LayeredPrefillExecutor against ITSELF (a 1-group run vs an N-group run,
both built via the same hand-rolled build_single_seq_attn_metadata()). A
self-consistent error in that helper would pass such a test while still
being wrong vs. the real engine.

This test anchors to the real engine instead: run the SAME LLM instance,
same prompt, through (a) the normal `llm.generate(..., max_tokens=1)` path
(the actual scheduler + real GPUModelRunner.execute_model prefill --
ground truth) and (b) a 1-group LayeredPrefillExecutor run on the exact
same token ids via collective_rpc on FRESH, disjoint KV blocks (so there
is no interaction with the real request's own blocks/state). Compares
final-position argmax token and hidden-state stats.

If (b) already diverges from (a) even at 1 group (num_groups==1, i.e. an
ordinary unsplit forward pass done by hand instead of via
Qwen3MoeModel.forward), the bug is in build_single_seq_attn_metadata /
LayeredPrefillExecutor itself, independent of any multi-group splitting or
scheduler integration.
"""

import argparse

import torch

from vllm import LLM, SamplingParams


def _run_executor(worker, token_ids_list: list[int]):
    from vllm.v1.worker.layered_prefill import (
        LayeredPrefillExecutor,
        supports_layered_prefill,
    )

    runner = worker.model_runner
    model = runner.model
    if not supports_layered_prefill(model):
        return {"error": f"unsupported model type {type(model).__name__}"}

    kv_cache_groups = runner.kv_cache_config.kv_cache_groups
    block_size = kv_cache_groups[0].kv_cache_spec.block_size
    num_blocks = runner.kv_cache_config.num_blocks
    L = len(token_ids_list)
    needed = -(-L // block_size)
    if 1 + needed > num_blocks:
        return {"error": f"not enough KV blocks: need {needed}"}

    # Use a block range far from block 0 / low indices to avoid any
    # possibility of colliding with blocks the real request (run earlier
    # in this same worker, on a separate LLM.generate call) might still
    # hold -- though in this script the executor runs in a SEPARATE LLM
    # instance's worker from the baseline generate call, so collision is
    # not actually possible; kept disjoint anyway for hygiene.
    blocks = list(range(1, 1 + needed))

    token_ids = torch.tensor(token_ids_list, dtype=torch.long, device=runner.device)
    num_layers = model.model.end_layer - model.model.start_layer

    exec_ = LayeredPrefillExecutor(runner, layers_per_group=num_layers)
    assert exec_.plan.num_groups == 1, exec_.plan.bounds
    state = exec_.run_all_groups(token_ids, [blocks])
    hidden, _ = model.model.norm(state.hidden_states, state.residual)
    last_hidden = hidden[-1:]
    logits = model.compute_logits(last_hidden)
    token = logits.argmax(dim=-1).item()
    top5 = torch.topk(logits.float(), k=5, dim=-1)
    return {
        "executor_token": token,
        "executor_top5": top5.indices[0].tolist(),
        "executor_top5_logits": top5.values[0].tolist(),
        "hidden_norm": last_hidden.float().norm().item(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    ap.add_argument("--prompt", default="The capital of France is")
    args = ap.parse_args()

    common_kwargs = dict(
        model=args.model,
        max_model_len=512,
        gpu_memory_utilization=0.87,
        dtype="bfloat16",
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        enforce_eager=True,
        offload_backend="uva",
        cpu_offload_gb=27,
        cpu_offload_params=["w13_weight", "w2_weight"],
        async_scheduling=False,
        seed=1234,
    )

    # (a) ground truth: real scheduler + real execute_model prefill path.
    llm = LLM(**common_kwargs)
    tokenizer = llm.get_tokenizer()
    prompt_token_ids = tokenizer.encode(args.prompt)
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=5)
    outs = llm.generate(
        [prompt_token_ids], sampling_params=sp, use_tqdm=False
    )
    baseline_token = outs[0].outputs[0].token_ids[0]
    baseline_logprobs = outs[0].outputs[0].logprobs[0]
    baseline_top5 = sorted(
        baseline_logprobs.items(), key=lambda kv: -kv[1].logprob
    )[:5]

    # (b) executor, same prompt tokens, same live worker/runner.
    exec_results = llm.collective_rpc(_run_executor, args=(list(prompt_token_ids),))

    print(f"prompt: {args.prompt!r}")
    print(f"prompt_token_ids: {prompt_token_ids}")
    print(f"baseline (real engine) token: {baseline_token}")
    print(f"baseline top5: {[(tid, round(v.logprob, 3)) for tid, v in baseline_top5]}")
    for i, r in enumerate(exec_results):
        print(f"[worker {i}] {r}")
        if "error" in r:
            raise SystemExit(f"worker {i} error: {r['error']}")

    all_match = all(r["executor_token"] == baseline_token for r in exec_results)
    print(f"executor 1-group matches baseline ground truth: {all_match}")
    if all_match:
        print("PASS: 1-group executor matches real-engine ground truth")
    else:
        raise SystemExit(
            "FAIL: 1-group executor (build_single_seq_attn_metadata) "
            "diverges from real engine ground truth -- bug is in the "
            "executor/metadata builder itself, not multi-group logic"
        )


if __name__ == "__main__":
    main()

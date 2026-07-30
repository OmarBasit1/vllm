#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Phase 6 follow-up: is the layered-prefill TTFT regression caused by
on-demand expert-loading stalls, or by the structural cost of spreading one
request's prefill across `num_groups` separate engine iterations (each of
which also carries the concurrent decode batch)?

Method: run the SAME cohort of long prompts through layered prefill twice in
the same process, back to back, with greedy sampling so token content (and
therefore expert routing) is identical both times.

  - Pass 1 ("cold"): expert cache starts empty. Every distinct expert this
    cohort's groups touch is a compulsory miss -- maximum on-demand load
    stalls.
  - Pass 2 ("warm"): the cache now holds every expert pass 1 touched (one
    small cohort's total footprint comfortably fits in the capacity used
    here, unlike the full 100-request trace that causes eviction thrashing
    in the batch sweeps). Because tokens are identical, routing is
    identical, so pass 2's groups need the SAME experts pass 1 already
    loaded -- on-demand load stalls should be ~zero.

If load stalls were the dominant cost, pass 2 should be dramatically faster
per group than pass 1. If per-group wall time is roughly the SAME cold vs
warm, the cost is structural (iteration count / decode interleaving), not
loading -- which is exactly the question that determines whether a
multi-iteration lookahead expert-prefetch scheme is worth building.

Runs entirely via `collective_rpc` (like `finish_step_check.py` /
`equivalence_check_real_weights.py`): the worker is a separate process, so
`LayeredPrefillExecutor.run_next_group` is monkeypatched there (read-only
diagnostic, not a code change) with a `torch.cuda.synchronize()` on both
sides of each call so the timing reflects completed GPU work.

Usage:
    python additional_stuff/layered_prefill/diag_bottleneck_cold_vs_warm.py \
        --max-inflight 8 --num-prompts 8
"""

import argparse
import time

from vllm import LLM, SamplingParams

LONG_TOPICS = [
    "The history of the Roman Empire spans over a thousand years, beginning "
    "with the founding of the city of Rome and ending with the fall of "
    "Constantinople in 1453. During this time, Rome grew from a small "
    "settlement on the Italian peninsula into a vast empire that stretched "
    "from Britain in the west to Mesopotamia in the east, encompassing the "
    "entire Mediterranean basin. The empire's legal, political, and military "
    "institutions influenced the development of Western civilization for "
    "centuries after its collapse, and its language, Latin, gave rise to the "
    "Romance languages spoken by hundreds of millions of people today.",
    "Machine learning models are trained by adjusting their internal "
    "parameters to minimize a loss function computed over a training "
    "dataset. This process, known as gradient descent, iteratively updates "
    "weights in the direction that most reduces prediction error. Modern "
    "deep learning systems use variants of this basic algorithm, such as "
    "Adam or RMSprop, which adapt the learning rate for each parameter "
    "individually based on the history of past gradients. Regularization "
    "techniques like dropout and weight decay help prevent the model from "
    "memorizing the training data instead of learning generalizable "
    "patterns that transfer to unseen examples.",
    "The Pacific Ocean is the largest and deepest of Earth's oceanic "
    "divisions. It extends from the Arctic Ocean in the north to the "
    "Southern Ocean in the south, and is bounded by Asia and Australia in "
    "the west and the Americas in the east. The Pacific contains about "
    "25,000 islands, more than the total number in the rest of the world's "
    "oceans combined, most of them found south of the equator. Its floor "
    "features the Mariana Trench, the deepest point on Earth, plunging "
    "nearly eleven kilometers below sea level and hosting extremophile "
    "organisms adapted to crushing pressure and total darkness.",
    "Photosynthesis is the process by which green plants and some other "
    "organisms use sunlight to synthesize nutrients from carbon dioxide and "
    "water. Photosynthesis in plants generally involves the green pigment "
    "chlorophyll and generates oxygen as a byproduct. This process takes "
    "place in the chloroplasts, specialized organelles containing "
    "thylakoid membranes stacked into structures called grana, where the "
    "light-dependent reactions occur. The resulting energy carriers power "
    "the Calvin cycle, a series of light-independent reactions that fix "
    "atmospheric carbon into glucose molecules the plant uses for growth.",
    "The stock market is a collection of exchanges where activities like "
    "buying, selling, and issuance of shares of publicly-held companies "
    "take place. Such financial activities are conducted through "
    "institutionalized formal exchanges, whether physical or electronic, "
    "and are subject to a defined set of regulations. Prices are determined "
    "by the forces of supply and demand, reacting to corporate earnings "
    "reports, macroeconomic indicators, interest rate policy, and investor "
    "sentiment. Index funds and exchange-traded funds have made broad "
    "market exposure accessible to retail investors without requiring them "
    "to select individual securities themselves.",
    "In computer science, a binary search tree is a rooted binary tree data "
    "structure where each internal node stores a key greater than all keys "
    "in its left subtree and less than all keys in its right subtree. This "
    "ordering property enables efficient lookup, insertion, and deletion "
    "operations, each taking time proportional to the tree's height rather "
    "than the total number of elements. Balanced variants such as AVL "
    "trees and red-black trees guarantee logarithmic height by performing "
    "local rotations after insertions and deletions, preventing the "
    "degenerate linear-chain shape that would otherwise arise from "
    "inserting already-sorted input.",
    "The Amazon rainforest produces roughly twenty percent of the oxygen in "
    "the Earth's atmosphere and is home to an estimated ten percent of all "
    "known species on the planet. Spanning nine countries in South America, "
    "the majority of the forest lies within Brazil, and it is drained by "
    "the Amazon River, which discharges more water than the next seven "
    "largest rivers combined. Deforestation driven by cattle ranching, "
    "soy cultivation, and logging has removed a significant fraction of "
    "the original forest cover over the past half century.",
    "Quantum computing exploits phenomena such as superposition and "
    "entanglement to perform certain calculations far faster than classical "
    "computers. A qubit, unlike a classical bit, can represent a "
    "combination of zero and one simultaneously until measured, and "
    "entangled qubits exhibit correlations that have no classical "
    "analogue. Practical quantum computers remain limited by decoherence, "
    "the tendency of qubits to lose their quantum state through "
    "interaction with the environment, which is why current systems "
    "require extensive error correction and near-absolute-zero cooling.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--layers-per-group", type=int, default=12)
    ap.add_argument("--max-inflight", type=int, default=8)
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--expert-cache-capacity", type=int, default=3072)
    ap.add_argument("--expert-cache-budget-gb", type=float, default=27)
    ap.add_argument(
        "--predictor-artifacts",
        default="/export3/obasit/ClusterMoE/qwen3_coder",
    )
    args = ap.parse_args()

    prompts = [LONG_TOPICS[i % len(LONG_TOPICS)] for i in range(args.num_prompts)]
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    llm = LLM(
        model=args.model,
        max_model_len=8192,
        gpu_memory_utilization=0.87,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_batched_tokens=8192,
        max_num_seqs=args.num_prompts,
        enforce_eager=True,
        offload_backend="expert_cache",
        expert_cache_capacity=args.expert_cache_capacity,
        expert_cache_budget_gb=args.expert_cache_budget_gb,
        expert_cache_predict_k=-1,
        expert_cache_prefetch_horizon=1,
        expert_cache_predictor_artifacts=args.predictor_artifacts,
        expert_cache_params=["w13_weight", "w2_weight"],
        expert_cache_waves=2,
        enable_layered_prefill=True,
        layered_layers_per_group=args.layers_per_group,
        layered_max_inflight=args.max_inflight,
        layered_min_prompt_tokens=20,
        seed=1234,
    )

    def install(worker):
        import torch

        from vllm.v1.worker import layered_prefill as lp_module

        if not hasattr(worker, "_diag_timings"):
            # Patch `run_group_batch`, not `run_next_group`: since Phase 6b
            # Stage 2 the runner calls the batched entry point directly, and
            # one call now covers a whole group-aligned cohort rather than a
            # single request. Record (ms, batch_size, tokens) so the merged
            # call count and batch width are visible, not just the mean.
            orig = lp_module.LayeredPrefillExecutor.run_group_batch
            worker._diag_timings = []

            def timed(self, states):
                n = len(states)
                tokens = sum(s.token_ids.shape[0] for s in states)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                result = orig(self, states)
                torch.cuda.synchronize()
                worker._diag_timings.append(
                    ((time.perf_counter() - t0) * 1000, n, tokens)
                )
                return result

            lp_module.LayeredPrefillExecutor.run_group_batch = timed
        return "installed"

    def read_and_clear(worker):
        timings = list(getattr(worker, "_diag_timings", []))
        worker._diag_timings.clear()
        return timings

    llm.collective_rpc(install)

    results = []
    for label in ("cold", "warm"):
        t_wall0 = time.perf_counter()
        llm.generate(prompts, sampling_params=sp, use_tqdm=False)
        wall_ms = (time.perf_counter() - t_wall0) * 1000
        timings_per_worker = llm.collective_rpc(read_and_clear)
        records = timings_per_worker[0]
        timings = [r[0] for r in records]
        n = len(timings)
        mean = sum(timings) / n if n else 0.0
        total_subpass_ms = sum(timings)
        batch_sizes = sorted({r[1] for r in records})
        print(
            f"=== {label}: {n} run_group_batch calls "
            f"(batch sizes {batch_sizes}), wall={wall_ms:.0f}ms, "
            f"mean/call={mean:.1f}ms, total sub-pass={total_subpass_ms:.0f}ms ==="
        )
        print(f"    per-call (ms, nreq, tokens): {[(round(m, 1), n_, t) for m, n_, t in records]}")
        results.append(timings)

    cold, warm = results
    if cold and warm:
        cold_mean = sum(cold) / len(cold)
        warm_mean = sum(warm) / len(warm)
        delta = cold_mean - warm_mean
        pct = 100 * delta / cold_mean if cold_mean else 0.0
        print()
        print(f"cold mean/call: {cold_mean:.1f}ms")
        print(f"warm mean/call: {warm_mean:.1f}ms")
        print(f"delta (upper-bound load-stall contribution): {delta:.1f}ms ({pct:.1f}%)")
        if pct < 15:
            print(
                "VERDICT: load stalls are a small fraction of per-group time -- "
                "the cost is structural (iteration count / decode interleaving), "
                "not on-demand expert loading."
            )
        else:
            print(
                "VERDICT: load stalls are a substantial fraction of per-group "
                "time -- prefetch-ahead is well motivated."
            )


if __name__ == "__main__":
    main()

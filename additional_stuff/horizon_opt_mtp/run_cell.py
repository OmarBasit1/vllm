#!/usr/bin/env python3
"""agents_horizon_opt_MTP PLAN D10: run ONE live cell.

A cell = (arm, capacity, batch, run type, repeat). Every cell is a fresh
`vllm serve` process (the pool starts empty), numactl-pinned, run strictly one
at a time:

  1. start the server; wait for /health;
  2. warm-up: the 16 requests of `manifests/warmup.jsonl` at the cell's
     concurrency (excluded from everything);
  3. wait until the basic-stats JSON is quiet, snapshot it;
  4. measured requests (manifest order, closed loop, `--batch` concurrent),
     streamed, timed client-side (TTFT, TPOT, E2E), text hashed;
  5. quiet again, snapshot, diff = the cell's counters; stop the server.

Run types: L (latency: basic stats only) and T (trace: + routing trace with
forecast events, fc_route, detailed stats, mask sidecar). `--profile-iters N`
(Phase 5d O0, diagnostic only) runs the server under nsys with vLLM's NVTX
scopes and captures N engine steps after the warm-up (`profile.nsys-rep`).

    python run_cell.py --arm A3 --cap 3072 --batch 1 --run-type L --repeat 0 \\
        --manifest manifests/validation.jsonl --n-requests 100 --gpu 0 --out cells/...
    python run_cell.py ... --dry-run        # print the server command/env only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENV_BIN = Path(os.environ.get("HOPT_ENV_BIN") or Path(sys.executable).parent)  # bin dir of the vllm-MoE environment
MODEL = "Qwen/Qwen3.5-35B-A3B"
PREDICTOR = os.environ.get(
    "HOPT_PREDICTOR",
    "/export2/obasit/ClusterMoE/agents/agents_MTP_pred/models/"
    "H6_per-token-routing_7-tokens-bonus+draft1-6__in-drafterhidden-6steps-plus-top32ctx"
    "-plus-prior__joint-transformer-d1024x4-nomask-ctxbonus-fulllabels-dec-grouped8x256"
    "-priors9s10-hist10",
)  # r13, the study's predictor (PLAN D4); hist5 was the bring-up stand-in
# Phase 7B: verify-trained H8 baseline (agents_MTP_pred, no history input);
# a verify arm runs its first K+1 depths with drafter rows K..7 left zero
PREDICTOR_VERIFY = os.environ.get(
    "HOPT_PREDICTOR_VERIFY",
    str(HERE / "assets/forecasters" / "H8_per-token-routing_9-tokens-bonus+draft1-8__in-drafterhidden-8steps-plus-top32ctx"
        "-plus-prior__joint-transformer-d1024x4-nomask-ctxbonus-fulllabels-dec-grouped8x256"),  # model.pt: setup/stage_forecaster.sh
)
NSYS = "/usr/local/cuda-12.9/bin/nsys"
PYSPY = "/home/obasit/miniconda3/bin/py-spy"
# Phase 6: feature switches a parent shell may leave set; a cell's config
# comes only from its arm and --env (PLAN Phase 6 "sanitize inherited env").
# Phase 6 A1-fast (6e lock): exact execution knobs + target graphs (B5).
PHASE6_FAST_ENV = {"VLLM_EC_LEAN": "1", "VLLM_EC_ROUTE_PINNED": "1", "VLLM_EC_STATIC_MAP": "1",
                   "VLLM_EC_MOE_GRAPHS": "1"}
# The 6e lock writes the final knob set here (e.g. + B6 if adopted).
PHASE6_FAST_LOCK = HERE / "phase6_fast.json"
if PHASE6_FAST_LOCK.exists():
    PHASE6_FAST_ENV = json.loads(PHASE6_FAST_LOCK.read_text())["env"]
INHERITED_FEATURE_PREFIXES = ("VLLM_MTP_", "VLLM_EXPERT_CACHE_", "VLLM_HB_", "VLLM_RGP_",
                              "VLLM_NVTX_SCOPES_FOR_PROFILING", "VLLM_EC_", "VLLM_MOE_INFINITY_")
EXPERT_BYTES = 6.29e6  # one routed Qwen3.5 expert (w13 + w2), PLAN D2
GEMMA4_FORECASTER = HERE / "assets/forecasters" / (
    "gemma4-26b-a4b_H8_per-token-routing_9-tokens__in-drafterhidden-8steps-plus-top32ctx-plus-prior"
    "__joint-transformer-d1024x4-h8-allmask-ctxbonus-fulllabels-dec-grouped6x256")
# --model-profile (more_models_support PLAN section 14): everything model-specific a cell needs.
# qwen35 reproduces every earlier cell's command exactly.
PROFILES: dict[str, dict] = {
    "qwen35": {"model": MODEL, "expert_bytes": EXPERT_BYTES, "spec": {"method": "qwen3_5_mtp"},
               "chat_kwargs": {"enable_thinking": False}, "serve_args": [],
               "predictor_verify": PREDICTOR_VERIFY},
    # Gemma-4-26B-A4B-it: 30 x 128 experts of 3 x 2816 x 704 bf16; separate drafter
    # ("assistant"); Triton MoE kernel (the cache needs it); text-only; greedy defaults
    "gemma4": {"model": "google/gemma-4-26B-A4B-it", "expert_bytes": 11.89e6,
               "spec": {"method": "mtp", "model": "google/gemma-4-26B-A4B-it-assistant"},
               "chat_kwargs": {"enable_thinking": False},
               "serve_args": ["--language-model-only", "--moe-backend", "triton",
                              "--generation-config", "vllm"],
               "predictor_verify": os.environ.get("HOPT_PREDICTOR_VERIFY", str(GEMMA4_FORECASTER)),
               # arm knobs that do not apply: the forecast-only sub-head slices the first N
               # lm_head rows (BPE merge order); Gemma's drafter already scores only the
               # tokens of its top centroids, and its vocabulary is not in that order
               "arm_env_drop": ["VLLM_MTP_FC_SUBHEAD"],
               # paper baselines' tables (fair-baselines PLAN 4.5): replace the Qwen defaults
               "arm_env_tables": {
                   "VLLM_MOE_INFINITY_EAMC": os.environ.get(
                       "HOPT_MI_EAMC_G4", "/export3/obasit/ClusterMoE/moe_infinity/phase10_nebius/"
                       "mi_l_g4/train/eamc/eamc_counts.npy"),
                   "VLLM_FINEMOE_STORE": os.environ.get(
                       "HOPT_FM_STORE_G4",
                       "/export3/obasit/fair_baselines/tables/gemma4/store_d6_c1000.npz")}},
}
PROFILE = PROFILES["qwen35"]
# MoE-Infinity baseline (agents/paper_mlsys/moe-infinty, Phase 1 output)
MI_EAMC = os.environ.get(
    "HOPT_MI_EAMC", "/export3/obasit/ClusterMoE/moe_infinity/eamc_train_c1000/eamc_counts.npy")
# FineMoE baseline (agents/paper_mlsys/finemoe, build_store.py output)
FM_STORE = os.environ.get(
    "HOPT_FM_STORE", "/export3/obasit/ClusterMoE/finemoe/store_d6_c1000.npz")

# MoE-Infinity Phase 6 (moe-infinty PLAN L3): V4p's verify forecaster + a pEAM head
PREDICTOR_PEAM = os.environ.get(
    "HOPT_PREDICTOR_PEAM", str(HERE / "assets/forecasters/H8-verify-peamhead"))

# arm -> decode policy, drafting, forecast, extra env (PLAN D9)
# 7G (user 2026-09-30): V4 + forecast-driven prefetch (budgeted to the copy engine's
# idle window, behind demand copies; evicts unpredicted only)
_V4P = {"policy": "horizon_opt", "mtp": True, "verify": True, "forecast": True,
        "verify_k": 2,
        "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1", "VLLM_MTP_CAPTURE_STAGED": "1",
                "VLLM_MTP_DRAFTER_SIDE_STREAM": "1", "VLLM_MTP_VERIFY_BG_K": "2",
                "VLLM_EC_FC_PREFETCH": "1"}}
ARMS: dict[str, dict] = {
    "A1-lru": {"policy": "lru"},
    "A1-lfu": {"policy": "lfu"},
    "A1-window": {"policy": "policies_predictive:WindowRateEviction",
                  "env": {"VLLM_RGP_WINDOW": "64", "VLLM_RGP_HORIZON_PASSES": "16",
                          "VLLM_RGP_TIEBREAK": "lru"}},
    "A2": {"policy": "lru", "mtp": True},
    "A2f": {"policy": "shadow(lru,horizon_opt)", "mtp": True, "forecast": True},
    "A3": {"policy": "horizon_opt", "mtp": True, "forecast": True},
    # truth blocks from a truth-capture run's fc_route records (an A2f T run,
    # same manifest/order/n; build_truth_table.py); no drafter (PLAN D9)
    "A4": {"policy": "horizon_opt", "truth": True},
    # Phase 5c: the same arms with drafter CUDA graphs (target stays eager)
    "A2g": {"policy": "lru", "mtp": True, "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1"}},
    "A2fg": {"policy": "shadow(lru,horizon_opt)", "mtp": True, "forecast": True,
             "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1"}},
    "A3g": {"policy": "horizon_opt", "mtp": True, "forecast": True,
            "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1"}},
    # Phase 5e best-A3 lock (2026-09-27): A3g + S1 staged capture + S3 drafter
    # and forecast beside the next step + S3-loop graph (S3: not exact)
    "A3s3": {"policy": "horizon_opt", "mtp": True, "forecast": True,
             "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1", "VLLM_MTP_CAPTURE_STAGED": "1",
                     "VLLM_MTP_DRAFTER_SIDE_STREAM": "1", "VLLM_MTP_DRAFTER_LOOP_GRAPH": "1"}},
    # Phase 7A: MTP speculative decoding, drafts verified by the target
    # (--k-draft = drafts per step), LRU cache
    "V1-lru": {"policy": "lru", "mtp": True, "verify": True,
               "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1"}},
    # Phase 7B V1: verified drafts + horizon-OPT; the forecast after step s
    # covers step s+1's bonus + K draft rows (H8 verify predictor)
    "V3": {"policy": "horizon_opt", "mtp": True, "verify": True, "forecast": True,
           "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1", "VLLM_MTP_CAPTURE_STAGED": "1"}},
    # 7B gate (user 2026-09-28): V3, but a request verifies only drafts
    # before the first one whose forecast experts are < 75% resident
    "V3g": {"policy": "horizon_opt", "mtp": True, "verify": True, "forecast": True,
            "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1", "VLLM_MTP_CAPTURE_STAGED": "1",
                    "VLLM_MTP_VERIFY_GATE": "0.75"}},
    # V3g + the base tokens' predicted experts count as available (user)
    "V3gb": {"policy": "horizon_opt", "mtp": True, "verify": True, "forecast": True,
             "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1", "VLLM_MTP_CAPTURE_STAGED": "1",
                     "VLLM_MTP_VERIFY_GATE": "0.75", "VLLM_MTP_VERIFY_GATE_BASE": "1"}},
    # V3gb with per-depth thresholds: 50% for drafts 1-2, 75% after (user)
    "V3gb2": {"policy": "horizon_opt", "mtp": True, "verify": True, "forecast": True,
              "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1", "VLLM_MTP_CAPTURE_STAGED": "1",
                      "VLLM_MTP_VERIFY_GATE": "0.5,0.5,0.75",
                      "VLLM_MTP_VERIFY_GATE_BASE": "1"}},
    # 7B V4 (user 2026-09-29): draft --k-draft (6) per step, verify the
    # first `verify_k` (2); the other drafts + the forecast run on the side
    # stream while the next target step runs
    "V4": {"policy": "horizon_opt", "mtp": True, "verify": True, "forecast": True,
           "verify_k": 2,
           "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1", "VLLM_MTP_CAPTURE_STAGED": "1",
                   "VLLM_MTP_DRAFTER_SIDE_STREAM": "1", "VLLM_MTP_VERIFY_BG_K": "2"}},
    # 7G (user 2026-09-30): V4 + forecast-driven prefetch (budgeted to the
    # copy engine's idle window, behind demand copies; evicts unpredicted only)
    "V4p": _V4P,
    # 7H (user 2026-10-10): V4p + candidate preselection in the routing wait
    # (s), + per-layer-step cost/benefit prefetch gate (g), both (a)
    **{name: {**_V4P, "env": {**_V4P["env"], **extra}} for name, extra in (
        ("V4ps", {"VLLM_EC_FC_PRESELECT": "1"}),
        ("V4pg", {"VLLM_EC_FC_GATE": "1"}),
        ("V4pa", {"VLLM_EC_FC_PRESELECT": "1", "VLLM_EC_FC_GATE": "1"}),
        # + draft depth picked per step from measured step time (2, 4 or 6)
        ("V4pd", {"VLLM_MTP_DEPTH_CTRL": "2,4,6"}),
        # V4pad / V4pah / V4padh: gate (no preselect: it moved host time, saved
        # none, PROGRESS 7H) + depth control (d) and/or forecast-only drafts
        # 3..K from the first 32,768 vocabulary rows (h)
        ("V4pad", {"VLLM_EC_FC_GATE": "1", "VLLM_MTP_DEPTH_CTRL": "2,4,6"}),
        ("V4pah", {"VLLM_EC_FC_GATE": "1", "VLLM_MTP_FC_SUBHEAD": "32768"}),
        ("V4padh", {"VLLM_EC_FC_GATE": "1", "VLLM_MTP_DEPTH_CTRL": "2,4,6",
                    "VLLM_MTP_FC_SUBHEAD": "32768"}),
        # V4pA: as V4padh, and the controller may also turn forecasting off
        # (depth 0: 2 verified drafts, LRU eviction, no prefetch = LRU + drafts)
        ("V4pA", {"VLLM_EC_FC_GATE": "1", "VLLM_MTP_DEPTH_CTRL": "0,2,4,6",
                  "VLLM_MTP_FC_SUBHEAD": "32768"}),
        # V4pB: V4pA with every depth drafted on the main stream (forecast alone
        # on the side stream) and prefetch batches as one cudaMemcpyBatchAsync
        ("V4pB", {"VLLM_EC_FC_GATE": "1", "VLLM_MTP_DEPTH_CTRL": "0,2,4,6",
                  "VLLM_MTP_FC_SUBHEAD": "32768", "VLLM_MTP_BG_MAIN": "1",
                  "VLLM_EC_FC_BATCH_COPY": "1"}),
    )},
    # MoE-Infinity (arXiv:2401.14361, agents/paper_mlsys/moe-infinty PLAN):
    # autoregressive; Algorithm 1 decode eviction over the EAMC match, next-layer
    # top-8 prefetch without budget. MI-nopf (extra): the eviction alone.
    "MI": {"policy": "moe_infinity", "env": {"VLLM_MOE_INFINITY_EAMC": MI_EAMC}},
    "MI-nopf": {"policy": "moe_infinity", "env": {"VLLM_MOE_INFINITY_EAMC": MI_EAMC,
                                                  "VLLM_MOE_INFINITY_PREFETCH": "0"}},
    # MoE-Infinity Phase 5 (user 2026-10-09, moe-infinty PLAN; not the paper
    # baseline): Algorithm 1 over V4p's forecaster probabilities, MTP draft 2 /
    # verify 2 (`k_draft` overrides --k-draft), 7G prefetch with Algorithm 1 victims
    "MI-fc": {"policy": "moe_infinity_fc", "mtp": True, "verify": True, "forecast": True,
              "verify_k": 2, "k_draft": 2,
              "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1", "VLLM_MTP_CAPTURE_STAGED": "1",
                      "VLLM_MTP_DRAFTER_SIDE_STREAM": "1", "VLLM_MTP_VERIFY_BG_K": "2",
                      "VLLM_EC_FC_PREFETCH": "1"}},
    # MoE-Infinity Phase 6 (user 2026-10-09, moe-infinty PLAN): the paper's
    # algorithm with a learned PredictEAM (pEAM head on the frozen forecaster),
    # MTP draft 2 / verify 2, the paper's prefetch under the 7G budget
    "MI-L": {"policy": "moe_infinity_peam", "mtp": True, "verify": True, "forecast": True,
             "verify_k": 2, "k_draft": 2, "predictor": PREDICTOR_PEAM,
             "env": {"VLLM_MTP_DRAFTER_GRAPHS": "1", "VLLM_MTP_CAPTURE_STAGED": "1",
                     "VLLM_MTP_DRAFTER_SIDE_STREAM": "1", "VLLM_MTP_VERIFY_BG_K": "2",
                     "VLLM_EC_FC_PREFETCH": "1"}},
    # agents/paper_mlsys/finemoe: FineMoE (arXiv:2502.05370) baseline, AR decoding,
    # pre-filled Expert Map Store (build_store.py), searches on the GPU (D12),
    # prefetch into the copy engine's idle time (D13); run with --prefill-policy lru
    "FineMoE": {"policy": "finemoe",
                "env": {"VLLM_FINEMOE_STORE":
                        "/export3/obasit/ClusterMoE/finemoe/store_d6_c1000.npz"}},
    # agents/paper_sigmetrics/agents_fair_finemoe_moe-infinty: the two baselines as
    # their papers describe them, on H-OPT's tree. One token per step, the paper's
    # own predictor / eviction / prefetch, their own policy on prompt steps
    # (`prefill_policy` overrides --prefill-policy), native cache bookkeeping.
    "mi-orig": {"policy": "moe_infinity", "prefill_policy": "same",
                "env": {"VLLM_MOE_INFINITY_EAMC": MI_EAMC, "VLLM_MOE_INFINITY_PREFILL": "1",
                        "VLLM_MOE_INFINITY_EAGER": "1", "VLLM_EC_NATIVE": "1"}},
    "fm-orig": {"policy": "finemoe", "prefill_policy": "same",
                "env": {"VLLM_FINEMOE_STORE": FM_STORE, "VLLM_EC_NATIVE": "1",
                        "VLLM_FINEMOE_QUEUE_NATIVE": "1", "VLLM_FINEMOE_FAST": "1"}},
    "A4r": {"policy": "policies_horizon:HorizonBelady", "oracle": True,
            "env": {"VLLM_HB_MODE": "exact", "VLLM_HB_TIEBREAK": "lru"}},
    "A5": {"policy": "opt", "oracle": True},
}


def server_config(a) -> tuple[list[str], dict[str, str]]:
    arm = ARMS[a.arm]
    if arm.get("prefill_policy", a.prefill_policy) != a.prefill_policy:
        print(f"note: arm {a.arm} uses --prefill-policy {arm['prefill_policy']} "
              f"({a.prefill_policy} ignored)")
        a.prefill_policy = arm["prefill_policy"]
    if "k_draft" in arm and a.k_draft != arm["k_draft"]:
        print(f"note: arm {a.arm} drafts {arm['k_draft']} per step (--k-draft {a.k_draft} ignored)")
        a.k_draft = arm["k_draft"]
    if a.verify_k:
        # 7E: a V4-style arm at another K (verify --verify-k, draft --k-draft)
        if "verify_k" not in arm:
            raise SystemExit(f"--verify-k needs a background-verify arm (V4), not {a.arm}")
        arm = {**arm, "verify_k": a.verify_k,
               "env": {**arm.get("env", {}), "VLLM_MTP_VERIFY_BG_K": str(a.verify_k)}}
    out = Path(a.out)
    env = {k: v for k, v in os.environ.items() if not k.startswith(INHERITED_FEATURE_PREFIXES)}
    env["PYTHONPATH"] = f"{HERE.parent / 'road_to_opt'}:{ROOT}:{env.get('PYTHONPATH', '')}"
    env["VLLM_ENGINE_READY_TIMEOUT_S"] = env.get("VLLM_ENGINE_READY_TIMEOUT_S", "1800")
    if os.path.isdir("/export3/obasit/hf_home"):  # this machine; elsewhere set HF_HOME to the cache that holds Qwen3.5-35B-A3B
        env.setdefault("HF_HOME", "/export3/obasit/hf_home")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    env["VLLM_EXPERT_CACHE_BASIC_STATS_JSON"] = str(out / "basic_stats.json")
    env.update(arm.get("env", {}))
    for k in PROFILE.get("arm_env_drop", ()):
        env.pop(k, None)
    for k, v in PROFILE.get("arm_env_tables", {}).items():
        if k in env and env[k] in (MI_EAMC, FM_STORE):
            env[k] = v
    if a.phase6 == "fast":
        env.update(PHASE6_FAST_ENV)
        a.target_graphs = True
    env.update(dict(kv.split("=", 1) for kv in a.env))
    if a.run_type == "T":
        env["VLLM_EXPERT_CACHE_TRACE"] = str(out / "trace.jsonl")
        env["VLLM_EXPERT_CACHE_TRACE_ROUTING"] = "1"
        env["VLLM_EXPERT_CACHE_STATS_JSON"] = str(out / "stats.json")
    if arm.get("oracle"):
        if not a.oracle_table:
            raise SystemExit(f"{a.arm} needs --oracle-table (build_oracle_table.py on a T-run trace)")
        env["VLLM_EXPERT_CACHE_ORACLE_TABLE"] = a.oracle_table
        if a.arm == "A4r":
            env["VLLM_HB_HORIZON_TICKS"] = str(a.h_use * 40)
    if arm.get("truth"):
        if not a.truth_table:
            raise SystemExit("A4 needs --truth-table (build_truth_table.py on an A2f T run)")
        env["VLLM_MTP_TRUTH_TABLE"] = a.truth_table
        env["VLLM_MTP_FORECAST_H_USE"] = str(a.h_use)
    if arm.get("mtp") and not arm.get("verify"):
        env["VLLM_MTP_DRAFT_ONLY"] = "1"
    if arm.get("verify") and a.phase6 == "fast":
        # B5b MoE graphs must cover a verify step's B(1+K) rows
        env["VLLM_EC_MOE_GRAPHS_MAX_TOKENS"] = str(a.batch * (1 + arm.get("verify_k", a.k_draft)))
    if arm.get("forecast"):
        if arm.get("verify"):
            a.h_use = a.k_draft + 1
            if a.predictor == PREDICTOR:
                a.predictor = arm.get("predictor", PROFILE["predictor_verify"])
        env["VLLM_MTP_FORECAST_MODEL"] = a.predictor
        env["VLLM_MTP_FORECAST_H_USE"] = str(a.h_use)
        env["VLLM_MTP_FORECAST_TOP_M"] = str(a.top_m)
    budget = round(a.cap * PROFILE["expert_bytes"] / 1e9 * 1.02, 3)
    nsys = []
    if a.profile_iters:
        env["VLLM_NVTX_SCOPES_FOR_PROFILING"] = "1"
        # Phase 6 B0: `--nsys-graph-trace graph` for arms without per-node
        # interest (node tracing inflated each graph launch ~50x in 5d O0).
        nsys = [NSYS, "profile", "-t", "cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                f"--cuda-graph-trace={a.nsys_graph_trace}", "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop", "--force-overwrite=true", "-o", str(out / "profile")]
    elif a.nsys_full:
        # 5e S3 diagnosis: whole-run capture; a hang watchdog SIGINTs nsys, which
        # stops collection and writes the report (the stuck kernel = the last
        # main-stream launch without a GPU record)
        env["VLLM_NVTX_SCOPES_FOR_PROFILING"] = "1"
        nsys = [NSYS, "profile", "-t", "cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                "--cuda-graph-trace=graph", "--kill=sigkill", "--force-overwrite=true",
                "-o", str(out / "profile")]
    pyspy = []
    if a.pyspy_rate:
        # Phase 6 B0: py-spy must be the server's parent (ptrace scope 1).
        pyspy = [PYSPY, "record", "--subprocesses", "--nonblocking", "--idle",
                 "--rate", str(a.pyspy_rate), "--format", "raw", "-o", str(out / "pyspy.txt"), "--"]
    cmd = [
        *pyspy, str(ENV_BIN / "numactl") if (ENV_BIN / "numactl").exists() else "numactl",
        f"--cpunodebind={a.numa}",
        {"local": "--localalloc", "preferred": f"--preferred={a.numa}",
         "interleave": "--interleave=all"}[a.numa_mem], *nsys,
        str(ENV_BIN / "vllm"), "serve", PROFILE["model"],
        "--port", str(a.port), "--dtype", "bfloat16",
        "--max-model-len", str(a.max_model_len),
        "--max-num-seqs", str(a.batch),
        "--gpu-memory-utilization", str(a.gpu_mem_util),
        *([] if a.target_graphs else ["--enforce-eager"]),
        "--no-enable-prefix-caching", "--no-async-scheduling",
        "--offload-backend", "expert_cache",
        "--expert-cache-capacity", str(a.cap),
        "--expert-cache-budget-gb", str(budget),
        "--expert-cache-params", "w13_weight", "w2_weight",
        "--expert-cache-waves", str(a.waves),
        "--expert-cache-predict-k", "0", "--expert-cache-prefetch-horizon", "0",
        "--expert-cache-predictor", "first_k",
        "--expert-cache-eviction-policy", arm["policy"],
    ]
    if a.prefill_policy != "same":
        cmd += ["--expert-cache-eviction-policy-prefill", a.prefill_policy]
    if arm.get("mtp"):
        cmd += ["--speculative-config",
                json.dumps({**PROFILE["spec"], "num_speculative_tokens": a.k_draft})]
    if a.profile_iters:
        cmd += ["--profiler-config",
                json.dumps({"profiler": "cuda", "max_iterations": a.profile_iters})]
    if a.target_graphs:
        # Phase 6 B5: piecewise CUDA graphs for the target, split at attention
        # and the expert-cache MoE op; eager backend = same kernels (5c recipe).
        env["VLLM_EC_TARGET_GRAPHS"] = "1"
        env["VLLM_DISABLE_COMPILE_CACHE"] = "1"
        sizes = list(range(1, a.batch + 1))
        if arm.get("verify"):
            # Phase 7A: a verify step runs 1 + K rows per decode request
            vk = arm.get("verify_k", a.k_draft)  # rows per request = 1 + verified drafts
            sizes = sorted(set(sizes) | {n * (1 + vk) for n in range(1, a.batch + 1)})
        cmd += ["--compilation-config", json.dumps({
            "mode": 3, "backend": "eager", "cudagraph_mode": "PIECEWISE",
            "cudagraph_capture_sizes": sizes, "max_cudagraph_capture_size": max(sizes),
            "compile_sizes": []})]
    cmd += PROFILE["serve_args"] + shlex.split(a.extra_args)
    return cmd, env


# -- client ---------------------------------------------------------------------
SAVE_TEXT = False  # --save-text (Phase 7: first-divergence position vs AR)
TAG_UID = False  # --tag-uid: measured requests are tagged with their manifest `uid`


def stream_one(port: int, req: dict, max_tokens: int, tag: str) -> dict:
    """`tag` becomes the engine request id (`chatcmpl-<tag>-<suffix>`), so
    T-run traces map back to manifest positions."""
    import requests

    body = {
        "model": PROFILE["model"],
        "messages": [{"role": "user", "content": req["prompt"]}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": PROFILE["chat_kwargs"],
    }
    t0 = time.perf_counter()
    first = last = None
    pieces, n_chunks, usage, finish = [], 0, None, None
    with requests.post(f"http://localhost:{port}/v1/chat/completions", json=body,
                       headers={"X-Request-Id": tag}, stream=True, timeout=3600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data == b"[DONE]":
                break
            msg = json.loads(data)
            if msg.get("usage"):
                usage = msg["usage"]
            for ch in msg.get("choices", []):
                text = (ch.get("delta") or {}).get("content")
                if text:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    pieces.append(text)
                    n_chunks += 1
                finish = ch.get("finish_reason") or finish
    t_end = time.perf_counter()
    n_out = (usage or {}).get("completion_tokens", n_chunks)
    text = "".join(pieces)
    return {
        "id": req.get("s9_request_id", req.get("uid")), "tag": tag, "workload": req.get("workload"),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "output_tokens": n_out, "finish_reason": finish,
        "ttft_s": (first - t0) if first else None,
        "tpot_s": ((last - first) / (n_out - 1)) if first and n_out > 1 else None,
        "e2e_s": t_end - t0,
        "text_sha1": hashlib.sha1(text.encode()).hexdigest(),
    } | ({"text": text} if SAVE_TEXT else {})


def run_closed_loop(
    port: int, reqs: list[dict], conc: int, max_tokens: int, prefix: str
) -> list[dict]:
    q: queue.Queue = queue.Queue()
    for i, r in enumerate(reqs):
        q.put((i, r))
    out: list[dict | None] = [None] * len(reqs)
    errors: list[str] = []

    def worker() -> None:
        while True:
            try:
                i, r = q.get_nowait()
            except queue.Empty:
                return
            try:
                tag = r["uid"] if TAG_UID and "uid" in r else f"{prefix}{i}"
                out[i] = stream_one(port, r, max_tokens, tag) | {"order": i}
            except Exception as e:  # noqa: BLE001
                errors.append(f"{i}: {e!r}")
                out[i] = {"order": i, "error": repr(e)}

    ts = [threading.Thread(target=worker) for _ in range(conc)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errors:
        print(f"[cell] {len(errors)} request errors, first: {errors[0]}", flush=True)
    return [x for x in out if x is not None]


def quiet_snapshot(path: Path, quiet_s: float = 1.5, timeout_s: float = 60.0) -> dict:
    """The stats file is rewritten ~0.25 s after any counter changes; once
    its mtime is `quiet_s` old the server is idle and the snapshot exact."""
    t_end = time.time() + timeout_s
    while time.time() < t_end:
        if path.exists() and time.time() - path.stat().st_mtime >= quiet_s:
            return json.loads(path.read_text())
        time.sleep(0.25)
    raise TimeoutError(f"{path} never went quiet")


def diff(after, before):
    if isinstance(after, dict):
        return {k: diff(v, before.get(k) if isinstance(before, dict) else None) for k, v in after.items()}
    if isinstance(after, (int, float)) and not isinstance(after, bool) and isinstance(before, (int, float)):
        return after - before
    return after


class MemPoller:
    """Gate M: device memory (`nvidia-smi memory.used`, MiB) at 1 Hz, with
    the peak per phase (from `mark(phase)` to the next mark)."""

    def __init__(self, gpu: int):
        self.gpu, self.phase = gpu, "start"
        self.peak: dict[str, int] = {}
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(self.gpu)]
        while not self._stop.is_set():
            try:
                v = int(subprocess.check_output(cmd, text=True).strip())
                self.peak[self.phase] = max(self.peak.get(self.phase, 0), v)
            except (subprocess.SubprocessError, ValueError):
                pass
            self._stop.wait(1.0)

    def mark(self, phase: str) -> None:
        self.phase = phase

    def summary(self) -> dict:
        self._stop.set()
        return {"peak_by_phase": self.peak, "peak": max(self.peak.values(), default=0)}


def rederive(c: dict) -> dict:
    """Derived counters (means, rates, medians) are not differences; recompute
    them from the diffed sums."""
    fc = c.get("forecast")
    if isinstance(fc, dict):
        n = fc.get("depth0_usable_count", 0)
        fc["depth0_usable_mean"] = fc.get("depth0_usable_sum", 0.0) / n if n else None
        tot = fc.get("published", 0) + fc.get("dropped", 0)
        fc["drop_rate"] = fc.get("dropped", 0) / tot if tot else None
        hist = {int(k): v for k, v in (fc.get("install_lag_hist") or {}).items() if v}
        seen, med = 0, None
        for lag in sorted(hist):
            seen += hist[lag]
            if 2 * seen >= sum(hist.values()):
                med = lag
                break
        fc["install_lag_median"] = med
    return c


def engine_threads(root_pid: int) -> dict[int, str]:
    """{tid: "<proc name>/<thread name>"} of every descendant of the server
    process group's root (API server, EngineCore, workers)."""
    import psutil

    out = {}
    try:
        procs = [psutil.Process(root_pid), *psutil.Process(root_pid).children(recursive=True)]
    except psutil.NoSuchProcess:
        return out
    for p in procs:
        try:
            pname = p.name()
            for t in p.threads():
                try:
                    comm = Path(f"/proc/{p.pid}/task/{t.id}/comm").read_text().strip()
                except OSError:
                    comm = "?"
                out[t.id] = f"{p.pid}:{pname}/{comm}"
        except psutil.Error:
            continue
    return out


def sched_snapshot(root_pid: int) -> dict[int, tuple]:
    """Per thread (/proc/<tid>/schedstat): ns on CPU, ns waiting on a run
    queue (descheduled while runnable), timeslices; plus voluntary /
    involuntary context switches. Phase 6 B0: CPU running vs descheduled."""
    snap = {}
    for tid, name in engine_threads(root_pid).items():
        try:
            on, wait, slices = map(int, Path(f"/proc/{tid}/schedstat").read_text().split())
            st = Path(f"/proc/{tid}/status").read_text().splitlines()
            vol = next(int(x.split()[1]) for x in st if x.startswith("voluntary_ctxt_switches"))
            inv = next(int(x.split()[1]) for x in st if x.startswith("nonvoluntary_ctxt_switches"))
        except (OSError, StopIteration, ValueError):
            continue
        snap[tid] = (name, on, wait, slices, vol, inv)
    return snap


def sched_diff(before: dict, after: dict, wall_s: float, top: int = 12) -> dict:
    rows = []
    for tid, (name, on, wait, sl, vol, inv) in after.items():
        b = before.get(tid, (name, 0, 0, 0, 0, 0))
        rows.append({"tid": tid, "name": name, "on_cpu_s": (on - b[1]) / 1e9,
                     "runq_wait_s": (wait - b[2]) / 1e9, "timeslices": sl - b[3],
                     "vol_cs": vol - b[4], "invol_cs": inv - b[5]})
    rows.sort(key=lambda r: -r["on_cpu_s"])
    tot_on = sum(r["on_cpu_s"] for r in rows)
    return {"wall_s": wall_s, "total_on_cpu_s": tot_on, "n_threads": len(rows),
            "cpu_util_cores": tot_on / wall_s if wall_s else None, "top_threads": rows[:top]}


def code_identity() -> dict:
    """Phase 6: commit + fingerprint of the uncommitted patch (5d work is
    uncommitted, so the commit alone does not identify a baseline)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                              text=True, check=False).stdout
    patch = git("diff", "HEAD", "--", "vllm")
    untracked = sorted(x for x in git("ls-files", "--others", "--exclude-standard", "--", "vllm").split() if x)
    h = hashlib.sha1(patch.encode())
    for f in untracked:
        h.update(f.encode() + (ROOT / f).read_bytes())
    return {"rev": git("rev-parse", "HEAD").strip(), "vllm_patch_sha1": h.hexdigest(),
            "vllm_dirty_files": sorted(set(git("diff", "HEAD", "--name-only", "--", "vllm").split()) | set(untracked))}


def load_manifest(path: str, n: int | None) -> list[dict]:
    rows = [json.loads(x) for x in open(path)]
    return rows[:n] if n else rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--model-profile", choices=sorted(PROFILES),
                    default=os.environ.get("HOPT_MODEL_PROFILE", "qwen35"),
                    help="model-specific settings (more_models_support PLAN section 14)")
    ap.add_argument("--cap", type=int, default=3072)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--run-type", choices=["L", "T", "P"], default="L",
                    help="P = nsys profile (diagnostic; needs --profile-iters)")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--h-use", type=int, default=7)
    ap.add_argument("--top-m", type=int, default=8)
    ap.add_argument("--k-draft", type=int, default=6,
                    help="drafts per step: the predictor's H_model (r13: 6); V1 arms: verified drafts K")
    ap.add_argument("--verify-k", type=int, default=0,
                    help="V4 arms: verified drafts per step (default: the arm's, 2)")
    ap.add_argument("--save-text", action="store_true", help="keep each request's output text in cell.json")
    ap.add_argument("--tag-uid", action="store_true",
                    help="engine request id = chatcmpl-<uid>-<suffix> for manifest rows with a uid"
                         " (consolidated-dataset captures; build_store.py --requests)")
    ap.add_argument("--predictor", default=PREDICTOR)
    ap.add_argument("--prefill-policy", default="mru",
                    help="policy for prompt-including steps; same = the decode policy object")
    ap.add_argument("--waves", type=int, default=1)
    ap.add_argument("--oracle-table", default="")
    ap.add_argument("--truth-table", default="")
    ap.add_argument("--manifest", default=str(HERE / "manifests/validation.jsonl"))
    ap.add_argument("--warmup", default=str(HERE / "manifests/warmup.jsonl"))
    ap.add_argument("--n-requests", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--warmup-max-tokens", type=int, default=256,
                    help="warm-up only fills the pool (PLAN refinements 2026-09-25)")
    ap.add_argument("--mem-poll", action="store_true",
                    help="Gate M: poll nvidia-smi memory.used at 1 Hz (not for latency cells)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--numa", type=int, default=1)
    ap.add_argument("--numa-mem", choices=["local", "preferred", "interleave"], default="local",
                    help="host memory placement; preferred spills past a small NUMA node "
                         "(Gilbreth A10 nodes: 8 x 64 GB, the pinned experts alone are ~60 GB)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra server env (recorded in cell.json), e.g. a Phase 5d knob")
    ap.add_argument("--label", default="", help="variant tag; report.py groups by arm[label]")
    ap.add_argument("--profile-iters", type=int, default=0,
                    help="diagnostic: nsys-capture this many engine steps after the warm-up")
    ap.add_argument("--nsys-graph-trace", choices=["node", "graph"], default="node",
                    help="P runs: CUDA-graph trace granularity (node inflates launches)")
    ap.add_argument("--phase6", choices=["off", "fast"], default="off",
                    help="Phase 6 preset: fast = A1-fast (PHASE6_FAST_ENV + --target-graphs)")
    ap.add_argument("--target-graphs", action="store_true",
                    help="Phase 6 B5: piecewise CUDA graphs for the target (MoE op eager)")
    ap.add_argument("--pyspy-rate", type=int, default=0,
                    help="diagnostic: run the server under py-spy record (raw stacks) at this rate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nsys-full", action="store_true",
                    help="diagnostic: nsys over the whole run (hang hunting)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    global SAVE_TEXT, PROFILE, TAG_UID
    PROFILE = PROFILES[a.model_profile]
    SAVE_TEXT = a.save_text
    TAG_UID = a.tag_uid
    if (a.run_type == "P") != bool(a.profile_iters):
        raise SystemExit("--run-type P and --profile-iters go together")
    baseline_ok = os.environ.get("HOPT_TEST_BASELINES") == "1" and a.arm.startswith(("A1-", "V1-"))
    if ("test" in Path(a.manifest).name and not os.environ.get("HOPT_BEST_A3_LOCKED")
            and not baseline_ok):
        raise SystemExit("test-split requests only after the best-A3 lock (set HOPT_BEST_A3_LOCKED=1); "
                         "training-free A1 baselines: HOPT_TEST_BASELINES=1 (user, 2026-09-26)")
    out = Path(a.out)
    cmd, env = server_config(a)
    changed = {k: v for k, v in env.items() if os.environ.get(k) != v}
    changed.update(dict(kv.split("=", 1) for kv in a.env))
    if a.dry_run:
        print(json.dumps({"cmd": cmd, "env": changed}, indent=2))
        return
    if (out / "cell.json").exists():
        print(f"[cell] {out} already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    reqs = load_manifest(a.manifest, a.n_requests)
    warm = load_manifest(a.warmup, None)
    import requests

    log = open(out / "server.log", "w")
    t_start = time.time()
    # Pinning the 64 GB expert copy with --localalloc can fail while the
    # checkpoint read still fills the node's page cache (cudaErrorInvalidValue
    # in empty_strided); a later start succeeds, so retry a failed start.
    for attempt in range(3):
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            try:
                if requests.get(f"http://localhost:{a.port}/health", timeout=5).ok:
                    break
            except requests.RequestException:
                pass
            if time.time() - t_start > 3600:
                os.killpg(proc.pid, signal.SIGKILL)
                raise SystemExit("server readiness timeout")
            time.sleep(5)
        if proc.poll() is None:
            break
        print(f"[cell] server start {attempt} exited rc={proc.returncode}; retrying", flush=True)
        log.write(f"\n[run_cell] start attempt {attempt} failed rc={proc.returncode}\n")
        log.flush()
        time.sleep(30)
    else:
        raise SystemExit(f"server failed to start 3 times; see {out / 'server.log'}")
    try:
        t_ready = time.time()
        mem = MemPoller(a.gpu) if a.mem_poll else None
        if mem:
            mem.mark("ready")
        warm_res = run_closed_loop(a.port, warm, a.batch, a.warmup_max_tokens, "hoptw-")
        if mem:
            mem.mark("warmup_done")
        before = quiet_snapshot(out / "basic_stats.json")
        sched0 = sched_snapshot(proc.pid)
        if a.profile_iters:
            requests.post(f"http://localhost:{a.port}/start_profile", timeout=60).raise_for_status()
        t0 = time.time()
        res = run_closed_loop(a.port, reqs, a.batch, a.max_tokens, "hopt-")
        wall = time.time() - t0
        sched = sched_diff(sched0, sched_snapshot(proc.pid), wall)
        after = quiet_snapshot(out / "basic_stats.json")
    finally:
        if a.pyspy_rate:
            # stop the server under py-spy, not py-spy: it writes on target exit
            import psutil

            for ch in psutil.Process(proc.pid).children():
                ch.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                pass
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=900 if a.profile_iters or a.nsys_full else 300)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()
    rec = {
        "arm": a.arm, "model_profile": a.model_profile, "model": PROFILE["model"],
        "label": a.label, "cap": a.cap, "batch": a.batch, "run_type": a.run_type, "repeat": a.repeat,
        "h_use": a.h_use, "top_m": a.top_m, "k_draft": a.k_draft, "verify_k": a.verify_k, "prefill_policy": a.prefill_policy,
        "waves": a.waves, "profile_iters": a.profile_iters, "predictor": a.predictor if ARMS[a.arm].get("forecast") else None,
        "manifest": a.manifest, "n_requests": len(reqs), "cmd": cmd, "env": changed,
        "startup_s": t_ready - t_start, "wall_s": wall, "code": code_identity(),
        "sched": sched, "pyspy_rate": a.pyspy_rate, "target_graphs": a.target_graphs,
        "phase6": a.phase6, "nsys_graph_trace": a.nsys_graph_trace if a.profile_iters else None,
        "warmup_errors": sum("error" in r for r in warm_res),
        "warmup_max_tokens": a.warmup_max_tokens,
        "gpu_mem_mib": mem.summary() if mem else None,
        "requests": res, "counters": rederive(diff(after, before)), "counters_at_warmup": before,
    }
    (out / "cell.json").write_text(json.dumps(rec, indent=2))
    print(f"[cell] {a.arm} cap={a.cap} b={a.batch} {a.run_type}{a.repeat}: "
          f"{len(res)} requests in {wall:.0f}s -> {out / 'cell.json'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())

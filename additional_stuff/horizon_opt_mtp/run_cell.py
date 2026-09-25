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
forecast events, fc_route, detailed stats, mask sidecar).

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
ENV_BIN = Path("/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin")
MODEL = "Qwen/Qwen3.5-35B-A3B"
PREDICTOR = os.environ.get(
    "HOPT_PREDICTOR",
    "/export2/obasit/ClusterMoE/agents/agents_MTP_pred/models/"
    "H6_per-token-routing_7-tokens-bonus+draft1-6__in-drafterhidden-6steps-plus-top32ctx"
    "-plus-prior__joint-transformer-d1024x4-nomask-ctxbonus-fulllabels-dec-grouped8x256"
    "-priors9s10-hist10",
)  # r13, the study's predictor (PLAN D4); hist5 was the bring-up stand-in
EXPERT_BYTES = 6.29e6  # one routed Qwen3.5 expert (w13 + w2), PLAN D2

# arm -> decode policy, drafting, forecast, extra env (PLAN D9)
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
    "A4r": {"policy": "policies_horizon:HorizonBelady", "oracle": True,
            "env": {"VLLM_HB_MODE": "exact", "VLLM_HB_TIEBREAK": "lru"}},
    "A5": {"policy": "opt", "oracle": True},
}


def server_config(a) -> tuple[list[str], dict[str, str]]:
    arm = ARMS[a.arm]
    out = Path(a.out)
    env = {k: v for k, v in os.environ.items()}
    env["PYTHONPATH"] = f"{HERE.parent / 'road_to_opt'}:{ROOT}:{env.get('PYTHONPATH', '')}"
    env["VLLM_ENGINE_READY_TIMEOUT_S"] = env.get("VLLM_ENGINE_READY_TIMEOUT_S", "1800")
    env.setdefault("HF_HOME", "/export3/obasit/hf_home")  # the Qwen3.5 weights live here
    env.setdefault("HF_HUB_OFFLINE", "1")
    env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    env["VLLM_EXPERT_CACHE_BASIC_STATS_JSON"] = str(out / "basic_stats.json")
    env.update(arm.get("env", {}))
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
    if arm.get("mtp"):
        env["VLLM_MTP_DRAFT_ONLY"] = "1"
    if arm.get("forecast"):
        env["VLLM_MTP_FORECAST_MODEL"] = a.predictor
        env["VLLM_MTP_FORECAST_H_USE"] = str(a.h_use)
        env["VLLM_MTP_FORECAST_TOP_M"] = str(a.top_m)
    budget = round(a.cap * EXPERT_BYTES / 1e9 * 1.02, 3)
    cmd = [
        str(ENV_BIN / "numactl"), f"--cpunodebind={a.numa}", "--localalloc",
        str(ENV_BIN / "vllm"), "serve", MODEL,
        "--port", str(a.port), "--dtype", "bfloat16",
        "--max-model-len", str(a.max_model_len),
        "--max-num-seqs", str(a.batch),
        "--gpu-memory-utilization", str(a.gpu_mem_util),
        "--enforce-eager", "--no-enable-prefix-caching", "--no-async-scheduling",
        "--offload-backend", "expert_cache",
        "--expert-cache-capacity", str(a.cap),
        "--expert-cache-budget-gb", str(budget),
        "--expert-cache-params", "w13_weight", "w2_weight",
        "--expert-cache-waves", str(a.waves),
        "--expert-cache-predict-k", "0", "--expert-cache-prefetch-horizon", "0",
        "--expert-cache-predictor", "first_k",
        "--expert-cache-eviction-policy", arm["policy"],
        "--expert-cache-eviction-policy-prefill", a.prefill_policy,
    ]
    if arm.get("mtp"):
        cmd += ["--speculative-config",
                json.dumps({"method": "qwen3_5_mtp", "num_speculative_tokens": a.k_draft})]
    cmd += shlex.split(a.extra_args)
    return cmd, env


# -- client ---------------------------------------------------------------------
def stream_one(port: int, req: dict, max_tokens: int, tag: str) -> dict:
    """`tag` becomes the engine request id (`chatcmpl-<tag>-<suffix>`), so
    T-run traces map back to manifest positions."""
    import requests

    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": req["prompt"]}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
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
        "id": req.get("s9_request_id"), "tag": tag, "workload": req.get("workload"),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "output_tokens": n_out, "finish_reason": finish,
        "ttft_s": (first - t0) if first else None,
        "tpot_s": ((last - first) / (n_out - 1)) if first and n_out > 1 else None,
        "e2e_s": t_end - t0,
        "text_sha1": hashlib.sha1(text.encode()).hexdigest(),
    }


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
                out[i] = stream_one(port, r, max_tokens, f"{prefix}{i}") | {"order": i}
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


def load_manifest(path: str, n: int | None) -> list[dict]:
    rows = [json.loads(x) for x in open(path)]
    return rows[:n] if n else rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--cap", type=int, default=3072)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--run-type", choices=["L", "T"], default="L")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--h-use", type=int, default=7)
    ap.add_argument("--top-m", type=int, default=8)
    ap.add_argument("--k-draft", type=int, default=6, help="= the predictor's H_model (r13: 6)")
    ap.add_argument("--predictor", default=PREDICTOR)
    ap.add_argument("--prefill-policy", default="mru")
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
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if "test" in Path(a.manifest).name and not os.environ.get("HOPT_BEST_A3_LOCKED"):
        raise SystemExit("test-split requests only after the best-A3 lock (set HOPT_BEST_A3_LOCKED=1)")
    out = Path(a.out)
    cmd, env = server_config(a)
    changed = {k: v for k, v in env.items() if os.environ.get(k) != v}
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
        t0 = time.time()
        res = run_closed_loop(a.port, reqs, a.batch, a.max_tokens, "hopt-")
        wall = time.time() - t0
        after = quiet_snapshot(out / "basic_stats.json")
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()
    rec = {
        "arm": a.arm, "cap": a.cap, "batch": a.batch, "run_type": a.run_type, "repeat": a.repeat,
        "h_use": a.h_use, "top_m": a.top_m, "k_draft": a.k_draft, "prefill_policy": a.prefill_policy,
        "waves": a.waves, "predictor": a.predictor if ARMS[a.arm].get("forecast") else None,
        "manifest": a.manifest, "n_requests": len(reqs), "cmd": cmd, "env": changed,
        "startup_s": t_ready - t_start, "wall_s": wall,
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

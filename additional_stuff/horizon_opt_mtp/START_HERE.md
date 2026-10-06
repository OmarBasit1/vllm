# START HERE: running the horizon-OPT / MTP system (V4p)

This folder, on branch `horizon-opt-mtp`, holds everything needed to build and run **V4p**, plus the plans and results that explain it. Items that cannot live in git are listed in section 4.

The repository root `AGENTS.md` is vLLM's upstream contribution policy. It applies to pull requests to `vllm-project/vllm`, not to work in this folder. The contract documents for this system are in `docs/predecessor/` (`AGENTS.md`, `PLAN.md`, `TODO.md`, `PROGRESS.md`). `PROGRESS.md` is the resume point.

## 1. What V4p is

A vLLM server for `Qwen/Qwen3.5-35B-A3B`, a mixture-of-experts model, on one 48 GB GPU. Most experts live in pinned CPU memory, and a GPU **expert cache** holds 3,072 of the 10,240 experts (30%). The cache is managed by a learned forecast of upcoming expert use:

1. **Verified MTP speculative decoding.** The model's MTP head drafts 6 tokens per request per step, and the target model verifies the first 2.
2. **A trained forecaster.** It reads the drafter's hidden states and predicts, per layer, the experts the next tokens will route to.
3. **Horizon-OPT eviction (decode steps).** Evict the cached expert whose next use is farthest away in the forecast (Belady's rule over the forecast). Unpredicted experts go first, in LRU order. Steps that include prefill use LRU.
4. **Budgeted forecast prefetch.** Predicted experts are copied behind demand loads, with a per-layer budget and a guard that backs off whenever a demand load finds a prefetch in flight.

Result on the A40 at 30% capacity (final test grid, vs an LRU cache with the same verified drafts): time per token falls by 4.5% / 16.0% / 24.0% at batch 1 / 2 / 4. On an A10 at 10% capacity the figures are 18.9% / 38.4% / 26.6%. The detailed validation numbers are in `docs/predecessor/PROGRESS.md` (its header date is stale; the Phase 7 entries are current).

Engine code:
- `vllm/model_executor/offloader/expert_cache.py` (cache, eviction, prefetch)
- `vllm/model_executor/offloader/mtp_forecast.py` (forecast runtime)
- `vllm/v1/spec_decode/llm_base_proposer.py` (drafter)
- `vllm/v1/worker/gpu_model_runner.py` (step bookkeeping; also the default-off step log `VLLM_EC_STEP_LOG`)
- `vllm/v1/attention/backends/gdn_attn.py`

## 2. Map

```
additional_stuff/horizon_opt_mtp/
  START_HERE.md                  this file
  run_cell.py                    runs one live cell: builds the server command for any arm (V4p is "V4p"), warms up, measures, stops
  run_sweep.py report.py         grids of cells and their summaries
  phase6_fast.json               switches of the fast path (--phase6 fast)
  manifests/                     request sets (validation, test, warm-up)
  results/                       gate results of the early phases
  *.py                           offline simulators, gates, profiling and analysis scripts
  assets/forecasters/H8_...      the forecaster's card and code (model.pt is staged separately, see 4)
  docs/predecessor/              PLAN / TODO / PROGRESS / AGENTS of the study that built V4p
  setup/                         requirements-lock.txt, stage_forecaster.sh
```

## 3. Hardware and software

| | used |
|---|---|
| GPU | NVIDIA A40, 48 GB (also run on an A10 at 10% capacity; see `docs/predecessor/PROGRESS.md`) |
| Host | NUMA-pinned (`numactl`, node 1 by default). The server pins about 64 GB of host memory and peaks around 128 GB at load. |
| Tools | `numactl` |
| Python | 3.11.15, torch 2.11.0+cu130. `setup/requirements-lock.txt` is the full pip freeze. |

The compiled vLLM extensions were built from this checkout and installed editable. The exact build command was not recorded. See the upstream `docs/` and `use_existing_torch.py`, then confirm with `python -c "import vllm; print(vllm.__file__)"`.

The root `AGENTS.md` suggests `uv` and a `.venv`; this system ran in a conda environment instead. Either works, because `run_cell.py` uses the interpreter that runs it (`HOPT_ENV_BIN` overrides this).

## 4. What is not in git

| item | how to get it |
|---|---|
| Qwen3.5-35B-A3B weights (about 67 GB) | `huggingface-cli download Qwen/Qwen3.5-35B-A3B` into `$HF_HOME` |
| forecaster `model.pt` (357 MB; over GitHub's 100 MB file limit) | copy it from the original machine (`agents/agents_MTP_pred/models/H8_...grouped8x256/model.pt`), then `setup/stage_forecaster.sh /path/to/model.pt`, which checks sha256 `25199e88...2dd9279` |
| compiled vLLM extensions | build from this checkout |

Without the forecaster weights the forecast is unavailable, and V4p is no longer V4p.

## 5. Run it

```bash
export HF_HOME=/path/to/hf_cache        # must hold Qwen/Qwen3.5-35B-A3B; servers run with HF_HUB_OFFLINE=1
cd additional_stuff/horizon_opt_mtp
PY=/path/to/env/bin/python

# print the exact server command and environment (no GPU needed)
$PY run_cell.py --arm V4p --cap 3072 --batch 4 --run-type L --verify-k 2 \
    --prefill-policy lru --phase6 fast --target-graphs --gpu 1 \
    --manifest manifests/test.jsonl --n-requests 24 --out /tmp/v4p_dry --dry-run

# run it: starts the server, warms up, measures TTFT / TPOT / E2E, writes cell.json, stops the server
$PY run_cell.py --arm V4p --cap 3072 --batch 4 --run-type L --verify-k 2 \
    --prefill-policy lru --phase6 fast --target-graphs --gpu 1 \
    --manifest manifests/test.jsonl --n-requests 24 --out /path/to/out/v4p-b4
```

These are the settings of the final test grid. The dry-run command is identical to the command recorded in that grid's `cell.json`. Server start-up takes several minutes. Use `--batch 1|2|4` for the other sizes and `--arm V4` (no prefetch) or `--arm V1-lru` (LRU cache) for the comparison arms. `report.py` and `compare_cells.py` summarize and compare cells.

To serve V4p as a long-running OpenAI-compatible server, take the `cmd` and `env` from the dry-run output; a cell is just that `vllm serve` command plus a client.

## 6. Rules and hazards that cost time before

- Kill processes by explicit PID. `pkill -f '<pattern>'` and `pgrep -f` match your own shell.
- Start long jobs with `setsid nohup ... < /dev/null &`. Jobs started otherwise died when the session ended.
- Run one cell at a time unless you know the host has the memory for two. CPU-heavy work beside a timed cell inflates its latency (a bs=1 step went from 41 to 56 ms).
- A GPU graph captures everything it uses implicitly, including cuBLAS workspaces. Two graph families that share a stream also share that workspace, and concurrent replay then hangs or returns wrong values. The drafter and forecast run on their own streams for this reason (details in `docs/predecessor/PROGRESS.md`, Phase 5e).
- With two GPUs on this machine, NCCL peer-to-peer hangs: use `NCCL_P2P_DISABLE=1` for anything multi-GPU.
- The forecaster was trained on specific traffic. Its gains depend on how well it predicts your traffic.
- Gains collapse onto one ratio: expert-cache slots divided by distinct experts needed per step. When that ratio drops below 1 (for example an A10 at batch 4 with 3 or more verified drafts), looking two steps ahead hurts.

## 7. Where the evidence is

`docs/predecessor/PLAN.md` explains the design (Phase 7G is the prefetch). `docs/predecessor/PROGRESS.md` has every gate, grid and result. `results/` and `manifests/` hold the early-phase artifacts.

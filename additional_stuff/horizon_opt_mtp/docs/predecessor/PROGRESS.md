# PROGRESS — Horizon-OPT with live MTP forecasts

Last updated: 2026-09-26.

## Current state (2026-09-25) — resume here

- **Overnight chain DONE (2026-09-26 14:43 UTC, `phase6/overnight.log`).**
  B6 rejected (exact, no gain); A1-fast lock = B1 B2 B3 B5 B5b; lock sweep
  `6e/lock_b1` 3/3 blocks exact, 113.17 -> 41.02 ms (-72.14 ms, t95
  [-73.49, -70.80], -63.8%). **Phase 4 baselines** (`phase4/baselines`,
  `baseline_summary.json`; A1-fast, test[0:24], 3 randomized blocks, 36/36
  cells, 0 errors; TPOT mean +- t95 half-width over blocks):

  | config | TPOT ms | TTFT ms | tok/s | decode hit |
  |---|---|---|---|---|
  | lru-c3072-b1 | 40.74 +- 0.13 | 793 | 24.31 | 0.8409 |
  | lru-c3072-b2 | 68.29 +- 0.20 | 870 | 28.24 | 0.7651 |
  | lru-c3072-b4 | 134.02 +- 1.69 | 1082 | 28.88 | 0.6842 |
  | lru-c5120-b1 | 34.30 +- 0.34 | 531 | 29.04 | 0.9428 |
  | lru-c5120-b2 | 47.43 +- 0.02 | 586 | 40.40 | 0.9049 |
  | lru-c5120-b4 | 83.09 +- 0.71 | 751 | 46.20 | 0.8593 |
  | lfu-c3072-b1 | 58.22 +- 0.08 | 797 | 16.68 | 0.5902 |
  | lfu-c3072-b2 | 95.56 +- 0.40 | 889 | 19.86 | 0.5750 |
  | lfu-c3072-b4 | 165.77 +- 1.77 | 1103 | 23.03 | 0.5682 |
  | lfu-c5120-b1 | 44.78 +- 0.12 | 533 | 21.83 | 0.7872 |
  | lfu-c5120-b2 | 66.14 +- 0.21 | 592 | 28.62 | 0.7765 |
  | lfu-c5120-b4 | 106.48 +- 0.19 | 737 | 35.45 | 0.7739 |

  LRU beats LFU in every config (LFU without decay keeps stale high-count
  experts; hypothesis, not tested). Hit rate falls with batch size; TTFT is
  set by capacity (prefill is MRU in both).
- **Current: Phase 6 executing (2026-09-26).** B0 done; B1, B2, B3, B5, B5b
  implemented behind default-off knobs, all exact on the matched bs=1 sweep;
  full stack TPOT 112.18 -> 40.91 ms (-63.5%). Running: bs=2/4 base vs full +
  Gate-M memory cell (`phase6/6e/run_bs24.sh`). Then B6 (overlap) and the 6e
  lock (>=3 randomized blocks). See "Phase 6 execution" below.

- PLAN signed off 2026-09-24. Branch `horizon-opt-mtp` (from
  `road-to-opt/predictive-eviction` `b16cd94da`): Phases 0-2 in `dcf8c0846`;
  Phase 3 + A4 + Phase 5c in `dd70eb818` (2026-09-25, user asked).
  Agent docs live outside the vllm-MoE repo (not under git).
- **Phase 3 is complete: every gate passed** (3-pre, 3a, 3b, 3c, 3d exact,
  3e +0.84%, 3f, M → high capacity 50%), for hist5 and **r13** (exported
  2026-09-25, leakage-checked; now the run default).
- **The overhead ladder (bs=1, 30%) shows DO drafting dominates:** A2 −
  A1-lru = +18.6 ms/token (+16.5%); the forecast path +1.10 ms; horizon-OPT's
  +1.06 pp decode hit saves only 0.35 ms. Even free drafting would leave A3
  ~0.75 ms slower than A1-lru in this regime.
- User decisions 2026-09-25: Phase 5c (drafter CUDA graphs) before Phase 4;
  built even after the profile showed graphs remove ≤ ~6 ms. **5c done:**
  drafter call 19.8 → 14.2 ms, bit-identical drafts/hiddens/logits.
- **A4 truth source implemented and live-checked (exact).**
- **Stopped by the user (2026-09-25 ~14:35)** during the graphs ladder sweep
  (`phase5c/ladder_graphs_b1`, first cell, no results).
- **Phase 5d executed 2026-09-25 (exact path; uncommitted):** O0 profile ->
  O1, O2, O3 (recompute) and new O12 implemented behind knobs (default on),
  all exact (text, decode hits, forecast counters identical; Gate 3b exact at
  bs=1 and bs=4). A3g -2.59 ms/token, A2g -2.00 ms. O4/O7 measured and not
  adopted (not exact / negligible); O5/O6 not pursued (forecast GPU now off
  the critical path). **Gap to A1-lru on the same 8 requests is still
  +12.2 ms (+10.8%)**, dominated by the drafter's head-GEMV GPU tail. Further MTP work (now deferred behind Phase 6)
  needs a user scope decision (O8 compressed head, O9 refresh cadence,
  O10 drafter overlap with late install), or Phase 4 as is. No GPU job is
  running.
- **Older proposed next step (superseded by Phase 5d):** rerun the graphs ladder (A1-lru, A2g, A2fg,
  A3g; ~8 h) to get the 5c TPOT effect, then decide Phase 4 (full D10 grid,
  a probe at 20% / bs=4 where eviction matters more, or write-up).
- Machine rules learned: one live server per NUMA node (each pins 64 GB on
  node 1); latency cells strictly alone; stop servers with a script whose
  patterns cannot match its own shell (`pkill -f` on an inline pattern killed
  the calling shell several times), and check for orphaned
  `VLLM::EngineCore` processes.

## Phase 5e execution (2026-09-26, "review and update phase 5/5d, optimize horizon-OPT overheads")

Output root `/export3/obasit/ClusterMoE/horizon_opt_mtp/phase5e/`. Code
uncommitted on `horizon-opt-mtp` (5d + Phase 6 work kept).

**E1 code (exact by construction; CPU/CUDA tests pass).**
- `MoERunner._use_out_ops` now defaults off; `ExpertCacheOffloader.wrap_modules`
  calls `MoERunner.enable_out_ops()` only for layers it manages. Before, with
  `VLLM_EC_TARGET_GRAPHS=1` every MoE runner used the split op, so the MTP
  drafter's resident MoE would have been cut out of its piecewise graphs and
  run eager 6x per step. A1 is unaffected (its 40 MoE runners are all managed).
- `GPUModelRunner`: draft-only + non-eager target sets
  `uniform_decode_query_len = 1` (the target sees one token per request).
  Otherwise vLLM rounds capture sizes to multiples of 1 + K = 7 and raises
  "No valid cudagraph sizes" at bs <= 4, i.e. no forecast arm could start with
  target graphs.
- B1 lean applies to the forecast arms automatically (`capable` holds: waves 1,
  no predict/prefetch, no detailed stats); horizon-OPT reads only the slot
  arrays (`key_id`, `last_used`) that lean keeps. New test
  `test_phase6_fast_paths_match_original_forecast_policy[horizon_opt|shadow]`
  (forecast installs at layer 0 and late at layer 2, prefill steps, evictions;
  non-vacuous: forecasts change residency vs LRU, 152 vs 140 hits): lean + B2
  + B3 identical maps/residency/counters/last_used. Offloader suite (CPU):
  195 passed, 10 skipped; Phase 6 tests on CUDA (GPU 0): 4/4.
- Running (`phase5e/run_e12.sh`, starts after the overnight chain): A3g_fast
  (`--phase6 fast`), A3g_eager (exactness reference), A2g_fast, A2fg_fast,
  A1_fast, A3g_fast_pyspy; bs=1, 30%, 8 validation requests; log
  `phase5e/e12.log`.
- Then (user, 2026-09-26) the **horizon-OPT baselines**: A3g locked as-is on
  the A1-fast stack, test[0:24], cap 3072/5120 x bs 1/2/4, 1 block
  (`phase4/run_a3.sh`; gated on A3g fast == eager; log `phase4/a3.log`).

**E1 result: exact.** `phase5e/cmp_A3g_eager_A3g_fast.json` (bs=1, 30%, 8
validation requests): text 8/8, decode hits 1,772,119 = 1,772,119 (misses
equal), forecast counters equal (published/installed 6,499, dropped 0,
superseded 0, rebuilds 8, violations 0, install lag 0 for all). TPOT 126.45 ->
55.28 ms (paired -71.17 ms, CI [-71.51, -70.78]); TTFT 868 -> 814 ms.

**E2 overhead ladder (same 8 requests, all `--phase6 fast`, one cell each;
`phase5e/cmp_*.json`).**

| arm | TPOT ms | step vs previous (paired, CI) | decode hits |
|---|---|---|---|
| A1-fast (LRU) | 41.28 | - | 1,748,746 |
| A2g-fast (+ DO drafter, LRU) | 53.01 | +11.73 [+11.66, +11.78] | 1,748,746 |
| A2fg-fast (+ forecast + shadow policy, LRU acts) | 56.26 | +3.25 [+3.13, +3.41] | 1,748,746 |
| A3g-fast (horizon-OPT acts) | 55.28 | -0.98 [-1.17, -0.80] | 1,772,119 |

A3g-fast - A1-fast = **+14.00 ms (+33.9%), CI [+13.73, +14.27]**; TTFT
810 -> 814 ms. Text 8/8 identical along the ladder (DO never changes the
target). Decomposition per decode step (6,499 steps): drafter +11.7 ms;
forecast path (capture, history, predictor, side stream, install, horizon
scoring) ~ +3.2 ms (A3g - A2g + eviction gain); eviction gain -0.93 ms
(23,373 fewer misses = 3.6/step x ~0.26 ms). Layer-0 forecast wait: A3g-fast
9.70 ms/step mean (63.0 s / 6,498), A3g eager 8.91 ms. **New vs 5d:** in the
eager stack the forecast path was nearly hidden (A3g ~= A2g); on the fast
stack it costs ~3.2 ms, so E3 has an exact target. The first py-spy profile
(`A3g_fast_pyspy`) lost the engine process during startup (no
`execute_model` samples); retried after the A3 grid together with short nsys
timelines of A3g/A2g fast (`phase5e/run_e2prof.sh`, log `e2prof.log`).

**E2 profiles (bs=1, 30%, 1 validation request, nsys graph trace, 78 decode
steps; `phase5e/{A3g,A2g}_fast_P/attr.{txt,json}`; nsys inflates host API
time: step 66.2 / 62.0 ms profiled vs 55.3 / 53.0 unprofiled).** py-spy lost
the engine process at startup twice on the forecast arm (A1 worked), so no
py-spy for A3g. Per step, A3g vs A2g:
- `ec: entry` (40 per-layer entries) CPU 12.78 vs 2.58 ms, of which
  `fc: l0_wait` 6.66 ms -> **+3.54 ms host on the critical path** from the
  per-layer forecast hook: `ForecastManager.poll` + `capture_layer` (2
  `index_select` + `.long()` + 3 view creations per layer, ~240 torch ops per
  step) and +0.29 ms GPU (capture copies). The fast target is host-bound, so
  this adds 1:1 (hidden on the eager stack).
- Waiting for the drafter: A2g in the layer-0 route sync (`ec: route` 10.6
  ms); A3g in `fc: l0_wait` 6.66 + `ec: route` 3.39 ms. Same total; the
  forecast side stream (~1 ms GPU) runs after the drafter and extends it.
- `ec: control` + `ec: victims` 3.43 vs 2.80 ms (+0.6: horizon-OPT scoring).
  `fc: install` 0.25 ms (at the layer-0 poll, critical path);
  `fc: end_step` 0.41 + `side_enqueue` 0.20 + `begin_step` 0.19 ms (inside
  the drafter's GPU tail, hidden).
- GPU per step: main stream 14.8 ms, of which `mtp: sample` (six head GEMVs
  + argmax) 11.02 ms; copy stream 14.4 ms (27.6 demand loads). Main-stream
  compute is busy only ~25% of the step.
Unprofiled decomposition (A3g-fast 55.28 = A1-fast 41.28 + drafter 11.73 +
forecast path ~3.2 - eviction gain 0.93): forecast path ~= per-layer hook
~2 ms + side-stream predictor ~1 ms serial after the drafter + scoring/install
~0.3-0.6 ms. Exact E3 candidates (not started; user: baselines + analysis
first): per-layer capture off the host path (precomputed views / inside the
B5b expert graph), draft-independent predictor parts beside the drafter,
cheaper horizon-OPT scoring. Non-exact: the drafter's 11.7 ms (O8/O9/O10).

### 5e execution (user: "execute 5e", 2026-09-26)

**S1 (routing capture off the host) — implemented, exact.** Finding: Qwen3.5
passes `gate=` to FusedMoE, so the router GEMM runs inside the MoE runner's
eager split op, not in the target's CUDA graph; an in-graph capture op is not
possible without moving the gate. Implemented instead
(`VLLM_MTP_CAPTURE_STAGED=1`, default off until the timed cells): in steps
with <= `max_rows` tokens `capture_layer` only stores each layer's router
logits / top-k tensor references (fresh allocations, stream-ordered);
`ForecastRuntime._flush_staged` stacks all 40 layers into the capture buffers
at `end_step` (4 launches, `index_select` only for non-identity rows); larger
steps keep the per-layer path. CPU test
`test_runtime_staged_capture_matches_per_layer` (prefill identity/non-identity
rows, >max_rows fallback, mixed, reorder, finish, int32 top-k): capture
buffers, ring and every predictor input bit-identical. Live (bs=1, 2
validation requests, 1,500 dumped iterations; `phase5e/s1/cmp_dump_b1.json`,
new `compare_dumps.py`): **0 mismatches** over raw captures, drafter hiddens,
draft ids, predictor inputs, live logits and bits; text, decode hits and
forecast counters equal. Timed bs=1 (8 validation requests, matched fresh
cells `phase5e/s1/{off,on}_b1`, `cmp_b1.json`): text 8/8, decode hits/misses
and forecast counters identical; TPOT 55.12 -> 53.79 ms, **paired -1.33 ms,
CI [-1.45, -1.20]**; layer-0 wait 9.76 -> 9.49 ms/step. bs=4 (16 requests, `cmp_b4.json`): text
16/16, decode hits identical (2,978,344), TPOT 123.11 -> 122.94 ms, **paired
-0.17 ms, CI [-0.26, -0.11]**: at bs=4 each layer waits ~1.8 ms for demand
copies, so the host-side capture work was mostly hidden already.
**X3 (contention, synthetic `bench_overlap.py`, GPU 0; `phase5e/x3/`):**
drafter proxy (6 x full-vocab head GEMV + argmax) on a side stream vs a
host-driven 40-layer target proxy (bs=1: 1.3 misses/layer, 0.7 ms host per
layer; bs=4: 7.0 misses/layer, 1.0 ms host): target 35.20 -> 35.81 ms
(+0.61) at bs=1, 74.53 -> 75.60 ms (+1.07) at bs=4; drafter 11.04 -> 11.35
ms / 10.92 -> 11.46 ms. -> S3 go (X1 + X3).
**X2 (part): DO draft acceptance** (`s1/dump_off_b1`, 1,444 samples; draft j
vs the token processed j+1 iterations after the bonus token): per draft
0.870 0.735 0.589 0.464 0.387 0.304; whole chain 1..j correct 0.870 0.712
0.548 0.410 0.319 0.235.

**X1 (late-install cost, offline replay) — bs=1 done.** `replay_forecast.py
--install-delay-layers N` (installs/rebuilds applied N layer-steps late, order
and T0 kept; test `test_install_delay_applies_installs_n_layer_steps_late`).
On the eager-era A3 T trace `phase5c/g_a3` (bs=1, 30%, ~1,117 iterations; mask
sidecar incomplete after mask 1117, replay truncated there;
`phase5e/x1/g_a3_b1.json`), decode hit rate: empty (LRU order) 0.8127;
delay 0 0.8229; 5 0.8225; 10 0.8223; 15 0.8220; 20 0.8218; 30 0.8214;
40 0.8209; 80 0.8192. At the expected S3 install point (~layer 15) 91% of
the horizon-OPT hit gain remains (+0.28 misses/step, ~0.07 ms) -> S3 go at
bs=1; S4's stage A can recover at most that ~9%.
Fresh fast-stack A3g T runs (`phase5e/s1/t_b{1,4}`, S1 on, 8 / 16 validation
requests; `phase5e/x1/t_b{1,4}.json`, replay truncated at the first missing
mask), decode hit rate by delay 0/3/6/10/15/20/40 (empty = LRU order):
- bs=1: empty 0.8301; 0.8430 0.8427 0.8425 0.8423 0.8420 0.8418 0.8410 ->
  gain kept 100/98/96/95/93/91/84%.
- bs=4: empty 0.6957; 0.7613 0.7603 0.7595 0.7586 0.7575 0.7566 0.7524 ->
  gain kept 100/99/97/96/94/92/86%.
At the expected S3 install points (~15 at bs=1, ~6 at bs=4) S3 keeps 93% /
97% of the eviction gain. **S4 bound:** a perfect stage A can recover only
the remaining 7% / 3% (~0.06 ms/step at bs=1, ~0.6 ms/step at bs=4 at 0.26
ms/miss) before its own cost -> S4 deprioritized; revisit only if the S3
profile shows much later installs. Finding: the mask sidecar's last part is
truncated at server shutdown in T runs (also in the eager-era `g_a3`);
`load_mask_sidecar` also assumes every entry is NUM_KEYS long although
`r<seq>` entries are per-request (B x NUM_KEYS). X1 uses its own loader
(`phase5e/x1/x1_run.py`); the engine-side fix is deferred (not needed for
L runs).

**S3 (drafter on a side stream) — implemented, not yet run.**
`VLLM_MTP_DRAFTER_SIDE_STREAM=1` (needs O1 skip-D2H; disables `wait_l0`):
`GPUModelRunner._propose_do_side_stream` runs the DO padded-EAGLE proposal on
`_draft_stream` after cloning every input the next step rewrites (token ids,
positions, target hidden states, all tensor/ndarray fields of
`CommonAttentionMetadata`, slot mappings; `record_stream` on clones and
sampled/next-token ids); S1 staged captures are flushed on the main stream
first; `_fc_end_step` runs under the draft stream so the forecast waits for
the drafter. Found hazard fixed: all piecewise CUDA graphs share one global
memory pool (vLLM notes it is unsafe with multiple streams); in S3 mode the
drafter's graphs (`eagle_head` compile prefix) get their own pool
(`compilation/backends._drafter_graph_pool`). Validation aid:
`VLLM_MTP_FORECAST_CHECKSUM=<file>` accumulates sync-free per-iteration
checksums of forecast bits, drafter hiddens and draft ids on the side stream
(written at exit): equal S3-off vs S3-on at bs=1 <=> no race changed any
forecast (dumps would serialize the streams).
**S3 attempt 1 FAILED correctness (`phase5e/s3/`, stopped by the agent):**
bs=1, 8 validation requests, S3 on vs off (both S1 on): TPOT 53.94 -> 50.73
ms (paired -3.20, CI [-3.83, -2.47]); installs at layer-steps 3-7 (lag hist
{3: 243, 4: 1,901, 5: 4,205, 6: 850, 7: 87}); **but text only 2/8 equal**
(the S3-off cell equals the earlier S1 cell 8/8, so S3 corrupts the target).
Root causes found in code: (1) `WorkspaceManager` keeps ONE global MoE
scratch buffer (per DBO ubatch) used by every fused-MoE call and baked into
both drafter and target CUDA graphs -> concurrent drafter/target MoE
overwrite each other; (2) KV blocks freed by finished/preempted requests can
be reallocated in the next step while the lagging drafter still writes MTP KV
into them (hybrid KV groups share raw cache tensors). Fixes:
`workspace.side_workspace()` (extra workspace slot) wrapping the proposer's
`propose`/`dummy_run` in S3 mode (so its graph capture bakes in the side
buffer); main stream waits for the draft stream before `_prepare_inputs` in
any step after finished/preempted requests (`_s3_blocks_freed`). Also the
checksum file was never written: the harness stops servers with SIGTERM,
which skips atexit hooks (same cause as the truncated mask sidecars); the
checksum now reaches `basic_stats.json` via a pinned host copy
(`forecast.chk_*`). Retry launched (`phase5e/s3b/`, gated on text 8/8).

**S3 attempt 2 HUNG (`phase5e/s3b/chk_on_b1`, 2026-09-26 21:19 -> stopped
2026-09-27 01:55 by the agent, explicit PIDs).** Progress stopped at 21:25:13
in the middle of request 18's decode (3,799 decode steps done; forecast
published 3,798 / installed 3,797; buffer stalls 0; install lag {3-7} as in
attempt 1), NOT at a request boundary (so the new blocks-freed wait was not
involved). For 4.5 h: engine main thread in state R at 100% CPU (host spin on
a CUDA sync), GPU 1 at 100% utilization, no Xid, no error in server.log. So a
GPU kernel ran without end, most likely a kernel looping on a corrupted
length/index (a remaining cross-stream race), or a cross-stream wait. py-spy /
gdb could not attach (ptrace_scope=1, process not a child of the shell), so the
stuck kernel/stack is unknown. The offloader has no custom or flag-polling
kernels; the drafter has its own attention-metadata builders (not shared). No
text/checksum/TPOT result from attempt 2; the queue after it did not run.

**S3 diagnosis (`phase5e/s3c/`, 2026-09-27).** New opt-in switches:
`VLLM_DEBUG_STACK_SIGNAL=1` (faulthandler: SIGUSR1 -> all Python stacks) and
`VLLM_MTP_SIDE_SERIAL=1` (side stream kept, every step waits for it). Every
cell has a progress watchdog (basic_stats.json stale -> SIGUSR1 -> kill).
(1) `csan` (torch CUDA stream sanitizer, all-eager, S3 on): stopped at its
first report, a FALSE positive. CSAN keys a zero-size tensor by its Python
`id()`; the drafter attention's zero-byte `kv_cache_dummy_dep`
(`torch.empty(0)`) and the runner's empty padding slice
`slot_mapping[n:n].fill_(-1)` got the same id. Re-run `csan2` queued with
zero-size tensors skipped (`s3c/csan_site/sitecustomize.py`, checked to still
catch a real race). (2) `hang_b1` (fast S3 unchanged) and (3) `serial_b1`
running.
(2) `hang_b1` HUNG again (after 3,246 decode steps, ~7 min): faulthandler
stack = engine thread in `self._route_ev.synchronize()`
(expert_cache.py:3882, B2 routing readback of a target MoE layer), i.e. a
MAIN-stream kernel never completed (event waits cannot form cycles), GPU at
100%. Facts narrowing it: without S3 the drafter never changes the target
(A1-fast vs A2g-fast text 8/8, A1 vs A3g 8/8); the MTP layer is the 11th layer
of the attention KV group, so its raw KV tensor is shared only with the 3 GDN
padding layers (KV writes cannot reach target layers); attempt 1 (before the
workspace/freed-block fixes) ran a whole cell without hanging, attempts 2-3
hung at ~3.2-3.8k steps (1 vs 2 samples; not conclusive). CSAN is blind to
state fetched inside custom ops (KV cache, MoE workspace, forward context).
(3) `serial_b1` (S3 + `VLLM_MTP_SIDE_SERIAL=1`: every step waits for the
drafter stream; the forecast side stream still overlaps the target): full
cell, no hang, **text 8/8 vs S1** -> the fault needs the DRAFTER to overlap
the target. Next (`run_bisect.sh`, after `csan2`): S3 with the drafter's CUDA
graphs off (`run_cell --drafter-eager` = speculative_config.enforce_eager),
2 cells, to split graph memory vs the drafter's eager ops. The drafter's
separate graph pool now logs when applied ("S3: drafter piecewise CUDA graphs
use their own memory pool"); it was never verified in attempts 1-3.
`csan2` (CSAN, zero-size tensors skipped, all-eager S3, 4 requests incl.
request finish/start; sanitizer confirmed active: 0.7 vs 20.6 tok/s): **no
race reported** -> no torch-visible tensor is shared across the streams
without a sync; the fault is in graph memory or in state fetched inside
custom ops (KV cache, workspace, forward context), or only appears with
graphs.
Drafter-graphs bisect: `run_cell --drafter-eager` (speculative_config
.enforce_eager) crashed at warmup (the Phase 5c VLLM_MTP_DRAFTER_GRAPHS path
forces PIECEWISE keys; runtime graph capture refused) -> flag removed; new
diagnostic `VLLM_MTP_DRAFTER_NO_GRAPHS=1` (dispatcher only allows NONE).
`deager_b1_1`: full cell, no hang, text 8/8 vs S1, BUT install lag {0: 45,
1: 5,707, 2: 747} = like serial (S3 with graphs: 3-7): the eager drafter's
host launch time lets the GPU finish it before the next step starts, so the
overlap mostly vanished -> uninformative; 2nd cell stopped. The drafter pool
log confirmed the separate pool IS applied. nsys cannot give GPU records for
a killed hung process (tested: no kernel table even with
--cuda-flush-interval) -> new diagnostic `VLLM_S3_BEACONS=1`
(`offloader/s3_beacons.py`): labeled CUDA events per stream (step.start,
L<i> MoE entry, moe:<layer> done, fwd.done, draft.launch/start/first/fwd/end,
fc.done) + a thread that, after 45 s of host silence, logs per stream the last
completed and first pending labels (tested on a spinning kernel). Running
`beacon_b1_{1,2}` (fast S3, stop at first hang).
Beacon results: try 1 hung at 190 passes but the report failed (events
recorded during graph capture are not queryable -> beacons now skipped while
capturing, per-event query errors tolerated). Try 2 (`beacon_b1_1_run2`)
HUNG at step 564: **main completed layer-0 and layer-1 MoE, never reached
layer-2 MoE entry; drafter (last `draft.end`, step 563) and forecast (last
`fc.done`, step 563) streams ALL DONE.** So nothing ran concurrently when the
kernel stalled: an earlier overlap corrupted state that a later main-stream
kernel in layer 2's pre-MoE span (norm, GDN in_proj, GDN core
conv1d_update + packed recurrent decode, out_proj, router) then chokes on.
Layers 0/1 (also GDN) passed with the same step metadata -> layer-specific
state (e.g. layer-2 GDN conv/ssm state) is the prime suspect. Copy-stream
waits only occur after the `L<i>` beacon, so none lie in that span. Try 3
running with finer beacons (`moe_in:<layer>` at MoE entry before routing,
`gdn:<prefix>` / `gdn.done` around the GDN core).
Try 3 (`beacon_b1_1`): no hang but **text 2/8** (corruption persists with
the workspace/freed-block fixes). Try 4 (`beacon_b1_2`) HUNG at step 373 in
the SAME place: main done through `gdn:layers.2` + `gdn.done`, never reached
`moe_in:layers.2` -> the stuck kernel is in the target piecewise CUDA graph
between layer 2's GDN core and its MoE (gated norm, out_proj GEMM, residual,
post-attn norm, router gate GEMM). ("drafter all done" is read 45 s later;
the drafter overlaps target layers ~0-7, so it was live when layer 2 ran.)
`a2fg_s3_b1` (old code; forecast only feeds a shadow policy) also HUNG ->
not mid-iteration installs; the overlap itself.

**ROOT CAUSE (confirmed): shared cuBLAS workspace.** The target's
`_dummy_run` calls `drafter.dummy_run` inside the same `graph_capture()`
context, so the drafter's graphs are captured on the SAME stream as the
target's; PyTorch keys the cuBLAS/cuBLASLt workspace by (handle, stream), so
both graph families bake in ONE workspace and trample it when replayed
concurrently (split-K GEMMs keep reduction state/semaphores there -> wrong
values or a kernel that spins forever at 100% GPU). CSAN cannot see it
(internal to cuBLAS). Synthetic repro (`scratchpad cublas_ws.py`, decode-shaped
GEMM graphs, 3,000 concurrent replays): same capture stream -> HANG; separate
capture streams -> 0 mismatches; same stream + CUBLAS_WORKSPACE_CONFIG=:0:0 +
CUBLASLT_WORKSPACE_SIZE=0 -> 0 mismatches.
**Fix:** `llm_base_proposer.new_unique_stream()` (a raw cudaStreamCreate'd
non-blocking stream wrapped in `torch.cuda.ExternalStream`; torch's pooled
streams are handed out round-robin and can coincide). In S3 mode the proposer
owns `s3_stream`; its `dummy_run` (warm-up + graph capture) runs on it, and
the runner launches `propose` on it, so the drafter's graphs bake in a
workspace nothing else uses concurrently. The forecast gets its own unique
side stream in S3 mode (`ForecastRuntime(side_stream=...)`), since its graphs
now overlap the target too. Synthetic check of the fix pattern: 0/3,000
mismatches. CPU tests 210 passed, 10 skipped. Validation running
(`phase5e/s3d/run_fix.sh`: fix_b1 x2 text vs S1 + checksums, chk_off_b1,
then bs=4 pair and Gate M 50%).
**Fixed S3 validated at bs=1 (`phase5e/s3d/`).** `fix_b1_1`, `fix_b1_2`:
full cells, no hang, **text 8/8 vs S1 (both)**, install lag 3-7 (full
overlap kept). Race check: `fix_b1_1` forecast checksums (bits, drafter
hidden, draft ids, n=6,499) **bit-identical** to the same-session S3-off cell
`chk_off_b1` (text 8/8 vs S1); `fix_b1_2` recorded n=6,500 (one extra step in
its stats snapshot) so its sums are not comparable. Paired TPOT vs `chk_off_b1`
(same session): **-4.29 ms [-4.41, -4.17] (-7.9%)** and **-3.89 ms [-4.01,
-3.76] (-7.1%)**; TTFT -0.7/-0.5 ms. Ladder bs=1/30% (validation, 8 req):
A1-fast 41.28 | A3g-fast 55.28 | +S1 53.79 | S3-off (this session) 54.47 |
+S1+S3 50.18 / 50.58 -> A3 - A1 gap +14.0 -> ~+9.1 ms. X3 put GPU contention
at ~+0.6 ms, so most of the remaining gap is likely host time (the host still
enqueues the six draft steps, incl. eager attention between graph pieces,
before the next step) -> the planned S3 nsys profile should attribute it.
**Fixed S3 at bs=4 (30%, 16 validation requests):** `on_b4` 114.58 vs
`off_b4` 123.14 ms TPOT, paired **-8.56 ms [-11.03, -6.13] (-6.9%)**; decode
hit 0.7712 vs 0.7691; install lag 3-7 (mostly 4); drop 0, stalls 0, no hang;
TTFT +77 ms (queueing noise at bs=4). Text 3/16 equal, which is NOT a
correctness signal at bs>1: repeats of the IDENTICAL LRU config (Phase 4
blocks, no drafter) give 5/24 or 9/24 in about half the bs=2/4 pairs
(bimodal 24-or-5, 24-or-9; always 24/24 at bs=1) because the closed-loop
client admits requests on HTTP timing, so batch composition (and bf16
batched numerics) differ between runs. S3 correctness rests on the bs=1
checks (text + bit-identical forecast checksums) plus a batch-independent
mechanism/fix.
**Gate M with S3 (50%, bs=4, KV 5 GiB):** peak **45,419 MiB > 45,056 limit
(fails by 363 MiB)**; without S3 45,227 (fails by 171). S3 adds ~190 MiB (the
drafter's own MoE workspace + allocator pools of the two unique streams). Cell
clean: 8 requests, 0 errors, TPOT 79.43 ms, lag mostly 5, drop 0. The KV 4 GiB
decision (user) still resolves it. S3 nsys timeline (`s3d/on_b1_P`) running.
**S3 nsys timeline (`s3d/on_b1_P/attr.txt`, bs=1, 78 steps, graph-level
trace) vs `A3g_fast_P` (pre-S1/S3):** step wall 66.22 -> 59.97 ms (profiled;
inflated vs L cells). `fc: l0_wait` 6.66 -> 0 (gone); `ec: entry` 12.78 ->
2.83 (S1 staged capture); drafter head `mtp: sample` 11.1 ms GPU moved from
the main stream to the drafter stream. New costs: `ec: route` 3.39 -> 6.30
(+2.9 ms host wait for router results: the drafter's head GEMV now contends
for bandwidth with the target's first layers; X3's synthetic estimate was
~0.6) and `gpu_model_runner: draft` 5.80 -> 7.16 ms host (input snapshots +
six eager-attention draft steps enqueued before the next step can start).
Remaining A3-A1 at bs=1 (~9 ms) ~= drafter host enqueue (~7) + contention
(~3) - eviction gain (~1). Next levers: (a) one CUDA graph for the whole
6-step proposal loop incl. attention (host enqueue ~7 -> <1 ms; was the
"optional full proposal-loop graph" in the S3 plan), (b) drafter-stream
priority below the target / throttle to cut contention.

S3 status: **exact and working** (own arm, installs mid-iteration). Code
(all under VLLM_MTP_DRAFTER_SIDE_STREAM, uncommitted): side_workspace,
freed-block wait, unique drafter + forecast streams (drafter captured on its
stream), `ForecastRuntime(side_stream=)`. Diagnostics kept (opt-in):
VLLM_DEBUG_STACK_SIGNAL, VLLM_MTP_SIDE_SERIAL, VLLM_MTP_DRAFTER_NO_GRAPHS,
VLLM_S3_BEACONS (`offloader/s3_beacons.py`), `run_cell --nsys-full`.

**S3-loop (user 2026-09-27: capture the drafter's whole six-step loop as one
CUDA graph).** Implemented in `llm_base_proposer.py` (knob
`VLLM_MTP_DRAFTER_LOOP_GRAPH=1`, S3 mode only): `capture_loop_graphs` at the
end of `capture_model` captures, per decode batch size 1..max_num_seqs and on
the drafter's own stream (its cuBLAS workspace), `propose` with piecewise
graphs off (first pass + K-1 draft steps, FA2 attention, greedy argmax,
forecast hidden writes) from static inputs: token/next ids, positions ((3,b)
under the target's M-RoPE), hidden states, query_start_loc (arange),
seq_lens, block table (null block 0 at capture), slot mapping (padding slot
at capture), `max_seq_len` = max_model_len. `propose_loop_graph` copies the
snapshot clones into the static inputs on the drafter stream and replays;
anything else (prefill/mixed steps, other K, non-greedy, mm embeddings,
other block-table width) falls back to `propose`. Counters logged every
1,000 replays. Bring-up: 1st try silently unsupported (Qwen3.5 uses M-RoPE;
now supported, and a warning names any failed condition); 2nd try capture
failed ("inplace update to inference tensor outside InferenceMode": the hook
runs outside the runner's inference mode -> capture wrapped in
`torch.inference_mode()`). Capture: 0.008 GiB at max_num_seqs=1.
`loop_b1_1` (bs=1, 8 req): 10,000 replays / 24 fallbacks (prefills), **text
8/8 vs S1, forecast checksums (bits, drafter hidden, draft ids, n=6,499)
bit-identical to S3-off** (FA2 numerics unchanged by the baked
max_seqlen_k). TPOT 49.40 ms: -0.78/-1.18 ms vs the two earlier fixed-S3 cells
(other session), -5.07 vs `chk_off_b1`; install lag moved later (mostly 6).
Drafts vs the eager S1 dump (`dump_loop_b1`, 1,500 iters): all 6 drafts equal
1500/1500, drafter hidden max|diff| 0, mask bits equal 1.00000 -> **bit-exact**.
Same-session TPOT (vs `s3ref_b1` 50.50 ms = S3 without the loop graph):
`loop_b1_1` 49.40 ms, paired **-1.09 ms [-1.17, -1.03]**; `loop_b1_2` 48.86 ms,
paired **-1.63 ms [-1.69, -1.58]**; text 8/8 both. bs=4 (16 req): `s3ref_b4`
114.72 -> `loop_b4` 112.91 ms, paired **-1.81 ms [-1.86, -1.73]** (-1.6%);
4,000 replays / 26 fallbacks; hot hits 2,906,932 vs 2,907,542 (cache
behaviour unchanged). Saving is ~flat in batch size = host enqueue removed.
Gate M 50%/bs=4 cell SKIPPED (user 2026-09-27; stopped mid-run, no result).
Profile `loop_b1_P` (nsys, graph-level trace, 78 steps; `attr.txt` vs
`s3d/on_b1_P/attr.txt`): step wall 59.97 -> 57.40 ms; host `draft` 7.16 ->
**2.20 ms** (mtp forward/sample ranges gone: inside the graph); but host
`ec: route` 6.30 -> **8.75 ms** and `forward` 49.19 -> 51.54 ms: the drafter's
GPU work (head GEMV ~11 ms) now starts earlier and overlaps more of the
target's early layers, so the target waits longer for its router results.
~5 ms of host saved, ~2.4 ms given back to contention -> contention is the
next lever (drafter stream priority). The drafter's in-graph GPU time is not
visible in this attribution (graph-level records not attributed to s13).

## Phase 7A execution (user 2026-09-27: "execute part a, sweep till K=6 only")

Output root `/export3/obasit/ClusterMoE/horizon_opt_mtp/phase7/`.

**7A-0 offline estimate (`p7_verify_sim.py`, `phase7/a0/sim.json[l]`).**
Stage 9 verify traces (K=8 greedy; codegen + sharegpt + wildchat, 200 each,
seed 0) replayed as K' = 1..6: steps re-derived along each recorded
iteration's committed tokens (bonus + up to K' draft rows incl. rejected;
commit accepted prefix + 1), LRU via the simulator (private NUMBA_CACHE_DIR:
the shared cache index cannot save the kernel's function-typed args). AR
reproduces the engine: sim hit .840 vs live A1-fast .841 (bs=1, 30%).
bs=1, 30%: tokens/step 1.72 / 2.33 / 2.64 / 2.99 / 3.13 / 3.24 (K 1..6);
misses per output token 51.3 (AR) -> 55.3 / 59.5 / 63.1 / 66.9 / 70.5 / 75.0
(verification touches more distinct experts: rejected rows + union of rows;
LRU hit .840 -> .788). The per-step fixed cost (~24 ms at bs=1) is shared by
the extra tokens -> rough model ~31-33 ms/token for K 1-4 vs 40.9 (A1-fast):
**gate passes**. Full fit (`sim.log`; AR rows at 30% vs A1-fast final30
TPOT): step_ms = 24.3 + 10.0 us x refs + 0.26 ms x misses + 1.95 ms x K
(free fit: 24.7, 8.5 us, 0.264 ms). Predicted TPOT ms, K 0..6:
bs=1 40.9 32.6 30.5 30.9 31.3 32.6 34.2; bs=2 68.6 61.8 61.5 64.0 66.3
70.1 76.2; bs=4 134.8 130.9 141.1 139.3 204 266 298. **bs=4 working-set
cliff:** distinct experts per step 1,184 (AR) -> 1,808 / 2,345 / 2,675 /
3,072 / 3,312 / 3,558 for K 1..6 = the whole 3,072-slot pool from K=4 ->
LRU thrashes (decode hit .680 -> .615 .546 .554 .316 .112 .036). Best K by
the model: 2 (bs=1, bs=2), 1 (bs=4, ~-3%).

**7A-1 engine (knobs = today's behaviour for existing arms).**
- runner `_spec_verify` (spec config without DO): a request is decode once
  its prompt is done, whatever its token count (was `n == 1`), and
  `ExpertCacheOffloader.set_step_has_prefill` hands the split to the cache;
  `_batch_bucket` uses it when set (was `max_query_len > 1` -> every verify
  step would have evicted with the prefill policy, MRU). CPU test
  `test_batch_bucket_uses_runner_split_for_verified_drafts`.
- `run_cell.py`: arm `V1-lru` (MTP verify, `--k-draft K`, drafter graphs
  knob as A3g); verify arms don't set VLLM_MTP_DRAFT_ONLY; target graph
  capture sizes 1..B plus n(1+K); `VLLM_EC_MOE_GRAPHS_MAX_TOKENS=B(1+K)`;
  `--save-text`; `HOPT_TEST_BASELINES` also admits `V1-` arms.
  `run_sweep.py` passes boolean plan values as bare flags.
  `p7_summary.py` (TPOT, hit, tokens per request-step, misses per output
  token, text vs AR + median common-prefix fraction).
- Bring-up (`phase7/a2/bringup_k2_b1`, 2 validation requests x 256 tokens):
  0 errors, 163 verify steps all bucketed decode, mean acceptance length
  2.3-2.75 (vLLM log), 2.36 tokens/request-step, hit .780, 64.5 misses per
  output token (sim: 2.33 / .797 / 59.5); TPOT 31.7 / 35.4 vs 41.1 / 42.0
  AR on the same requests (sim CPU job running alongside). Texts differ from
  AR (0/2): verification runs 1+K rows per forward, so near-tie argmaxes
  can flip -> measured as first-divergence prefix in 7A-2/3.
- **7A-2 gates PASS (`phase7/a2`, bs=1, 30%, 8 validation requests):**
  `v1_k2_b1` 31.20 ms vs `ar_b1` 41.48 ms, paired **-10.28 [-11.55, -8.83]
  (-24.8%)**; 2.43 tokens/request-step; decode hit .7958 vs .8409; 56.7 vs
  50.9 misses per output token; 0 errors; all verify steps bucketed decode.
  Text 2/8 equal, median common prefix 21% of the AR text; divergences are
  fluent near-tie alternatives ("I have added a few synthetic data points"
  vs "I have included a synthetic dataset"), not corruption -> batched
  1+K-row verification numerics, as expected.
- Queued: 7A-2 gates (`a2/run_gates.sh`: ar_b1 + v1_k2_b1, 8 validation
  requests, texts kept) -> 7A-3 sweep (`a3/plan.json`: A1-fast + V1 K 1..6 x
  bs 1/2/4, 21 cells, 1 block randomised; `a3/summary.txt`).
- **7A-3 K sweep, prefill MRU (`phase7/a3`, validation, 30%, 1 block):
  18/21 cells** -- the session ended overnight and killed the background
  jobs (ar-b4, v1-k3-b1, v1-k2-b2 not run; user 2026-09-28: not resumed,
  prefill switched to LRU). TPOT ms / decode hit / tokens per request-step
  (`p7_summary.py`), 0 errors everywhere:
  bs=1 AR 41.09 / .841; K1 33.73 / .811 / 1.83; **K2 31.20** / .796 / 2.43;
  K4 31.65 / .777 / 3.22; K5 33.60; K6 35.44.
  bs=2 AR 66.13 / .783; **K1 58.54** / .737 / 1.82; K3 59.79 / .712 / 2.72;
  K4 63.78; K5 67.30; K6 72.50.
  bs=4 (no AR cell; final30 A1-lru 134.78): **K1 117.75** / .643 / 1.83;
  K2 124.50 / .580; K3 120.88 / .602; K5 236.67 / .183; K6 258.56 / .139
  (K4 finished, 628 s wall vs 387-424 for K1-3). The sim (7A-0) tracks bs=1
  within ~1 ms, bs=2 within ~3 ms, bs=4 over-predicts 10-15%; the bs=4
  working-set cliff is real (K >= 5: 2x slower than AR). Text vs AR 1-3 of
  8/16 equal (near-tie flips, as 7A-2).
- **Lesson:** background jobs started through the agent's shell die with
  the session; long runs now start with `setsid nohup ... &`.
- **7A-3p (prefill LRU, user 2026-09-28) running** (`phase7/a3p`, same plan
  and seed, bs=4 K5/K6 left out: decode thrash, not a prefill effect).

**7B-0 offline (2026-09-28, `p7b_sim.py`, `phase7/b0/sim_b*_k*.json[l]`;
600 Stage 9 verify requests, 30%, closed-loop batching as 7A-0).** Rolling
forecast blocks per decode iteration, simulator `horizon_opt`; `--recall r`
swaps each forecast (step, expert) for a random expert of that layer with
probability 1-r (keeps the top-k set size). V1 = forecast of the step's own
rows (bonus + K drafts); V2 = V1 + the drafter's recorded continuation to
depth 6 mapped to the next step; h2 = V1 + the true next step (bound).
Misses saved per decode step vs LRU (V1, recall .7; x 0.26 ms):
| bs | LRU miss/step K1..K4 | V1 saved K1 / K2 / K3 / K4 |
|---|---|---|
| 1 | 95 / 138 / 166 / 200 | 1.8 / 3.8 / 5.5 / 7.6 (0.5-2.0 ms) |
| 2 | 271 / 392 / 475 / 570 | 10.5 / 21.5 / 32.6 / 44 (2.7-11.5 ms) |
| 4 | 697 / 1064 / 1193 / 2102 | 49 / 137 / 114 / 618 (13-160 ms) |
bs=4 decode hit, LRU -> V1 (.7): K1 .615 -> .642, K2 .546 -> .605, K3
.554 -> .597, K4 .316 -> .517, K5 .112 -> .455, K6 .036 -> .425: the
forecast of the step's own rows removes most of the working-set cliff
(within-step Belady). V2 at recall .7 adds little over V1 (bs=1 K2 -6.9 vs
-3.8) and needs the drafter 6 deep (+~2 ms per extra draft on the critical
path) -> not built. **Gate (gain > forecast cost ~1-2 ms/step): PASS at bs
2 and 4; ~break-even at bs=1.** Horizon-OPT gains grow with K, so its best
K may be larger than LRU's.
Predictor (`p7b_trunc_recall.py`, `b0/trunc_recall.json`; 4,000 Stage 9
test rows, CPU): the verify-trained H8 baseline (no history) with drafter
hidden/ids past K ZEROED (a K-step drafter) keeps per-layer union recall of
the K+1 executed rows at top-8 .670 / .690 / .699 / .705 / .712 (K 1/2/3/4/6)
vs .72-.73 with all 8 drafts; top-12 .78-.82, top-16 .84-.88. -> V1 needs no
deeper drafting; recall .7 in the sim matches top-8.

**7B-1 engine (V1, arm `V3`; CPU tests pass).**
- `ForecastManager.verify`: at install every depth bit ORs into bit 0 (the
  next step: bonus + K drafts run in one forward); violation = a live
  contributor not scheduled at all (any token count is fine).
- `ForecastRuntime.stage_max_tokens` (verify: B(1+K)) keeps verify steps on
  the S1 staged path; `set_ctx_rows(token_indices_to_sample)` (runner, after
  `prepare_inputs_padded`) replaces each request's capture row by its LAST
  ACCEPTED token before the staged flush (ring_len 1; the H8 ctx input);
  draft ids fill columns 0..K-1, later columns stay 0; drafter hidden rows
  past K are never written (zeros).
- Runner `_fc_setup`: forecast allowed in verify mode with K <= H_model, a
  no-history predictor, H_use = K+1 and CAPTURE_STAGED; wait_l0 on.
- `run_cell.py` arm `V3` (horizon_opt, verify, forecast, drafter graphs,
  staged capture; predictor = H8 verify baseline `PREDICTOR_VERIFY`,
  H_use = K+1 automatically).
- Tests: `test_manager_verify_maps_all_depths_to_next_step`,
  `test_runtime_verify_ctx_is_last_accepted_row`; forecast suite 28 passed,
  expert-cache + replay 195 passed.
- **7B-2 bring-up (V3 K2 bs=1, 2 requests x 256).** 1st try: engine
  IndexError in `_fc_begin_step` -- a verify step's last positions are
  draft rows whose ids are not output tokens yet (`bringup_k2_b1_fail1`).
  Fix: the tail stops at the last known token (ctx row is replaced after
  sampling anyway). 2nd try PASS: 0 errors, 163/163 decode steps published
  and installed, install lag median 0 (layer 0), 0 violations; TPOT 31.6 /
  35.0 ms vs V1-lru 31.7 / 35.4 on the same requests (bs=1 ~break-even, as
  7B-0); texts identical to the V1-lru bring-up (2/2).
- **a3p CPU contention:** the 7B-0 CPU jobs (13:14-13:44) overlapped a3p
  ar-b1 (55.85 ms vs 41 expected), v1-k4-b1 (36.08 vs 31.65 MRU) and 1 min
  of v1-k4-b2 -> renamed `*_cpucontended`, rerun (`b2/run2.sh`) before the
  7B-2 sweep. Never run CPU-heavy work beside timed cells.
- **7B-2 sweep, 1st pass (17:47-18:53):** bs=1 V3 cells OK; all 8 bs2/bs4
  V3 cells died at the first mixed step: a prefill chunk + verify rows
  exceed `stage_max_tokens`, so the step is captured per layer during the
  forward and `set_ctx_rows` raised (cells renamed `*_fail1`). Fix:
  `ReqStep.tail_offset` (verify: K draft rows after the tail) makes the
  begin-step capture row the BONUS row; `set_ctx_rows` on an unstaged step
  keeps it (stat `ctx_rows_unstaged`) instead of raising. CPU test extended
  (mixed step over the stage limit); 223 CPU tests pass. bs=1 cells unaffected
  (bs=1 has no mixed steps; staged rows are overwritten either way).
  Bring-up 3 (V3 K2 bs=4, 8 x 256): 0 errors, 223/223 decode+mixed steps
  published/installed, 5 unstaged ctx, lag median 0 -> bs2/bs4 cells rerun.
- **a3p reruns (clean):** ar-b1 40.85 (was 55.85 contended), v1-k4-b1 31.32
  (36.08), v1-k4-b2 63.86. Drift check (b2 `v1r-*`, ~1 h later): K2 bs1
  30.86 vs 30.84, K2 bs4 125.49 vs 125.54, hits equal to 4 digits, text
  16/16 -> cross-sweep comparison is sound.
- **7A-3p final (prefill LRU), TPOT ms / hit:** bs=1 AR 40.85; K1 33.25; **K2
  30.84** (-24.5%); K3 31.03; K4 31.32; K5 33.28; K6 35.11. bs=2 AR 65.74;
  K1 58.34; **K2 57.94** (-11.9%); K3 59.75; K4 63.86; K5 67.40; K6 72.69.
  bs=4 AR 126.35 / .708; **K1 118.02** (-6.6%); K2 125.54; K3 122.33; K4
  184.20 / .369 (cliff). MRU vs LRU prefill: same cells agree within ~0.5
  ms and ~0.001 hit (prefill policy barely matters here).
- **7B-2 bs=1 (V3 vs V1-lru, same K, prefill LRU):** K2 30.95 vs 30.84; K3
  30.96 vs 31.03; K4 31.09 vs 31.32; decode hit +0.4..+0.6 pt; text 8/8
  identical -> bs=1 break-even, as 7B-0 predicted.
- **7B-2 validation, V3 - V1-lru (same K, paired per request, 95% CI):**
  bs=1 K2 +0.11 [-0.02, +0.22]; K3 -0.07 [-0.23, +0.06]; K4 -0.23 [-0.46,
  -0.04]. bs=2 K1 +1.18 [-0.46, +3.07]; K2 -1.31 [-2.82, +0.37]; **K3 -1.79
  [-2.02, -1.49] (same schedule, text 16/16)**; K4 -3.75 [-5.31, -2.36]. bs=4
  K1 -1.53 [-3.34, +0.71]; **K2 -11.30 [-14.03, -8.00] (-9.0%)**; K3 -7.41
  [-10.82, -4.32]; **K4 -54.1 [-63.1, -43.6] (same schedule, text 16/16;
  hit .369 -> .581: the cliff is gone, as 7B-0 predicted)**. Decode hit
  gain +0.4..+0.6 pt (bs1), 0..+2.3 pt (bs2), +1.1..+21 pt (bs4). All
  forecasts installed at layer 0 (lag median 0, no waits); 13-15 mixed
  steps per bs>1 cell used the bonus-row ctx. bs>1 pairs other than b2k3 /
  b4k4 differ slightly in schedule (decode refs within 3.5%; texts differ
  from different batch numerics), so their TPOT deltas are indicative.
  TPOT ms: V3 bs1 K2 30.95 / K3 30.96 / K4 31.09; bs2 K1 59.52 / **K2
  56.64** / K3 57.96 / K4 60.11; bs4 K1 116.49 / **K2 114.24** / K3 114.93
  / K4 130.07.
- **vs AR (A1-fast, same prefill LRU, paired):** bs=1 V1 K2 -10.01 [-11.26,
  -8.59] (-24.5%), V3 K2 -9.90 (-24.2%); bs=2 V1 K2 -7.79 [-9.96, -5.80]
  (-11.9%), V3 K2 -9.10 [-11.21, -7.01] (-13.8%); bs=4 V1 K1 -8.33 [-12.11,
  -4.72] (-6.6%), V3 K2 -12.11 [-15.82, -8.79] (-9.6%). For reference the
  draft-only horizon-OPT lock A3s3 (validation, same schedule) was ~48.8 ms
  at bs=1 (+19% vs AR) and 113.0 vs 126.2 at bs=4 (-10.5%): verified drafts
  keep the bs=4 gain and turn bs=1/2 from losses into -24% / -14%.
- 7A-4 + 7B-3 final 30% test grid (`phase7/final30v`) started 20:33 and
  stopped during its first cell at the user's request ("skip 7A-4 / 7B-3").: bring-up V3 K2 bs=1 (2
  requests x 256 tokens; gate: 0 errors, installed >= 90% of decode steps),
  then 13 cells: V3 bs1 K2-4, bs2 K1-4, bs4 K1-4 + fresh V1-lru K2 bs1/bs4
  drift checks; compared with the a3p V1-lru cells (`b2/summary.txt`).

**Committed 2026-09-27 (user: "commit changes"):** vllm-MoE `b5359ebab` on
`horizon-opt-mtp` (Phase 6, 5d, 5e code + harness, 33 files; CPU tests 210
passed / 10 skipped). This agents folder is not under git.

**FINAL 30% TEST GRID (2026-09-27 17:24-20:57, `phase5e/final30/`; A3s3 vs
same-session A1-lru, test[0:24], bs 1/2/4, 2 blocks, 12/12 cells, 0 errors;
`summary.txt`).** Mean of 2 blocks (TPOT ms / decode hit):
| bs | A1-lru | A3s3 | paired A3s3 - LRU, identical schedule | old A3g (P4) |
|---|---|---|---|---|
| 1 | 40.92 / .8409 | 48.49 / .8503 | +7.52..+7.64 (+18.4..18.7%), 24/24 text | 54.94 |
| 2 | 68.58 / .7648 | 69.98 / .7923 | +1.44 / +1.53 [0.97, 2.09] (+2.1..2.2%) | 78.39 |
| 4 | 134.78 / .6829 | 118.47 / .7532 | -15.87 [-17.12, -14.46] (-11.8%); other schedule -16.7 | 129.24 |
Schedules: bs=1 deterministic; bs=2 LRU b1 = A3s3 b0/b1 (6,404,555 refs),
LRU b0 differs; bs=4 LRU b0/b1 = A3s3 b0 (6,056,486), A3s3 b1 differs.
LRU matches Phase 4 (40.74 / 68.29 / 134.02). TTFT unchanged (797/888/1085
vs 793/874/1072 ms). bs=4 throughput 28.8 -> 32.3 tok/s. Phase 5e vs old A3g:
-6.5 / -8.4 / -10.8 ms. Verdict at 30%: horizon-OPT loses at bs=1 (+18%),
~ties/loses slightly at bs=2 (+2%), wins at bs=4 (-12%).

**BEST-A3 LOCK (2026-09-27, validation-decided, 30%): arm `A3s3`** =
A3g + S1 + S3 + S3-loop on `--phase6 fast` (run_cell ARMS). Validation
evidence: S1 exact; S3-loop drafts bit-exact vs eager; bs=1 ~48.8 ms vs
A3g 55.3 (A1-fast 41.3); 30%/bs=4 113.0 ms / hit .768 vs A1-lru 126.2 / .708
(same schedule). S3 is not exact (installs mid-iteration), hence its own arm.
Final 30% test grid -> `phase5e/final30/`.

**S4 check (user 2026-09-27: "check S4 as well") -> NO-GO.** A realistic
stage A (A0-A3s) carries at most the information of the full forecast, so
its ceiling is the full forecast installed at layer 0 (X1 delay 0) minus the
hit rate at S3-loop's measured install lags. X1 replay extended to delays
4-8 (`phase5e/x1/s4/t_b{1,4}.json`, S1 T traces), weighted by the live
S3-loop lag histograms (`loop_b1_1`: mostly 5-7; `loopref_b4`: mostly 4-7):
- bs=1: empty .8301, delay 0 .8430, S3-loop-weighted .8425 -> ceiling
  0.048 pp (3.7% of the 1.29 pp horizon-OPT gain) ~0.15 misses/step
  ~0.04 ms/step.
- bs=4: empty .6957, delay 0 .7613, weighted .7598 -> ceiling 0.148 pp
  (2.3% of 6.56 pp) ~1.5 misses/step (1,019 refs/step) ~0.39 ms/step.
Cost of stage A: a second predictor pass + install + q-table recompute per
step (~0.2-0.4 ms host on the critical path from the profiles, plus side
GPU); the best candidate (A1, shifted drafts) applies on <= 87% of steps
(draft_1 acceptance, X2) and is no better than the full forecast. Net <= 0
at bs=1, <= break-even at bs=4 for a PERFECT stage A. S3-loop's earlier
installs (lag ~6 vs X1's assumed ~15 at bs=1) shrank S4's window.
Not built; X2's per-candidate replay not needed.

**Stream priority (user 2026-09-27), `VLLM_MTP_STREAM_PRIORITY=1`; `phase5e/s3f/`.**
- Microbench (`bench_overlap.py --priority`, GPU 0): no gain (target +0.60
  vs +0.62 ms at bs=1; drafter +0.61 vs +0.29) -> overlap is bandwidth-bound.
- Implementation: 1st try created the high-priority stream in
  `vllm.utils.torch_utils.current_stream()`, but that lazy per-process stream
  is never created in this engine: the first `with torch.cuda.stream(...)`
  exit pins the legacy default stream as current (the target has always run
  on the legacy stream; `prio_b1_1_inactive`, aborted). Fix: `Worker.init_device`
  sets the greatest-priority raw stream (-3 on A40) right after
  `set_device_index`; the runner logs main/drafter stream priorities once.
- bs=1 same-session (vs `loopref_b1` 48.81 ms): `prio_b1_1` 48.68 (paired
  -0.13 [-0.17, -0.09]), `prio_b1_2` 48.69 (-0.12 [-0.16, -0.08]); text 8/8
  x2; install lag mode 6 -> 7. Profile `prio_b1_P`: step 57.16 vs 57.40 ms,
  `ec: route` 8.71 vs 8.75 ms -> priority does not remove the contention.
- bs=4: `loopref_b4` 112.97 ms, hit .7677 -> `prio_b4` 103.06 ms, hit
  **.8125** (paired -9.9 [-14.7, -5.4]; text 15/16 equal). Every earlier
  30%/bs=4 validation cell has hit .768-.771 -> UNVERIFIED (see race).
- LRU control (A1-lru fast, bs=4, same schedule as `loopref_b4`): `lru_b4`
  126.20 -> `lru_prio_b4` 126.14 ms, paired -0.06 [-0.10, -0.02]; hits,
  misses and text identical -> moving the target off the legacy stream is
  free and changes nothing by itself.
- **Verdict: stream priority is exact but ineffective** (bs=1 -0.12 ms,
  bs=4 within drift, profile route waits unchanged): the drafter/target
  overlap is bandwidth-bound, which scheduling priority cannot change. Not
  added to the lock; knob stays default off.
- Side result (same schedule, ~1 h apart): at 30%/bs=4 validation, A3g with
  S1+S3+S3-loop 112.97 ms / hit .768 vs A1-lru fast 126.20 ms / hit .708
  (~-13 ms, -10%).
- **bs=4 jump was a one-off** (`run_b4.sh`): `prio_b4_2` (same schedule as
  `loopref_b4`: batch hist 471/248/260/2820, refs 3,872,705 identical, text
  16/16) hit .7678 vs .7677 (hits +229 = +0.008%), paired TPOT **+0.97 ms**
  [0.93, 1.03] (55 min apart; `loopref_b4` -> `loopref_b4_2` drifted +1.09
  [-1.33, 3.40]). `loopref_b4_2` drew the other schedule (199/620/42/2747,
  12,606 tokens) -> `prio_b4_2` vs it -0.11 [-2.41, 2.29]. In `prio_b4` the
  one diverged request (2,048-token length cap in both) ran at 97.8 vs
  117.7 ms and every co-scheduled request sped up; refs +29k -> its text,
  not priority, raised the hit rate to .8125. bs=4 per-iteration race-trace
  comparison needs equal schedules (not the case for `loopref_b4_2`).
- **RESOLVED 2026-09-27: EXACT, no race** (the "race" below was a
  measurement artifact). `VLLM_MTP_RACE_TRACE` ref vs prio (`race_*_b1`):
  all 10 per-iteration sums (drafter inputs/outputs on its stream, forecast
  bits, drafter hidden/ids and target captures as the forecast read them)
  equal on all 9,728 recorded iterations; **end-of-run checksum totals
  (warm-up snapshot + cell diff) bit-identical** across `loop_b1_1`,
  `race_ref_b1`, `race_prio_b1` (n = 10,013). Cause of the differing cell
  checksums: `quiet_snapshot` reads `basic_stats.json`, which the engine
  rewrites only after a step, while `_chk_host` is filled by an async copy
  on the side stream; with priority the side stream finishes after the last
  rewrite, so the warm-up snapshot held n = 3,513 vs the host's 3,514
  (`counters_at_warmup`). Compare totals, not diffs, for checksums.
- (superseded) **NOT exact: a stream race.** `prio_b1_1` forecast checksums differ from
  `loop_b1_1` (bits, drafter hidden, draft ids; n equal). The dump
  (`dump_prio_b1`, synchronizes every step) is bit-identical to S1 over 1,500
  iterations (captures, drafter hidden, drafts) -> numerics unchanged; the
  difference only appears with overlap = a race that the default ordering
  (drafter always ahead of the next step) had hidden. Every buffer the
  drafter/forecast reads was audited as ordered; hunting it with
  `VLLM_MTP_RACE_TRACE` (per-iteration sums of drafter inputs/outputs on its
  stream and of what the forecast reads, no syncs; `run_race.sh`,
  `cmp_race.py`). Priority is not adoptable until the race is found; the
  bs=4 hit-rate jump may be the race (a forecast reading later data).

**S2 (user 2026-09-27: "complete both Drafter stream priority and S2") --
measured, recorded as negligible under the plan's rule (> ~0.5 ms or skip).**
- S2a (draft-independent predictor stages beside the drafter): under S3 the
  predictor is off the critical path, so S2a can only move the install
  earlier. Draft-independent stages (5d `bench_forecast`, b=1): ctx 0.062 +
  history encoder 0.109 + history reduction 0.027 + prior ~0.04 = ~0.24 ms
  GPU -> install ~0.25 layer-step earlier at bs=1 (~0.1 at bs=4); X1 puts a
  layer of delay at ~0.5% of the eviction gain -> ~0.1% of the gain, no TPOT
  effect (and a split predictor adds a graph launch on the host). Not built.
- Scoring half: host cost of horizon-OPT vs LRU on the engine cache (CPU,
  `bench_policy_overhead.py`, 3072 slots, top-8, ~0.8 hit): LRU 3.37 ->
  horizon-OPT 4.04 ms/iteration (+0.67; install 0.10). Per method
  (scratch `pol_break.py`): bump 0.39 -> 0.66 (on_step 0.23 incl. the
  layer-0 `_recompute` 0.09), score 0.15 -> 0.28, rest of load +0.17. Live
  profile agrees: `ec: victims` equal to A2g (1.78 vs 1.76 ms), `ec: control`
  +0.52 ms profiled. `_recompute` = 77 us, of which the two float64 table
  gathers over all 10,240 keys ~45 us (a sparse form over the ~20% set keys
  would save ~50 us/step). Realistic exact trims ~0.05-0.1 ms/step (ceiling
  0.33 ms if horizon-OPT's policy work were free), below the paired-TPOT
  resolution -> not built.
- Remaining horizon-OPT host cost is the forecast plumbing (`fc: *` ~0.95 ms
  profiled: begin_step meta + H2D, end_step H2D/events/2 graph replays/D2H,
  install), not scoring; a single graph for hist+forecast+D2H and one merged
  H2D could save ~0.2 ms (outside S2 as specified; not started).

**Horizon-OPT baselines (A3g locked as-is, `--phase6 fast`, test[0:24], 1
block; `phase4/a3/`, `phase4/a3.summary`, paired vs each LRU block in
`phase4/a3/cmp_lru-*.json`).** All cells: 0 errors, forecast drop 0, install
lag 0, depth-0 usable 1.0, stalls 0, violations 0.

| config | LRU (3 blk) | LFU (3 blk) | A3 (1) | A3 - LRU paired (range over LRU blocks) | dec hit LRU -> A3 | layer-0 wait ms/step |
|---|---|---|---|---|---|---|
| c3072-b1 | 40.74 | 58.22 | 54.94 | +14.14..+14.23 (+35%) | 0.8409 -> 0.8508 | 9.64 |
| c3072-b2 | 68.29 | 95.56 | 78.39 | +10.05..+10.20 (+15%) | 0.7651 -> 0.7933 | 10.78 |
| c3072-b4 | 134.02 | 165.77 | **129.24** | **-3.99..-5.21 (-3.0..-3.9%)**, CI excl. 0 | 0.6842 -> 0.7533 | 12.70 |
| c5120-b1 | 34.30 | 44.78 | 49.39 | +14.94..+15.19 (+44%) | 0.9428 -> 0.9441 | 9.55 |
| c5120-b2 | 47.43 | 66.14 | 61.61 | +14.18..+14.19 (+30%) | 0.9049 -> 0.9115 | 10.25 |
| c5120-b4 | 83.09 | 106.48 | 93.10 | +9.68..+10.18 (+12%) | 0.8593 -> 0.8787 | 11.89 |

TTFT: A3 within +-35 ms of LRU everywhere (prefill is MRU in both). A3 beats
LFU in every config and LRU only at 30% / bs=4: there it removes 22% of
decode misses (1,920,354 -> 1,494,360 vs the LRU blocks with identical text
24/24) and the eviction gain exceeds the drafter+forecast cost. The gain
grows with batch size (decode-hit gain at 30%: +1.0 / +2.8 / +6.9 pp at bs
1/2/4; the drafter's head GEMVs are shared by the batch) and shrinks with
capacity (+0.1 / +0.7 / +1.9 pp at 50%). The fixed cost (layer-0 wait
9.6-12.7 ms/step) dominates at bs=1 and at 50%. Text identity vs LRU is 24/24
where the live batch schedule matched (bs=1 always; bs>1 in some blocks).
**Gate M: FAIL by 171 MiB** at c5120-b4: nvidia-smi peak 45,227 MiB vs the
45,056 MiB limit (c5120-b1 44,879, c5120-b2 44,973; all 30% cells <= 39,793).
A1-fast at the same config peaked at 43,301 MiB; the drafter graphs +
forecast runtime add ~1.9 GiB. KV use at c5120-b4 peaked at 41% of 60,733
tokens (4 x 8,192 = 32,768 max), so `--kv-cache-memory 4 GiB` would restore
the margin without any preemption risk (not applied; A1 used 5 GiB).

**Expected budget (written before E2; superseded by the ladder above).** A1-fast 41 ms; decode
miss cost ~0.26 ms (one 6.3 MB expert at ~24 GB/s); r13 A3 +1.1 pp decode hit
~= 3.5 fewer misses/token ~= 0.9 ms. Drafter GPU (5d O0) 13.7 ms/step (six
~1 GB head GEMVs 10.96 ms + MTP forward 2.9 ms) + forecast side stream ~1 ms,
serial before the next layer-0 install; its host work is hidden inside that
wait. Exact levers left are small (drafts-independent predictor parts beside
the drafter, ~0.2 ms); the rest needs O8/O9/O10 or prefetch (5b).

## Phase 6 execution (2026-09-25, "execute plan phase 6"; in progress)

Output root `/export3/obasit/ClusterMoE/horizon_opt_mtp/phase6/` (`b0/`, `6b/`,
`chain_after_b0.sh`). All code uncommitted on `horizon-opt-mtp`; 5d work kept.

**Tooling added.** `ec: *` NVTX ranges in `iter_expert_waves`/`load` and
`moe: select`/`moe: fused` in `moe_runner.py` (only under
`VLLM_NVTX_SCOPES_FOR_PROFILING=1`). `run_cell.py`: `--nsys-graph-trace`,
`--pyspy-rate` (py-spy as the server's parent, raw stacks), per-thread
schedstat deltas over the measured window (`sched`), `code` identity (rev +
sha1 of the `vllm/` patch), and inherited feature env vars (`VLLM_MTP_*`,
`VLLM_EXPERT_CACHE_*`, `VLLM_HB_*`, `VLLM_RGP_*`, `VLLM_EC_*`, NVTX switch)
stripped. `profile_timeline.py` (interval unions sm/h2d/both/idle, per-range
CPU + blocking-API wait, per-layer all-hit vs miss, median-layer critical
path); `profile_pyspy.py` (EngineCore `execute_model` samples by bucket).
`perf_event_paranoid=3` rules out nsys CPU sampling/ctxsw.

**A1-base L (`b0/A1base_L_b1`, bs=1, 30%, 8 validation requests):** TPOT
113.28 ms, decode hit 0.8409; vs the 5d A1 cell: text 8/8, decode hits equal,
paired +0.09 ms CI [-0.09, +0.26] -> run-to-run noise ~0.1 ms. EngineCore
main thread on CPU 736.9 of 737.5 s, run-queue wait 0.04 s: never
descheduled (spin waits count as on-CPU) -> B7 placement has nothing to fix.

**B0 nsys (`b0/A1base_P_b1`, graph-level trace, 300 iters): the app deadlocked
at `cudaProfilerStop`** (EngineCore + `[NSys Comms]` thread in futex, 0% CPU);
killed by hand. The written report lost most CUPTI records (~640 launches/step
vs ~2,500 expected; no kernels in layer windows): GPU interval numbers are
INVALID. Host NVTX ranges are complete (93 steps x 40 layers), step 143 ms
profiled vs 113 unprofiled. Host attribution per step (profiled ms):
non-MoE model dispatch (attention/GDN/norms/projections, unranged) ~78
(~1.85 ms/layer); `moe: fused` host launch 20.7 (~520 us/layer); `ec:
publish` 17.3 (3.5 of it `cudaStreamSynchronize`; 166 us all-hit, 301 us
miss layer); `ec: load` 7.7 (victims 1.9, copy submit 3.6); `ec: route` 5.7;
entry+post+control 7.6; `moe: select` 2.8. -> B1-B3 target ~30 ms profiled;
the largest block is eager non-MoE dispatch (B5). Retry with the 5d settings
(node trace, 150 iters, watchdog) queued in `chain_after_b0.sh`.

**6b/6c matched sweep (`phase6/6b/`, bs=1, 30%, 8 validation requests, one
fresh server per cell, serial GPU 1; `summarize.sh` -> `cmp_base2_*.json`).**
Every cell vs the fresh `base2` (knobs off):

| cell | TPOT ms | paired dTPOT ms [95% CI] | text | decode hits/misses |
|---|---|---|---|---|
| base2 | 112.18 | - | - | - |
| B1 lean | 106.70 | -5.48 [-5.67, -5.28] | 8/8 | equal |
| B2 pinned routing | 112.09 | -0.09 [-0.18, +0.01] | 8/8 | equal |
| B3 static map | 98.68 | -13.50 [-14.72, -12.23] | 8/8 | equal |
| B1+B2+B3 | 91.22 | -20.96 [-22.28, -19.60] | 8/8 | equal |
| B5 piecewise graphs | 81.35 | -30.83 [-30.97, -30.71] | 8/8 | equal |
| B1+B2+B3+B5 | 61.91 | -50.27 [-51.43, -49.08] (-44.8%) | 8/8 | equal |
| B5+B5b | 54.97 | -57.21 [-57.40, -56.99] (-51.0%) | 8/8 | equal |
| **B1+B2+B3+B5+B5b (full)** | **40.91** | **-71.27 [-71.50, -70.99] (-63.5%)** | 8/8 | equal |

B5b on top of B5: -26.38 ms [-26.51, -26.24]. Full stack: 24.4 tok/s end to
end, EngineCore main thread still on CPU 100% of wall (spin waits). 40.9 ms is
near B0's rough bound for the waves=1 dependency chain (compute + serialized
expert transfer ~36 ms profiled): the next lever is overlap (B6).

TTFT 860 -> 810 ms with B3 (B5 alone leaves it unchanged). B2 alone is noise
(the router readback waits for the GPU anyway while `publish` drains it) but
adds ~1.9 ms once B3 removes the publish sync (B123 > B1+B2+B3 summed). Noise:
base2 vs A1-base (same path, different process) = -1.10 ms [-1.29, -0.88], so
the between-process floor is ~1 ms; single-pair effects below ~2 ms are not
claimable (6e uses >= 3 randomized blocks).

**Full stack at bs=2/4 and memory (`phase6/6e/`, 30%, 8 validation requests).**
- bs=2: text 8/8, decode hits/misses equal (1,641,381 / 454,803), identical
  step mix (817 x b1, 2,941 x b2, 1 prefill, 7 mixed); TPOT 138.76 -> 66.42
  ms, paired -72.34 [-72.52, -72.14] (-52.1%); TTFT 1,071 -> 957 ms.
- bs=4: TPOT 186.11 -> 118.70 ms (-36.2%), 15.9 -> 29.5 tok/s, but text only
  1/8 equal and a different step mix (613 vs 343 single-request steps): the
  faster engine changes closed-loop arrival timing, hence batch composition,
  and batched kernels are not batch-invariant. **Deterministic-batching parity
  PASS** (`offline_parity.py`, all 8 prompts submitted before step 0,
  `max_num_seqs`=4, 512 tokens): 8/8 requests token-identical (3,029 tokens),
  identical decode batch histogram {1: 278, 2: 103, 3: 24, 4: 613}, step
  kinds, misses and evictions. The fast run has exactly 12 extra passes (480
  ticks) from startup CUDA-graph capture, all hits (+3,840 hits, 0 misses);
  offline counters include startup (no warm-up snapshot). Capture at bs=4:
  0.21 GiB. -> the live bs=4 differences are scheduling, not execution.
- Gate M (full stack, 50% = 5,120 slots, bs=4, KV 5 GiB, `--mem-poll`): peak
  43,301 MiB <= 45,056: PASS (1.7 GiB headroom); TPOT 75.1 ms, 0 errors.

**Full-stack py-spy (`6e/fast_pyspy_b1`, bs=1).** Route readback 25.5% (22.5%
self in the event `synchronize` = host ahead, waiting for the GPU); MoE runner
glue 15.3% (static-input copies, fused_topk, op dispatch); GDN core (eager
splitting op) 14.0%; other cache control 10.3%; model dispatch 9.8%; copy
submission 6.6%; full attention 4.6%; norms/fused-MoE Python ~0 (in graphs).
Cache control outside the wait is spread thin (publish ~2.3, victims ~2,
route issue 2.2): a native B4 rewrite would buy ~2-3 ms at most.

**B6 copy submission (`VLLM_EC_FOREACH_COPY`, default off, exact).** Cached
per-slot destination and per-key pinned-source views, one
`torch._foreach_copy_` per load (same pairs/order/stream/bytes). Microbench,
2-expert load: host 70.9 -> 41.5 us -> ~0.8-0.9 ms/token expected, below the
~1 ms between-process floor; to be measured in repeated pairs before
adoption. Equivalence test extended (asserts B6 active on CUDA): expert-cache
tests 178/178 on CUDA, 168 + 10 skipped on CPU; full CPU suite 203 + 10
skipped.

**B6 decision (2026-09-26 02:45, `phase6/6e/b6_decision.json`): REJECTED.**
ABBA at bs=1 (A = A1-fast, B = A1-fast + B6), all pairs 8/8 text and decode
hits/misses equal. Paired TPOT (B - A): A1/B1 +0.23 ms (CI 0.16..0.33),
A2/B2 -0.03 ms (CI -0.13..0.13); A-vs-A drift +0.37 ms. The host saving does
not reach TPOT (the copy submission is off the critical path once the route
sync dominates). A1-fast lock = B1 B2 B3 B5 B5b (`phase6_fast.json`); B6 stays
implemented, default off.

**B0 GPU intervals (`b0/A1base_P2_b1`, node trace, 150 iters, watchdog).**
Deadlocked again at the same point: both captures stop CUPTI records after
~25 steps and hang ~93 steps in, independent of max_iterations (300 vs 150)
and graph-trace mode. `profile_timeline.py` now keeps only the leading steps
with complete kernel records (23 steps, 2,563 kernels/step). Per step
(profiled wall 150.6 ms): SM active 17.4 ms, H2D active 18.9 ms (454 MB at
24.1 GB/s), SM and H2D overlapping 0.0, **GPU fully idle 114.1 ms (76%)**;
160 `cudaStreamSynchronize` = 13.9 ms blocked (13.5 in `ec: publish`);
~2,530 launches. All-hit layer: GPU kernels of 1-4 us spaced ~20 us apart
after the MoE (dispatch-paced). Rough bound for the current dependency
structure (waves=1): compute + transfer ~36 ms/step vs 113 ms unprofiled.

**B0 py-spy (`b0/A1base_pyspy_b1`, 250 Hz, 2 requests, 101,919
`execute_model` samples; `pyspy_buckets.json`).** ec: publish 19.4% (16.5%
self on `torch.tensor(slots, device=cuda)`: the pageable upload's implicit
sync = host waiting for the whole queued GPU work incl. miss copies); MoE
runner Python outside kernels 17.7% (5.3% self in vLLM
`Parameter.__torch_function__`, moe_align_block_size, _resize_cache);
norms/act/rotary 17.7% (RMSNorm dispatches the native op sequence from
`vllm/ir/ops/layernorm.py` in eager); GDN 9.8%; module dispatch 7.5%; linear
7.4%; other ec ~16% (entry/post 5.3, timing events 2.8, copy submit 2.6,
unique/tolist 2.5, load/victims/pin/bump ~2). -> B5 (graph the non-MoE
segments, same kernels) is the largest exact lever (~40% of samples);
replacing native RMSNorm with the C++ kernel would be a numerical variant.

**B5 prototype (in progress).** `VLLM_EC_TARGET_GRAPHS=1` + `run_cell.py
--target-graphs` (drops --enforce-eager; `--compilation-config` mode 3,
backend eager, PIECEWISE, capture sizes 1..bs, no compile cache):
- new ops `vllm::moe_forward_out` / `moe_forward_shared_out` (moe_runner.py)
  write into buffers allocated in the preceding piece (stable addresses;
  `CUDAGraphWrapper` checks input addresses only in debug mode) and are
  appended to the default splitting ops (compilation.py) -> MoE op (host
  cache decisions) stays eager;
- `vllm/config/vllm.py`: the expert_cache "requires --enforce-eager" check
  allows exactly this case (knob + PIECEWISE);
- `RMSNormGated.forward_cuda` under `torch.compiler.is_compiling()` calls a
  new opaque op `vllm::rmsnorm_gated_fla` (same FLA Triton kernel); Dynamo
  cannot trace FLA's `input_guard` (`torch.accelerator.device_index`).
- **Bring-up PASS (`b5/try3`, GPU 1, bs=1, 2 validation requests):** Dynamo
  6.5 s, capture 1 s / 0.02 GiB; texts identical (758 + 128 tokens); decode
  hits 230,321 / misses 52,559, prefill counts, evictions, tick 35,440 and
  passes identical to the base path on the same requests (py-spy cell);
  **TPOT 82.4 vs 114.0 ms (-28%)**, TTFT unchanged.
- **B5b (implemented, knob `VLLM_EC_MOE_GRAPHS`, default off):** CUDA graph
  per (layer, token count <= `VLLM_EC_MOE_GRAPHS_MAX_TOKENS`=8) of the routed
  experts (`forward_modular`, shared_experts=None) + the shared-expert MLP on
  the main stream, replayed after the cache's host decisions from static
  copies of x / topk weights / ids / shared input. Only with the expert cache
  at fixed waves=1 (pool weights and `_expert_map` never move), non-monolithic
  kernels, no MK-internal shared overlap, not inside another capture; lazy
  capture on first use (eager warm-up on a side stream first, private pool).
  Target: `moe: fused` host launch ~520 us/layer. Cells queued after the sweep.
- Bring-up attempt on GPU 0 in parallel was OOM-killed: **one vLLM server per
  machine** (each ~128 GB RAM at load). B5 runs on GPU 1 after B0; the 6b
  sweep waits on `phase6/HOLD_6B` (delete to release).

**B1-B3 implemented (knobs default OFF until the 6e lock; exact):**
`VLLM_EC_LEAN` (B1; capability-gated: waves 1/2, predict_k 0, horizon 0, no
detailed stats/Fate, default predictor hooks; no timing events, untimed reused
load event, no prediction/prefetch scaffolding or stats-only provenance, no
freq upkeep when no policy reads it; `prefetch_budget_zero` and all basic
counters kept), `VLLM_EC_ROUTE_PINNED` (B2; routing <= 512 ids -> pinned buffer
copy issued at layer entry + one event sync, `np.unique`; larger -> torch.unique),
`VLLM_EC_STATIC_MAP` (B3; ring of 4 pinned int32 staging maps, one async H2D
into the persistent `_expert_map`, params bound once per layer). Test
`test_phase6_fast_paths_match_original` (waves 1/2): maps, weights at every
yield, residency after every layer-step, counters and `last_used` identical
to the original path; asserts B2/B3 active on CUDA. CPU 191 passed / 10
skipped before the new test; phase6 tests pass on CPU and CUDA.

## Phase 6 planning (2026-09-25; no implementation or GPU runs)

Read the updated Phase 5d evidence and inspected the current LRU code, preserving
all uncommitted implementation work. Added Phase 6 to PLAN and synchronized
TODO. The target-forward profile (139.5 ms host, 14.2 ms main-stream GPU) is
from profiled A3g, not A1; host wall contains waits and excludes neither profiler
overhead nor copy activity. Phase 6 first measures A1 and actual idle intervals.

Concrete candidates: per-layer `unique(...).tolist()`; `publish` constructing
GPU tensors/rebinding pool views; compute/gap/transfer timing outside detailed
stats; generic frequency/provenance bookkeeping; per-expert Python H2D calls.
The pool already avoids dense weight gathering, maps are already persistent,
victim selection already uses vectorized slot mirrors, and NUMA binding already
exists. Phase 6 targets remaining work rather than reimplementing those changes.

The plan prioritizes fixed-size pinned routing handoff, lean LRU control,
static expert-map publication and GPU segment capture around host decisions.
CPU/native cache control, transfer submission/overlap and engine placement follow
profile evidence. Exact global LRU/ties and slot-reader safety are explicit
gates. Waves/batching/async are labeled experiments rather than assumed wins.
A1-fast must be compared to a fresh matched A1-base; MTP comparisons resume only
with equivalent shared execution improvements and renewed overlap measurements.

Validation for this turn: documentation/source inspection only; no tests or
model execution. Saved original docs and nested-repo worktree status under
`/tmp/horizon-phase6-docs-before/` for scoped diff checks. Existing 5d runtime
changes remain owned by the prior implementation work. All three document
`git diff --no-index --check` checks passed; B0-B9 checklist coverage passed;
the nested-repo worktree status is unchanged from the pre-edit snapshot.

## Further overhead investigation (2026-09-25; planning, superseded by the execution section below)

User requested a plan for another agent to implement. Added Phase 5d, methods
O0–O11, to PLAN.md and synchronized TODO.md. The immediate handoff is profiling
and exact-path cleanup; the full graphs ladder was not resumed.

Concrete code findings: DO still initiates draft-ID D2H before discarding drafts;
`_hist_impl` reduces the full prefill-sized capture buffer (11 rows per configured
sequence for r13) even for one-row decode; H_use truncates after all output heads;
history projections are recomputed for the ten past tokens. These are candidates,
not measured savings. The dominant measured cost remains six full-vocabulary
head reads (10.9 ms). The shared target head must not be mutated to optimize the
drafter. r13's all-to-all attention and static priors require all six draft IDs,
so fewer drafts/final-projection removal needs a changed-input experiment.

Higher-impact options recorded separately: compressed draft head, vocabulary
shortlist, less frequent refresh with a KV-state audit, and eventual smaller/
no-drafter models. The last category remains outside the frozen-model scope.
The old +0.75 ms estimate with free drafting assumes unchanged forecast cost and
eviction gain; reducing forecast overhead can change that estimate.

Validation: read-only source/model-card inspection and planning-document review;
`vllm-MoE` worktree was clean before editing docs. No runtime implementation,
model execution, tests, dependency changes or GPU jobs in this investigation.
Planning documents are outside the nested git repo; document diffs are checked
against saved originals in `/tmp/horizon-overhead-docs-before/`.
`git diff --no-index --check` passed for all three documents; nested-repo
`git diff --check` passed and its worktree remains clean.

## Phase 5d execution (2026-09-25, "execute 5d")

Code on `horizon-opt-mtp` (uncommitted). Knobs (all default on in DO mode;
`=0` restores the 5c behaviour): `VLLM_MTP_DO_SKIP_DRAFT_D2H` (O1),
`VLLM_MTP_FORECAST_HIST_ACTIVE_ROWS` (O2), `VLLM_MTP_DO_EARLY_SAMPLED_D2H` +
`VLLM_MTP_FORECAST_WAIT_L0` (O12). Diagnostics: NVTX scopes under vLLM's
`VLLM_NVTX_SCOPES_FOR_PROFILING=1` (`fc: *`, `mtp: forward/sample`,
`gpu_model_runner: draft_ids_to_cpu`); `run_cell.py --run-type P
--profile-iters N` (nsys, capture after warm-up); `profile_attr.py` (per-step
CPU wall + GPU time of the work each NVTX range launched, per stream);
`bench_forecast.py` (forecast stages as CUDA graphs on real Gate 3b dump
inputs); `run_cell.py --env KEY=VALUE` (recorded).

**O0 attribution (A3g, bs=1, 30%, r13, 398 decode steps under nsys;
`phase5d/o0/A3g_b1/attr.json`).** nsys inflates host API time (step wall
158 ms vs ~127 ms unprofiled; graph launches ~240 us each under
`--cuda-graph-trace=node` vs 5 us measured offline), so host numbers below
are upper bounds.
- Target forward: 139.5 ms host (host-bound); main-stream GPU 14.2 ms.
- Drafter (6 steps): host 6.35 ms to launch; GPU 13.7 ms = head GEMV +
  argmax 10.96 ms (`mtp: sample`) + MTP forward 2.9 ms. The drafter is
  GPU-bound: **`_bookkeeping_sync` then blocks 8.8 ms in
  `cudaEventSynchronize`**, because `_to_list` records its sampled-token
  D2H event after the drafter was queued. After bookkeeping, 2.96 ms of
  host work precedes the next forward and its first blocking sync comes
  2.83 ms in: ~5.8 ms of host work that could overlap the drafter tail
  (-> new method O12, PLAN).
- Forecast path host: `fc: begin_step` 0.19 ms, `fc: end_step` 0.76 ms
  (0.48 ms of it nsys-inflated graph launches), `fc: install` 0.33 ms
  (numpy OR + q1/q2 recompute). Side-stream GPU 1.06 ms/step, overlapped
  with the host-bound forward today.
- Offline forecast stages (`phase5d/o0/bench_forecast.json`, graph replay
  GPU ms, b=1 / 2): ctx 0.062 / 0.072, prior+draft_in 0.078 / 0.080,
  history encoder 0.109 / 0.107, transformer 0.484 / 0.537, head 0.042,
  decoder 0.052, depth masks 0.034 / 0.040; whole predictor + masks
  0.87 / 0.93 ms. History reduction: 11 rows 0.039, 44 rows 0.070, active
  rows 0.027 ms. Graph launch host cost ~5 us.
- Consequences: O2 saves 13-43 us of overlapped side-stream GPU (kept:
  exact, small). O4 saves ~20 us and is not bit-exact at H_use=1 (head
  GEMM shape change: max |dlogit| 0.25 at b=1, masks equal on the sample)
  -> not adopted. O3/O5/O6/O7 targets are small next to the drafter's
  GPU-bound tail; O12 is the largest exact lever found.

**Implemented (exact, knobs default on):**
- O1 `_copy_draft_token_ids_to_cpu` returns after `prev_num_spec_tokens`
  in DO (consumer audit: `take_draft_token_ids` returns None in DO; the
  only other reader is async scheduling, which DO forbids).
- O2 `hist_b` graphs: reduce capture rows `[0, b)` when the step's rows
  fit its hist bucket (every pure-decode step); full buffer otherwise.
  CPU test: ring bit-identical to the full reduction through prefill,
  mixed, reorder, finish and short-history steps.
- O12 `_start_to_list` issues the sampled-token D2H + `transfer_event` in
  the drafter closure (DO, no routed-experts capture, 1 token/request);
  `_to_list` skips the copy when it was issued early. `ForecastRuntime`
  (`wait_l0`) points `ForecastManager.wait_ev` at the previous iteration's
  block; the layer-0 poll host-waits on it (`l0_waits`, `l0_wait_ms`).
- O3 (partial) `HorizonOPTEviction._recompute`: uint16 masks + float64
  tick table with NaN at 0; bitwise-equal to the int64 form (new test);
  141 -> 75 us per install (CPU microbench, concurrent with a live cell).
  `_h2d` staging and event reuse not done: that host work now runs
  inside the O12 wait window (see below), so it is off the critical path.

**Validation (bs=1, 30%, r13, 8 validation requests, matched cells;
`phase5d/val/`, `compare_cells.py`).** A3g with O1/O2/O12 off vs on
(O3 recompute not yet in either): **text 8/8 identical; decode hits
1,772,119 = 1,772,119, misses 307,561 = 307,561; published/installed/
dropped/superseded/rebuilds/violations and install-lag histogram equal
(lag 0, depth-0 usable 1.0)**. Paired TPOT **-2.59 ms/token (-2.0%), CI
[-2.65, -2.53]**; mean TPOT 128.0 -> 125.4 ms; TTFT -10 ms. The layer-0
wait fired on 6,498 of 6,499 forecast steps, **8.98 ms mean**: the host
now reaches layer 0 ~9 ms before the drafter + forecast finish, so the
remaining drafter GPU tail (six ~1 GB head GEMVs) is the critical path.
Gate 3b with the 5d defaults (dump, bs=1, 1,500 iterations, 1,493 via
`hist_b`): inputs exact (597,200 history + 59,720 ctx rows exact, 0 field
mismatches), graph vs eager 0.0, bits 0 mismatches, CPU fp32 top-8
overlap 0.997 -> PASS (`results/gate3b_r13_5d_b1.json`). Same at **bs=4**
(1,500 iterations incl. prefill/mixed/finish, 5,641 forecasts): 2,256,400
history + 225,640 ctx rows exact, graph vs eager 0.0, bits exact, overlap
0.997 -> PASS (`results/gate3b_r13_5d_b4.json`).

**Batch 2 (same protocol; O3 recompute included).** A2g 5d-off vs on
(O1+O12): text 8/8, decode hits equal (1,748,746); TPOT 127.22 -> 125.22
ms, paired **-2.00 ms (-1.6%), CI [-2.09, -1.90]**. A3g 5d-on vs
`VLLM_MTP_FORECAST_WAIT_L0=0` (late install instead of the layer-0 wait):
installs move to layer 1 (lag 1 for 6,498/6,499), depth-0 usable 0.975,
decode hits -53 (of 1.77 M); paired TPOT -0.06 ms, CI [-0.12, +0.01]:
**no gain**, because the layer-0 routing sync already waits for the
drafter on the main stream, and the side-stream forecast overlaps the next
step's first main-stream kernels. The wait stays on (exact). With 5d on,
A3g (125.4 ms) ~= A2g (125.2 ms): the forecast path's host work is now
hidden inside the drafter wait, and its GPU time off the critical path
(so O5/O6 would not shorten TPOT at bs=1).

**Where 5d leaves bs=1 / 30% (same 8 requests; `phase5d/val/cmp_A1_*`).**
A1-lru 113.19 ms (hit 0.8409). A2g 5d-on 125.22 ms: **+12.04 ms (+10.6%),
CI [+11.95, +12.13]**. A3g 5d-on 125.43 ms (hit 0.8521, +1.12 pp):
**+12.24 ms (+10.8%), CI [+11.98, +12.47]**. (Old eager ladder, 24
requests: A2 - A1 = +18.6 ms.) The remaining gap is the drafter itself:
~9 ms of GPU tail the host waits for at layer 0 (six full-vocabulary head
reads, bandwidth-bound) plus its host launch work. No exact method in
O0-O7 removes it; closing it needs a scope decision (below / PLAN).

**O7 head GEMV (isolated, GPU 0; `phase5d/o0/bench_head.json`).** cuBLAS
`F.linear` 248,320 x 2,048 BF16 at b=1: 1.81 ms/call = 561 GB/s (argmax
+0.04 ms). Best swept Triton GEMV (FP32 accumulation, BF16 output):
1.67 ms = 611 GB/s -> at most ~0.9 ms/token over six calls at bs=1 (a
naive batched variant was slower at b=4). Its logits are never
bit-equal to cuBLAS (0/50 random inputs; argmax agreed 50/50), so draft
identity cannot be guaranteed: per PLAN this is a proposable numerical
variant, not adopted. No exact head change removes the six ~1 GB weight
reads.

## Gate results

| Gate | Result | Evidence |
|---|---|---|
| 0 | PASS | `py_compile` + `git diff --check` clean. CPU run (`CUDA_VISIBLE_DEVICES=""`): 194 passed, 10 skipped (CUDA-only). The pre-change baseline was 144 passed / 10 skipped, and all 144 still pass. |
| 1a | PASS, exact | 60 verify requests (20/workload), 13,021 samples. Every field is bit-identical to `horizon_cache_s9`: drafter hidden, ctx ids/probs, draft ids, all 10 history columns (ids, probs, tok, role, offset, valid). hist5 on assembled vs cache inputs (256 samples): max \|Δ\| = 0.0. `results/gate1a_hist5.json` |
| 1b-cpu | PASS | hist5 max \|Δlogit\| = 3.05e-5, **r13 3.43e-5** vs `example_io.pt`. `results/gate1b_{hist5,r13}.json` |
| 1c | reference (hist5; r13 in the Phase 3 section) | 91 validation DO twins, 83,445 samples. Per-depth recall of the real continuation, d = 0..8. top-8: .710 .670 .608 .545 .491 .445 .408 .377 .351. top-16: .870 .831 .766 .698 .639 .588 .546 .511 .482. Decays much faster than the verify-mode coverage (draft_8 .604@8), because DO labels are the actual future tokens, not the drafts. `results/gate1c_hist5_validation.json` |
| 1d | PASS | 22 CPU tests in `tests/model_executor/offloader/test_mtp_forecast.py`, fake side stream (list in the TODO item). |
| 2a | PASS | 21 tests appended to `test_expert_cache.py`. Simulator parity uses a pure-Python `run_kernel_blocks` reference, 8 tie-free seeds; mutation-checked: a policy that consumes a depth during its own step fails 8/8. The key-id tie-break matches the reference on tie-heavy traces (4 seeds). |
| 2b | PASS | `gate2b_vs_simulator.py` runs the held-out test subset (71 requests), H=4, top-8, fed the simulator's own demand and `BlockStream`. Hits per run: **b1, key order: 17,498,586 = 17,498,586 (exact)**; b1, slot order: +106 (+0.0005 pp, tie order). **b2, key order: −1,759 (−0.0086 pp), fully explained as a simulator defect**: `build_blocks` emits entries contribution-major, i.e. not ascending by step inside a block (127,088 inversions in 31,877 blocks). `run_kernel_blocks`' cursor assumes ascending order, so consumed keys keep a stale `pnext` and stay over-protected. With entries stably sorted by step, the simulator gives 15,963,949 hits, **exactly the replay's count** (`gate2b_sim_block_order.py`). b2, slot order: +109 vs the corrected simulator (tie order). → The simulator's batch ≥ 2 block-kind numbers are slightly optimistic; not fixed there (separate repo, out of scope). `results/gate2b_test_b12_H4.{log,json}` |
| 2c | PASS | `additional_stuff/horizon_opt_mtp/test_replay_forecast.py`. A hand-computed victim sequence with a late install, a drop, a rebuild and a supersede. Moving an install or a rebuild one layer earlier changes the victims. The empty counterfactual keeps positions and behaves as LRU. Tick mismatches are caught. Truth-mode OR is checked, including after a rebuild. |

## Phase 3 bring-up (2026-09-25, GPU 1; hist5 unless noted; validation split only)

Manual servers from `run_cell.server_config` (cap 3072, TP=1, eager,
`--no-enable-prefix-caching --no-async-scheduling`, prefill `mru`), bs=1.
r13 training still occupied the host (NUMA node 1) for part of it: no
latency number below is a Gate 3e measurement.

| step | result |
|---|---|
| 1. Qwen3.5 + cache, `lru`, no spec | first run of Qwen3.5 on this engine: works. 3 validation requests, all EOS; TPOT ≈ 117 ms; decode hit rate 0.8128; 1116 decode steps |
| 2. + MTP DO, K=8 (A2) | text identical to no-spec (3/3 SHA-1); 1116 decode steps (no draft ever accepted); hit rate 0.8127; TPOT ≈ 140 ms (drafting +20%) |
| 3. A2f (T run) | forecast path runs on GPU. 5 requests: text identical; published = installed = 1782, **install lag 0 for all**, drop 0, stalls 0, violations 0, depth-0 usable 1.0; T-run TPOT ≈ 145 ms (includes detailed stats + route logging) |
| 4. A3 (T run + dump) | text identical on the 3 hashed requests (Gate 3a holds with horizon-OPT deciding) |

Bugs found live and fixed (code on `horizon-opt-mtp`, uncommitted):
- **Lifecycle lost finishes:** vLLM reports `finished_req_ids` in a
  token-less step, and `execute_model` returns before `_prepare_inputs` on
  it, so `_fc_begin_step` never saw them. Slots leaked; the pool was exhausted
  on the 3rd request (bs=1, Q=1). Fix: `_fc_note_lifecycle` accumulates
  finished/preempted/resumed ids right after `_update_states` (every step);
  `_fc_begin_step` consumes them. The Gate 1d fakes had put finishes only
  in steps with work.
- **Trace/sidecar never flushed on SIGTERM** (the flush is atexit-only; the
  engine core never runs atexit). Fix: `ExpertCacheOffloader.flush_outputs()`
  (sidecar, trace, stats JSON, dump), called on every token-less step (the
  engine went idle).
- **Startup pinning failure** (`cudaErrorInvalidValue` in `empty_strided`):
  each server pins a 64 GB expert copy on its NUMA node under
  `--localalloc`; while the 67 GB checkpoint read fills that node's page
  cache (or another server holds node 1), it fails. A second server cannot
  share node 1 (1 GB free with one server up). `run_cell.py` now retries a
  failed start up to 3 times; run servers one at a time.

Added for Gates 3-pre/3b/3c:
- `VLLM_MTP_FORECAST_DUMP=<prefix>` (+ `_DUMP_ITERS`, default 2000): per
  iteration the schedule, raw captures, drafter hiddens, draft ids, live
  predictor inputs (from the GPU ring after the graph's `hist_update`),
  graph logits/bits, and an eager rerun of the same program. Host sync per
  iteration: debug runs only.
- `additional_stuff/horizon_opt_mtp/gate3b.py`: independent reference from
  raw captures + Stage 9 history rules (not the ring metadata) vs live inputs
  (3b); graph vs eager, bits, CPU fp32 vs live bf16 top-8 overlap (3-pre);
  live per-depth recall (3c). Its reference builder is unit-tested against a
  CPU runtime dump (`test_replay_forecast.py`, prefill/mixed/finish/preempt/
  resume with capped offsets).
- `run_cell.py` sets `HF_HOME=/export3/obasit/hf_home`, `HF_HUB_OFFLINE=1`.

### Live gates, hist5 A3 T-run + dump (15 requests: 3 validation + first 12 DO twins; H_use 7, M 8, bs=1)

| Gate | Result | Evidence |
|---|---|---|
| 3-pre | PASS | graph vs eager max \|Δ\| = 0.0 (all 13,846 forecasts); bits == `depth_masks(live logits)` 0/13,846 mismatches when recomputed on the GPU (on CPU, bf16 logits tie at rank 8 and CPU `topk` breaks ties differently); CPU fp32 predictor on the live inputs vs live bf16: top-8 overlap **0.997** (2,000 forecasts). `hist_update` vs a CPU reference: tok/role/offset/valid exact; top-32 (id, prob) rows equal up to tie order / rank-32 boundary ties except 123 ctx + 623 hist rows whose probs differ by 1 fp16 ulp (≤ 2.4e-4 < 1e-3). `results/gate3b_hist5_bringup.json`, `results/gate3pre_hist5_cpu_reference.json` |
| 3b | PASS, exact | independent reference (per-request streams from raw captures, Stage 9 rules), router reduction on the GPU: all 553,840 ctx rows and 2,769,200 hist rows bit-identical to the live inputs; tok/role/offset/valid 0 mismatches; ctx ranks 0-7 == real top-8 (0 mismatches); all finite |
| 3c | PASS (diagnostic) | live top-8 recall .714 .678 .621 .561 .509 .462 .423 .391 .363 vs Gate 1c on the same 12 twins .716 .678 .619 .559 .505 .459 .420 .387 .359: \|Δ\| ≤ 0.004 at every depth (the live set has 3 extra non-twin requests) |
| 3d | PASS, exact | `replay_forecast.py` on the T-run trace + sidecar: overall hit rate 0.8315342766339288 = live `stats.json` to the last digit; hits 3,743,327 = live `hot_hits`; 0 tick mismatches over 554,520 layer-steps. `results/gate3d_hist5_bringup.json` |
| 3a | PASS | greedy text of the 3 hashed validation requests identical for no-spec, A2 (DO), A2f and A3 (hist5 and r13) at 30%, and for r13 A3 at 20% and 50% (bs=1; `phase3/gate3a_caps_b1`, decode hit 0.745 / 0.925 on those 3 requests); 0 pool errors; 0 schedule violations. (bs=4 text differs from bs=1 for some requests: batched kernels are not batch-invariant.) |
| 3f (bs=1) | PASS so far | 13,845 published = installed, install lag 0 for all, drop 0, stalls 0, depth-0 usable 1.0 (T run; L runs pending) |

Counterfactual replay on the same trace (decode hit rate; D9): empty (= LRU
order) 0.8274, **predicted 0.8397 (+1.23 pp)**, truth blocks 0.8526
(+2.52 pp). The hist5 predictor captures 49% of the truth-block gain at bs=1.

### Live gates, r13 A3 T-run + dump (same 15 requests; H_use 7 = T, M 8, bs=1)

Output under `/export3/obasit/ClusterMoE/horizon_opt_mtp/bringup/r13_a3/`
(trace, sidecar, dump, stats).

| Gate | Result |
|---|---|
| 3-pre | PASS: graph vs eager 0.0; bits 0/13,846 mismatches; CPU fp32 vs live bf16 top-8 overlap **0.9969** |
| 3b | PASS, exact: 553,840 ctx + 5,538,400 hist top-32 rows bit-identical; tok/role/offset/valid, splice, finite all clean |
| 3c | PASS: live top-8 .715 .679 .620 .561 .508 .461 .419 vs Gate 1c (same 12 twins) .717 .679 .619 .558 .505 .457 .416 (\|Δ\| ≤ 0.0034) |
| 3d | PASS, exact: decode hits 3,720,498 = live; overall 0.8314627483 = live; 0 tick mismatches |
| 3a | all 15 texts identical to the hist5 A3 run (same demand trace, so predictors compare paired) |
| 3f (bs=1) | 13,845 installed, lag 0 for all, drop 0, stalls 0, depth-0 usable 1.0 |

Counterfactuals (same trace as hist5): empty 0.8274, **predicted 0.8396**,
truth 0.8526. r13 = hist5 − 326 decode hits (−0.007 pp); both capture 49%
of the truth-block gain at bs=1, H_use 7, M 8, 30%.

Basic-stats lag found: the dumper thread clears `_basic_dirty` (set at
layer 0) mid-pass, so the file missed the last pass (tick 554,518 vs
554,520). Fixed: `flush_outputs` (engine thread, idle) also writes basic
stats; tmp names are per thread.

r13 Gate 1c (91 validation twins, 83,445 samples): top-8 .712 .671 .608 .545
.490 .444 .404 (depths 0-6) = hist5 within 0.004 at every shared depth;
top-16 .871 .832 .766 .698 .638 .587 .543. r13's higher verify-mode AP does
not carry over to DO recall; it has 2 fewer depths (T=7) at 2 fewer drafter
steps. `results/gate1c_r13_validation.json`

### Gate M: PASS, high capacity = 50% (5,120 slots)

- 30%, bs=1 (hist5 A3, default `--gpu-memory-utilization 0.9`): 39,839 MiB
  (pool 19.3 GB, non-expert weights + drafter 7.1 GiB, KV 12.78 GiB =
  127k tokens, predictor + graphs).
- **50%, bs=4, r13 A3, `--kv-cache-memory 5368709120` (5 GiB = 60,733
  tokens): peak 44,325 MiB** over startup, warm-up and 8 measured requests
  (`run_cell --mem-poll`), ≤ 45,056 MiB (44 GiB; PLAN refinements
  2026-09-25). 731 MiB headroom, so 55% would not fit. High-capacity cells
  must pass `--extra-args="--kv-cache-memory 5368709120"`.
  `phase3/gateM_cap5120_b4/cell.json`.
- The same cell is Gate 3f at bs=4 (L run): 2,755 published = installed,
  lag 0 for all, drop 0, stalls 0, violations 0. Observed decode batch
  hist {1: 613, 2: 1096, 3: 213, 4: 828}, 5 mixed + 1 prefill step;
  `evictions_of_forecast` 2,648 (prefill-bucket evictions of protected keys).
- Text at bs=4 differs from bs=1 for some requests (batched kernels are not
  batch-invariant), so Gate 3a compares capacities at bs=1.
- `run_cell.diff` subtracted derived fields (means, rates, medians);
  `rederive()` now recomputes them from the diffed sums.

Output root for Phase 3 cells: `/export3/obasit/ClusterMoE/horizon_opt_mtp/phase3/`.

### Gate 3e: PASS (+0.84%) — and the overhead ladder (2026-09-25)

`phase3/gate3e_b1`: A1-lru, A2, A2f, A3 (r13, H_use 7, M 8); 30%, bs=1, L
runs, 24 validation requests (21,209 output tokens, identical in all 8
cells), 2 blocks in randomised order (seed 3), host quiet (r13 training
over). Per-request paired bootstrap (`report.py`, `results/gate3e_b1_ref_*.json`):

| arm | TPOT (b0 / b1) | paired vs A1-lru | decode hit |
|---|---|---|---|
| A1-lru | 112.7 / 113.1 ms | — | 0.8410 |
| A2 (DO drafter, K=6) | 131.6 / 131.5 | +18.6 ms (+16.5%) | 0.8410 |
| A2f (+ capture, hist, predictor graph, D2H, install, shadow) | 132.6 / 132.7 | +19.7 ms (+17.5%) | 0.8410 |
| A3 (horizon-OPT decides) | 131.8 / 132.8 | +19.4 ms (+17.2%) | **0.8516** |

- **Gate 3e: A2f − A2 = +1.10 ms, CI [1.02, 1.17], +0.84% ≤ 1%: PASS.**
- **Gate 3f (L, bs=1): drop 0, lag median 0, depth-0 usable 1.0, stalls 0:
  PASS.** (bs=4: Gate M cell, same.)
- **A3 vs A2f: −0.35 ms, CI [−0.51, −0.18] (−0.27%)** for +1.06 pp decode
  hit. The eviction gain is real but ~50x smaller than the drafting cost
  (+18.6 ms/token for 6 eager MTP steps). Even truth blocks (+2.5 pp on the
  15-request trace) would recover only ~1 ms. **At bs=1 / 30% the D10 win
  criterion (A3 faster than A1-lru) cannot be met in DO mode** unless
  drafting becomes nearly free.
- Cell cost: startup ~150 s, capped warm-up ~5 min, 24 requests ~47 min
  (A2/A2f/A3) or ~40 min (A1): ≈ 55 min per bs=1 cell.
- User decision 2026-09-25: cut drafting cost first (Phase 5c before Phase 4).

### Phase 5c step 1: drafter profile (2026-09-25) — graphs can remove ≤ ~6 of 19.9 ms

Temporary env-gated profiler around the runner's drafter call (A2, r13
K=6, bs=1, 30%, one 758-token request; removed afterwards).
`results/drafter_profile_r13_k6_b1.txt`:

| per drafter call | ms |
|---|---|
| host wall, synced, no profiler (200 calls) | **19.9** (= the +18.6 ms A2−A1 ladder step) |
| GPU kernel time (200 calls, per-call profiler) | 13.9 |
| of which lm_head GEMV (`gemv2T`, 6 × 1.81 ms: 248k × 2048 bf16 = 1 GB read per step at ~560 GB/s) | **10.9** |
| everything else (MTP layer, MoE, argmax, copies; 736 kernels) | 3.0 |
| launch / host overhead (what CUDA graphs can remove) | **~6** |

- The drafter is bandwidth-bound on the full-vocabulary lm_head, not
  launch-bound. 5c alone would take A2 from +16.5% to about +11-12% TPOT.
- The ladder bounds any drafting speedup at bs=1 / 30%: with free
  drafting, A3 − A1 ≈ +1.10 ms (A2f − A2) − 0.35 ms (A3 − A2f) = **+0.75 ms
  (slower)**. The eviction gain is below the forecast machinery's own cost
  in this regime.
- User decision 2026-09-25: build the graphs anyway (PLAN decision log).

### Phase 5c step 2: drafter CUDA graphs under the eager target (2026-09-25)

`VLLM_MTP_DRAFTER_GRAPHS=1` (run_cell arms `A2g`, `A2fg`, `A3g`):
- `llm_base_proposer._create_draft_vllm_config` installs a drafter-only
  compilation config after construction (VllmConfig post-init would reset it
  under the target's enforce_eager): `VLLM_COMPILE`, **eager backend** (the
  traced aten ops and custom kernels unchanged, no inductor fusion),
  piecewise at the attention ops, capture sizes 1..max_num_seqs (decode
  batches never padded). Shallow copy, so `static_forward_context` stays
  shared. `initialize_cudagraph_keys` rebuilds the drafter's dispatcher on
  it with PIECEWISE keys.
- `GPUModelRunner.capture_drafter_graphs()`, called by `gpu_worker` when
  the target is eager and the knob is on (1 eager warm-up + capture per
  size, largest first). bs=1: 0.9 s, 0.04 GiB.
- **Upstream inefficiency found and fixed** (`vllm/compilation/decorators.py`):
  with `VLLM_USE_AOT_COMPILE` (default) and the eager backend,
  `aot_compiled_fn` is never set, so every forward recomputed the
  VllmConfig hash (JSON of the HF config) before reaching the compiled
  fast path: ~4 ms per forward, making the first graphs attempt 2x slower
  than eager (37.8 vs 19.8 ms/call). Found with py-spy (launched as the
  server's parent: ptrace of non-children is blocked); invisible to the torch
  profiler. Fix: compiled + eager backend → fast path before the AOT block.
- **Result: drafter call 19.8 → 14.2 ms (−5.6 ms)**, now ~GPU-bound (kernels
  ~13.9 ms, lm_head 10.9 ms).
- **Correctness: bit-identical.** A3 T + dump, first 3 validation requests,
  graphs vs the eager r13 dump: 1,119 / 1,119 iterations with identical
  drafter hiddens, draft ids and predictor logits; texts identical.
- `phase5c/a4_then_ladder.sh`: the A4 live check completed (PASS, below);
  the graphs ladder `ladder_graphs_b1` (A1-lru, A2g, A2fg, A3g; bs=1, 30%,
  24 requests, 2 blocks, seed 5) was **stopped by the user** during its
  first cell (b0/A1-lru, no `cell.json`). No graphs-ladder numbers exist.
  To resume: rerun `run_sweep.py phase5c/plans/ladder_graphs_b1.json --out
  phase5c/ladder_graphs_b1` (delete the partial `b0/A1-lru` first).

### A4 truth source (implemented 2026-09-25; live check PASS, exact)

Live check (`phase5c/a4check/`, bs=1, 30%, 6 validation requests + 16
warm-up): A2f T capture → `build_truth_table` (22 requests, 6,054 decode
positions) → A4 T run. Texts identical; truth contributions 2,540, diverged
0, untracked 0, lag 0. **A4 live hot_hits 1,686,662 (hit rate
0.8303983757) = truth-mode replay of the capture trace exactly**; capture
live `lru` 0.8090971214 = replay empty mode exactly; the r13 blocks the A2f
shadow computed would give 0.8197 (predicted-mode replay). Implementation notes:

- `fc_route` records now carry the processed token's absolute `pos` and
  `tok` (`ReqStep.pos` = `num_computed_tokens + n - 1`).
- `build_truth_table.py TRACE --out truth.npz`: from a truth-capture run
  (A2f T run, DO, `lru` deciding) → per client tag (`hopt-<i>` in the engine
  request id), contiguous decode positions with token id + real top-8.
- `mtp_forecast.TruthRuntime` (`VLLM_MTP_TRUTH_TABLE`, `_fc_setup_truth`):
  depth `d` of a decode request at position `p` = logged top-8 of `p+1+d`
  (clipped at the end). Same `apply_lifecycle` (now shared with
  `ForecastRuntime`), contributor, OR, install and rebuild path; masks built
  on the host, published complete. A token mismatch at `p` marks the request
  diverged (no contribution from then on). Counters `truth_contributions`,
  `truth_diverged`, `truth_untracked`. No drafter/predictor (A4 latency is
  reported separately anyway, PLAN D9).
- `run_cell.py --arm A4 --truth-table <npz>` (the capture and A4 runs must
  use the same manifest, order and request count).
- Test: `test_replay_forecast.py::test_truth_table_and_runtime_build_a4_blocks`.

Also: `run_sweep.py` (block-randomised, resumable; `--key=value` argv so
values may start with `--`); `report.py` adds Gate 3f freshness fields and
re-derives counters of older cells.

## Implementation notes (where things are)

- `vllm/model_executor/offloader/expert_cache.py`:
  - `HorizonOPTEviction` (`horizon_opt`) and `HorizonOPTLFUEviction`
    (`horizon_opt_lfu`) use the q1/q2 cost model (see the PLAN refinements).
  - `ShadowEviction` via `shadow(lru,horizon_opt)`.
  - Engine hooks:
    - `_step_policies` + `on_step` in `bump()`;
    - `bind_num_layers` in `build_pool()`;
    - `evictions_by_bucket` / `evictions_of_forecast` in `_pick_victims`;
    - `attach_forecast`, and poll + capture at `iter_expert_waves` entry,
      before `bump`;
    - the basic stats JSON with a daemon dumper.
- `vllm/model_executor/offloader/mtp_forecast.py` (new):
  - `ForecastCard`;
  - pure functions: `reduce_router_rows`, `HistoryRing.push`,
    `assemble_inputs`, `depth_masks`, `or_masks`, `truth_mask`;
  - `SlotPool` (quarantine + generations);
  - `ForecastManager`: publish, drop, poll/install/supersede,
    invalidate/rebuild, violations, D11 events, `MaskSidecar`;
  - `ForecastRuntime`: packed static buffers, scratch slot, side stream,
    N_BUF sets, `capture_graphs()`, `fc_route` for T runs.
- `vllm/v1/worker/gpu_model_runner.py`:
  - `_fc_setup`, `_fc_begin_step` (after `_prepare_inputs`) and
    `_fc_end_step` (after drafting);
  - DO suppression in `take_draft_token_ids`.
- `vllm/v1/spec_decode/llm_base_proposer.py`: `_fc_hidden_out` row copy.
  The row rule was only checked offline (Gate 1a); live checking is Gate 3b.
  It assumes K >= 2.
- `additional_stuff/horizon_opt_mtp/`:
  - `build_manifests.py` → `manifests/`:
    - validation 434, test 450, warm-up 16, DO-twins-validation 91;
    - the order mapping is verified by tokenizer length, 3000/3000.
  - `gate1_assembly.py` (1a/1b/1c) and `gate2b_vs_simulator.py`;
  - `replay_forecast.py` (`EngineReplay`, `replay_log`, counterfactuals);
  - `test_replay_forecast.py` (Gate 2c and report stats);
  - `run_cell.py` (D10 cell; `--dry-run`; the test split is refused
    without `HOPT_BEST_A3_LOCKED=1`; requests tagged `X-Request-Id: hopt-<i>`);
  - `report.py` (t-intervals, paired bootstrap);
  - `bench_policy_overhead.py`.
- Environments:
  - tests / replay / engine: `vllm-moe-expert-cache`, run with
    `CUDA_VISIBLE_DEVICES=""` while training owns the GPUs;
  - trace-reading gate scripts (`gate1_assembly.py`): the `vllm-moe` env,
    because the expert-cache env lacks `zstandard`;
  - mypy is not installed in either env, so it was not run.

## Measured host overhead (Gate 3e risk)

Tool: `bench_policy_overhead.py`. CPU, engine cache, 3,072 slots, top-8,
~0.80 hit rate, one 7-depth block per iteration. LRU costs ≈3.5
ms/iteration.

| policy | overhead vs LRU |
|---|---|
| horizon-OPT | +0.70 ms/iteration (0.18 ms of it is the install) |
| `shadow(lru,horizon_opt)` | +0.93 ms/iteration |

- The first version cost +1.18 ms (per-layer refresh, `on_reference`
  path); the q1/q2 + fused-score redesign brought it down.
- Earlier live cells on this engine ran at 270-700 ms TPOT (Qwen3-Coder,
  20% capacity, batch 4), so this is probably below 1%. But Qwen3.5 at 30%
  and batch 1 is unmeasured.
- If Gate 3e fails, the next step is numba kernels for `_recompute`/`score`.

## Open items

- Graphs ladder (5c effect on TPOT): stopped, not measured (see Current state).
- Phase 4 not started; its scope is the user's decision after the ladder.
- A3s (synchronous forecast) not implemented: Gates 3e and 3f did not
  conflict, so it is not needed.
- Batch 2/4 correctness beyond Gate M's bs=4 cell (freshness only) is
  untested live; texts at bs=4 differ from bs=1 (batch-variant kernels), so
  A4 at bs>1 will report divergences (PLAN risk 10).
- `vllm/compilation/decorators.py` carries a small upstream fix (eager
  backend + AOT: config hash on every call); keep it with the branch.

## Facts established during planning (verified by reading code)

- The expert cache has never been run on Qwen3.5 on this branch: there are no
  Qwen3.5 references under `vllm-MoE/additional_stuff/`.
- `qwen3_5_mtp.py` builds its MTP layer without `make_layers`, so the offloader
  never wraps the drafter MoE, and `iter_expert_waves` passes it through. It
  stays GPU-resident, matching the simulator.
- On this upstream, the drafter runs every step whenever a speculative config is
  set (`sample_tokens` → `propose_draft_token_ids`). Draft-only mode can drop
  drafts at `take_draft_token_ids` without touching the drafter.
- Training feature rules (`stage9/build_horizon_cache.py`): drafter row
  `i < K-1` = step `i+1` input hidden, last row = step `K-1` output hidden; ctx =
  the last real token's top-32 with the real top-8 spliced in. The predictor
  scatters ctx into a 40x256 block, so rank order inside the 32 does not matter.
- `HorizonBelady` defaults: window measured from the current tick
  (`VLLM_HB_HORIZON_TICKS=192`), `VLLM_HB_MODE=passgran`,
  `VLLM_HB_TIEBREAK=lfu`. That is not the fixed-endpoint block semantics, which
  is why it is only reference arm A4r.
- `SchedulerOutput` exposes `finished_req_ids`, `preempted_req_ids` and
  `resumed_req_ids`, which the D8 lifecycle hooks use. `enable_prefix_caching`
  defaults to True, so cells must pass `--no-enable-prefix-caching`.
- `_detailed_stats` is switched on by `VLLM_EXPERT_CACHE_STATS_JSON`, and it
  adds a layer-0 host sync (+5.8% TPOT measured in Phase 8). Hence the new
  basic stats JSON for latency runs.
- Qwen3.5 sizing: one routed expert = 6.29 MB; 40x256 = 64.4 GB. At 30% capacity
  the pool is 3,072 slots = 19.3 GB.

**7B gate variant V3g (user 2026-09-28; K=4 only per user).** Engine:
`ForecastRuntime.gate_drafts` (after end_step: wait for the forecast, per
decode request the first draft whose top-8 predicted experts are < 75%
resident -> keep drafts before it; clear dropped depths from the block),
`resident_key_mask()` on the offloader, drafts trimmed in
`take_draft_token_ids`; knob `VLLM_MTP_VERIFY_GATE`; arm `V3g`; CPU test
`test_runtime_verify_gate_keeps_drafts_before_first_poorly_cached`.
- First cells (`b3/cells_k4`, 21:05-21:41): TPOT bs1 35.51 / bs2 70.18 /
  bs4 135.05 vs V3 K4 31.09 / 60.11 / 130.07; mean drafts kept 2.63 / 0.96
  / 0.53; mean resident fraction of a draft's predicted experts .81 / .69 /
  .63. **INVALID: output text corrupted** (repeats, e.g. "generator:\n\n
  generator:"). Diagnosis (`b3/diag`, bs1 K2, 2 requests): gate on but never
  cutting -> text identical to V3 (gate machinery OK); gate always cutting
  to 0 drafts -> corrupted. Cause: a decode request with 0 drafts gets
  `num_decode_draft_tokens = -1` and the GDN (linear-attention) builder
  also drops to the non-spec path when the step's draft total is 0; the
  non-spec path reads conv/SSM state slot 0, but after a verify step the
  live state is in slot num_accepted-1 -> stale state. Fix (gate-only):
  `_mark_zero_draft_decodes` marks such requests 0 (both prepare branches)
  and `gdn_attn` takes the spec path when any request is >= 0. (Stat
  artifact: `gate_frac_sum` is not warm-up-subtracted; divide by
  run + warm-up `gate_frac_n`.)
- **Real cause (isolation cells `b3/diag`, bs1 K2, 2 requests; prefix =
  first differing character vs AR):** V1-lru with drafts forced to 0
  (`VLLM_MTP_DEBUG_KEEP_DRAFTS=0`) fast/off: clean (940 / 631 = whole
  text); V3 + forced 0: clean; V3g gate 1.01 (cut all) with Phase 6 off, or
  without clearing dropped depths (`VLLM_MTP_GATE_NO_CLEAR`): corrupted at
  23-26 chars. The gate cannot act on the step after prefill (no forecast
  yet), so it runs K drafts; the next steps run 0 drafts. When NO request in
  a step has drafts (`use_spec_decode` False), the runner did not pass
  `num_accepted_tokens` / `num_decode_draft_tokens_cpu` to the GDN builder at
  all -> non-spec path -> conv/SSM state slot 0, stale after the verify
  step. Fix: pass them whenever the gate is on (plus the two earlier
  changes). After the fix: cut-all 370 / 350 chars vs AR, gate 0.75 415 /
  119 (a ":**" vs "**:" near-tie), no repetitions. The 3 corrupt K4 cells
  were renamed `*_corrupt` and rerun (`run_k4b.sh`). Diagnosis knobs
  (`VLLM_MTP_DEBUG_KEEP_DRAFTS`, `VLLM_MTP_GATE_NO_CLEAR`) to be removed.
- **V3g K4 (clean, after the fix; `b3/cells_k4`), TPOT ms / decode hit /
  tokens per request-step:** bs=1 36.64 / .799 / 2.38 (V3 31.09 / .784 /
  3.22; AR 40.85); bs=2 69.01 / .769 / 1.84 (V3 60.11 / .711 / 3.06; AR
  65.74); bs=4 138.50 / .690 / 1.50 (V3 130.07 / .581 / 3.02; AR 126.35).
  Mean drafts kept of 4: 2.58 / 1.53 / 0.89 (none 26 / 49 / 66%, all 57 /
  29 / 14%); mean resident fraction of a draft's predicted experts .81 /
  .73 / .67. Text sound (median first difference vs AR as V1/V3).
  -> The gate raises the hit rate but halves tokens per step; misses per
  output token barely move at bs=1 (66.4 vs 65.0); +1 host sync per step.
  Slower than V3 at every batch size (+18 / +15 / +6%).
- User 2026-09-29: the check did not count the next step's base-token
  experts -> arm `V3gb` (`VLLM_MTP_VERIFY_GATE_BASE=1`: available = resident
  OR predicted for any decode request's base token; CPU test
  `test_runtime_verify_gate_counts_base_token_experts`); K4 bs 1/2/4 running
  (`b3/cells_k4b`, `summary_gb.txt`). Diagnosis knobs removed.
- V3gb K4 (before the user stopped it): bs=1 34.81 / tok 2.67; bs=2 68.23 /
  2.25 (mean drafts kept 2.35; available fraction .77-.82). Step-time
  decomposition (bs=2): miss cost per output token unchanged (41.8 ms V3 vs
  41.8 V3gb), fixed cost per token 18.3 -> 26.6 ms (fewer tokens per step,
  same fixed ~56-60 ms/step; drafter still drafts all 4); gate sync ~0.4
  ms/token. Threshold tests dropped by the user (V3gb2 bs=1 done, unused).

**7B V4 = draft 6, verify 2, drafts 3-6 + forecast on the side stream
(user 2026-09-29; `phase7/b4`).** Engine: `VLLM_MTP_VERIFY_BG_K=2` with 6
speculative tokens (KV lookahead for all 6 draft positions) and
`VLLM_MTP_DRAFTER_SIDE_STREAM=1`: the verify-mode proposal is prepared on
the main stream (ctx rows set, staged capture flushed), inputs snapshotted,
`drafter.propose` runs on the drafter's side stream; after draft 2 the
drafter copies drafts 1-2 to pinned memory and records an event
(`_maybe_publish_early`), `take_draft_token_ids` waits only for that event
and hands the scheduler 2 drafts; drafts 3-6 and the forecast finish beside
the next target step. `uniform_decode_query_len` = 3; forecast depths ->
steps by `verify_step_masks` (0-2 next, 3-5 after, 6 after that); GDN
short-draft handling on. Arm `V4` (`verify_k` 2: capture sizes n*3, MoE
graphs B*3). CPU tests 227 pass.
- Bring-ups: bs=1 text == V3 K2 (2/2), 163/163 forecasts, install lag
  median 2 layers; bs=4 0 errors, 220/220 installed, 5 mixed steps, texts
  differ from V3 only by near-ties (batch schedule), no repetition.
- **Validation (vs V3 K2, paired per request, 95% CI):** bs=1 31.51 vs
  30.95, **+0.56 [+0.37, +0.75]** (+1.8%; text 8/8 identical; hit .807 vs
  .801); bs=2 55.00 vs 56.64, **-1.64 [-3.40, +0.08]** (-2.9%; hit .746 vs
  .737; misses/token 68.3 vs 71.0); bs=4 104.92 vs 114.24, **-9.32 [-12.06,
  -6.56]** (-8.2%; hit .677 vs .636; misses/token 79.5 vs 89.4). **vs AR:
  -22.9% / -16.3% / -17.0%** (bs 1/2/4); vs LRU K2 bs=4 125.54 -> 104.92
  (-16%). Install lag median 2-3 layers.

### 2026-09-29 — 30% test grid for the user's table (done)
- User asked for LRU K2 (`V1-lru`), Horizon-OPT V3 K3 and V4 (draft 6,
  verify 2, background) on test[0:24], bs 1/2/4, 2 blocks (18 cells,
  block-randomised, seed 81, prefill LRU, cap 3072, GPU 1).
  `phase7/test30/` (`run.sh`, `plan.json`, `status.log`, `summary.txt`).
  Started 01:22 UTC; ~4 h. Test-split lock set by the user's request.
- Done 05:50 UTC, 18/18 cells, 0 errors; blocks agree within 0.9 ms.
  TPOT ms (mean of 2 blocks) / hit: LRU K2 bs1 30.58 / .795, bs2 60.58 /
  .697, bs4 134.19 / .553; V3 K3 30.91 / .796, 60.13 / .705, 122.78 / .599;
  **V4 31.42 / .806, 56.66 / .731, 111.35 / .650**. vs the earlier test
  one-token LRU (40.9 / 68.6 / 134.8): V4 -23% / -17% / -17%; LRU K2 at bs4
  is no faster than one-token LRU. V4 bs1 text == LRU K2 24/24 (both verify
  2); V3 K3 texts differ (verifies 3, near-ties).

### 2026-09-29 — 7C: why horizon-OPT barely helps at bs=1 (user question)
- Offline (`p7c_horizon_capacity.py`, verify K=2, 450 Stage 9 requests,
  `phase7/c1/k2.json`): LRU / OPT / horizon-OPT with the TRUE next H steps
  (H 1..50) / H=2 at recall .7, bs 1/2/4 x cap 10..60%. Sim matches live at
  30% (LRU .798/.695/.545 vs live .795/.697/.553; V4 live .806/.731/.650 ~
  sim H1..H2r.7).
- Mechanism (Che): under LRU an expert survives T_C steps after its last
  use; a horizon of H steps can rescue only misses whose reuse gap is in
  (T_C, T_C+H]. 30%: T_C 11 / 4 / 2 steps (bs 1/2/4) -> rescuable at H=2
  16% / 30% / 58% of LRU misses. The share of the LRU->OPT gap closed
  collapses on ONE variable: capacity / distinct experts per step (683 /
  1,299 / 2,353 at bs 1/2/4): ~4.5 (bs1 30%, bs2 50%) -> H2 closes 17-18%;
  ~2.3 (bs1 15%, bs2 30%, bs4 50%) -> 33%; ~1.3-1.6 -> 48-62%. bs=1 is not
  special: its cache simply holds more steps of demand. Full OPT would
  still save ~9 ms/token at bs1 30% (look-ahead ~10-20 steps needed).
- Live check (validation, 1 block, `phase7/c2/cells2`, texts identical per
  pair): bs1 10% LRU K2 53.15 / .470 vs V4 48.87 / .540 (-4.28 ms, -8.1%);
  bs1 15% 44.67 / .597 vs 42.95 / .633 (-1.72, -3.9%); bs2 45% 39.24 / .858
  vs 39.46 / .867 (+0.22, tie; 50% has no KV room with V4). V4 overhead
  ~0.7-1.6 ms/token (measured TPOT delta minus 0.26 ms x miss delta x bs).

### 2026-09-29 — 7D: rare experts and locality, draft-only bs=1 30% (user theory)
- `p7d_rare_experts.py` (`phase7/d1/heldout.json`, 164 held-out draft-only
  requests, 149.5k decode tokens): per-reference replica of
  `run_kernel_blocks` (hit rate == simulator for LRU / trained / truth-7 /
  OPT). Decode hit LRU .840, trained horizon-OPT (K=8 joint transformer,
  top-8, 7 depths) .850, perfect 7-token forecast .862, OPT .934.
- Routing: a request uses ~200 of 256 experts per layer while decoding.
  Used 1-2 times: 17% of pairs, 0.7% of references, 3.3% of LRU misses
  (predictor depth-0 recall .19-.26). Used 51+: 20% of pairs (~39/layer),
  72% of refs, 36% of misses; used 11-50: 36% of pairs (~72/layer), 23% of
  refs, **47% of misses**. Reuse gap 1 token: 39% real vs 17% shuffled;
  32-token window overlap .78 (adjacent) -> .67 (16 windows apart), shuffled
  flat .825 -> bursty use + slowly drifting working set.
- Verdict on the user's theory: rare experts exist and are hard to
  predict, but carry ~3% of misses (<= +0.5 pp if all saved). Trained
  horizon-OPT's net saves: 63% from 51+ experts, 33% from 11-50, 0.2% from
  <= 2. Cause of LRU ~ horizon-OPT: LRU survival ~30 tokens vs a 7-token
  forecast -> a perfect 7-token forecast can reach 17% of misses (saves
  14%); the trained one saves 6.8% (recall on LRU misses .50 vs .71 overall).
- 7D-2 miss anatomy (`p7d_miss_anatomy.py`, `phase7/d1/anatomy.json`): for
  each miss, the expert's last eviction. LRU misses of experts used 11-50
  times (hit .678): 86.5% return > 7 tokens after the eviction (median 40,
  p90 202 tokens) = out of any 7-token forecast's reach; 6.4% return within
  7 and were predicted at eviction (horizon-OPT saves these); 7.1% within 7
  but not predicted. All misses: 84% beyond, 8.5% predicted, 7.4% not.
  Trained horizon-OPT misses: 90% beyond, 10% predictor misses. Bottleneck
  = forecast reach, not predictor quality.
- 7D-3 LRU hold time (`p7d_lru_hold.py` + `_plot.py`, `phase7/d1/lru_hold.{npz,png}`):
  iterations since last use at eviction, decode-step evictions, draft-only
  bs=1. 30%: median 30, mean 30.1, p5-p95 21-42, p99 49 (7.65M evictions;
  2.6% under 18, flat 0.1-0.2%/iteration). 15%: median 9 (p5-p95 7-13).
  50%: median 92 (40-146). Replay hit rate == simulator (.8298 at 30%).

### 2026-09-29 — 7C-2: verify mode, does the choice depend on K too? (user)
- `p7c_horizon_capacity.py` for K 1/3/4/6 (+K2), bs 1/2/4, cap 10-60%,
  horizon-OPT H1/H2 (true) + H2 recall .7 (`phase7/c1/k{1,2,3,4,6}.json`,
  `k_collate.json`). Distinct experts per step bs1: 507 / 683 / 799 / 946 /
  1,144 (K 1/2/3/4/6); tokens per step 1.72 -> 3.23.
- Gap closed collapses on ONE variable across all K and bs: capacity /
  distinct experts per step (~1.1: H2 closes .56-.70; ~1.5: .47-.58; ~2.3:
  .33-.36; ~3: .23-.26; ~4.5: .13-.17; ~6: .08-.12). K and bs enter only
  through it. Latency payoff also scales with bs (ms/token = saved
  misses/token x 0.26 x bs). bs1 30%: K1 -> K6 raises the H2 r.7 saving
  0.8 -> 2.2 ms/token (ratio 6.1 -> 2.7). Numba: a shared cache dir with 24
  workers fails (KeyError on save) -> fresh NUMBA_CACHE_DIR per run.

### 2026-09-30 — 7E: live check of the K x bs table, A40 + A10 (user, overnight)
- Arms per (K, bs): `V1-lru --k-draft K` vs `V4 --verify-k K --k-draft
  min(2K+1, 8)` (new `run_cell.py --verify-k`: overrides the V4 arm's
  verify_k and VLLM_MTP_VERIFY_BG_K). K 1/2/3/4/6 x bs 1/2/4, test[0:24],
  1 block, prefill LRU, seed 91. Fault-tolerant runner `e1/run_grid.sh`
  (failed cell -> `_fail<n>`, grid continues, one retry pass).
- Bring-ups (`e1/bringup`, 2-4 validation requests x 256): K4 d8 bs4, K1 d3
  bs2, K6 d8 bs1: 0 errors, forecasts
  installed 383/384, 1124/1125, 1089/1090, 0 violations, lag median 1-2
  layers. K1 bs2 ran beside the 20-process sims: TPOT 364 ms, TTFT 15 s
  (renamed `_cpucontended`); rerun on the idle host 55.9 ms -> contention
  confirmed. A40 grid started 03:07 UTC (`e1/grid_a40`).
- Miss cost (`p7e_h2d_bw.py`, pinned H2D of one 6.29 MB expert): A40 0.244-
  0.264 ms; A10 (gilbreth-h014) 0.247-0.254 ms -> same per-miss cost.
- Predictions: `p7c_horizon_capacity.py --recall-horizon 1 2` (new flag) at
  5-30%, K 1/2/3/4/6 (`e1/sim/k*.json`); comparison `p7e_compare.py`.
- Gilbreth setup (`/scratch/gilbreth/obasit/hopt`): conda env tar-copied
  to `envs/`, symlinked at `/home/obasit/miniconda3/envs/vllm-moe-expert-cache`
  (keeps run_cell's paths); repo working tree (no .git); CUDA 12.9 libcudart
  + libnvrtc in `cuda12lib/` (vLLM extensions link cudart 12; torch is
  cu130; driver 590); model downloaded at the same revision (59d61f3) —
  `refs/main` had to be written by hand for HF offline mode; H8 verify
  predictor via HOPT_PREDICTOR_VERIFY; `common.sh`, `probe.slurm`,
  `grid.slurm`. Slurm: account ychu, partition a10, 8 CPUs / 160 GB (16
  CPUs did not fit any node with a free A10).
- A10 memory probe (V4 K6 d8 bs4, gpu-mem-util .90): 512 slots -> 6.06 GiB
  KV (60k tokens); **1,024 slots (10%) -> 3.06 GiB KV (30.4k tokens), peak
  19.3 GB, 0 errors** -> A10 grid at 1,024 slots (job 11844332; bs 1/2
  first, bs 4 after). 1,536 would leave ~0 KV.
- A10 server start-up read the model from Lustre: 380 / 1,344 / 571 s over
  the first 3 cells (A40 ~150 s). The model is now staged to node-local
  `/tmp/hopt_hf_home` at job start (67 GB in 137 s; `grid.slurm`); job
  11844332 cancelled mid `h2-k6-b2` (-> `_killed1`), resumed as job
  11844920 (05:27 UTC; done cells kept). Cell run times on the A10: 1,103-
  2,134 s vs 590-1,471 s on the A40.
- **A40 grid DONE (03:07-11:17 UTC, 30/30 cells, 0 errors;
  `e1/grid_a40`, `e1/cmp_a40.json`).** Live LRU hit matches the sim within
  .01 in every non-thrashing cell (K6 bs4: .078 live vs .032 sim) and the
  live ratio matches the sim's. TPOT LRU -> H2 (ms), hit gain (pt):
  bs1 K1 33.07 -> 33.90 (+0.7), K2 30.57 -> 31.09 (+0.9), K3 30.94 ->
  31.29 (+1.2), K4 31.45 -> 31.58 (+1.2), **K6 35.02 -> 34.63 (+1.1)**;
  bs2 K1 60.89 -> 58.83 (+2.2), K2 60.61 -> 57.45 (+2.9), K3 62.30 ->
  58.18 (+3.6), K4 65.37 -> 61.03 (+3.6), K6 77.88 -> 70.79 (+4.8);
  bs4 K1 126.50 -> 116.93 (+4.8), K2 134.26 -> 113.07 (+8.9), K3 131.61
  -> 123.66 (+4.7), K4 203.42 -> 135.40 (+28.2), K6 279.81 -> 163.12
  (+43.3). Live gains = 0.46-0.95 x the sim's H2 recall-.7 gain (median
  ~0.69) and always between the sim's H1 and H2 recall-.7 gains. The
  decision flips where the table said: bs1 H2 loses at K1-K4 (-0.83 ->
  -0.13 ms), wins at K6 (+0.40); bs2/bs4 win at every K. Overhead
  (miss ms saved - TPOT saved) 0.6-1.3 ms bs1, 0.8-1.0 bs2, 1.9-4.5 bs4.
- **Collapse holds live on both GPUs** (`e1/gap_vs_ratio.png`): share of
  the LRU->OPT gap closed (OPT from the sim) falls with capacity / distinct
  experts per step on one curve for A40 and A10 cells (e.g. ratio ~2.0:
  A40 K3 bs2 .20, A10 K1 bs1 .19; ~1.2: A40 K3 bs4 .20, A10 K3 bs1 .25).
- A10 partial (11:20 UTC, 12/20 bs1-2 cells + 0/10 bs4): LRU hit matches
  the sim (.510/.508, .460/.456, .445/.445, bs2 thrash .001/.002). bs1 at
  10% flips the bs1 decision: K1 54.85 -> 52.13 ms (+4.1 pt), K3 56.61 ->
  52.41 (+6.1 pt), overhead only 0.1-0.2 ms (the side-stream drafts hide
  under the longer, miss-bound steps). bs2 K3 154.76 -> 105.45 (+36 pt).
  Job 11844920 continues (bs2, then bs4; ETA bs1-2 ~15:30 UTC).
- **A10 bs1-2 DONE (16:35 UTC, 20/20 cells, 0 errors; `e1/cmp_a10_b12.json`).**
  At 10% horizon-OPT (H2) wins at every K and bs 1/2. TPOT LRU -> H2 ms
  (hit gain pt): bs1 K1 54.85 -> 52.13 (+4.1), K2 54.99 -> 51.30 (+6.7),
  K3 56.61 -> 52.41 (+6.1), K4 65.67 -> 57.20 (+10.0), K6 100.16 -> 71.27
  (+33.1); bs2 K1 115.40 -> 109.15 (+9.1), K2 153.86 -> 104.16 (+39.2),
  K3 154.76 -> 105.45 (+36.4), K4 163.51 -> 115.06 (+34.2), K6 179.08 ->
  141.73 (+26.9). LRU hit = sim within .02 (thrash cells .001 live).
  Every live gain lies between the sim's H1 and H2 recall-.7 gains, as on
  the A40. bs4 cells started 16:35 (job 11844920).
- Theory given to the user (2026-09-30): LRU = threshold T on the reuse
  gap (Che; T >= C/D); horizon-OPT can rescue only T < G <= T+H, share
  q_H(T) = P(G <= T+H | G > T); heterogeneous per-expert reuse rates make
  the pooled gap a mixture of geometrics -> decreasing hazard -> q_H(T)
  falls with T; with non-increasing gap pmf, gain <= H/T <= H D / C.

### 2026-09-30 — 7F: offline prefetch estimate (user: "yes, estimate prefetch gain")
- `p7f_prefetch.py`: verify-mode replay (`p7b_sim.build`, 450 Stage 9
  requests) with a per-layer timeline: layer compute from the live-LRU fits
  (A40: 27.6 + 0.0136 refs + 0.271 misses + 0.05 K ms/step, max err 7 ms;
  A10: 31.1 + 0.0197 refs + 0.245 misses + 0.94 K, max err 4 ms — the miss
  cost equals the H2D test: loads are fully serial today), one H2D bus,
  demand loads before prefetch, forecast F(t) at layer lam, N(t) = V4's
  deeper drafts for t+1; horizon-OPT eviction; prefetch victims unpredicted.
- `p7f_calib.py` (real draft-only predictor, 164 held-out requests):
  precision .71 (next token), .61 (d2); its wrong guesses were used
  <= 11 tokens earlier 61% (uniform random 15%, recent-window 74%) ->
  calibrated noise = 78% recent / 22% uniform (`--noise mix`).
- Results (`phase7/f1/*.json`), TPOT vs LRU, calibrated, no forecast overhead:
  A40 30% K2: h2 -2.5 / -7.0 / -17.5% -> **h2+pf -17.4 / -19.5 / -26.4%**
  (bs 1/2/4); ideal+pf -44 / -42 / -45%. A10 10% K2: h2 -8.3 / -31.7 /
  -23.2% -> h2+pf -21.9 / -38.9 / -29.8%. K=2 stays best or near-best.
  bs1 A40 brackets: uniform noise -3.2%, recent -25.9%; in-layer share of
  the fixed cost .25/.75 -> -14.5 / -21.2%. Prefetch useful 60-76%, late
  waits 7-30 per step. Thrash cells (A10 bs2 K6, bs4 K2/3): ideal (whole
  next step, truth) prefetch churns the cache (worse than h2+pf) -> 7G
  bounds lookahead and never evicts predicted experts.
- 7F complete (54 runs). A10 bs4 K3/K4/K6 (ratio ~0.3-0.4): h2 worse than h1
  (-9.2 / -3.9 / -8.2% vs -14.9 / -14.0 / -13.1%), h1+pf best (-20 to -21%):
  with less than one step of demand cached, protecting/prefetching the next
  step displaces this step's experts (rule added to PLAN 7G risks).
- 7F drafter window (user: "what about prefetching while the draft layer is
  running?"; `tail*_*.json`, K2): no tail prefetch = identical to h2+pf
  (next-step candidates were already fetched inside the step's layers);
  next-step prefetch ONLY in the tail (+ the next step's layers before the
  new install) = identical too (A40 bs1 -17.5 vs -17.4%, bs2 -19.5/-19.5,
  bs4 -26.4/-26.4; A10 -21.9/-38.9/-29.8 both), even with a 2.9 ms tail
  (in-layer share .9: -21.4 vs -21.3%). h1+pf (no next-step forecast):
  A40 -13.8/-14.1/-18.6%, A10 -16.3/-30.9/-22.5%.
- 7F `--replace` (engine semantics: a new install drops the old block's
  prediction for this iteration; `replace_*.json`, K2): h2+pf A40 -17.2 /
  -19.0 / -25.8% (union -17.4 / -19.5 / -26.4), A10 -21.7 / -37.7 / -29.8%
  (union -21.9 / -38.9 / -29.8); prefetch useful fraction unchanged.

### 2026-09-30 — 7G implementation (user: "start implementation")
- `expert_cache.py` (uncommitted): `fc_prefetch_candidates` (pure: the
  next `ahead` layer-steps' predicted, non-resident experts from
  `HorizonOPTEviction._q1`, nearest first, wrap into the next iteration
  unless `allow_next` is off), `_FcPrefetchState` (per-layer idle-window
  EMA = entry-to-entry host time minus the layer's demand copies, decode to
  decode only; budget `s * window / ms_per_expert` after 3 samples; AIMD on
  a prefetch batch still in flight at the next layer entry; distinct
  experts per step for the ratio rule; stats), `_GlobalExpertCache.load(...,
  spare_predicted, done_event)` (prefetch victims only without a predicted
  tick, truncate instead of raising; own completion event so demand compute
  never waits on a prefetch through the shared lean event), wasted
  accounting (`fc_prefetch_unused` / `fc_prefetch_wasted`), hook in
  `iter_expert_waves` (entry timing after the routing readback; guard +
  used-count after pin, before the demand load; `_fc_prefetch` after the
  demand load, before the compute launch; skipped while graph-capturing),
  late count in `_wait_for_pending_prefetch`, `basic_stats["fc_prefetch"]`.
  Knobs: VLLM_EC_FC_PREFETCH, _SAFETY (0.8), _AHEAD (4), _NEXT_MIN_RATIO (0.5).
- `run_cell.py`: arm `V4p` = V4 + VLLM_EC_FC_PREFETCH=1.
- G0: 3 new tests (candidates vs a real installed block, window/budget/
  AIMD/ratio, spare_predicted truncation + wasted); offloader suite 216
  passed, replay 14 passed.
- **G1 (A40 GPU 1, validation, verify 2 / draft 6, 30%, `phase7/g1`):**
  V4p text == V4 at bs1 in every variant (2/2) and at bs4 when the schedule
  matched (4/4; a later bs4 run drew a different first prefill batch,
  12,832 vs 13,525 prefill refs -> texts differ, not a race). 0 errors;
  forecasts 1,569/1,570 installed, 0 violations. Guard: demand blocked on
  0.6% of decode layer-steps (G2 bound 2%), late (compute waited for a
  prefetch) 0.05-0.14%. First version: bs1 misses/token 60.6 -> 45.4 but
  TPOT only 33.84 -> 32.54 (-3.8%): host cost 0.227 ms/decode layer-step
  (0.18 in `load()`: full victim scoring + per-copy launches) = ~4 ms/token.
  Planning after the compute launch (knob VLLM_EC_FC_PREFETCH_POST) did not
  help (host-bound either way; copies start later: 48.2 misses/token,
  32.92 ms). Fast path: `_GlobalExpertCache.fc_prefetch_load` (no victim
  scoring; victims from a queue of the 128 least recently used unpredicted
  unpinned residents, rebuilt when spent or an iteration old, re-validated
  per pop), one `_foreach_copy_` per batch, dict residency for candidates:
  host 0.106 ms/layer-step (candidates 0.03, copy launch 0.058, queue
  0.004), TPOT 32.14 ms (-5.0% vs V4), prefetch used 57%. Microbench: stream
  context 11 us + fork record 7 us + ~13 us per expert (2 param copies).
  At bs1 the prefetch planning hides behind a layer's demand copies only
  while there are misses, so the better prefetch works the more host time
  shows. G3 validation sweep (bs 1/2/4, LRU K2 / V4 / V4p) running.
- **G3 validation (8 requests, 30%, `phase7/g3`, 1 block, 0 errors):** TPOT
  ms LRU K2 / V4 / V4p: bs1 30.83 / 31.47 / **29.91**; bs2 56.91 / 53.97 /
  **51.67**; bs4 115.24 / 98.97 / **97.26**. Paired per request (95% CI):
  V4p-V4 -1.57 [-1.91, -1.22] / -2.30 [-2.84, -1.76] / -1.71 [-1.94,
  -1.48]; V4p-LRU -0.93 [-1.57, -0.28] / -5.23 [-5.98, -4.49] / -17.99
  [-24.2, -11.7] (-3.0 / -9.2 / -15.6%). Text V4p == V4 8/8, 6/8 (bs2
  schedule differs by one step), 8/8. Misses/token V4 -> V4p 53.6 -> 41.3,
  68.2 -> 61.3, 75.9 -> 71.9. Prefetch used 54-57%; demand blocked 0.24-
  0.58% of decode layer-steps, late 0.1-0.4%; zero budget 0 / 15 / 51% of
  layer-steps (bs4 windows mostly taken by demand copies); host 0.106 /
  0.096 / 0.063 ms per layer-step. Offline 7F predicted V4p-vs-LRU -17 /
  -20 / -26%: the live gap is host cost (~1.8 ms/token at bs1), a smaller
  usable window (s = 0.8, 1.0 ms/layer measured) and a lower used fraction
  (55% vs 64-73%). First horizon-OPT variant that beats LRU at bs1.
- **G4 (user settings: safety 0.95, whole-forecast lookahead, prefetch may
  evict experts predicted for a later iteration than the target's;
  `phase7/g4`, validation 8 requests, 30%, V4 rerun as same-session pair,
  0 errors):** TPOT ms V4 / V4p: bs1 31.47 / **29.77**, bs2 53.99 /
  **50.94**, bs4 98.92 / **95.51**. V4p-V4 paired -1.69 [-2.17, -1.21] /
  -3.05 [-3.40, -2.70] / -3.41 [-6.43, -0.39]; vs G3 V4p -0.14 [-0.29,
  +0.01] / -0.73 [-1.08, -0.38] / -1.75 [-4.83, +1.33]; vs LRU (G3) -3.4 /
  -10.5 / -17.1% (G3 V4p -3.0 / -9.2 / -15.6%). V4 reproduces G3 within
  0.05 ms. Misses/token V4p 41.3 -> 38.2, 61.3 -> 58.9, 71.9 -> 71.2.
  Issued per decode layer-step 1.51 -> 2.25 (bs1), used 54 -> 47%; mean
  lookahead of candidates 10.8 / 3.8 / 2.0 layer-steps (budget goes
  nearest first). Predicted-victim evictions 0 and no-victim stops 0 at
  every bs: at 30% there is always an unpredicted resident, so the new
  victim rule never fired (it matters only at smaller caches). Host cost
  0.106 -> 0.173 ms per layer-step at bs1 (whole L x E scan + residency
  mask per layer-step; ~+1.1 ms/token), which eats most of bs1's miss
  saving. Demand blocked 1.03 / 0.82 / 0.40% (bound 2%), late <= 0.16%;
  bs1 `s` backed off to 0.78. Text V4p == V4 8/8, 8/8, 3/8: bs4 texts are
  identical until the first request completes (13 s); the closed-loop
  client's next request then joins at a different engine step in the
  faster run (prefill refs 33,554 vs 33,886, batch histogram differs) and
  later tokens diverge; a rerun reproduced the same schedule and texts
  (TPOT 95.90).
- **G2 priority check (nsys, `phase7/g2`, V4p G4 settings, 120 steps after
  warm-up; `p7g_profile.py`, new NVTX range `ec: fc_prefetch`):** every
  H2D copy labelled by the NVTX range of its API call. A demand batch is
  "blocked" when the copy ahead of it on the copy stream is a prefetch
  that ends after the demand was submitted and the demand starts right
  behind it (< 3 us). bs1: 3,529 demand batches, 34 blocked (0.96%),
  blocked time 10.8 ms = 0.16% of copy time; bs4: 4,265 batches, 26
  blocked (0.61%), 7.7 ms = 0.04%. Gate (<= 2% / < 5%) passed. Layer
  timelines: demand copies first, prefetch copies queued behind them
  (submitted ~200 us later, after the planning), finished before the next
  layer's first demand copy is submitted (the host submits it only after
  the routing readback, which waits for this layer's compute). One expert
  = 2 copies, ~162 + ~83 us. Demand submit -> GPU start p50 49 us (the
  fork wait on earlier compute), same as without prefetch.
- Test grid launched (user: "continue the plan"): A40 30% `phase7/g5`
  (LRU K2 / V4 / V4p, verify 2 draft 6, bs 1/2/4, test[0:24], 9 cells);
  A10 10% Gilbreth job 11855587 (`out/g5_c1024`, same cells), queued
  after the 7E bs4 job; Gilbreth `expert_cache.py` synced (old copy
  `hopt/expert_cache.py.pre7g`).
- **7E A10 bs4 DONE (job 11852531, 01:47 UTC 2026-10-01, 10/10 cells, 0
  errors; `e1/grid_a10_c1024/cells_b4`, `e1/cmp_a10.json`, chart
  `e1/gap_vs_ratio.png` redrawn with x from 0.27).** LRU thrashes at 10%
  bs4 (hit .000-.012 = sim). TPOT LRU -> H2 ms (hit gain pt): K1 285.59 ->
  188.40 (+36.9), K2 266.33 -> 200.21 (+29.3), K3 265.10 -> 208.64
  (+24.9), K4 272.81 -> 222.24 (+21.7), K6 291.58 -> 243.29 (+19.7):
  -34 / -25 / -21 / -19 / -17%. Every gain between the sim's H1 and H2
  (recall .7); share of the gap closed .59-.75 at 0.30-0.59 steps of
  demand, on the same curve as the other cells. Forecast overhead 5-7 ms
  per token (-3.8 at K1). So the full A10 table: horizon-OPT wins at every
  K and bs at 10%.
- **Test grid A40 30% DONE (`phase7/g5`, test[0:24], 9 cells, 03:03
  UTC; G4 settings).** TPOT ms LRU K2 / V4 / V4p: bs1 30.63 / 31.41 /
  **29.88**; bs2 60.63 / 56.68 / **53.57**; bs4 134.33 / 111.81 /
  **109.67**. Paired per request (95% CI): V4p-LRU -0.76 [-1.30, -0.21]
  (-2.5%) / -7.06 [-7.91, -6.22] (-11.6%) / -24.65 [-28.02, -21.28]
  (-18.4%); V4-LRU +0.78 (+2.5%) / -3.95 (-6.5%) / -22.52 (-16.8%);
  V4p-V4 -1.54 [-1.89, -1.19] / -3.11 [-3.26, -2.96] / -2.14 [-3.20,
  -1.08]. Hit V4 -> V4p .806 -> .862, .731 -> .764, .648 -> .661;
  misses/token 54.0 -> 38.3, 72.0 -> 63.0, 85.4 -> 82.4. Prefetch used 45
  / 54 / 56%; zero budget 0 / 11 / 80% of layer-steps (bs4: demand copies
  fill the windows); demand blocked 1.05 / 0.85 / 0.15%; host 0.179 /
  0.172 / 0.059 ms per layer-step; predicted-victim evictions 0. Text
  V4p == V4 24/24, 24/24, 16/24 (bs4 schedule). Confirms validation (G4)
  on held-out requests: prefetch makes horizon-OPT beat LRU at bs1.
  `EngineDeadError` in v4p-b1's log is the known SIGTERM shutdown race
  (also in g3 v4p-b1 and e1 h2-k3-b2), after all 24 requests finished.
- Note: the budget divides by the start-up calibration 0.323 ms/expert,
  but profiled copies take 0.245 ms/expert (G2): the effective safety is
  ~0.72, not 0.95 (candidate fix: EMA of measured prefetch copy time).
- **Bug: start-up copy calibration (A10 test grid, 2026-10-01).** A10
  v4p-b1 tied V4 (54.93 vs 54.95 ms): budget 0 on 97% of layer-steps,
  window mean -4.75 ms, because the budget used the start-up calibration
  1.109 ms/expert (A10 measures 0.25). Fix (PLAN decision log "live copy
  cost"): sampled timing events on demand copies, EMA. Suite 217 passed.
  A40 bring-up (`phase7/g1`, 2 x 256, bs1): 30% measured 0.284 ms/expert
  (start-up 0.311), TPOT 31.15 (V4 33.84), text 2/2; **10% (1,024 slots)
  V4 51.74 -> V4p 47.07 ms (-9%)**, misses/token 136.4 -> 110.0, text
  2/2, demand blocked 3.0% of layer-steps (2.0% at 30%), predicted-victim
  evictions still 0 at bs1. Gilbreth synced (03:28 UTC; A10 v4p-b1 moved
  to `_startcal`, rerun by the retry pass; v4p-b2/b4 not yet started);
  A40 test-grid V4p cells rerun (old ones `_startcal`).
- **A40 test grid, V4p rerun with the live copy cost (`phase7/g5`, 04:08
  UTC; old cells `*_startcal`).** TPOT ms LRU K2 / V4 / V4p: bs1 30.63 /
  31.41 / **29.25**; bs2 60.63 / 56.68 / **50.92**; bs4 134.33 / 111.81 /
  **102.07**. V4p-LRU paired -1.38 [-2.06, -0.71] (-4.5%) / -9.71
  [-10.67, -8.75] (-16.0%) / -32.25 [-34.70, -29.81] (-24.0%) (start-up
  calibration: -2.5 / -11.6 / -18.4%); V4p-V4 -2.16 / -5.76 / -9.74.
  Measured 0.298 / 0.283 / 0.290 ms per expert vs start-up 0.297 / 0.304 /
  0.333: small error, large effect at bs4 (zero budget 80% -> 0%: the
  error x ~10 misses per layer-step wiped out the window). Misses/token
  35.2 / 56.4 / 74.0 (V4 54.0 / 72.0 / 85.4); issued/layer-step 2.8 / 3.5
  / 4.8, used 46 / 57 / 65%. Demand blocked 1.81 / 2.81 / 3.21% of decode
  layer-steps (G2 count bound 2% exceeded at bs2/bs4), late 0.14 / 4.86 /
  7.64%; host 0.18-0.24 ms per layer-step. Text V4p == V4 24/24, 24/24,
  6/24 (bs4 schedule). Re-profiling bs4 for the blocked time (`g2/p_b4_live`).
- **G2 re-profile bs4 with the live copy cost (`g2/p_b4_live`):** 42 of
  4,265 demand batches blocked (0.98%; was 0.61%), 20.2 ms = 0.11% of copy
  time; demand submit -> GPU start p50 50 us, p99 388 us (was 64). Gate
  passed on the measured delay. The engine's counter (prefetch batch in
  flight at the next layer's entry) reads 3.75% here: it overcounts, since
  the demand copies are submitted only after the routing readback, by
  which time most such batches have finished. Late (compute waits for a
  prefetch it uses) 7.4% of layer-steps.
- **Test grid A10 10% DONE (Gilbreth job 11855587, 07:55 UTC; local copy
  `phase7/g5_a10`; V4p with the live copy cost; v4p-b1 rerun by the
  retry pass, old `v4p-b1_startcal`).** TPOT ms LRU K2 / V4 / V4p: bs1
  61.46 / 54.95 / **49.86**; bs2 172.67 / 113.77 / **106.42**; bs4 297.55
  / 224.00 / **218.44**. V4p-LRU paired -11.60 [-12.62, -10.58] (-18.9%) /
  -66.25 [-69.65, -62.85] (-38.4%) / -79.11 [-82.95, -75.26] (-26.6%);
  V4p-V4 -5.09 [-5.97, -4.21] (-9.3%) / -7.34 [-10.90, -3.79] (-6.5%) /
  -5.56 [-11.62, +0.51] (-2.5%, n.s.). Start-up calibration on the A10
  1.08 / 1.15 / 2.99 ms per expert vs measured 0.289 / 0.293 / 0.282.
  **The new victim rule fires here:** bs2 7% of prefetch evictions hit
  later-iteration predicted experts, prefetch stops for lack of a victim
  on 6.8% of layer-steps; bs4 57% and 73% (cache ~0.3 steps of demand:
  almost every resident is predicted for this or the next iteration),
  issued 0.68 per layer-step (bs1 3.05), used 72%. Demand blocked (count)
  2.6 / 4.0 / 0.5%, late 0.9 / 10.9 / 1.3%. Text V4p == V4 24/24, 9/24,
  7/24 (bs2/bs4 schedules). LRU thrashes at bs2/bs4 (hit .009/.006).
  `EngineDeadError` in v4-b2 / v4p-b4 logs = SIGTERM shutdown race after
  all 24 requests.

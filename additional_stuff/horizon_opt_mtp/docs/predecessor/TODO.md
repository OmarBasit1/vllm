# TODO — Horizon-OPT with live MTP forecasts

Mirrors PLAN.md (including Phase 6 baseline-speedup handoff, 2026-09-25). Signed off 2026-09-24. Phases 0-2 done (dcf8c0846). Phase 3 done 2026-09-25 (all gates pass). Phase 5c pulled ahead and done; its TPOT ladder was stopped by the user before results. Phase 4 awaits a user decision.

## Phase 0 — Branch + scaffolding (no GPU)
- [x] Create branch `horizon-opt-mtp` from `road-to-opt/predictive-eviction` (`b16cd94da`)
- [x] DO switch `VLLM_MTP_DRAFT_ONLY`: suppress drafts in `take_draft_token_ids`; assert `--no-async-scheduling`; `K_draft = H_model`
- [x] `publish_forecast` / `on_forecast` to the decode policy only; `ShadowEviction(primary, shadow)`
- [x] `VLLM_EXPERT_CACHE_BASIC_STATS_JSON` (no `_detailed_stats`): bucket hit/miss, observed decode-batch histogram, mixed-step fraction, freshness counters (drop, install lag, depth-0 usable, supersede, stall count)
- [x] Lifecycle bookkeeping (D8): req_id → (slot, generation); quarantine; finish/abort/preempt/resume; violation check; contributor removal from in-force + pending blocks
- [x] D11 event-log writer (`fc_publish` / `fc_drop` / `fc_install` / `fc_supersede` / `fc_rebuild`, ordered with step records; mask sidecar `.npz`)
- [x] Manifests: S9 validation (bring-up + tuning), S9 test (final only), warm-up (16, excluded) — `additional_stuff/horizon_opt_mtp/manifests/`
- [x] Gate 0: `py_compile`, `git diff --check`, existing `test_expert_cache.py` passes with knobs off

## Phase 1 — Forecast assembly + predictor (CPU only)
- [x] Model-card loader (H_model, T, n_hist); asserts T ≤ 16, 1 ≤ H_use ≤ T
- [x] Pure functions: capture reduction (layer-batched top-32 + top-8 splice), ring update, input assembly, predictor call, per-request top-M uint16 bit-pack, host OR over valid contributors
- [x] Proposer per-step hidden copy (row rule, D6); capture-row staging; `index_select` capture in `iter_expert_waves`
- [x] D7 machinery (code written; exercised by fakes now, GPU later): side stream FIFO; `hist_update` on every step; `forecast` graph per bucket only when decode requests exist and a D2H slot is free; N_BUF buffer sets with `ev_side_done` waits + stall accounting; 2 pinned slots; `.query()` install; side-stream `slot_reset`
- [x] Gate 1a: verify-trace-fed assembly == training caches exactly; predictor Δ = 0
- [x] Gate 1b-cpu: fp32 vs `example_io` < 1e-3 (hist5 PASS 3.05e-5; r13 PASS 3.43e-5)
- [x] Gate 1c: offline DO per-depth recall reference on validation-split draft-only twins (hist5 + r13 done; test twins only after the lock)
- [x] Gate 1d: lifecycle/ownership tests with simulated events (finish, abort, preempt+resume, reorder, mixed step, pure-prefill history update, short chunk, padding, violation rebuild + pending filter, quarantine vs pending graph, drop with history advancing)

## Phase 2 — Policy + replay (CPU only)
- [x] `HorizonOPTEviction` / `horizon_opt_lfu` (features incl. `freq`); next-tick maintenance (q1/q2 + `on_step`, PLAN refinements); install/rebuild; late install
- [x] D11 replay adapter (engine-exact `EngineReplay`, not `replay_sim_base.ReplayCache` — see PLAN refinements); counterfactual mask swap (predicted / truth / empty) keeping install and rebuild positions
- [x] Gate 2a: ordering, late install, rebuild, empty ≡ lru, truth ≡ Bélády (fits-in-block fixture), incremental == recompute, mixed-step publication vs selection, shadow returns primary victims
- [x] Gate 2b: replay vs `simulator_for_caching` ≤ 0.02 pp, residuals explained (exact with key ties; b≥2 residual = simulator block-order defect, see PROGRESS)
- [x] Gate 2c: synthetic event log reproduces a hand-computed victim sequence; shifting an install one layer earlier changes it

- [x] (extra, D7) CUDA-graph capture for `hist_update` / `forecast` (packed static buffers, scratch slot); validated only at Gate 3-pre
- [x] (extra) Cell runner `run_cell.py` (dry-run checked) and `report.py` (stats unit-tested) written ahead of Phase 3/4

## Phase 3 — Live bring-up (one GPU; validation requests only)
- [x] Qwen3.5 + cache TP=1 cap 3072 lru (`--no-enable-prefix-caching`, `--no-async-scheduling`) → + MTP → DO → A2f → A3 (hist5, K=8; r13 K=6 next)
- [x] (extra) live fixes: lifecycle ids from token-less steps; idle-step flush of trace/sidecar; startup retry for the pinning failure
- [x] (extra) `VLLM_MTP_FORECAST_DUMP` + `gate3b.py` (3-pre/3b/3c from one dump run)
- [x] Gate M: memory log + warm-up peak ≤ 44 GB; decide the high capacity (50%: peak 44,325 MiB at bs=4 with `--kv-cache-memory 5 GiB`)
- [x] Gate 3-pre: bf16 top-8 overlap ≥ 0.98; graph vs eager < 1e-6; `hist_update` vs CPU reference (hist5 + r13 PASS)
- [x] Gate 3a: text identity; 0 pool errors; 0 violations at bs=1 (30%: no-spec = A2 = A2f = A3; A3 at 20% / 30% / 50% identical)
- [x] Gate 3b: dump → offline re-assembly == live inputs; offline predictor == live; invariants (hist5 + r13 exact)
- [x] Gate 3c: live recall vs Gate 1c (> 0.02 → investigate; diagnostic) (|Δ| ≤ 0.004)
- [x] Gate 3d: live vs D11 replay ≤ 0.01 pp (hist5 + r13 exact)
- [x] Gate 3e: A2f − A2 ≤ 1% mean TPOT (+0.84%, CI [+0.78%, +0.89%])
- [x] Gate 3f: drop ≤ 1%, median install lag 0, depth-0 usable ≥ 0.95, stall ≤ 0.2%; if 3e/3f conflict → add A3s to validation (all 0 / 0 / 1.0 / 0 at bs=1 and bs=4; no conflict, A3s not needed)
- [x] A4 live truth source implemented (CPU-tested): `fc_route` carries pos + token; `build_truth_table.py` (A2f T-run trace → npz keyed by client tag + position); `TruthRuntime` (`VLLM_MTP_TRUTH_TABLE`, no drafter; divergence + untracked counted); `run_cell --arm A4 --truth-table`
- [x] Live A4 check: A2f T capture → table → A4 T run: 0 diverged, live hits = truth-mode replay of the capture exactly (1,686,662)

## Phase 4 — Experiments (one GPU; D10 protocol)
- [x] **Baselines first (user, 2026-09-26; only after the Phase 6 A1-fast lock):**
  A1-lru and A1-lfu x capacity {30%, 50%} x bs {1, 2, 4} on the locked A1-fast
  path, no prefetch; D10 cells (fresh server, warm-up excluded, serial, repeats);
  50% bs=4 with `--kv-cache-memory 5 GiB`. **Test split** (user, 2026-09-26) via
  `HOPT_TEST_BASELINES=1` (A1 arms only; A3 lock guard unchanged). Scheduled
  overnight after the lock: test[0:24], 3 blocks, 36 cells (`phase4/baselines`).
  DONE 2026-09-26 14:43: 36/36 cells, 0 errors; table in PROGRESS (current
  state). LRU < LFU TPOT in every config. A3 (locked) grid follows (Phase 5e).
- [x] Cell runner: fresh server, warm-up + snapshot, L/T, serial, numactl (`run_cell.py`; startup retry, warm-up cap 256, `--mem-poll`); block-randomised sweep orchestrator `run_sweep.py` (seed + order recorded, resumable)
- [ ] Validation @30%: A3 H_use {1,2,4,7} × M {8,16} (+ A3s if needed) + A1 lru × bs {1,2,4}; prefill ablation (lfu, lru)
- [ ] Lock best A3 in PROGRESS.md (30% only; reused unchanged at other capacities) before any test-split request
- [ ] Test @30% bs=1: A1 ×3, A2, A2f, best A3, A4, A4r, A5 — live, 3 L repeats + T for A2f/A3/A4
- [ ] Test @30% bs=2/4: A1 ×3, A2, A2f, best A3, A4 live; A4r/A5 replay-only
- [ ] Test @20% and Gate-M high capacity: best A3 vs A1 lru
- [ ] Counterfactual replays on every A3 T run
- [ ] Report: live vs simulator; prediction loss/gain (counterfactual); A4/A4r/A5 references; overhead ladder; freshness; observed batch; tracing overhead; paired CIs; verdict

## Phase 5 — Later (separate go-ahead each)
- [ ] 5a verified speculative decoding (next after Phase 4)
- [ ] 5b prefetch from depth-0 forecast
- [ ] **5c drafter CUDA graphs under an eager target — pulled ahead of Phase 4 (user, 2026-09-25)**
  - [x] profile the drafter step: 19.9 ms wall = 13.9 ms kernels (10.9 ms lm_head GEMV) + ~6 ms launch overhead; graphs remove ≤ ~6 ms (PROGRESS). Awaiting user decision.
  - [x] graphs for the drafter while the target stays eager; drafts + hiddens identical to eager (piecewise, eager backend; 19.8 → 14.2 ms/call; 1,119/1,119 iterations bit-identical; AOT-hash hot-path fix in decorators.py)
  - [ ] re-run the ladder A1-lru / A2g / A2fg / A3g at bs=1, 30% — **stopped by the user during its first cell**; rerun `run_sweep.py phase5c/plans/ladder_graphs_b1.json` (delete partial `b0/A1-lru`), then decide Phase 4 with the user


## Phase 5d — Further overhead reduction (implementation started 2026-09-25, "execute 5d")

Planned 2026-09-25 as a handoff; the user then said "execute 5d" (same day).
Methods and gates are in PLAN.md, Phase 5d; results in PROGRESS.md.

- [x] Inspect current drafter, live forecast runtime and exported r13; separate
  measured costs from unmeasured opportunities and record dependency constraints.
- [x] **O0 first:** short validation CPU/GPU attribution with graphs enabled;
  separate predictor inference from the complete +1.10 ms forecast path
  (nsys A3g bs=1: `run_cell --run-type P`, `profile_attr.py`; PROGRESS "Phase 5d")
- [x] (extra, from O0) **O12:** early sampled-token D2H so bookkeeping stops
  waiting for the drafter; layer-0 wait keeps install lag 0 (PLAN O12).
  A3g bs=1: identical text/hits/forecast counters, TPOT -2.59 ms (-2.0%)
- [x] **O1:** bypass unused DO draft-ID host copies/events after consumer audit
  (`VLLM_MTP_DO_SKIP_DRAFT_D2H`; measured bundled with O12).
- [x] **O2:** active-row/pure-decode history reduction graphs; retain prefill path
  (`VLLM_MTP_FORECAST_HIST_ACTIVE_ROWS`; Gate 3b exact; saves 13-43 us side-stream GPU).
- [~] **O3:** install cost trimmed (`_recompute` 141 -> 75 us, bitwise-equal);
  pinned-staging/event reuse not done: after O12 that host work is hidden in the
  layer-0 wait window.
- [-] **O4:** measured, not adopted: ~20 us of side-stream GPU and not bit-exact
  at H_use=1 (head GEMM shape change, max |dlogit| 0.25).
- [-] **O5, profile-dependent:** not pursued: after O12 the forecast's GPU time
  is off the critical path (no-wait cell: no TPOT change), history encoder 0.11 ms.
- [-] **O6, profile-dependent:** not pursued, same reason (predictor 0.87 ms, hidden).
- [-] **O7, profile-dependent:** measured: best Triton GEMV 611 vs cuBLAS 561 GB/s
  (<= ~0.9 ms/token at bs=1) but never bit-equal -> numerical variant only, not
  adopted; proposal-loop graphs not justified (drafter is GPU-bound, not host-bound).
- [ ] **O8, separate scope decision:** draft-only compressed head or shortlist;
  separate weights from target, measure disagreement/recall and real speedup.
- [ ] **O9, separate scope decision:** refresh every 2/3 iterations with aged
  blocks, continuous history and audited MTP KV catch-up; then adaptive refresh.
- [ ] **O10, conditional:** overlap history with drafting; broader drafter/target
  overlap only after shared-state and freshness analysis.
- [ ] **O11, research/out of scope:** smaller or no-drafter DO predictor;
  retraining/distillation requires a scope decision (5a remains separate).
- [x] Validate each accepted exact-path method with existing parity/lifecycle
  gates and short matched L cells (CPU tests 201 passed; Gate 3b exact bs=1/4;
  A3g/A2g off-vs-on: text, decode hits and forecast counters identical;
  install lag 0, freshness unchanged). Memory not re-measured (no new GPU
  buffers except `hist_b` graphs on the shared pool).
- [ ] Full ladder with the 5d defaults (fresh directory) -- waiting on the user,
  together with the O8/O9/O10 scope decision (PLAN "Execution status").

Do not shorten K merely by lowering H_use or skip draft_6's projection: r13's
all-to-all attention consumes all six token priors. Do not silently reclassify
approximate methods as exact. The stopped ladder remains stopped for this task.


## Phase 6 — Baseline speedup (executing since 2026-09-25, "execute plan phase 6")

User requested a plan for other agents. PLAN Phase 6 defines A1-base/A1-fast,
ordered methods B0-B9, work packages 6a-6e and correctness/performance gates.
This phase targets no-speculation LRU inference before further MTP work.

- [x] Read updated 5d results and inspect LRU routing, cache control, transfers,
  publication, timing and wave execution; document evidence and limitations.
- [x] **6a / B0:** profile A1 alone with low-overhead GPU timeline and separate
  CPU attribution; distinguish CPU execution/wait/descheduling, PCIe and idle.
  Establish fixed-config A1-base and captured-step correctness fixtures.
  Done: A1-base L (113.28 ms, reproduces 5d A1), schedstat (never descheduled),
  host NVTX attribution, GPU intervals (23 complete steps: GPU idle 76%,
  compute/copy never overlap), py-spy buckets, routing-trace fixture
  (`b0/A1base_T_b1/trace.jsonl`). nsys deadlocks ~93 steps into A1 captures.
- [x] **6b / B1:** (exact; `VLLM_EC_LEAN`; -5.48 ms alone) lean fixed-waves/no-prefetch path; suppress unused timing,
  prediction and stats scaffolding while retaining dependency events/counters.
- [x] **6b / B2:** (exact; `VLLM_EC_ROUTE_PINNED`; noise alone, ~-1.9 ms with B3) persistent pinned B*8 routing readback + CPU unique/sort for
  small decode batches, preserving needed order and prefill fallback.
- [x] **6b / B3:** (exact; `VLLM_EC_STATIC_MAP`; -13.50 ms alone) persistent map staging/upload and prebound pool views;
  remove per-wave tensor allocation/rebinding with completion-safe ownership.
- [x] **6b / B7 (placement):** schedstat: EngineCore main thread never descheduled
  (0.04 s run-queue wait in 737 s) -> no placement change. Original item: verify NUMA/affinity/thread placement; benchmark only changes
  supported by CPU samples (numactl is already in use).
- [ ] **6c / B4:** if material, specialize/native-batch LRU metadata operations;
  preserve global policy, tick ties, victims and generic fallback.
- [~] **6c / B5:** prototype one-layer GPU segment capture around CPU cache
  decisions, then extend decode buckets with eager fallback and parity gates.
  Implemented via vLLM piecewise graphs split at new `vllm::moe_forward(_shared)_out`
  ops (`VLLM_EC_TARGET_GRAPHS`, `run_cell --target-graphs`; eager compile backend).
  Matched bs=1: B5 -30.83 ms exact; + B5b (expert-compute graphs,
  `VLLM_EC_MOE_GRAPHS`) -26.38 ms more, exact; full stack 40.91 ms (-63.5%).
  bs=2/4 and memory (Gate M) running.
- [x] **6c / B6:** reduce per-expert copy submission (profile-directed): tested, rejected (see below).
  - [-] waves=2/adaptive overlap: dropped (user, 2026-09-26: ignore waves=2).
- [ ] **6d / B7:** reduce remaining dispatch/scheduler costs; optional no-spec
  async scheduling experiment with deterministic-step validation.
- [ ] **6d / B8, conditional:** GPU cache metadata/all-hit progression plus
  native miss service only if per-layer host decisions still dominate.
- [x] **6e / B9:** combine winning changes, 3 paired randomized validation
  blocks, throughput tradeoff sweep, memory checks and reproducible A1-fast lock.
  Done: bs=2/4 (bs=4 exact under deterministic batching), Gate M 50% PASS;
  lock (`6e/lock_b1`, 3 blocks, all exact): 113.17 -> 41.02 ms, -72.14 ms
  [-73.49, -70.80], -63.8%. A1-fast = B1 B2 B3 B5 B5b (`phase6_fast.json`).
- [x] **6c / B6 copy submission:** implemented, exact (`VLLM_EC_FOREACH_COPY`);
  ABBA 2026-09-26: +0.23 / -0.03 ms (no gain) -> rejected, default off; not in
  the A1-fast lock.
- [~] Reassess shared optimizations and forecast overlap before the next MTP
  comparison; do not compare optimized arms against a historical slow baseline.
  -> Phase 5e below.

Preserve the uncommitted 5d changes. Initial baseline keeps 30% capacity,
bs=1, waves=1, decode LRU/prefill MRU and no MTP/predictor/prefetch; bs=2/4
follow. No runtime changes or GPU jobs were launched by this planning task.

## Phase 5e — Horizon-OPT overhead on the Phase 6 stack (started 2026-09-26)

- [x] PLAN review of 5d against A1-fast (decision log + PLAN "Phase 5e").
- [~] **E1** forecast arms on the Phase 6 stack (exact):
  - [x] split ops only for expert-cache-managed MoE layers
    (`MoERunner.enable_out_ops`, called from `wrap_modules`);
  - [x] draft-only + target graphs: `uniform_decode_query_len = 1`;
  - [x] B1 lean under horizon-OPT/shadow: CPU+CUDA equivalence test
    (`test_phase6_fast_paths_match_original_forecast_policy`);
  - [x] live bring-up A3g `--phase6 fast`: vs A3g eager text 8/8, decode
    hits/misses and forecast counters exact; 126.45 -> 55.28 ms. Gate M at
    50% via the A3 grid's a3-c5120-b4 cell (memory poll).
- [x] **E2** overhead ladder A1-fast / A2g / A2fg / A3g (all `--phase6 fast`,
  bs=1, 30%, validation) + py-spy/nsys attribution of A3g-fast.
  Ladder done: 41.28 / 53.01 / 56.26 / 55.28 ms (drafter +11.7, forecast
  path ~+3.2, eviction gain -0.9). nsys profiles done (A3g/A2g fast): the
  per-layer forecast hook costs ~+3.5 ms host (profiled) on the critical
  path. py-spy fails on forecast arms (engine process lost at startup).
- [x] **Horizon-OPT baselines** (user, 2026-09-26: before optimizations):
  DONE 17:49 (table in PROGRESS 5e). A3 < LRU only at 30%/bs=4 (-4 to -5 ms);
  +10 to +15 ms elsewhere. Gate M FAIL by 171 MiB at c5120-b4 (KV 5 GiB is
  oversized; 4 GiB would fit; needs a decision before more 50% A3 cells).
  A3g locked as-is, `--phase6 fast`, test[0:24], cap 3072/5120 x bs 1/2/4,
  1 block (`phase4/plan_a3.json`, `phase4/run_a3.sh`, log `phase4/a3.log`,
  summary `phase4/a3.summary`, GPU memory poll `phase4/a3_mem.txt` for
  Gate M). Starts after E1/E2; stops unless A3g fast == eager (exact).
- [ ] **E3** exact reductions chosen from E2 (knob per change; after the
  baselines + latency analysis are reviewed with the user). -> superseded by
  the user's proposals S1-S4 below.

### Phase 5e proposals (user, 2026-09-26) — APPROVED ("execute 5e"), executing
- [~] **S1** routing capture off the host (exact). Changed approach (router
  GEMM runs inside the MoE op, not the target graph): per-layer tensor
  references + one stacked copy per step (`VLLM_MTP_CAPTURE_STAGED`). CPU
  test + live dump (1,500 iterations) bit-exact. Timed cells bs=1/4 running.
- [x] **S2** measured 2026-09-27, NEGLIGIBLE (plan rule > ~0.5 ms): S2a ~0
  under S3 (install ~0.25 layer earlier, no TPOT effect); scoring trims
  ~0.05-0.1 ms (horizon-OPT policy host +0.67 ms/iter total). Not built.
  Was: **S2a** draft-independent predictor stages beside the drafter +
  cheaper horizon-OPT scoring (exact); expect -0.3..-0.6 ms.
  (S2b next-token-only early prediction = S4 stage A; needs S3.)
- [~] **S3** (implemented; attempt 1 text 2/8 -> workspace + freed-block
  fixes; attempts 2-4 HUNG / text 2/8 -> ROOT CAUSE: drafter and target
  graphs captured on one stream share the cuBLAS workspace; fixed with a
  unique drafter stream (capture + run) and unique forecast stream;
  VALIDATED `phase5e/s3d/`: bs=1 text 8/8 x2 + checksums bit-identical,
  TPOT -3.9/-4.3 ms; bs=4 -8.6 ms; Gate M 50%/bs4 fails by 363 MiB (KV 5 GiB);
  profile: remaining = drafter host enqueue ~7 ms + contention ~3 ms.
  [x] **S3-loop** (user 2026-09-27): whole 6-step proposal loop as one CUDA
  graph per decode batch size, `VLLM_MTP_DRAFTER_LOOP_GRAPH`; gates: text
  8/8, drafts vs eager, TPOT vs S3 bs=1/4, profile host draft time.
  Done: bit-exact drafts, text 8/8 x2, bs=1 -1.1/-1.6 ms, bs=4 -1.8 ms vs S3.
  Gate M 50% skipped (user 2026-09-27). Profile: host draft 7.2 -> 2.2 ms,
  route wait +2.4 ms (contention) -> DONE.
  [x] **Stream priority** (user 2026-09-27) DONE: exact, ineffective (bs=1
  -0.12 ms x2, bs=4 within drift, LRU control -0.06, route waits unchanged);
  not locked, `VLLM_MTP_STREAM_PRIORITY` default off (set in
  `Worker.init_device`; the target had always run on the legacy stream).
  The bs=4 -9.9 ms / hit .81 cell was one diverged request's text (repeat:
  hit .7678, same schedule); the checksum "race" was a warm-up snapshot
  artifact (compare totals). `phase5e/s3f/`.
  Original plan items: bs=1
  checksum race check + TPOT, bs=4 pair, Gate M 50%, nsys) drafter +
  predictor on a side stream, next step starts at once,
  forecast installs mid-iteration (not exact; own arm); input snapshots,
  `record_stream`, optional full proposal-loop graph;
  `VLLM_MTP_DRAFTER_SIDE_STREAM`; expect fixed cost ~15 -> ~3-5 ms.
- [x] **S4** NO-GO (user 2026-09-27 "check S4"): ceiling (layer-0 install vs
  S3-loop's lags, replay) 0.048 pp / ~0.04 ms bs=1, 0.148 pp / ~0.39 ms bs=4
  for a perfect stage A vs ~0.2-0.4 ms cost. Not built.
  Was: two-stage forecast = S3 + stage A early block at layer 0
  (A0 previous block / A1 shifted previous drafts / A2 placeholder drafts /
  A3s one MTP step) + stage B full update mid-iteration;
  `VLLM_MTP_FORECAST_TWO_STAGE`.
- [x] **X1** replay `--install-delay-layers N`: fast-stack T runs keep 93%
  (bs=1, delay 15) / 97% (bs=4, delay 6) of the eviction gain -> S3 go; S4's
  stage A can recover <= 7% / 3% -> deprioritized.
- [ ] (found) mask sidecar: last part truncated at shutdown; loader assumes
  NUM_KEYS-long entries (breaks on per-request `r` entries at bs>1).
- [x] **X2** (closed by the S4 ceiling) DO draft acceptance (bs=1, 1,444 samples): draft_1 0.87, chain
  1..6 0.87/0.71/0.55/0.41/0.32/0.24. Stage-A recall/replay pending; S4's
  benefit is bounded by X1 (<= the late-install loss).
- [x] **X3** contention microbench: target +0.61 ms (bs=1) / +1.07 ms
  (bs=4), drafter +0.3 / +0.5 ms when overlapped.
- [ ] Decision points: S1 first; X1+X3 -> S3 go/no-go; X2 -> S4 go/no-go;
  new arms keep their own names; test-split grid only after a new
  validation-decided best-A3 lock; Gate M for every variant.
- [x] **Final 30% test grid** DONE 20:57 (bs1 +7.6 ms / bs2 +1.5 / bs4 -15.9
  vs LRU; PROGRESS) (user 2026-09-27 "do final runs for 30% cache
  for now"): best-A3 lock `A3s3` (A3g + S1 + S3 + S3-loop) vs same-session
  A1-lru, test[0:24], bs 1/2/4, 2 blocks (`phase5e/final30/`). 50% waits for
  the KV-size decision.
- [ ] **E4** measured tradeoff for O8/O9/O10 (user decision).

## Phase 7 — Verified speculative decoding (user 2026-09-27; PLAN "Phase 7")
- [x] 7A-0 offline LRU-verify estimate (gate PASS; PROGRESS 7A) (simulator, Stage 9 verify traces, K
  1..8, 30/50%, bs 1/2/4) -> go/no-go for 7A engine work
- [x] 7A-1 engine: verify arm, real prefill/decode bucket, B(1+K) fast-path
  sizing, stats (+ CPU tests)
- [x] 7A-2 bring-up gates PASS: K=2 bs=1 -24.8% (`phase7/a2`)
- [x] 7A-3 K sweep, prefill MRU (`phase7/a3`): stopped at 18/21 (session ended overnight); user 2026-09-28: not resumed
- [x] 7A-3p K sweep, prefill LRU (`phase7/a3p`): best K bs1 2 (-24.5%), bs2 2 (-11.9%), bs4 1 (-6.6%)
- [x] 7B-0 offline: PASS at bs 2/4, ~break-even at bs 1 (`phase7/b0`); H8 verify predictor works with a K-step drafter (top-8 union recall .67-.71)
- [x] 7B-1 engine V1 (arm `V3`, CPU tests pass)
- [x] 7B-2 bring-up + validation (`phase7/b2`): V3 ties at bs1, -1.3..-3.7 ms bs2, -11.3 ms (K2) / -54 ms (K4) bs4
- [-] 7A-4 / 7B-3 final 30% test grid: skipped (user 2026-09-28)
- [x] 7B gate variants V3g / V3gb (75% availability gate, +base-token experts): slower than V3 at all bs; threshold tests dropped (user)
- [x] 7B V4 draft 6 / verify 2 / background drafts 3-6 (`phase7/b4`): vs V3 K2 +0.56 / -1.64 / -9.32 ms (bs 1/2/4); vs AR -23 / -16 / -17%
- [x] 30% test grid for the user table (2026-09-29, `phase7/test30`, done 05:50 UTC): TPOT LRU K2 / V3 K3 / V4 = bs1 30.6 / 30.9 / 31.4, bs2 60.6 / 60.1 / 56.7, bs4 134.2 / 122.8 / 111.4 ms
- [x] 7C bs=1 / capacity analysis (offline `phase7/c1` + live `phase7/c2`): gain depends on capacity per step of demand; bs1 gains at 10-15%, bs2 ties at 45%
- [~] **7G forecast-driven prefetch** (approved 2026-09-30): G0/G1/G3 done (V4p -3.0/-9.2/-15.6% vs LRU); G4 = safety 0.95 + whole-forecast lookahead + later-iteration predicted victims (user) DONE: -3.4/-10.5/-17.1% vs LRU; victim rule never fired at 30%; host 0.17 ms/layer-step; G2 PASSED (blocked 0.96% / 0.61% of demand batches bs1 / bs4); test grid A40 DONE (live copy cost: V4p vs LRU -4.5 / -16.0 / -24.0%), A10 DONE (V4p vs LRU -18.9 / -38.4 / -26.6%; vs V4 -9.3 / -6.5 / -2.5% n.s.)
- [x] 7E live check of the K x bs table (user 2026-09-30, overnight): A40 30% grid DONE (30/30, collapse + decision confirmed; PROGRESS 7E); A10 10% grid DONE 30/30 (H2 wins at every K and bs; bs4 -17..-34% TPOT); `e1/cmp_a10.json`

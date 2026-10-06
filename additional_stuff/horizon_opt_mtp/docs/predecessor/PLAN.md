# PLAN — Horizon-OPT expert eviction driven by live MTP forecasts (vLLM, real GPU)

Status: **SIGNED OFF 2026-09-24** ("execute plan"). First written 2026-09-24
and revised three times that day (see "Decision log"). Implementation of the
GPU-free phases (0-2) started 2026-09-24; GPU phases wait for a free A40.

## Goal

Run horizon-OPT expert-cache eviction inside the real serving engine. It uses the
trained MTP expert-routing predictor from `agents/agents_MTP_pred/` as its future
knowledge, and serves `Qwen/Qwen3.5-35B-A3B` on one A40 with most experts
offloaded to CPU. Then measure what the simulator could not: whether its hit-rate
gains survive live, and what they are worth in TPOT, TTFT and throughput once the
cost of drafting and prediction is paid.

The question to answer: at 30% capacity and batch 1/2/4, does live MTP-forecast
horizon-OPT beat LRU (and the best training-free policy) on decode hit rate
**and** latency? And how much of the ideal-forecast gain does the trained
predictor keep?

## Decision log

**User, 2026-09-30 ("start implementation"):** Phase 7G plan approved as
written (budgeted forecast prefetch behind demand copies, AIMD guard,
unpredicted-only victims, drafter window, replace semantics, next-iteration
targets off below 0.5 steps of demand).

**User, 2026-09-30 ("verify that the K / bs1 / bs2 / bs4 table is
generalizable ... run tests on the A40 ... and on the A10 ... on gilbreth
through slurm ... overnight"):** 7E = live check of the 7C-2 table
(`phase7/e1`). Arms per (K, bs): `V1-lru` (verify K) vs `V4 --verify-k K
--k-draft min(2K+1, 8)` (the table's 2-step horizon-OPT; drafts past K +
forecast on the side stream; K=4 covers 4/5 of step 2, K=6 only 2/7 of it,
so K=6 sits between H1 and H2). K 1/2/3/4/6 x bs 1/2/4, test[0:24], 1
block. A40: 30% (3,072 slots), GPU 1, seed 91. A10 (Gilbreth, `ychu`,
partition a10): the largest capacity that fits V4 K6 bs4 (memory probe
first), same cells; env copied (conda env + CUDA 12.9 cudart/nvrtc + repo
working tree + H8 verify predictor) to `/scratch/gilbreth/obasit/hopt`.
Predictions: `p7c_horizon_capacity.py` at 5-30% with H1/H2 recall .7
(`e1/sim`); miss cost measured per machine (`p7e_h2d_bw.py`).

**User, 2026-09-29 (why horizon-OPT barely helps at bs=1; does capacity
explain it):** 7C = offline horizon/capacity sweep (`p7c_horizon_capacity.py`)
+ 6 live validation cells (LRU K2 vs V4 at bs1 10%/15%, bs2 45%; 50% did
not fit with V4).

**User, 2026-09-29 ("do 2 blocks", on the offer to run the table settings
on the test split):** LRU K2, V3 K3 and V4 (draft 6, verify 2, background)
run on test[0:24] at 30% capacity, bs 1/2/4, 2 blocks, prefill LRU
(`phase7/test30`). No one-token reference in this grid; the table's test
columns come from the earlier final30 run.

**User, 2026-09-29 ("actually drop the threshold test. it would seem that a
constant verification of 2 for horizon OPT drafting 6 tokens is a very good
point" ... "run in the background, ie 2 are generated and then the next
iteration is started while the other 4 drafts are done in the
background"):** threshold tests stopped (V3gb2 bs=1 done, rest stopped).
New arm `V4`: the drafter drafts 6 per step, the target verifies the first
2; drafts 3-6 and the forecast run on a side stream while the next target
step runs (scheduler gets drafts 1-2 as soon as draft 2 is sampled). The
engine is configured with 6 speculative tokens (KV lookahead covers all 6
draft positions) and hands the scheduler 2. Forecast depths 0-2 -> next
step, 3-5 -> the step after, 6 -> the one after that; it installs during
the next step (no layer-0 wait). Validation K_verify=2 at bs 1/2/4 vs V3 K2
(`phase7/b4`).

**User, 2026-09-29 ("stop the current test. let us tweak things a bit.
make the threshold 50% for the first two draft tokens while 75% for the
rest of the tokens"):** V3gb stopped after bs=2 and bs=1 (bs=4 cut short,
discarded). New arm `V3gb2` = V3gb (base-token experts count as
available) with per-depth thresholds 0.50 / 0.50 / 0.75 / 0.75
(`VLLM_MTP_VERIFY_GATE=0.5,0.5,0.75`, last value repeats). K=4, bs 1/2/4
(`phase7/b3/cells_k4b2`).

**User, 2026-09-29 ("does the 75% resident check also include the experts
that will be used in the base token for the next iteration (which may or
may not be resident)? if these are not included then add a check for them
and redo experiments"):** they were not included (only experts resident at
the end of the step counted). New arm `V3gb` = V3g where a draft's predicted
experts count as available if resident OR predicted for a base token of the
next step (depth 0 of every decode request in the batch: all base rows run
in the same forward, so their experts load anyway; bs=1 = the request's
own). Knob `VLLM_MTP_VERIFY_GATE_BASE=1`. User confirmed the batch union ("it should count all requests base tokens, because all of those will definitely be brought into memory"). Redo K=4 at bs 1/2/4
(`phase7/b3/cells_k4b`); V3g results kept.

**User, 2026-09-28 ("you dont need to run a K sweep as the threshold
should make a variable K in itself. so only check K=4 for all 3 batch
sizes"):** V3g runs K=4 only (the gate picks 0..4 drafts per request and
step), bs 1/2/4 (`phase7/b3/cells_k4`, `plan_k4.json`); the 12-cell plan
was stopped after its first cell (v3g-k4-b2, kept).

**User, 2026-09-28 ("could you test a variant of horizon OPT with
verification: do verification only for those drafts that have more than 75%
of experts available (expert availability is predicted by the expert
predictor); if we are verifying k tokens and only the ith token (i<k) does
not have 75% experts available in the cache already, then don't verify
tokens from i to k, only 0 to i-1"):** arm `V3g` = V3 + gate. After each
step's forecast (H8 verify predictor, top-8 per token and layer), per
decode request and draft depth i = 1..K: fraction of draft i's predicted
experts resident in the GPU pool at the end of the step; the first draft
under 0.75 and all later drafts are dropped before the drafts go to the
scheduler (the bonus row always runs); dropped depths are cleared from the
forecast. Knob `VLLM_MTP_VERIFY_GATE` (0 = off). Validation cells K
2/3/4/6 x bs 1/2/4 vs V3 / V1-lru at the same K (`phase7/b3`).

**User, 2026-09-28 ("skip 7A-4 / 7B-3"):** the final 30% test grid for
verified drafts is not run; `phase7/final30v` was stopped during its first
cell (no results). Phase 7 conclusions rest on the validation cells.

**Agent, 2026-09-28 (per the approved Phase 7 plan, 7A-4 / 7B-3, and the
user's "if 7B is feasible also run tests for it"):** validation-decided
locks for the final 30% test grid (`phase7/final30v`, test[0:24], 2 blocks,
prefill LRU): V1-lru K2 at bs 1/2, K1 at bs 4 (7A-3p best K); V3 K2 at all
batch sizes (7B-2: best or within 0.01 ms of best at every bs); same-session
A1-lru reference. `HOPT_BEST_A3_LOCKED=1` admits V3 to the test split.

**User, 2026-09-28 ("skip the prefil MRU runs and continue with the LRU
prefill runs"):** the MRU-prefill K sweep (`phase7/a3`) stays at 18/21
cells (the session ended overnight; ar-b4, v1-k3-b1, v1-k2-b2 not run and
not resumed). The LRU-prefill sweep (`phase7/a3p`) starts now.

**User, 2026-09-28 ("yes get started on 7B-0. also, the current prefill
policy is MRU, how about changing it to LRU as well. so redo the 7A results
with it. i leave you with these tasks overnight. if 7B is feasible also run
tests for it overnight. I will require a report in the morning"):**
(1) start 7B-0 (offline, CPU) now; (2) redo 7A with the prefill-bucket
eviction policy LRU instead of MRU (`run_cell --prefill-policy lru`, same
knob as `--expert-cache-eviction-policy-prefill`; the AR reference is rerun
with it too so pairs stay same-policy); the MRU results are kept as the
record they are; (3) if 7B-0 passes its gate, implement 7B-1 and run its
gates / validation cells overnight; (4) a morning report (published page).
GPU order overnight: finish the MRU sweep -> LRU-prefill sweep -> 7B cells
-> 7A-4 final grid as time allows (serial, GPU 1).

**User, 2026-09-27 ("execute part a, sweep till K=6 only"):** execute 7A
(7A-0..7A-4) with K in {1,..,6}; 7B waits.

**User, 2026-09-27 ("phase 7: add support for also varifying the draft
tokens. first part would just be doing it with LRU, second part would be to
do it with horizon OPT"):** new Phase 7 = verified speculative decoding (the
old Phase 5a, extended). 7A: MTP spec decode (target verifies the drafts)
with the LRU expert cache on the A1-fast stack. 7B: horizon-OPT with
verified drafts. Planned below ("Phase 7"); offline estimates gate each part
before engine work.

**User, 2026-09-27 ("do final runs for 30% cache for now"):** lock the
Phase 5e best A3 (validation-decided) and run the final test-split cells at
30% only; 50% waits (its KV-size decision is still open). Lock = arm
**A3s3** = A3g + S1 (`VLLM_MTP_CAPTURE_STAGED`) + S3
(`VLLM_MTP_DRAFTER_SIDE_STREAM`) + S3-loop (`VLLM_MTP_DRAFTER_LOOP_GRAPH`),
`--phase6 fast`, predictor r13 as locked. Stream priority, S2, S4 rejected.
Grid: test[0:24], cap 3072, bs 1/2/4, A3s3 and a same-session A1-lru
reference, 2 blocks, block-randomised (`phase5e/final30/`); compared also
with the Phase 4 LRU/LFU (3 blocks) and old A3g test cells.

**User, 2026-09-27 ("check S4 as well"):** evaluate S4 (two-stage forecast)
by its decision point (stage A must clearly beat A0 in replay). Done with
the upper bound instead of per-candidate masks: even a perfect stage A
recovers <= 0.04 ms/step (bs=1) / <= 0.39 ms/step (bs=4) at S3-loop's
install lags, below its own cost -> no-go (PROGRESS 5e "S4 check").

**User, 2026-09-27 ("complete both Drafter stream priority and S2"):** after
S3-loop (bit-exact, -1.1..-1.8 ms; profile: host draft 7.2 -> 2.2 ms but the
target's route waits +2.4 ms from GPU contention). Two items, in order:
(P) stream priority so the target's kernels are scheduled ahead of the
drafter's/forecast's when both are queued (exact: only kernel scheduling
order changes); knob `VLLM_MTP_STREAM_PRIORITY`. (S2) as specified in
"Phase 5e proposals" (S2a draft-independent predictor stages beside the
drafter; cheaper horizon-OPT scoring), exact, knob per change. Under S3 the
predictor is already off the critical path, so S2a mainly shortens the
install lag; the scoring half is what can lower TPOT. Both judged by the
same-session paired L cells (bs=1 and bs=4, 30%, validation) vs S3-loop,
plus exactness gates.

**User, 2026-09-27 ("skip the 50% caceh check"):** the S3-loop Gate M cell
(50% = 5,120 slots, bs=4, KV 5 GiB) is dropped from the S3-loop validation;
it was stopped mid-run and has no result. The open question of KV 4 GiB for
50%/bs=4 cells is unchanged.

**User, 2026-09-27 ("Capture the drafter's whole six-step loop as one CUDA
graph"):** after S3 was fixed and validated (exact at bs=1, -3.9/-4.3 ms),
its profile put ~7 ms/step of host time in enqueueing the drafter (six draft
steps, eager attention between piecewise graphs) before the next step can
start. Chosen next step (over drafter stream priority and S2): the "full
proposal-loop graph" already listed under S3. Scope: S3 mode only, knob
`VLLM_MTP_DRAFTER_LOOP_GRAPH`; decode-only steps with batch B <= max_num_seqs
replay one captured graph per B (first pass + K-1 draft steps, attention
included, greedy sampling); everything else falls back to the current path.
Captured at startup on the drafter's own stream with dummy inputs on the
null block; FA2's `max_seqlen_k` is baked at `max_model_len` (upper bound;
split heuristic may change drafter numerics slightly, target text is
unaffected in draft-only mode). Gates: target text 8/8 vs S1 at bs=1, drafts
agree with the eager path, TPOT paired vs S3 at bs=1/4, host draft time in
the profile, Gate M. Arm stays S3 (A3g + knobs); nothing committed.

**User, 2026-09-26 ("given these new developments, review and update phase
5/5d, check and optimize the overheads of the horizon OPT system"):** Phase 6
made the A1 baseline 2.7x faster (A1-fast 41.0 ms vs 113 ms at bs=1/30%), so
the 5d overhead picture (A3g +12.2 ms on a 113 ms step) is obsolete. New
work package **5e** (section "Phase 5e" at the end of this file): run the
forecast arms (A2g/A2fg/A3g) on the Phase 6 execution stack, re-attribute
their overhead against A1-fast, and remove exact overheads first. The
comparison baseline for every forecast arm is now A1-fast (same knobs), never
the eager A1. Semantics-changing overhead methods (O8-O10) still need their
own scope decision; 5e presents their measured tradeoff.

**User, 2026-09-26 (after the baselines + latency analysis): proposed four
systems to test** — (1) move the per-layer routing copy off the host; (2) run
the draft-independent predictor parts while the drafter runs, with cheaper
scoring and a next-token-only early prediction; (3) run the drafter
alongside the next step; (4) combine (3) with running the predictor twice:
an early prediction at the end of the iteration starts the next iteration,
and a second, complete prediction after the drafter finishes updates the
expert-use forecast for all upcoming tokens. Written up as 5e S1-S4 plus
offline explorations X1-X3 (section "Phase 5e proposals" at the end of this
file). **Status: approved 2026-09-26 ("execute 5e"): execute S1-S4 and
X1-X3 in the stated order with the stated decision points.** The 4 GiB KV
setting for 50%/bs=4 (Gate M) is still undecided; 50% cells keep 5 GiB.

**User, 2026-09-26 (before any 5e optimization):** first obtain the
horizon-OPT baselines and the latency analysis. **A3 is locked as-is** for
this: A3g (r13, H_use 7, top-M 8, horizon-OPT decode / MRU prefill, 5d
defaults) on the locked A1-fast stack (`--phase6 fast`). It runs the Phase 4
baseline grid on **test[0:24]** (same requests as A1-lru/A1-lfu; enabled by
`HOPT_BEST_A3_LOCKED=1`): capacity 30%/50% x bs 1/2/4, **1 block first**
(more repeats later if warranted). Any later A3 tuning uses validation only.
Order: E1 exactness (A3g fast vs eager, validation) must pass first; the
latency analysis is E2 (bs=1 ladder + profile, validation).

**User, 2026-09-26 (Phase 4 scope, after Phase 6):** once every Phase 6
optimization is finalized and A1-fast is locked, run the Phase 4 **baseline**
tests: training-free LRU (A1-lru) and LFU (A1-lfu) at 30% (3,072 slots) and
50% (5,120 slots) capacity, each at bs 1, 2 and 4, on the locked A1-fast
execution path (same knobs for both policies; decode policy varies, prefill
stays MRU). No prefetch (predict-k 0, prefetch-horizon 0). The D10 cell
protocol applies (fresh server per cell, warm-up excluded, serial, repeats);
50% cells at bs=4 use `--kv-cache-memory 5 GiB` (Gate M). MTP/forecast arms
(A2-A5) are not part of this step. Notes: LFU reads `freq`, so B1's
freq-skip is off for A1-lfu automatically (the rest of B1 still applies).
Split (user, same day): **test split** (`manifests/test.jsonl`). Enabled by
`HOPT_TEST_BASELINES=1`, which `run_cell.py` honours only for training-free
`A1-*` arms; the best-A3 lock still guards every forecast arm.

**User, 2026-09-26 (during Phase 6):** ignore waves=2 for this work. B6's
waves=2 / adaptive-waves experiment is dropped; Phase 6 stays on fixed
waves=1 (B5b's expert-compute graphs require it). B6's transfer-submission
part (fewer per-expert copy calls, same bytes/addresses) remains eligible.

**User, 2026-09-25 ("execute plan phase 6"):** implement Phase 6 in its stated
order (6a/B0 attribution first, then 6b B1-B3/B7, then measured 6c-6e items),
each behind its own knob with exactness gates and short matched validation L
cells. Short diagnostic/validation GPU runs are authorized by this instruction.
Uncommitted 5d work is preserved; nothing is committed without a user request.

**User, 2026-09-25 (Phase 6: baseline speedup):** Prioritize reducing CPU-side
bottlenecks and GPU idle gaps in LRU-only inference. Read the updated Phase 5d
results and write an implementation plan for other agents. This turn plans
Phase 6 only; it does not implement changes or start GPU jobs. Phase 6 now takes
priority over further drafter/predictor changes and the outstanding ladder.
The existing uncommitted Phase 5d changes must be preserved. Phase 6 initially
uses the no-speculation A1-lru arm, without any MTP/forecast/prefetch work.

**User, 2026-09-25 ("execute 5d"):** implement Phase 5d in its stated order
(O0 attribution → O1/O2 → O3/O4 → profile-dependent O5–O7), each behind its
own knob with before/after evidence and the 5c identity gates. Short
diagnostic/validation GPU runs are authorized by this instruction. O8/O9
(approximations / refresh policy) still need a separate scope decision, O11
stays out of scope, and the full ~8 h ladder runs only after a short-run
gain is shown.

**User, 2026-09-25 (further overhead investigation):** Ground in this agent
folder, investigate further drafter/predictor overhead reductions, and record
methods in PLAN/TODO for another agent to implement. This turn is documentation
and code inspection only; no implementation, GPU jobs, or restart of the stopped
ladder. The new Phase 5d below is an implementation handoff, not a claim of
measured speedups or approval to change the frozen predictor. Phase 4 remains
pending. Existing 5a/5b and training scope decisions remain in force.

**User, 2026-09-24 (plan modifications, not sign-off):**
1. Draft-only mode first. Verified speculative decoding comes later (Phase 5a).
2. The predictor is the model currently training (`r13_h6_hist10_priors9s10`:
   H=6, 10 history slots, S9+S10 static prior, grouped decoder), treated as
   final. Use top-8 experts per token and layer; top-16 as a sensitivity arm.
3. Prefill never uses horizon-OPT, because of predictor inference cost.
   Prefill-bucket steps use MRU by default, with LFU and LRU as ablations.
4. No GPU for some time. GPU-free work goes first.
5. Integrate the predictor so that it adds minimal latency (D7).

**User, 2026-09-25 (after Gate 3e): Phase 5c goes before Phase 4.**
Gate 3e passed (A2f − A2 = +0.84%), but the ladder at bs=1 / 30% showed
drafting costs +18.6 ms/token (+16.5% vs A1-lru) while horizon-OPT's
+1.06 pp decode hit saves 0.35 ms. Phase 4's win criterion cannot be met
while drafting costs that much. Decision: do 5c (drafter CUDA graphs under
the eager target) now, re-measure the ladder (A1-lru, A2, A3), then decide
on Phase 4. Gate for 5c: drafts and drafter hiddens identical to eager
(the predictor inputs must not change), and the Gate 3a/3b checks still
pass with graphs on.

**User, 2026-09-25 (after the drafter profile): build 5c anyway.** The
profile showed 19.9 ms/call = 10.9 ms lm_head GEMV (bandwidth-bound) +
3 ms other kernels + ~6 ms launch overhead, so graphs remove at most ~6 ms,
and at bs=1 / 30% even free drafting leaves A3 ~0.75 ms slower than A1-lru.
The user chose to implement the drafter graphs regardless (also useful for
5a), then re-measure the ladder.

**Review 1, 2026-09-24 (user-supplied, adopted):**
- truth blocks through the same policy;
- model-card-derived uint16 masks with truncation;
- the request-lifecycle contract;
- corrected gates with tolerances;
- the full experiment protocol;
- smaller consistency fixes.

**Review 2, 2026-09-24 (user-supplied, adopted):**
- a complete asynchronous state-ownership contract: history updates are
  independent of publication, slot quarantine, and invalidation/rebuild of
  installed and pending blocks (D7, D8);
- replay reproduces the actual install schedule (D11);
- prediction quality is isolated by same-trace counterfactual replay, not by
  A4−A3 (D9);
- a freshness gate next to the overhead gate, and an A2f definition that
  includes everything except the decision (D7, D9);
- phase and checklist synchronisation: GPU gates deferred, oracle-arm scope,
  tuning at 30% only, bring-up on validation requests.

**Implementation refinements, 2026-09-24 (found while building Phases 0-2;
none changes a gate or an arm):**
- **D6 ctx/hist probs:** the Stage 9 trace logger computed
  `torch.softmax(router_logits)` in the logits' own dtype (bf16 for
  Qwen3.5's `ReplicatedLinear` gate), then spliced the real top-8. The live
  capture copies that (`mtp_forecast.reduce_router_rows`); "fp32 softmax" in
  D6 was wrong.
- **D11 replay engine:** replay drives the engine's own `_GlobalExpertCache`
  on CPU (one-float "weights"), with the live call sequence (bump, pin,
  load, unpin), instead of `replay_sim_base.ReplayCache`. Tie order (slot
  order in the engine; set order in `ReplayCache`; key id in the simulator)
  is then identical to live by construction. That matters for Gate 3d:
  top-8 routing ties constantly. `HorizonOPTEviction(tiebreak_key_id=True)`
  (offline only) breaks ties by key id like the simulator; Gate 2b runs both
  orders.
- **D8 preemption:** a preempted request releases its slot (quarantined) and
  gets a fresh one on resumption, instead of an in-place reset. This has the
  same effect and uses one code path.
- **D7 graphs:** per-step metadata is packed into one static int64 tensor per
  (buffer set, batch bucket), filled by a single pinned H2D copy. The
  `hist_update` and `forecast` programs read only static buffers, so the
  identical code runs eagerly (CPU tests) or as a captured CUDA graph.
  Bucket-padding rows point at a reserved scratch ring slot that no request
  owns. `it_self` is a device scalar, so it is not baked into the graph.
- **D5/D7 policy cost model** (replaces "incremental `next_tick`, only
  layer `l`'s 256 entries advance"):
  - Every layer runs once per iteration, so between two iteration starts a
    key's predicted tick is consumed at most once.
  - Each iteration start (layer 0), and each install or rebuild, therefore
    stores every key's first and second usable depth ticks.
  - A lightweight `on_step(layer, tick)` hook, called from `bump()`, swaps
    first ← second for the previous layer's just-consumed keys.
  - Ticks are stored as `4e15 − tick` (NaN = unpredicted), so scoring is
    `fmax(q[key_id], last_used)`: one gather.
  - `on_reference` is no longer used; it forced per-step key arrays in
    `bump()`.
  - Measured host overhead on CPU (engine cache, 3,072 slots, top-8, ~0.8
    hit rate, one block per iteration): horizon-OPT +0.70 ms/iteration and
    `shadow(lru,horizon_opt)` +0.93 ms/iteration over LRU (≈3.5 ms). The
    progression was +1.18 → +0.70 ms. Tool: `bench_policy_overhead.py`.
  - Gate 3e decides whether this is small enough; the next step, if not, is
    numba kernels for the recompute and the score.
- **Knobs:**
  - `VLLM_MTP_DRAFT_ONLY=1`;
  - `VLLM_MTP_FORECAST_MODEL=<dir>`;
  - `VLLM_MTP_FORECAST_{H_USE,TOP_M,NBUF,QUARANTINE,GRAPHS,MASKS}`;
  - `VLLM_EXPERT_CACHE_BASIC_STATS_JSON`;
  - policies `horizon_opt`, `horizon_opt_lfu`, `shadow(lru,horizon_opt)` (A2f).
  T runs (`VLLM_EXPERT_CACHE_TRACE` set) also log `fc_route` (each decode
  request's real top-8 per iteration) for counterfactual (b).

**Refinements, 2026-09-25 (Phase 3 bring-up; no gate or arm changes):**
- **Predictor:** r13 (`models/H6_...-priors9s10-hist10`) is the run
  default. It trained on S9 + S10 caches, each split on its own request ids,
  so the S9 split equals the manifests' rule; no manifest prompt occurs in
  S10 (checked). hist5 stays the bring-up stand-in only.
- **D10 warm-up:** the 16 warm-up requests are sent with `max_tokens` 256
  (`run_cell.py --warmup-max-tokens`). Warm-up only brings the pool to
  steady state (3,072 slots fill within tens of tokens); at 2,048 tokens it
  cost ~35 min per bs=1 cell. Counters are still diffed from the post-warm-up
  snapshot, so measured values do not change.
- **Gate M limit:** "≤ 44 GB" is read as 44 GiB = 45,056 MiB of
  `nvidia-smi memory.used` (the A40 reports 46,068 MiB), about 1 GiB of
  headroom. KV is sized with `--kv-cache-memory` for high capacities;
  `run_cell.py --mem-poll` records the per-phase peak.
- **Gate 3b/3-pre comparisons:** the reference's router reduction and top-M
  bit-pack run on the GPU, like the live path. On CPU, bf16 values tie often
  and CPU `topk` orders ties differently. The predictor scatters the
  (id, prob) pairs, so rank order is not an input. Top-32 rows are compared
  as pair sets; differences confined to ties at rank 32 are reported
  separately (`gate3b.compare_topm`).

## What already exists (read before changing anything)

| Piece | Where | State |
|---|---|---|
| Expert cache engine (global pool, pluggable `VectorizedEvictionPolicy`, per-bucket prefill policy, Bélády/OPT via oracle table, prefetch, stats/trace) | `vllm-MoE`, `vllm/model_executor/offloader/expert_cache.py`, branch `road-to-opt/predictive-eviction` (`b16cd94da`, clean tree) | Validated on Qwen3-Coder-30B-A3B only. **Never run on Qwen3.5.** |
| `HorizonBelady` (clamped oracle; window from the current tick; defaults `passgran`, LFU tiebreak, 192 ticks) | `vllm-MoE/additional_stuff/road_to_opt/policies_horizon.py` | Reference arm A4r only, with its mode set explicitly |
| Offline replay of any engine policy class on a live routing trace | `lowmem_study/replay_sim_base.py` | Extended with forecast events (D11) |
| Predictor: final = r13 (training, not exported). Same code as the exported `...-priorfix-hist5` folder | `agents/agents_MTP_pred/models/` | Develop against hist5 (H=8, N=5); switch to r13 on export |
| MTP trace logger (how training features were captured) | `vllm-MoE-gate-logging`, branch `mtp-expert-prediction` | Much older upstream base. Port, do not merge. |
| Raw Stage 9 traces (verify and draft-only) + training caches | `/export3/obasit/ClusterMoE/mtp_pred/`, `stage9/build_horizon_cache.py`, `stage9/build_history.py` | Ground truth for Gates 1a/1c |
| Simulator horizon-OPT semantics, Stage 9 draft-only numbers | `simulator_for_caching/` | Policy and block semantics copy these |

Simulator reference points (Stage 9 draft-only, 30% cap, H=6, target hit rate,
older H=8 joint model with top-8; the same policy is used for prefill there).
These are for plausibility only:

| batch | LRU | trained (top-8) | expert-exact proxy | ideal per-iteration | OPT |
|---|---|---|---|---|---|
| 1 | 0.829 | 0.839 | 0.843 | 0.853 | 0.927 |
| 2 | 0.759 | 0.787 | 0.797 | 0.817 | 0.897 |
| 4 | 0.676 | 0.745 | 0.768 | 0.803 | 0.859 |

## Decisions

### D1 — Branch and environment

- New branch **`horizon-opt-mtp`**, cut from `road-to-opt/predictive-eviction`
  (`b16cd94da`) in `/export2/obasit/ClusterMoE/vllm-MoE`. Python only, so no
  rebuild.
- Always run `/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python` by
  absolute path.
- MTP-side capture logic is ported from `mtp-expert-prediction`, not merged.

### D2 — Model, hardware, capacity, memory gate

- `Qwen/Qwen3.5-35B-A3B`, BF16, **TP=1 on one A40**, `--enforce-eager`,
  `--no-enable-prefix-caching` (D8), `--no-async-scheduling` (D3). Routed
  experts are 40 x 256 x 6.29 MB = 64.4 GB.
- Default capacity **30% = 3,072 slots (19.3 GB)**. Secondary: 20%, and a high
  capacity (50%, or the largest passing Gate M).
- The drafter's MoE (1.6 GB) stays GPU-resident outside the pool, as in the
  simulator. `qwen3_5_mtp.py` does not use `make_layers`, so the offloader never
  wraps it.

### D3 — Operating mode: draft-only (DO) first

- The target decodes autoregressively, one token per request per iteration.
- The drafter runs **K_draft = H_model** steps per iteration (r13: 6), only to
  feed the predictor. Drafts are never returned to the scheduler, so the target
  never verifies them.
- Predictor row `d` (0 = bonus, 1..H_model = drafts) predicts the token that
  iteration `s+1+d` processes. That gives up to `1 + H_model` iterations of
  lookahead (r13: 7).
- Implementation: in `GPUModelRunner`, return empty draft lists from
  `take_draft_token_ids` after the forecast inputs are captured. The drafter
  already runs every step whenever a speculative config is set, taking the
  post-prefill, zero-rejection path. `--no-async-scheduling` is asserted at
  startup.
- Verified speculative decoding (horizon 1 iteration) is **Phase 5a**.

### D4 — Forecast representation (all constants from the model card)

- Loaded once from `model_card.json` + `model.pt` args:
  - `H_model` (r13 6, hist5 8);
  - `T = 1 + H_model` (7 / 9);
  - `n_hist` (10 / 5).
- Derived, never hard-coded:
  - `K_draft = H_model`;
  - history ring length `n_hist + 1`;
  - usable depths ≤ T.
- **Mask:** uint16 per key, 10,240 keys; bit `d` = predicted at depth `d`.
  Startup asserts `T ≤ 16`.
- **Truncation:** `H_use` (env knob, default `T`) keeps depths
  `0..H_use-1`; startup asserts `1 ≤ H_use ≤ T`.
- Per-depth metrics are reported for `d < H_use`.
- The graph emits **per-request** masks, `(B, 10240)` uint16. The host ORs the
  valid contributors (D7, D8). A block therefore carries its contributor list,
  and can be rebuilt without any contributor.

### D5 — Policies: horizon-OPT for decode, MRU/LFU/LRU for prefill

**Publication and policy selection are separate.**

- **Publication:** after every step that ran the drafter, per-request forecasts
  are built for that step's *decode* requests. That includes decode requests in
  mixed prefill+decode steps, and excludes requests whose step was a prefill
  chunk. They go only to the *decode-bucket* policy (`on_forecast`).
- **Selection:** the existing per-step bucket decides which policy evicts.
  - Any step with prefill tokens (`bucket == "prefill"`, mixed steps included)
    evicts with the prefill policy: `mru` by default, `lfu`/`lru` as ablations,
    via `--expert-cache-eviction-policy-prefill`. That policy never receives or
    reads forecasts.
  - Pure-decode steps evict with `horizon_opt`.
  - Prefill evictions of forecast-protected keys are counted
    (`evictions_of_forecast`).

**`HorizonOPTEviction`** (`horizon_opt`; variant `horizon_opt_lfu`) is a
pure-numpy `VectorizedEvictionPolicy` with the semantics of
`simulator_for_caching/expert_cache_sim/policies.py::score_horizon_opt_lru`:

- The **in-force block** is a mask plus `T0`, the engine tick at which its
  target iteration `s+1` begins. Depth `d` of key `(l, e)` is used at tick
  `T0 + d*L + l + 1`. The +1 matches `_GlobalExpertCache.bump`; `L=40`.
- `next_tick[key]` = the smallest such tick greater than the current tick, or
  INF. It is recomputed in full on install or rebuild, then maintained
  **incrementally**: when layer `l` executes, only its 256 entries advance.
  Eviction scoring is one gather.
- `score` (smaller is evicted first):
  - keys with a predicted use score `-(next_tick - now)`;
  - keys with none score `NEG_BIG + last_used/tick` (LRU order), always below
    every predicted key.
- `features`: `{"key_id", "last_used"}`; `horizon_opt_lfu` adds `"freq"`.
- A block published after iteration `s` is never in force before `s+1` starts.
  If it installs late (D7), the previous block stays in force until then; its
  tick arithmetic already accounts for its age.
- **Contributors are clipped at request end,** as in the simulator: when a
  contributing request finishes, the in-force block is rebuilt without it (D8).

### D6 — Predictor inputs (r13; must reproduce the training features)

Per decode request, at the end of iteration `s` (after drafting). Builders:
`stage9/build_horizon_cache.py`, `stage9/build_history.py`.

| Input | Shape | Live source | Rule |
|---|---|---|---|
| `drafter_hidden` | (B, H_model, 2048) | drafter step hiddens, copied into a preallocated buffer in `llm_base_proposer.propose` | row `i < H_model-1` = hidden fed **into** step `i+1` (step 0's at `token_indices_to_sample`, never `[-1]`); last row = the last step's output hidden. Raw. |
| `ctx_prob_ids`, `ctx_probs` | (B, 40, 32) | router logits + `topk_ids` of the request's last real token this iteration | fp32 softmax over 256; ranks 0-7 = real `topk_ids` spliced in; ranks 8-31 = top-24 of the rest |
| `draft_token_ids` | (B, H_model) | proposer output | static-prior lookup |
| `hist_prob_ids`, `hist_probs` | (B, n_hist, 40, 32) | per-request GPU history ring (D8) | the n_hist real tokens before the ctx token, most recent first |
| `hist_token_emb` | (B, n_hist, 2048) | target `embed_tokens` of the ring's token ids | gathered in the graph |
| `hist_role`, `hist_offset`, `hist_valid` | (B, n_hist) | ring metadata | exactly as `stage9/build_history.py`. In DO, role is 0 or 1; role 2 never occurs. |

Output → top-M per (token, layer) (M=8; M=16 sensitivity) → per-request uint16
masks over depths `< H_use`.

### D7 — Low-overhead integration and asynchronous state ownership

Principle: the forecast path adds **no host sync**. The policy **never waits**
for a forecast. Every GPU-side wait it may cause is measured.

**Streams and ordering.** All forecast-side GPU work runs on one dedicated
**side stream**, FIFO in iteration order. Every iteration `s` enqueues, on the
side stream, gated by an event recorded on the main stream at the end of `s`
(after drafting, or after the forward if the drafter did not run):

1. **Capture reduction + history update** (`hist_update` graph). This runs on
   **every** step that processed tokens: pure-prefill, mixed, and decode steps,
   whether or not a forecast is published. It does the layer-batched softmax,
   top-32 and top-8 splice on the captured rows, then pushes the results into
   each request's ring slot.
2. **Forecast** (`forecast` graph, one per batch bucket 1, 2, 4, …,
   `max_num_seqs`, padded). This runs **only** if the step has decode
   requests *and* a pinned D2H slot is free (otherwise the block is dropped and
   counted as `forecast_dropped`). It does the history gather, `embed_tokens`,
   the predictor, top-M, the per-request mask bit-pack, and a non-blocking copy
   into a pinned slot, then records `ev_forecast[seq]`.

Because the stream is FIFO, a history update is never skipped or reordered by a
drop, and every forecast reads rings that are current as of its own iteration.

**Capture (main stream, cheap).**
- Before the forward, the runner stages capture-row indices with one pinned,
  non-blocking H2D copy: each decode request's row, plus each prefill chunk's
  last ≤ `n_hist+1` rows.
- In `iter_expert_waves`, only `index_select(out=...)` of `router_logits` and
  `topk_ids` into capture buffers: 2 launches per layer.
- The drafter's step hiddens are `copy_`'d into a drafter buffer.

**Buffer ownership.**
- Capture and drafter buffers are **ring-buffered in N_BUF sets** (default 2;
  3 if stalls appear), indexed by iteration mod N_BUF.
- Before the main stream writes set `k` for iteration `s`, it `wait_event`s
  `ev_side_done[s - N_BUF]`, the side-stream event marking completion of the
  last reader of set `k`.
- Stall accounting: before the wait, the host calls `.query()`; if the event is
  pending, it counts a stall. Timing events bracket the wait on the main
  stream, giving `buffer_stall_ms` (T runs; L runs keep only the count).

**Request slots.**
- History rings live in a pool of `max_num_seqs + Q` slots. `Q` is the
  quarantine headroom.
- A slot freed at iteration `s` (finish, abort, preemption) enters quarantine
  until `ev_side_done[s]` completes, which is checked by `.query()` at
  allocation time. Only then can it be reallocated.
- Each slot has a **generation counter**, bumped on reallocation or reset.
  Every forecast records the (slot, generation) of its contributors.
- Resets (preemption, violation) are **enqueued on the side stream** as a
  `slot_reset` op, never written by the host into a tensor a pending graph
  might read.

**D2H and install.**
- There are 2 pinned host slots. Each holds a `(B_max, 10240)` uint16
  per-request mask array plus the contributor list.
- At every `iter_expert_waves` entry, before that layer-step's eviction, the
  host calls `.query()` on the oldest pending `ev_forecast`. If it is complete:
  1. OR the masks of the still-valid contributors (D8) into the policy's own
     array. This is a numpy copy, so the pinned slot is free immediately
     afterwards.
  2. Set `T0`, recompute `next_tick`, and log the install (D11).
- Pending blocks older than a newer completed one are superseded and counted.
- The host never calls `synchronize()`.

**Freshness metrics** (both run types):
- `forecast_dropped` rate;
- `forecast_install_lag_layers`: layers of iteration `s+1` already executed at
  install; 0 = installed before layer 0;
- **depth-0 usable fraction**: of the block's depth-0 (layer, expert) entries,
  the fraction whose layer executes after install;
- superseded count;
- buffer stalls (count and ms).

**Policy cost:** the incremental `next_tick` makes scoring one gather. Install
and rebuild cost O(10,240 × T) numpy work.

**Gates (3e overhead, 3f freshness):**
- overhead: A2f − A2 ≤ 1% mean TPOT;
- freshness:
  - drop rate ≤ 1%;
  - median install lag = 0 layers;
  - mean depth-0 usable fraction ≥ 0.95;
  - buffer-stall time ≤ 0.2% of wall time.

Both must pass together. If only one can be met, the validation sweep includes
**A3s**, a synchronous variant where the forecast runs on the main stream and
installs before layer 0. That puts a number on the freshness-vs-overhead
tradeoff instead of hiding it. The drafter's own cost (A2 − A1) is reported
separately. Drafter CUDA graphs are Phase 5c.

### D8 — Request lifecycle and scheduling contract

- **Identity:** state is keyed by `req_id` → (slot, generation) (D7). Gather
  indices are built per step from `input_batch.req_ids`; input-batch indices are
  never trusted across steps.
- **New request:** a slot is taken from the free, post-quarantine pool, with the
  ring empty.
- **Prefill chunks:** the last ≤ `n_hist+1` rows of each chunk go into the ring
  in order (prompt role and offset) through `hist_update`, including on
  pure-prefill steps. A short final chunk keeps the earlier chunk's tail rows.
- **Decode step:** the processed token is pushed (sampled role, engine step
  index); offsets follow the `build_history.py` rule.
- **Finish / abort / cancel** (`finished_req_ids`):
  - the slot is quarantined, then freed;
  - the request is removed from the contributor set of the **in-force** block,
    which is rebuilt by host OR, and of every **pending** block, applied at
    install. This is the simulator's clip-at-request-end;
  - the event is logged (D11).
- **Preemption** (`preempted_req_ids`):
  - the same removal from in-force and pending blocks, plus a side-stream
    `slot_reset`;
  - on resumption (`resumed_req_ids`), the recompute prefill reseeds the ring.
    Re-seen generated tokens get the sampled role and the capped offset; this is
    documented and counted;
  - measured cells are sized so that it does not occur, and any that does is
    reported.
- **Prefix caching is disabled** in every cell. If it is ever enabled, missing
  rows are `hist_valid=False` and counted.
- **Depth-to-tick assumption:** in DO, every running decode request is
  scheduled exactly one token in every iteration until it finishes.
  - It holds when:
    - async scheduling is off (asserted);
    - there is no verification;
    - there is no preemption;
    - `max_num_batched_tokens ≥ max_num_seqs + prefill chunk size`.
  - **Enforcement:** each step checks every contributor of the in-force and
    pending blocks. A contributor neither scheduled with exactly 1 token nor
    finished is a **violation**. It is removed from those blocks (in-force
    rebuilt, pending filtered at install), its slot is reset on the side
    stream, and the event is counted (`forecast_schedule_violations`) and
    logged.
- **Tests** (CPU, synthetic scheduler-output sequences):
  - finish, abort, preempt+resume, reorder/condense;
  - mixed step, pure-prefill step history update, short last chunk, padding;
  - violation → in-force rebuild and pending filter;
  - slot quarantine vs a pending graph (simulated event states);
  - a dropped forecast with the history still advancing.

### D9 — Arms

| Arm | Decode policy | Forecast / drafting | Purpose |
|---|---|---|---|
| A1 | `lru`, `lfu`, `WindowRateEviction(W=64,Hp=16,lru)` | none | baselines |
| A2 | `lru` | drafter runs (DO), no forecast | drafting cost |
| A2f | `lru` **decides**; a shadow `horizon_opt` runs in full | drafter + capture + `hist_update` + forecast graph + D2H + install/rebuild + `next_tick` maintenance + shadow scoring on every eviction | cost of everything except the decision |
| A3 | `horizon_opt` | r13, H_use ∈ {1,2,4,7}, M ∈ {8,16} | the result |
| A3s | `horizon_opt`, synchronous forecast (D7) | same | validation only, if the Gate 3e/3f tradeoff is binding |
| A4 | `horizon_opt` | **truth blocks**, live | live reference: best achievable with this engine's block mechanics |
| A4r | `HorizonBelady` (`exact`, `lru`, window `H_use*40` from the current tick) | oracle table | moving-window reference; **live at batch 1 only** |
| A5 | `opt` (`BeladyEviction`) | oracle table | OPT ceiling; **live at batch 1 only** |

All arms share the prefill policy under test (MRU default). A2f is implemented
by a `ShadowEviction(primary, shadow)` wrapper: both are scored, and only the
primary's picks are returned.

**Truth blocks (A4, live).**
- A truth-capture run (DO, `lru`) logs each processed token's top-8 routing,
  keyed by (manifest request index, position), with its token id.
- A4 builds depth `d` for a request at position `p` from position `p+1+d`. That
  entry is valid only while the live token ids match the logged ones;
  mismatches are counted.
- Truth goes through the same contributor, OR, install and rebuild path.

**A4 − A3 is not a prediction-error measure.** The two differ in install
timing (truth lookup is faster than inference), and at batch 2/4 their live
demand traces differ. Live A4 is reported as a reference with its latency
**separately**.

**Prediction quality is isolated by same-trace counterfactual replay (D11).**
On each A3 T run's own demand trace and **its recorded install schedule**,
replay:
- (a) the recorded predicted blocks;
- (b) truth blocks for the same (source iteration, contributors), built from
  that trace's own per-request routing, clipped at request end;
- (c) empty blocks, which gives `lru` behaviour on the same trace.

(b) − (a) is the prediction loss. (a) − (c) is the predictor's gain. Both come
from identical demand and timing.

**Oracle arms at batch 2/4:** A4r and A5 are **replay-only**, on each arm's own
T-run trace. They are never run live at batch 2/4.

### D10 — Experiment protocol

- **Splits** (both disjoint from predictor training): the Stage 9
  **validation** split for bring-up, all Phase 3 gates and tuning; the Stage 9
  **test** split only for final Phase 4 runs, after "best A3" is locked. No
  test-split request is served before that lock. Both splits are re-derived by
  `train_k8`'s seed-0 rule and recorded in manifests. Requests go to
  `/v1/chat/completions` with `enable_thinking: false`, greedy, EOS-terminated,
  and `max_tokens` 2048 as a guard. The `stop` fraction is reported.
- **Cell lifecycle:**
  - every cell is a fresh server process, so the pool starts empty;
  - warm-up is the first 16 requests of a fixed warm-up list (validation split,
    excluded from tuning and reporting), sent at the cell's concurrency;
  - reported counters are the basic-stats-JSON value at the end minus a
    snapshot taken when warm-up completes;
  - latency comes from the client over measured requests only;
  - cells run strictly one at a time, numactl-pinned.
- **Run types:**
  - **L (latency):** basic counters only, via a new
    `VLLM_EXPERT_CACHE_BASIC_STATS_JSON`. It does **not** enable
    `_detailed_stats`, whose layer-0 sync cost +5.8% TPOT before. Freshness
    counters are included.
  - **T (trace):** detailed stats, routing trace, forecast event log (D11),
    per-request routing of capture rows, input dumps, and stall timing.
  - Latency claims come from L runs only. T−L TPOT is reported as the tracing
    overhead. L and T hit rates must agree within the repeat spread.
- **Repeats and pairing:**
  - 3 L repeats per final cell, each on a fresh server;
  - repeats are organised in blocks, each block running every arm once in an
    order randomised by a recorded seed;
  - request order is identical across runs.
- **Uncertainty:**
  - per arm: mean ± 95% t-interval over repeats;
  - the primary comparison is the paired per-request TPOT difference vs A1
    `lru`, with a bootstrap 95% CI over requests (10k resamples).
- **Tuning happens at 30% capacity only.**
  - On validation, choose the (H_use, M) minimising the geometric mean over
    batch {1,2,4} of mean-TPOT ratio vs A1 `lru`.
  - If configs are within 1%, prefer the smaller `H_use × M`.
  - The choice is locked in PROGRESS.md before any test run. The same locked
    config is used unchanged at 20% and at the high capacity, as a transfer
    test; there is no per-capacity tuning.
- **Win criterion:** on the test split, the paired TPOT CI vs both A1 `lru` and
  the best A1 excludes zero. Hit rate is reported either way.
- **Batch size:** report the configured `max_concurrency` together with the
  observed per-iteration decode batch-size distribution and the fraction of
  mixed steps.

### D11 — Forecast event log and replay (T runs)

Replay must never see a block earlier than the live engine did. The routing
trace (`VLLM_EXPERT_CACHE_TRACE_ROUTING`) is extended with forecast events. They
are written into the **same ordered stream** as the per-layer-step records, at
the exact point they happen relative to eviction:

| Event | Written when | Fields |
|---|---|---|
| `fc_publish` | forecast enqueued (host, end of iteration `s`) | `seq`, source iteration, `T0`, contributors (req, slot, generation), batch bucket |
| `fc_drop` | no free D2H slot | `seq` |
| `fc_install` | at `iter_expert_waves` entry, **before** that layer-step's `bump`/eviction record | `seq`, engine tick, layer index, contributors kept, installed mask id |
| `fc_supersede` | an older pending block is skipped | `seq` |
| `fc_rebuild` | contributor removed (finish, violation, preemption) | `seq` in force, removed contributors, reason, tick, new mask id |

- Installed masks (post-OR) and per-request masks are stored in a sidecar
  `.npz` keyed by mask id.
- Replay (`replay_sim_base.py` + the D11 adapter) processes events in log
  order. It applies each install or rebuild exactly before the layer-step it
  preceded live, and advances `next_tick` identically.
- Counterfactual replays (D9) keep the `fc_install` and `fc_rebuild` positions
  and swap only the mask contents.

## Phases and gates (GPU-free work first)

### Phase 0 — Branch + scaffolding (no GPU)

- Create the branch.
- Add, all gated:
  - the DO switch;
  - `publish_forecast` / `on_forecast` (decode policy only);
  - `ShadowEviction`;
  - the basic stats JSON with freshness counters;
  - lifecycle bookkeeping (D8);
  - the event-log writer (D11).
- Build the validation, test and warm-up manifests.

**Gate 0:** `py_compile` and `git diff --check` pass. The existing
`test_expert_cache.py` passes unchanged with all knobs off.

### Phase 1 — Forecast assembly + predictor (CPU only)

Build the pure functions shared by the live path and the checks:
- capture reduction;
- ring update;
- input assembly;
- predictor call;
- per-request top-M bit-pack;
- host OR over contributors.

**Gate 1a (trace-fed wiring):** Stage 9 **verify** traces fed through the
assembly functions must reproduce the training caches for the same samples.
- Required: **exact equality** for ids, roles, offsets, valid flags, draft ids,
  and fp16 drafter, ctx and hist values.
- Predictor on assembled inputs vs cache inputs: max |Δ| = 0.

**Gate 1b-cpu:** CPU fp32 vs `example_io.pt`: max |Δlogit| < 1e-3 (hist5 now,
r13 on export).

**Gate 1c (offline draft-only reference):** the same assembly (DO roles and
offsets) on Stage 9 **draft-only** traces of **validation**-split twins gives
r13's expected per-depth recall under DO. Recall = the fraction of the
request's real demand at `s+1+d` covered by depth `d`. This is the reference
for Gate 3c, and a pre-GPU measure of DO distribution shift. The test-split
twins are computed only after the lock.

**Gate 1d:** the D8 lifecycle tests pass, including block rebuild and pending
filtering, slot quarantine, and drop-with-history-advance. All use
simulated-event fakes.

(GPU parity gates, bf16 and graph replay, are deferred to Gate 3-pre.)

### Phase 2 — Policy + replay (CPU only)

Build `HorizonOPTEviction` / `horizon_opt_lfu` (incremental `next_tick`), and
the D11 replay adapter, including counterfactual mask swapping.

**Gate 2a (unit tests):**
- simulator ordering: tick offset, consumed depths, unpredicted before
  predicted;
- late install;
- rebuild on contributor removal;
- empty block ≡ `lru` (victim sequence);
- truth ≡ Bélády **only** on a fixture whose entire remaining future fits in
  the block (identical hit/miss sequence);
- incremental `next_tick` == recompute on a randomised fixture;
- mixed step: decode requests publish, `mru` evicts that step without seeing
  the block, and the next pure-decode step uses it;
- `ShadowEviction` returns exactly the primary's victims.

**Gate 2b (two implementations):** D11 replay with installs at iteration start
vs `simulator_for_caching`, on the same Stage 9 draft-only demand and blocks.
Target: identical hit counts on tie-free fixtures; overall ≤ 0.02 pp.
Residuals are explained before Phase 3.

**Gate 2c (event ordering):** a synthetic event log with late installs, drops,
supersedes and rebuilds. Replay must reproduce a hand-computed victim sequence,
and a log that moves an install one layer earlier must change it. That proves
the ordering is honoured.

### Phase 3 — Live bring-up (one GPU; validation requests only)

1. Qwen3.5 + cache, TP=1, cap 3072, `lru`, no speculation.
2. Add MTP K_draft=6, then DO.
3. `hist_update` + forecast, running as A2f first, then A3.

**Gates:**
- **Gate M (memory):** log `mem_get_info` after pool, drafter, predictor,
  graphs and KV; log the peak during a warm-up at max concurrency. A capacity
  is admitted only if the peak is ≤ 44 GB. This decides the high capacity.
- **Gate 3-pre (GPU parity):**
  - bf16 vs CPU fp32: mean per-(token, layer) top-8 overlap ≥ 0.98;
  - graph replay vs eager bf16: max |Δ| < 1e-6;
  - `hist_update` graph vs the CPU reference: exact on ids, and ≤ 1e-3 on
    probs.
- **Gate 3a:**
  - greedy text identical across capacities, and between DO and no-spec;
  - 0 pool errors;
  - 0 schedule violations at batch 1.
- **Gate 3b (live wiring):** raw captures, re-assembled offline, equal the live
  predictor inputs exactly; the offline predictor matches live outputs within
  the Gate 3-pre tolerance; `prob_ids[:, :8]` equals the real `topk_ids`; all
  values finite.
- **Gate 3c (recall diagnostic):** live per-depth recall vs the Gate 1c
  reference on the same validation requests. A gap > 0.02 at any depth triggers
  investigation. If Gate 3b passed, the gap is reported as numerics or shift,
  not wiring. It is not a blocker.
- **Gate 3d:** live vs D11 replay hit rate on the same T-run trace ≤ 0.01 pp.
- **Gate 3e (overhead):** A2f − A2 ≤ 1% mean TPOT.
- **Gate 3f (freshness):** drop rate ≤ 1%, median install lag 0 layers, depth-0
  usable ≥ 0.95, buffer-stall time ≤ 0.2%. If 3e and 3f cannot both be met,
  A3s joins the validation sweep (D7).

### Phase 4 — Experiments (one GPU; D10 protocol)

1. **Validation, 30% only:** A3 H_use {1,2,4,7} × M {8,16} (+ A3s if needed) and
   A1 `lru`, at batch {1,2,4}. Plus the prefill ablation (`lfu`, `lru`) on the
   leading A3 and on A1 `lru`. Lock "best A3".
2. **Test, 30%:**
   - Batch 1: A1 (lru / lfu / WindowRate), A2, A2f, best A3, A4, A4r, A5 —
     all live.
   - Batch 2/4: A1, A2, A2f, best A3, A4 live; A4r and A5 replay-only.
   - Runs: 3 L repeats per live cell, plus 1 T run for each A2f, A3 and A4
     cell.
3. **Test, 20% and the Gate-M high capacity:** the locked best A3 vs A1 `lru`,
   same protocol.
4. **Counterfactual replays (D9)** on every A3 T run: predicted / truth / empty
   blocks.
5. **Report in PROGRESS.md:**
   - live vs simulator;
   - prediction loss and gain from counterfactual replay;
   - live A4, A4r and A5 references;
   - the overhead ladder A1 → A2 → A2f → A3;
   - freshness metrics, observed batch size, tracing overhead;
   - paired CIs;
   - a plain verdict.

### Phase 5 — Later (separate go-ahead each)

- **5a** Verified speculative decoding (horizon 1 iteration), next after
  Phase 4.
- **5b** Prefetch from the depth-0 forecast through `_issue_prefetch`.
- **5c** Drafter CUDA graphs under an eager target. **Pulled ahead of
  Phase 4 on 2026-09-25** (decision log).

(Predictor and `hist_update` CUDA graphs are part of D7.)

## Files expected to change or be added (branch `horizon-opt-mtp`)

- `vllm/model_executor/offloader/expert_cache.py`:
  - `horizon_opt*` and `ShadowEviction`;
  - `on_forecast` dispatch;
  - non-blocking install/rebuild at `iter_expert_waves` entry;
  - capture `index_select`;
  - basic stats JSON with freshness counters;
  - D11 event writes.
- `vllm/model_executor/offloader/mtp_forecast.py` (new):
  - model-card loading;
  - slot pool with quarantine and generations;
  - history ring;
  - pure assembly functions;
  - `hist_update` and `forecast` graphs;
  - side stream, N_BUF buffer sets and pinned D2H slots;
  - contributor tracking;
  - truth-block source (A4).
- `vllm/v1/spec_decode/llm_base_proposer.py`: per-step hidden copy
  (attribute-gated).
- `vllm/v1/worker/gpu_model_runner.py`:
  - capture-row staging;
  - side-stream enqueue after each step;
  - lifecycle hooks from `SchedulerOutput`;
  - violation check;
  - DO suppression and asserts.
- Tests:
  - `tests/model_executor/offloader/test_expert_cache.py` (policy, shadow);
  - new `test_mtp_forecast.py` (assembly, lifecycle, ownership, events).
- `additional_stuff/horizon_opt_mtp/`:
  - manifests;
  - Gate 1a/1c scripts;
  - D11 replay adapter + counterfactuals;
  - truth capture;
  - cell runner (L/T, warm-up snapshot, randomised blocks);
  - report script (paired bootstrap).

Added during Phase 3 / 5c (2026-09-25):
- `vllm/v1/worker/gpu_worker.py` + `GPUModelRunner.capture_drafter_graphs()`
  and `llm_base_proposer._drafter_graph_compilation_config()`: drafter
  CUDA graphs under the eager target (`VLLM_MTP_DRAFTER_GRAPHS`, 5c);
- `vllm/compilation/decorators.py`: compiled + eager backend takes the fast
  path before the AOT block (it recomputed the config hash per call);
- Phase 5d: `gpu_model_runner.py` (O1 skip, O12 `_start_to_list`, NVTX
  scopes), `llm_base_proposer.py` (NVTX), `mtp_forecast.py` (O2 `hist_b`,
  O12 `wait_ev`/`wait_l0`, `nvtx_scope`), `expert_cache.py` (O3
  `_recompute`); `run_cell.py --run-type P/--env/--label`,
  `profile_attr.py`, `bench_forecast.py`, `bench_head.py`,
  `compare_cells.py`;
- `mtp_forecast.TruthRuntime` / `TruthTable` + `build_truth_table.py` (A4);
  `VLLM_MTP_FORECAST_DUMP` + `gate3b.py` (Gates 3-pre/3b/3c);
  `run_sweep.py` (D10 blocks).

## Risks

1. **No GPU for some time.** Phases 0-2 are CPU-only.
2. **r13 is not exported yet.** hist5 is the stand-in, and the card-derived
   constants keep the code model-agnostic.
3. **DO distribution shift:** Gate 1c measures it offline, Gate 3c live.
4. **First Qwen3.5 run on the expert cache:** GDN state, multimodal wrapper,
   shared experts, KV sizing.
5. **Upstream draft-only behaviour:** Gate 3a.
6. **Side-stream contention and freshness:** Gates 3e/3f; A3s quantifies the
   tradeoff.
7. **Async state bugs** (stale slot reuse, lost history): Gate 1d fakes, then
   Gate 3b/3d live.
8. **Prefill steps ignore the forecast:** frequent at bs>1;
   `evictions_of_forecast` counts it.
9. **Small batch-1 effects:** the paired design and repeats; otherwise report
   "no detectable difference".
10. **Truth-capture divergence at bs>1:** it affects only live A4, which is a
    reference. Counterfactual replay does not depend on it.

## Out of scope

Training or changing the predictor, TP>1, open-loop arrival, quantized experts,
upstreaming.


## Phase 5d — Further overhead reduction: implementation handoff (2026-09-25)

### Evidence and feasibility

Further reduction is possible, but the size of the gain is unmeasured. Start
from the committed graphed path (`dd70eb818`), not the eager drafter. The existing
profile measured 10.9 ms for six full-vocabulary BF16 lm_head projections, about
3.0 ms for other GPU kernels, and the graphed call measured 14.2 ms. Optimizing
launches alone now has limited headroom. The A2f−A2 **1.10 ms is the entire
incremental forecast path**, including capture, history, predictor, transfer,
install and shadow policy; it is not a predictor-only inference measurement.
The graphs TPOT ladder was stopped and has no completed results.

The old bs=1/30% ladder implies about +0.75 ms versus LRU even with free
drafting **if forecast cost and eviction gain stay unchanged**. This is a
conditional estimate from that experiment, not a lower bound after changing
forecast machinery, policy or workload. No proposed optimization below has a
new timing measurement. Do not add component kernel times to wall-time savings:
side-stream overlap and shared memory bandwidth change the critical path.

Code inspected (paths below relative to `vllm-MoE/` unless stated):
- `vllm/v1/spec_decode/llm_base_proposer.py`: `_greedy_sample`, `propose`,
  `_create_draft_vllm_config`, `load_model` head sharing.
- `vllm/model_executor/models/qwen3_5_mtp.py::compute_logits`: uses `lm_head`;
  proposer shares this object with the target. Never quantize it in place.
- `vllm/v1/worker/gpu_model_runner.py`: draft-call closure,
  `_copy_draft_token_ids_to_cpu`, `take_draft_token_ids`, `_fc_end_step`.
- `vllm/model_executor/offloader/mtp_forecast.py`: `ForecastRuntime`,
  `HistoryRing`, `reduce_router_rows`, `depth_masks`, `ForecastManager.poll`.
- `agents/agents_MTP_pred/models/H6_...-priors9s10-hist10/` (workspace root):
  `model_card.json`, `token_predictor.py::JointTokenExpertPredictor.forward`,
  `HistoryEncoder.forward`, `GroupedDecoder.forward`.

### Ordered methods

**O0 — Attribute the remaining cost before choosing large changes (first).**
Use a short validation-only A2g/A2fg/A3g profile, with separate CPU wall and GPU
stream timelines. Split head projection, argmax, MTP forward/attention metadata,
capture (40 layers), history reduction/update, history encoding, transformer,
output heads, top-M/pack, D2H and host install/scoring. Include CPU allocation,
event polling and any copies/synchronization. Record actual decode batch and
active rows. Diagnostic synchronization/profiling is allowed only in diagnostic
runs; remove it from L runs. Microbench replay uses actual captured hiddens and
metadata, not only random tensors. Do not restart the ~8 h stopped ladder merely
to obtain this attribution; obtain new run authorization in the implementation
session, respecting the previous stop.

**O1 — Remove unused draft-ID host transport in DO (small, low risk).**
The draft-call closure still calls `_copy_draft_token_ids_to_cpu` although
`take_draft_token_ids` returns None in DO. Add a DO-specific bypass after auditing
all consumers, preserving device IDs for `_fc_end_step` and required bookkeeping
such as `prev_num_spec_tokens`. Avoid the copy-stream wait, tiny D2H, event record
and request-ID list work where unused. Test ordinary speculation with the knob
off and DO with the predictor both enabled and disabled. Bytes saved are tiny;
the possible benefit is launch/host overhead. Do not promise milliseconds.

**O2 — Reduce only active capture rows (high-priority forecast candidate).**
`_hist_impl(k,b)` currently reduces all of `cap_logits[k]`, sized
`max_num_seqs * (n_hist+1)`, regardless of b or `_n_rows`. At max_seqs=1,
r13 pure decode reduces 11 rows/layer although only one is current. Add static
capture-row buckets or a pure-decode graph reducing b rows; retain the existing
prefill/mixed path initially. Remap/pad row indices correctly and keep scratch
slots, real top-8 splice, BF16 softmax and top-k tie behavior. A reduction in
row count is not an 11x claim for total history or predictor cost. Then consider
fusing softmax/splice/tail-topk, and the two per-layer capture copies, only if
profiling still points there.

**O3 — Reuse host staging/events and streamline install (small, measured first).**
`_h2d` creates and pins a fresh CPU tensor for every metadata upload; `end_step`
creates events per iteration. Preallocate pinned metadata per buffer/bucket;
reuse only after the H2D reader finishes. Bound/recycle completed event records
only after auditing quarantine, pending blocks and buffer readers (the runtime
keeps `ev_side_done` by iteration). Profile host OR, q1/q2 recomputation, scoring
and per-layer poll; use vectorization or a compiled CPU kernel only if material.
Retain poll-before-eviction semantics, full A2f shadow work and D11 ordering.
This is not permission to reduce poll frequency and silently worsen freshness.

**O4 — Decode only requested predictor output depths (exact math candidate).**
Today `h_use` slices logits in `depth_masks`, after all seven output depths have
passed through the dense head and grouped decoder. Add an inference wrapper
that retains the complete transformer sequence but selects output states
`0:h_use` before those heads. Keep the full-logit diagnostic path for Gate 3b.
Benefit exists only at H_use<7 and affects heads/packing, not the transformer or
six MTP steps. Validate retained logits/masks; different GEMM shapes can change
rounding even though the computation is mathematically equivalent.

**O5 — Cache invariant history projections (moderate complexity).**
`HistoryEncoder` recomputes routing scatter + `rout`, token LayerNorm + `tok`
and role features for all ten past tokens each step. Store these invariant
components when a real token enters the ring, then gather and add current
`off(offset)` and distance terms each forecast, preserving addition order as
far as possible. Offsets, distance, validity and transformer outputs are NOT
invariant. Preserve chunk-tail retention, resets, generations and side-stream
ownership. Benchmark total work including insertion-time projection and graph
memory; small per-token GEMMs may be less efficient than the current batched
projection. A related optional experiment is precomputing static prior input
projections by prior-table row; account for extra GPU memory, dtype/rounding and
checkpoint identity before adopting it.

**O6 — Fuse/compile predictor and packing after profiling (numerical gate).**
Graphs already remove launches; they do not fuse dense scatter/cat/normalization
or grouped decoder operations. Try an inference-only compiled wrapper, static
weight casting where safe, and top-M directly to uint16 masks without the
`(B,H_use,10240)` int32 selection intermediate. Avoid wholesale dtype conversion:
normalization and prior/history math have existing FP32 contracts. Check masks
and boundary ties, not just average logit error. Retain per-request masks for
contributor removal. Prefer isolated wrapper code over editing exported model
artifacts; verify graph/eager parity and memory for every batch bucket.

**O7 — Full-vocabulary head kernel + argmax (largest exact-path target,
limited by weight traffic).**
Benchmark a decode GEMV specialized for B=1/2/4, optionally fused with tiled
argmax, against the existing head. Preserve logit processing, vocabulary bounds,
BF16 output rounding and lowest-index tie semantics. Qwen3.5 MTP currently has
no `get_top_tokens` implementation; turning on `use_local_argmax_reduction`
alone is not an implementation, and TP=1 offers no all-gather saving. All six
~1 GB weight reads remain for exact full-vocabulary search, so fused argmax
alone cannot remove the measured 10.9 ms. Do not assume a new kernel beats the
already bandwidth-heavy baseline; keep it only with measured improvement and
draft/hiddens parity. Full proposal-loop capture, including head and argmax,
is a later option if O0 finds host gaps; sequence metadata and KV addresses
must remain valid and the eager target stays outside the graph.

**O8 — Draft-only compressed head or vocabulary shortlist (highest potential
bandwidth reduction; approximation experiment, separate scope decision).**
Use a separate draft head representation (e.g. weight-only INT8/INT4 with an
A40-compatible measured kernel), retaining the target BF16 head unchanged.
Quantization/dequantization overhead and extra memory must be measured; do not
assume hardware support or a speedup from dtype alone. Alternatively project
only a candidate vocabulary derived from target top-k or training/validation
statistics, with a full-vocabulary fallback. A shortlist margin does NOT prove
the global argmax is inside the shortlist. BF16 re-scoring a few quantized
candidates likewise does not certify exactness. Track draft disagreement,
hidden drift, per-depth DO routing recall, hit-rate gain and actual TPOT.
Target sampling remains unchanged in DO, but forecast inputs/quality change.
These variants cannot pass as transparent Phase 5c optimizations and must not
replace the frozen baseline silently.

**O9 — Amortize drafting and prediction over several target iterations
(high potential; forecast-policy experiment, separate scope decision).**
Try refresh interval 2, then 3, reusing the remaining depths of the original
block at its original T0; never shift old depth zero to the current iteration.
Continue real-token capture/history and lifecycle invalidation every step.
Do not extend expired masks: fall back to the defined no-forecast policy.
Avoid drafter execution as well as predictor execution on skipped refreshes;
audit MTP KV catch-up first, because subsequent proposals may depend on draft
state for target tokens skipped in between. Advance any necessary state or
rebuild it, and include that cost. Deliberate refresh skips need their own
counter, separate from overload drops. Report forecast age, coverage and
remaining usable depths; the current freshness gate alone does not characterize
this policy. Compare same-trace predicted/truth/empty replay at the new install
schedule. Adaptive refresh may follow the fixed-cadence experiment, not precede
it. Pure-prefill drafting can similarly be skipped only after a KV/state audit;
history updates must still run, and this mainly affects TTFT/mixed workloads.

**O10 — Overlap more work (conditional, lower priority).**
Start capture reduction/history after the target forward while drafting runs,
then make prediction wait for both; currently the side stream starts after
drafting. Preserve reset FIFO and buffer ownership. This can hide history work
but can also slow the bandwidth-bound head. Moving the whole drafter beside
the next target forward is much riskier: shared scratch/KV state, contributor
lifetimes and layer-0 forecast deadlines all require redesign. Measure target
slowdown, freshness and total wall time, not side-stream time alone. More
buffers are useful only if stalls appear; prior measurements had zero stalls.

**O11 — Shorter/no drafter or smaller predictor (research, outside current
frozen-model scope).**
Train/distill DO-specific K=0/1/2/3 or context/history-only predictors, or a
smaller transformer/decoder. Evaluate routing recall and cache/latency benefit,
not verify-mode AP alone. r13 has `mask="all"`: every retained output can depend
on every draft, including draft_6's static prior, even though draft embeddings
are disabled. Thus reducing H_use does not permit reducing K, and omitting the
last lm_head call changes inputs despite its token not feeding another MTP
step. Zero-filling missing drafts or reusing token IDs is an approximation,
not a compatible shortcut. Training changes remain out of scope unless chosen
explicitly. Verified speculation (5a) is a separate way to amortize drafting by
accepting tokens; it requires its existing separate decision and protocol.

**O12 (extra, found by O0 on 2026-09-25) — Stop bookkeeping from waiting
for the drafter (exact).** The O0 nsys profile (A3g, bs=1, 30%) shows
`_bookkeeping_sync` blocking ~8.8 ms/step in `cudaEventSynchronize`: `_to_list`
records its sampled-token D2H event *after* the drafter was queued on the
main stream, so the host waits for all six drafter steps to get a token
sampled before them. ~5.8 ms of host work (engine loop, preprocess, the next
forward up to its first blocking sync) could overlap that GPU tail. Method:
in DO mode, enqueue `_to_list`'s pinned D2H + event right after sampling,
before the drafter launch (not when routed-experts capture needs the later
event); bookkeeping then waits only for sampling. GPU work order is
unchanged, so tokens, drafts, hiddens and forecasts stay bit-identical. To
keep the forecast schedule identical (install at the next iteration's layer
0, lag 0), the layer-0 poll host-waits on the previous iteration's pending
block event instead of installing late; this relaxes D7's "never waits"
only at that point, where the host previously waited in bookkeeping anyway.
Own knobs; Gates 3a/3b/3d/3f and the drafter identity check apply.

### Execution status (2026-09-25)

Exact path done (PROGRESS "Phase 5d execution"): O0, O1, O2, O3 (install
recompute), O12 adopted, all exact; O4 and O7 measured and rejected (not
bit-exact / negligible); O5/O6 not pursued because after O12 the forecast's
GPU work is off the critical path. bs=1 / 30%: A3g -2.59 ms/token, A2g
-2.00 ms, but A3g is still +12.2 ms (+10.8%) behind A1-lru on the same
requests. The remaining cost is the drafter: its ~9 ms GPU tail (six
full-vocabulary head reads) that the next iteration's layer 0 waits for,
plus its host launch work. Only non-exact or semantics-changing methods
can remove it, each needing a scope decision:
- **O8** a draft-only compressed head / shortlist (drafts change; extra
  head memory against Gate M);
- **O9** refresh every 2-3 iterations (aged blocks; MTP KV catch-up audit);
- **O10 (drafter beside the next forward)** a separate drafter stream so
  the next forward's layer-0 sync no longer waits for it; forecasts then
  install a few layers late (depth 0 lost for those layers). Found hazard:
  the drafter reads and edits runner-owned attention metadata
  (`common_attn_metadata` seq_lens/slot mappings/block table) that the
  next `_prepare_inputs` rewrites on the main stream, so its inputs must be
  snapshotted into proposer-owned buffers first; cross-stream tensor
  lifetimes need `record_stream`. The drafter's host launch work stays on
  the critical path unless the proposal loop is also graph-captured.
Or accept the gap and run Phase 4 / the full ladder with the 5d defaults.

### Implementation sequence and acceptance

1. O0 attribution, then O1/O2; consider O3/O4 next. These have concrete removable
   work and bounded changes. Give each method its own knob and before/after
   result. O4 with H_use=7 is a no-op, not a speedup.
2. Use the profile to choose O5/O6/O7. Do not spend large kernel effort on work
   hidden behind the target or a component already close to its traffic limit.
3. Present O8/O9 tradeoffs if exact-path savings cannot close the gap; O10 is
   conditional and O11 remains research. Keep baseline and approximation arms
   separately named. Record changed semantics and gates before implementation.
4. For semantics-preserving work: run local syntax/diff checks before execution,
   existing lifecycle/assembly tests as applicable, then eager-vs-optimized
   drafts/hiddens, Gate 3-pre/3a/3b/3d and 3f. Include bs=1/2/4, reorder,
   prefill/mixed steps, short history and slot reuse. Strict 5c draft/hiddens
   identity remains the default; a kernel that fails it becomes an explicitly
   proposed numerical variant rather than weakening the gate silently.
5. Measure short isolated microbenchmarks first, then matched validation L
   cells A1-lru/A2g/A2fg/A3g with identical knobs across affected arms. Preserve
   full A2f shadow semantics. Report component wall/GPU times, paired TPOT,
   hit rate, TTFT, throughput, freshness/stalls and peak memory. Gate M still
   applies, especially the tight 50% configuration. T/dump times are diagnostic.
6. Only after correctness and a useful short-run gain, run the authorized full
   ladder (fresh output directory; preserve the stopped partial cell as an
   artifact). Retain D10 repeats/CIs for final claims. No test-split tuning.
   Phase 4's success criterion remains a live latency improvement versus A1;
   a faster drafter alone is not evidence of that outcome.


## Phase 6 — Baseline speedup (LRU-only; implementation handoff, 2026-09-25)

### Objective, evidence and comparison contract

Make the no-drafter LRU baseline faster by reducing host execution, launch and
synchronization overhead, keeping the GPU supplied with useful work. Optimize
end-to-end TPOT first; GPU activity is an explanatory metric, not the objective.
An extra kernel or busy-wait that raises utilization without lowering latency
is not a win. Preserve BF16 model weights, routing, sampling, expert capacity
and global LRU behavior in the initial implementation track.

Evidence from PROGRESS Phase 5d: an **A3g**, bs=1, 30% profile showed target
forward 139.5 ms host wall versus 14.2 ms main-stream GPU work; the entire
profiled step was 158 ms versus about 127 ms unprofiled. The no-spec A1-lru
matched validation measurement was 113.19 ms TPOT. This strongly motivates
host-path work, but does not measure the A1 bottleneck directly. Host wall
includes GPU waits; main-stream work excludes copy-stream work. Therefore
139.5−14.2 is neither measured CPU execution time nor measured GPU idle time.
The existing nsys node tracing inflated graph-launch cost dramatically. First
measure A1 and separate CPU running, descheduled, CUDA-waiting, copy-engine
activity, and periods when neither compute nor copies are active.

Baseline for Phase 6:
- Qwen3.5-35B-A3B, TP=1, BF16, A40, **no speculative config**, no predictor,
  forecast/truth runtime or prefetch; predict-k=0 and prefetch-horizon=0.
- 30% / 3,072 expert slots, bs=1 first; then bs=2 and bs=4. Fixed KV allocation,
  max model length, request manifest/order, token limit, sampling and warm-up
  across each pair. Record actual decode batch and mixed/prefill steps.
- Existing A1-lru means decode LRU with **prefill MRU**, waves=1, eager target,
  prefix caching off and async scheduling off (`run_cell.py` defaults).
  Preserve this for the historical comparison. If LRU for prefill is desired,
  label it LRU/LRU and establish a separate baseline; do not conflate the two.
- Call the starting snapshot `A1-base`, each individual variant `A1-S6-Bn`,
  and the combined winner `A1-fast`. Record commit plus patch fingerprint,
  all flags/env, software versions and machine placement. Phase 5d is currently
  uncommitted; commit hash alone does not identify this baseline.
- Sanitize inherited feature env vars and assert the actual loaded configuration
  has no MTP/forecast/prefetch. Keep L runs to basic counters with tracing,
  dumps, detailed stats and diagnostic NVTX/profilers disabled.

### B0 — Attribute A1 time and establish an honest ceiling (first)

Use `run_cell.py`, `profile_attr.py`, and the existing validation manifests.
Extend instrumentation/reporting only as needed; the P runner currently forces
`--cuda-graph-trace=node` and disables CPU sampling/context-switch tracing.
Use separate short runs for a lower-overhead CUDA timeline and CPU stack/
scheduling attribution (e.g. py-spy as the server's parent, as already used).
Do not collect every expensive profiler at once. Compare profiled versus
unprofiled step times and never use P/T runs for latency claims.

Add coarse offloader ranges, then focus on the largest range:
1. Attention/dense/router work and Python model dispatch between MoE calls.
2. `torch.unique(topk_ids)` and `.tolist()`; count CUDA APIs/waits per layer.
3. Hit/miss classification, `bump`, pin, victim selection, load bookkeeping.
4. CPU-side submission of expert H2D copies, actual copy duration and bytes.
5. `publish`: map construction/upload, tensor allocation, parameter rebinding.
6. Fused-MoE launch/compute, event/timing management and stats/trace scaffolding.
7. Runner preprocess/sampling/bookkeeping and scheduler/IPC/client overhead.

Report per-step and per-layer median/p95, API counts, copies by direction/size,
CPU on-core samples, and a chronological critical-path diagram for a typical
all-hit layer and a miss layer. Compute interval unions on a common timeline
for SM activity, copy activity, their overlap and neither active; do not sum
concurrent durations or subtract GPU duration from nested NVTX wall ranges.
Count all-hit/mixed-hit/all-miss layers. Report total required expert bytes and
measured PCIe bandwidth, including launch gaps. Form a rough bound using actual
compute plus non-overlappable transfer/dependency costs; do not promise a
113 -> 14 ms baseline just from the old profile.

Deliverable: `phase6/b0/` reports plus ranked attributable costs in PROGRESS.
No optimization receives a claimed millisecond saving until measured.

### B1 — Lean fixed-LRU execution path (first implementation candidate)

`expert_cache.py::iter_expert_waves` still creates/records/queries compute and
gap timing events when detailed stats are off. `load` similarly records transfer
timing. These feed adaptive waves, transfer regression and prefetch budgeting;
A1 uses fixed waves=1 and no prefetch. Add a capability-gated lean mode that
bypasses timing consumers/producers only when none of those features needs them.
Keep dependency events for copy completion and slot safety, without timing
where timing is unused. With adaptive waves/prefetch/diagnostics enabled,
retain the existing instrumentation or a separately validated sampling scheme.

Skip prediction/EMA/prefetch scaffolding when disabled, and avoid constructing
`step_record` when no trace writer is active. Gate stats-only per-key provenance,
`_ever_loaded`/refetch tracking and source/episode bookkeeping when genuinely
unused; audit all readers and basic/report contracts first. In `bump`, LRU
reads recency but frequency and `_max_freq` are still maintained: skip them
only for configurations with no LFU/distance/stateful consumer, preserving the
prefill policy and generic fallback. Keep required hit/miss/bytes counters and
error checks. Do not delete features or change reported values to zero while
claiming they were measured. This is a runtime fast path, not an L-only trick.

### B2 — Replace variable-size routing extraction with a fixed-size handoff

At each of 40 routed layers, current code executes `torch.unique(topk_ids)` then
`needed_gpu.tolist()`. For bs=1/2/4 decode the input is only B*8 IDs. Prototype
one non-blocking fixed-size copy of those IDs into persistent pinned memory,
record an event, perform independent host work, and wait only when the CPU
actually needs the IDs. Deduplicate/sort this tiny array on CPU to reproduce
`torch.unique`'s current ascending needed order, including duplicates and batch
padding. If beneficial, narrow IDs after verifying the global expert range.
Keep the existing prefill path first; large-token prefill may favor a GPU
bitset/compaction plus bounded readback instead.

This removes GPU unique/compaction and dynamic-size host handoffs, but **does
not eliminate the route dependency or the need for CPU-visible routing before
CPU-controlled demand loads**. Do not report it as synchronization-free. Use
per-layer or ring-owned pinned buffers with completion-safe reuse; no host
reads before event completion, no whole-device synchronize. Benchmark all-hit
and miss layers separately, including GPU stalls caused by the host response.

### B3 — Persistent expert-map publication and prebound pool views

`_GlobalExpertCache.publish` already uses pool indirection (no dense expert
weight gather) and a persistent map, but each wave still fills the map, creates
two device tensors from Python lists and scatters, then reassigns parameter
`.data` and `local_num_experts`. Do not reimplement the eliminated weight gather.

Prototype a persistent CPU pinned 256-entry int32 map, filled with -1 and the
current gid->slot assignments, followed by one async upload to the existing
GPU map. Compare with a compact persistent (gid,slot) upload + fill/scatter
kernel; at 256 entries a full-map upload may be cheaper. Eliminate allocation
and implicit pageable staging. Bind the fixed pool parameter views and local
expert count at initialization if all consumers permit it; retain the generic
path for incompatible configurations. Preserve -1 for experts outside a wave.
A persistent residency map alone is insufficient for the two-wave path because
hits and misses must be masked into separate contributions.

H2D staging cannot be refilled while an earlier upload reads it. GPU map updates
must follow all previous readers on the correct stream. Include shared-expert,
aux-stream and mixed-step cases in the ownership audit. Test output parity and
pool-slot reuse, not just map values. This should prepare static addresses for B5.

### B4 — Reduce cache-control Python work where B0 shows it matters

The current victim path already has slot-array mirrors, vectorized feature
gathers and argpartition; the prior policy work reduced much of its overhead.
Do not assume victim scoring explains the full host gap. Profile dictionary/
tuple/set construction, pinning, metadata updates and copy submission too.

Candidates in `_GlobalExpertCache`: integer keys `layer_idx*256+expert_id`,
dense key->slot/last_used arrays for the fixed 10,240-key domain, preallocated
needed/hit/miss/free-slot workspaces, and a native loop combining classify,
recency update, pin and victim/admission bookkeeping. Maintain a compatibility
path for policies/tests that mutate dictionary mirrors. Cross Python/native
only once per meaningful batch of work, not once per expert.

A specialized LRU queue/heap is a later candidate if scans still dominate;
it is not automatically identical. All needed experts get the same tick in
`bump`, and the existing argpartition/free-slot ordering determines observable
tie choices. Preserve selected victims/slot assignment on reference traces;
if a new tie convention is desired, declare it as a separate policy variant.
Never replace global LRU with per-layer LRU or individual-touch OrderedDict
order and call it the same baseline. Keep current-step pins and prior GPU
readers safe. No native rewrite without measured benefit over the array path.

### B5 — Capture target GPU segments around CPU cache decisions (high leverage)

The target currently runs eagerly. Simply removing `--enforce-eager` cannot
capture the dynamic Python generator, host routing readback and cache decisions.
Use `layers/fused_moe/runner/moe_runner.py` (the `iter_expert_waves` boundary),
model forwards and the runner's graph infrastructure to prototype **one layer**:
- Stable attention/dense/router segment up to routing availability.
- CPU route extraction and LRU demand load/map publication outside capture.
- Static routed-expert compute segment after the map/weights are ready; include
  adjacent elementwise work where input/output ownership permits.
Expand only after profiling demonstrates fewer launches and shorter idle gaps.

Capture the existing kernels first (eager backend, as in 5c); fusion/Inductor is
a separate numerical experiment. Fixed pool/map/workspace addresses plus device
metadata carry changing routes, token positions, KV/state and slot maps into
replay. Capture decode buckets 1/2/4 with explicit padding masks; use eager
fallback for unsupported prefill/mixed shapes initially. Account for Qwen3.5
attention/GDN state updates, shared experts and any auxiliary streams. Capture
warm-up must not pollute cache/LRU/sequence state used by measured requests.

No tensor addresses or host decisions may be accidentally frozen into a graph.
Do not capture H2D weight loads with stale expert source/destination addresses.
Maintain copy-stream event dependencies outside/at graph boundaries. Test
varying routes, frequent eviction, reused slots, request reordering and long
positions. Count actual graph replays/fallbacks, graph memory and capture time.
If dispatch/CPU overhead remains, enlarge GPU-only segments rather than creating
many tiny graphs. This changes D2's eager-target constraint only for labeled
Phase 6 variants; the old eager path remains the comparison/fallback.

Execution refinement (2026-09-25): B5 uses vLLM's existing piecewise
machinery rather than a custom one-layer capture. New ops
`vllm::moe_forward_out` / `moe_forward_shared_out` write into buffers allocated
in the preceding captured piece and are appended to the splitting ops under
`VLLM_EC_TARGET_GRAPHS=1`; the target compiles with mode VLLM_COMPILE, backend
`eager` (custom ops stay `all` = the eager kernels), PIECEWISE, capture sizes
1..bs. The expert_cache "requires --enforce-eager" validator allows exactly
this combination. `RMSNormGated` calls an opaque `vllm::rmsnorm_gated_fla`
op while Dynamo traces (FLA's launcher is untraceable). Everything inside the
MoE op, including the cache's host decisions and H2D loads, stays eager, so no
weight/map address is frozen into a graph.

### B6 — Lower demand-transfer submission overhead and overlap useful work

`_copy_into` submits Python `copy_` calls for each missed expert and each weight
parameter (w13/w2). Cache source/destination views or submit a batch of direct
pinned-host copies from native code, preserving the same addresses and bytes.
Use any available batched-copy facility only after checking the local runtime.
Do not introduce a CPU gather of multi-MB weights without measuring the extra
host bandwidth/latency against the saved submissions. A packed representation
may reduce calls but needs an explicit layout, memory and kernel-compatibility
plan. No expert-weight quantization in this track.

Preserve fork-event protection against overwriting slots still read by previous
kernels. Relax a broad copy wait only with per-slot last-reader dependencies
proved correct. Coalesce contiguous sources/destinations only when actually
contiguous. Report bytes/expert, copies/miss, submission time, transfer bandwidth
and exposed copy time. More streams cannot increase the PCIe bandwidth ceiling.

Separately benchmark existing waves=2 and adaptive waves against waves=1:
launch resident-hit compute while missing experts transfer. Benefit is bounded
by min(hit-compute, miss-copy), minus second-wave/map/reduction overhead; earlier
Qwen3-Coder results are not proof for Qwen3.5. Shared experts execute once.
Two-wave accumulation may change BF16 rounding, so keep it a labeled numerical
variant unless exact output gates pass. Adaptive timing requirements override
B1's event suppression. Start with fixed choices before an adaptive policy.

### B7 — CPU placement and engine overhead (profile-directed)

Verify GPU/NUMA/PCIe topology, memory placement of the pinned expert backing,
CPU affinity/migrations, thread counts and competing processes. The runner
already uses `numactl --cpunodebind --localalloc`: use that as the starting point,
not a proposed new optimization. Compare engine-core affinity to a few physical
cores with front-end/tokenization work on other suitable cores, and cap BLAS/
OpenMP thread pools only if oversubscription is observed. Record settings;
no global governor/driver/system changes as part of this plan.

Measure model Python dispatch, repeated forward-context/config work, attention
metadata preparation and sampled-token readback. Phase 5c already fixed the
known eager-backend AOT hash loop; verify it remains fixed rather than counting
it as a new gain. Optimize proven repeated computation/allocation and trim
scheduler/IPC work only after separating engine time from HTTP streaming time.

Async scheduling can be trialed later in this **no-speculation** baseline, with
supported Qwen3.5 state/worker paths audited first. It may overlap between-step
CPU work but cannot remove intra-layer routing/load dependencies. Reordering
requests changes batch composition; validate against a deterministic replay of
step inputs and report live serving effects separately. D3's async prohibition
still applies to DO arms. This experiment does not enable async for them.

### B8 — More ambitious removal of host decisions (only after B1-B7 evidence)

If the per-layer CPU round trip still dominates, prototype GPU-resident
residency/recency metadata and routing->slot-map construction, with a bounded
miss descriptor passed to a native host loader. An all-hit path could execute
without waiting for the host, but exact global LRU requires every hit's tick to
be visible before the next eviction. Ordered hit logs must be flushed before
host victim selection, or LRU selection must move to the GPU too. Host/device
mirrors need a precise ownership protocol. A device flag polled every layer
merely moves the synchronization unless execution can progress without it.

Keep scope to one-layer replay first: bounded miss queues, pins, admission,
last-reader events, and identical eviction/output traces. Dynamic device-driven
host loading is not a normal monolithic CUDA graph; identify a supported
mechanism before committing to the design. GPU kernels reading pinned host
weights directly or CPU expert computation are separate bandwidth/compute
architectures, not assumed shortcuts. Abandon this branch if complexity or
CPU service latency exceeds measured benefits of the segmented path.

### B9 — Throughput tuning and final baseline lock

After fixed-bs latency improvements, sweep concurrency/batching separately at
bs=1/2/4 and larger sizes only if memory permits. Larger batches can amortize
launch/read costs but increase union-of-experts traffic and change TTFT/TPOT;
report the latency/throughput tradeoff, not just higher GPU utilization. Keep
capacity fixed for execution comparisons. Capacity/KV repartition, prefix
caching and altered prefill policy are separate configuration studies with
fresh baselines, not execution speedups credited to B1-B8.

Lock A1-fast with reproducible commands and a patch/commit identity. Afterward,
rebase shared execution improvements into MTP/forecast arms and remeasure their
costs before drawing another A1-vs-A3 conclusion. A faster target can expose
forecast work that was previously hidden; Phase 5d's overlap conclusion may no
longer hold. Do not compare newly optimized A3 against historical slow A1.

### Execution order, agent work packages and gates

This is a handoff, not a request to spawn implementation agents in this turn.
- **6a / B0:** baseline/profile owner produces attributable cost and deterministic
  routing/step fixtures; this is a prerequisite for ranking expensive work.
- **6b / B1-B3, B7 placement:** start with lean instrumentation, fixed-size routing
  readback and static map publication, each with a knob and isolated result.
- **6c / B4-B6:** choose measured CPU-control, segmented-graph or transfer work.
  B5 depends on stable map/weight ownership from B3. Multiple agents may prepare
  isolated patches after interfaces are agreed, but `expert_cache.py` changes
  need one integration owner and latency cells run strictly serially.
- **6d / B7 scheduling, B8:** investigate remaining critical-path costs only if
  simpler changes leave meaningful headroom. Defer/reject with evidence.
- **6e / B9:** combine winners, rerun validation and lock A1-fast.

Required acceptance:
1. Preserve existing uncommitted 5d work. Before code execution, run local syntax
   and diff checks. Use existing expert-cache tests and add focused invariants
   for changed ownership/ordering; no implementation-mirroring test explosion.
2. CPU deterministic trace replay: identical needed order, hits/misses, victim
   selections, admissions, pin safety and final cache state at 20/30/50% capacity,
   including all-hit/all-miss/duplicate IDs and prefill/mixed cases. Generic
   policy fallback remains functional. No data races or pool errors.
3. GPU controlled replay and live validation at bs=1/2/4: identical greedy tokens
   and routing for exact-path variants, selected layer outputs where graphs or
   map/copy changes demand it, matched-step cache outcomes. Live batch scheduling
   can change even without a policy change; use captured step inputs to separate
   execution correctness from scheduling effects. Label numerical variants and
   define their evaluation before adopting any gate relaxation.
4. For each candidate, short paired validation L cells with a fresh process and
   identical warm-up/config, diagnostic profiles separately. Reject gains that
   disappear without profiling. Final combined comparison: at least 3 randomized
   blocks of A1-base/A1-fast on the same validation request set, paired TPOT CI,
   p50/p95 TPOT, TTFT, tokens/s, observed batch, hit/miss count, expert bytes,
   CPU utilization, GPU compute/copy/idle intervals, and peak GPU/pinned memory.
   Profile activity metrics need not come from the timed L cells.
5. Preserve capacity and memory headroom (Gate M <=44 GiB where applicable),
   including graph/workspace additions. No increasing cache size to disguise
   execution overhead. Keep a change only with a repeatable end-to-end gain and
   no unexplained correctness or memory regression; report negligible results.
6. Write results, active knobs and rejected ideas to PROGRESS/TODO after every
   work package. Use a new `phase6/` output root; do not resume/overwrite the
   stopped ladder. No test-split tuning or Phase 4 launch as part of planning.


## Phase 5e — Horizon-OPT overhead on the Phase 6 stack (2026-09-26)

### Why the 5d picture changed

5d measured A3g at 125.4 ms vs eager A1 113.2 ms (+12.2 ms, +10.8%) at bs=1 /
30%. Phase 6 then made A1 41.0 ms (A1-fast, exact). The drafter's ~9 ms GPU
tail + host launch work is now ~30-35% of a baseline step, while the eviction
gain is bounded by the miss cost: at A1-fast each decode miss is one ~6.3 MB
expert copy (~0.26 ms); +1.1 pp decode hit (the r13 A3 gain at bs=1/30%) is
~3.5 fewer misses/token, ~0.9 ms/token. The forecast arms also still ran the
eager target: none of B1-B5b applied.

### Review of the 5d items against the new baseline

- O1, O2, O3 (recompute), O12: keep (exact, default on). O12's layer-0 wait
  becomes the dominant stall once the target is fast (the host reaches layer
  0 even sooner); it stays exact.
- O4/O7: still rejected (not bit-exact / <1 ms).
- O5/O6: only if the new attribution shows forecast GPU work on the critical
  path.
- O8/O9/O10: still semantics-changing; 5e measures their headroom so the user
  can decide. O10 (drafter beside the next target forward) gains relevance:
  A1-fast leaves the GPU idle for a large share of each step (host-driven
  per-layer cache control), which a side-stream drafter could fill.

### Ordered steps

**E1 — Forecast arms on the Phase 6 stack (exact, required).**
- `VLLM_EC_TARGET_GRAPHS` split ops only for layers the expert cache manages;
  the drafter's (resident) MoE stays inside the drafter's piecewise graphs.
- Draft-only mode under target graphs: the target sees 1 token/request, so the
  runner uses `uniform_decode_query_len = 1` (vLLM otherwise rounds capture
  sizes to multiples of 1 + K = 7 and fails for bs <= 4).
- B1 lean for stateful forecast policies (horizon-OPT, shadow): CPU
  equivalence test with forecast installs (maps/residency identical to lean
  off). B2/B3/B5b already apply.
- `run_cell.py --phase6 fast` works for every arm (drafter graphs come from
  the target capture; `VLLM_MTP_DRAFTER_GRAPHS` only matters under an eager
  target).
- Gates: A3g-fast vs A3g (eager target, same 5d knobs): text identical,
  decode hits/misses and forecast counters identical (bs=1; bs=4 via
  offline deterministic parity if the live step mix differs); Gate M at 50%.

**E2 — Re-attribute (bs=1/30%, validation).** Matched L cells A1-fast,
A2g-fast, A2fg-fast, A3g-fast (overhead ladder), then py-spy + a short nsys
profile of A3g-fast: drafter host/GPU, forecast side stream, layer-0 wait,
install/scoring, policy victim selection vs LRU.

**E3 — Exact reductions chosen from E2** (each knob-gated, exact gates as in
5d/Phase 6), e.g. lean bookkeeping in the forecast hot path, drafter
proposal-loop host work, install/scoring on the critical path.

**E4 — Tradeoff report for the semantics-changing options** with measured
headroom (O10 overlap, O9 cadence, O8 compressed head), for a user decision.
No test-split tuning; validation split only.


## Phase 5e proposals — S1-S4 and explorations X1-X3 (for approval, 2026-09-26)

### Cost model these proposals act on

From the ladder, profiles and the A3 grid (PROGRESS 5e): **A3 - LRU ~=
F - 0.26 ms x (misses avoided per step)**, with a fixed cost F ~= 15-16 ms
per step in all six grid configs (drafter ~11.7 ms, forecast path ~3.2 ms).
Break-even ~58 avoided misses/step; only 30%/bs=4 (79/step) reaches it.
Every proposal lowers F; S3/S4 trade some forecast freshness for most of F.

Background facts used below:
- A step = one target forward over 40 layers (~1.03 ms/layer at bs=1/30%
  fast; ~2.9 ms/layer at bs=4), then sampling, then the drafter (6 MTP
  steps, ~13.7 ms GPU at bs=1, of which six ~1 GB head reads 11.0 ms), then
  the predictor on a side stream (~1 ms GPU). Today the next step's layer 0
  host-waits for that whole chain (`fc: l0_wait`, 9.6-12.7 ms/step).
- r13 top-8 recall by depth (Gate 1c, validation): d0 .712, d1 .671, d2
  .608, ... The in-force block from the previous iteration already covers
  the current token at its depth 1: a late block falls back to a
  ~4 pp-worse forecast, not to no forecast (horizon-OPT keeps using the
  in-force block's remaining depths at its original T0).
- r13 has `mask="all"`: every output depth depends on all six drafts, so a
  prediction without (some) drafts is an input-distribution change, not a
  subset of the current computation.

### S1 — Per-layer routing capture off the host path (exact)

Today `iter_expert_waves` calls `ForecastManager.poll` and
`ForecastRuntime.capture_layer` in every layer: two `index_select`s, a
`.long()` cast and three view creations -> ~240 host-side torch calls per
step, +3.5 ms profiled (~2 ms unprofiled), all on the host-bound critical
path.
- Router logits: a new non-splitting custom op in the Qwen3.5 MoE block
  (right after the gate GEMM, inside the target's piecewise CUDA graph)
  copies the step's logits into a persistent staging buffer
  `[L, max_graph_tokens, E]`; replayed with the graph, zero host cost per
  layer. One gather at `end_step` moves the active rows into `cap_logits[k]`.
- Top-k ids: B2 already reads each layer's top-k back into a pinned host
  buffer; write them into a pinned `[L, rows, 8]` staging array (numpy) and
  upload once per step into `cap_topk[k]` (or capture inside the B5b expert
  graph if the host copy measures slower).
- Prefill / mixed / non-graph steps keep the current per-layer path.
- `poll` stays (a deque check when nothing is pending); S3/S4 need it for
  mid-iteration installs.
- Knob `VLLM_MTP_CAPTURE_STAGED` (default off until gated).
- Gates: Gate 3b input exactness (history/ctx rows bit-identical) at bs=1
  and 4 with prefill/mixed/reorder/finish; live A3g-fast text, decode
  hits/misses and forecast counters identical to S1-off.
- Expected: ~-2 ms/step at every config (F 15 -> ~13 ms).

### S2 — Draft-independent predictor work beside the drafter; cheaper scoring

Two parts, different kinds:
- **S2a (exact):** split the forecast graph so the stages that do not read
  drafts (context/top-32 ctx embedding, history reduction/update, history
  encoder, prior of the sampled token) run on the side stream as soon as the
  target forward ends, concurrently with the drafter; only the draft-dependent
  tail (draft embeddings, transformer, heads, masks) waits for the drafter.
  Offline stage timings (5d `bench_forecast`): draft-independent ~0.2-0.3 ms
  of the ~1 ms predictor. Horizon-OPT scoring/install: vectorize or cache
  the q-table recompute and victim scoring (+0.6 ms profiled vs LRU).
  Expected -0.3 to -0.6 ms. Exact: forecasts and victims bit-identical
  (Gate 3b + live counters).
- **S2b (the "next-token-only" early prediction):** a depth-0-only forecast
  available before the drafter finishes is only useful if the next step is
  allowed to start before the drafter finishes. With the drafter on the
  main stream the next step's GPU work queues behind it anyway, so S2b needs
  S3 and is specified as stage A of S4 (not tested standalone).

### S3 — Drafter alongside the next step (single late install; not exact)

Move the DO drafter (and the predictor after it) to a side stream: after
sampling, the host enqueues the drafter and immediately starts the next
step. The forecast block installs at the first layer-step whose `poll` sees
it complete (expected ~layer 14-15 at bs=1, ~layer 6 at bs=4 without
contention); until then the previous block's remaining depths apply.
- Target text is unaffected (DO drafts never reach the target); eviction
  decisions change (fresher-late vs fresh-on-time forecast) -> evaluated by
  hit rate and TPOT like a policy variant, never claimed exact.
- Required engineering (5d O10 hazards): snapshot every drafter input the
  next `_prepare_inputs`/forward overwrites (target hidden states — under
  piecewise graphs they live in the graph pool — positions, next-token ids,
  `common_attn_metadata` seq_lens/slot mappings/block table) into
  proposer-owned buffers on the main stream before the side-stream drafter
  reads them; `record_stream` for cross-stream lifetimes; the MTP layer's
  own KV cache is separate from the target's (no write conflict, to be
  verified); drafter graphs replayed on the side stream.
- Host launch: the drafter's 6-step launch loop (metadata prep + graph
  replays, a few ms host) moves onto the critical path. Capture the whole
  proposal loop as one CUDA graph if the profile shows it matters (this is
  where full drafter capture pays off).
- GPU contention: the head reads are bandwidth-bound (~560 GB/s); the
  target's main-stream compute is ~25% busy, so the drafter mostly fills
  idle time, but overlapping kernels slow both. Measured, not assumed.
- Knob `VLLM_MTP_DRAFTER_SIDE_STREAM`; `wait_l0` off in this mode.
- Expected: F from ~15 to ~3-5 ms (host launch + hook + contention); hit
  loss from late installs quantified first by X1.

### S4 — Two-stage forecast: early prediction + full update (S3 + stage A)

S3 plus a fresh early block for the start of each iteration:
- **Stage A** (at the end of iteration t, before the next step starts): a
  cheap prediction for iteration t+1 (at least depth 0, optionally more)
  from inputs available without the new drafts, installed at layer 0.
- **Stage B**: when the side-stream drafter finishes, the full r13 forecast
  runs and installs mid-iteration (as in S3), replacing stage A for the
  remaining layers of this iteration and all upcoming depths.
- Stage A candidates (no training; ranked by cost):
  - A0 no new prediction: the previous block's depth-1 row (= S3; free);
  - A1 r13 on the *previous* iteration's drafts shifted by one: if its
    draft_1 equals the token just sampled, its drafts 2-6 are the drafter's
    continuation from the correct prefix (6th slot missing); else fall back
    to A0. Cost ~1 ms side-stream GPU, no drafter work;
  - A2 r13 with placeholder drafts (zero/pad): approximation, likely poor;
  - A3s one MTP step (draft_1 only, ~2.3 ms GPU) then r13 with drafts 2-6
    missing.
  A trained history-only / depth-0 head is out of scope (training change).
- Stage A is worth adding only if it beats A0 by a margin on the layers it
  covers (before stage B lands): at most ~4 pp recall (d0 .712 vs d1 .671)
  on ~1/3 of the layers at bs=1, fewer at bs=4. X2 decides this offline.
- Extra cost vs S3: stage A's predictor (~1 ms GPU) before layer 0 (or its
  own late install), a second install per iteration (~0.25 ms host).
- Knob `VLLM_MTP_FORECAST_TWO_STAGE={a0,a1,a2,a3s}`.

### Explorations before building (cheap; offline or one cell)

- **X1 — late-install cost (offline, no GPU):** add `--install-delay-layers
  N` to `replay_forecast.py` (apply every `fc_install` N layer-steps later;
  the previous block stays in force meanwhile) and replay the existing A3
  T-run traces (`phase5c/g_a3`, `g2_a3`, bs=1 validation) for N = 0, 5, 10,
  15, 20, 30, 40, plus `empty` (LRU-like) and `truth`. Record one new A3g
  T run at bs=4 / 30% (validation) for the same curve. Output: hit-rate
  loss vs install layer -> S3's hit cost at the expected install layers
  (~15 at bs=1, ~6 at bs=4).
- **X2 — stage-A quality (offline, GPU 0 microbench):** from Gate 3b-style
  dumps (per-iteration predictor inputs + real future routing), compute
  A0/A1/A2/A3s masks and their depth-0/1 top-8 recall vs the full forecast;
  measure the DO draft_1 acceptance rate (draft_1 == next sampled token),
  which bounds A1's coverage. Extend X1's replay with a two-install schedule
  (A at layer 0, B at layer N) for the best candidate.
- **X3 — contention (GPU 0 microbench):** time the drafter graph (6 steps)
  concurrently with a target-like load (expert-copy stream + MoE/attention
  kernels) vs alone, to bound S3's slowdown before the live prototype.

### Order, gates and decision points

1. S1 (exact, independent, also helps S3/S4) -> exactness gates -> matched
   validation L cells A3g-fast S1-off vs on (bs=1, bs=4).
2. X1 + X3 (offline) -> go/no-go for S3 (proceed if the hit loss at the
   expected install layer is well below the time saved).
3. S2a (exact) alongside, if its measured saving is repeatable (> ~0.5 ms);
   otherwise record as negligible.
4. S3 prototype -> validation L cells at bs=1/4, 30% (+50% for Gate M):
   TPOT, hit rate, install-layer histogram, drafter/target overlap from a
   short nsys profile; paired vs A3g-fast and A1-fast.
5. X2 -> S4 only if the best stage A beats A0 clearly in replay.
6. Winners re-run on the A3 grid (test[0:24]) only after a new best-A3 lock
   decided on validation. Every non-exact variant keeps its own arm name
   (e.g. A3s3, A3s4); A3g stays the locked reference.
Gate M applies to every variant (S3/S4 add snapshot buffers and possibly a
second drafter graph set).

## Phase 7 — Verified speculative decoding (2026-09-27; planned)

### What changes when drafts are verified

- Draft-only (DO, Phases 3-6): the target decodes 1 token per request per
  step; the drafter's K=6 guesses only feed the forecast.
- Verify mode: each step the target processes, per request, the last
  accepted token plus the K drafts (1+K rows) in one forward; greedy
  rejection keeps the longest matching prefix and emits accepted+1 tokens.
  Measured DO acceptance (X2, codegen-like validation): chain 1..j correct
  0.870 0.712 0.548 0.410 0.319 0.235 -> expected tokens per step 1.87 (K=1),
  2.58 (K=2), 3.13 (K=3), 3.54 (K=4), 4.10 (K=6). Stage 9 K=8 codegen:
  3.65 accepted drafts per step; chat lower (2.64).
- Expert-cache effect: a step routes (1+K) x B rows per layer, so each layer
  touches the union of up to 8(1+K)B experts instead of 8B. More misses per
  step, but they are shared by 1.9-4.1 output tokens, and the per-step host
  cost (40 layer loops, route syncs) is also amortized. Whether this beats
  AR at 30% capacity is the Phase 7A question.
- Forecast effect (7B): all K drafts of step s are processed in step s+1, so
  the DO multi-step lookahead collapses to one step. Beyond it, positions
  depend on how many drafts get accepted.

### Code facts found (2026-09-27)

- `_GlobalExpertCache._batch_bucket` labels a step "prefill" when
  `max_query_len > 1`. Every verify step has query length 1+K, so as-is it
  would use the prefill policy (MRU) and prefill stats. Must use the real
  prefill/decode split (scheduler: `num_computed_tokens` vs prompt length),
  passed from the runner.
- A1-fast sizing assumes 1 token per request: `run_cell --target-graphs`
  captures sizes 1..B (needs up to B(1+K), `uniform_decode_query_len=1+K`);
  B5b MoE graphs stop at `VLLM_EC_MOE_GRAPHS_MAX_TOKENS=8` (needs B(1+K));
  B2 pinned routing handles <= 512 ids (B(1+K)x8 = 224 at bs4/K6: fine).
- `run_cell` sets `VLLM_MTP_DRAFT_ONLY=1` for every `mtp` arm; verify arms
  must not. The 5e S3/loop-graph paths assume DO (padded batch, no
  rejections) and stay off in verify mode (drafter on the main stream, vLLM's
  own verify path + drafter CUDA graphs).
- Simulator (`simulator_for_caching`, run_sim.py): `--mode spec --spec-k`
  replays traced 1+K verify chunks; Stage 9 verify traces (K=8; codegen,
  sharegpt, wildchat) in `compact/stage9/verify_*.npz`; `--mtp spec`
  horizon forecasts for verify; `--batch B` synthetic batching.

### 7A — Verified drafts with the LRU cache

1. **7A-0 offline estimate (CPU, simulator).** LRU at 30% (and 50%), bs
   1/2/4 synthetic, verify traces with K in {1,2,3,4,6,8} (K<8 derived by
   truncating the traced chain: greedy acceptance for K' is
   min(accepted, K'); check whether run_sim supports it, else add a
   truncation mode). Output per K: tokens/step, misses/step, misses per
   output token vs AR (`--mode ar`). With the measured A1-fast cost model
   (per-step fixed ~host+compute, ~0.26 ms per miss, verify compute of 1+K
   rows) -> predicted TPOT per K. Gate: continue if some K predicts a TPOT
   gain over A1-fast at bs=1 or bs=4; else report and stop 7A.
2. **7A-1 engine support (knobs, default = today's behaviour).**
   - arm `V1-lru` (+ `--k-verify K`): spec config without DO;
   - step bucket from the runner's real prefill/decode split (exact for
     all existing arms: DO steps have query length 1);
   - fast-path sizing for B(1+K) rows: target graph capture sizes,
     `uniform_decode_query_len`, MoE graph max tokens; drafter CUDA graphs
     (vLLM's verify path);
   - stats: per-step output tokens, acceptance histogram, misses per output
     token.
   CPU tests for the bucket rule (verify step = decode; prefill/mixed
   unchanged); existing suites unchanged.
3. **7A-2 bring-up gates (validation, bs=1, 30%).** Greedy text vs A1-fast
   (AR) reported (verify batches 1+K rows, so exact equality is not
   guaranteed; mismatch rate and first-divergence position recorded);
   acceptance per position vs X2/Stage 9; cache counters consistent
   (hits+misses = routed rows' unique experts); 0 errors; Gate M at 30%.
4. **7A-3 K sweep (validation, 30%, bs 1/2/4, paired vs same-session
   A1-fast).** K from 7A-0's best range (default {1,2,3,4}). Pick best K per
   batch size.
5. **7A-4 final 30% test grid** (test[0:24], 2 blocks, same-session A1-lru
   AR and A3s3 from the final30 grid as references).

### 7B — Verified drafts with horizon-OPT

Design options (7B-0 decides offline):
- **V1 one-step forecast:** the r13 forecast after step s covers the 1+K
  rows of step s+1 (depths 0..K all map to step s+1); horizon-OPT protects
  them, LRU elsewhere. Lookahead 1 step; the forecast must be installed
  before step s+1's layer 0 (drafter output is on the critical path in
  verify mode anyway).
- **V2 draft beyond the verify window:** verify K_v (e.g. 2-3) but let the
  drafter continue to 6 drafts for the forecast; depths > K_v map to step
  s+2.. at the expected acceptance (mapping uncertain, rebuilt each step).
- **Predictor:** r13 was trained on DO trajectories; verify-mode history
  (multi-row steps, rejected rows) is a distribution shift. Measure r13
  recall on Stage 9 verify data first; retraining is a separate decision.

1. **7B-0 offline (simulator `--mtp spec`, oracle and r13-noise
   forecasts):** hit-rate gain of V1/V2 over LRU-verify at 30%, bs 1/2/4,
   best K from 7A. Gate: gain big enough to cover the forecast cost
   (~1-2 ms/step host+GPU from 5e) at some batch size.
2. **7B-1 engine:** forecast runtime in verify mode (capture rows = the
   verified rows; history pushes accepted tokens only; tick mapping per
   V1/V2; lifecycle unchanged), arm `V3`.
3. **7B-2 gates + validation sweep, 7B-3 final 30% test grid** as 7A.

Order: 7A-0 -> (gate) -> 7A-1..4 -> 7B-0 -> (gate) -> 7B-1..3. Offline
steps may run while GPU cells run (CPU only). Every non-exact variant gets
its own arm name. Nothing replaces A1-fast / A3s3 as references.


## Phase 7G — Forecast-driven prefetch for horizon-OPT (PROPOSED 2026-09-30, awaiting user approval)

User: "plan to add prefetching to the h-OPT ... be careful that the
prefetch is not prioritized over actual on-demand experts ... it is also
probably not possible to prefetch all the predicted experts as that depends
on extra available BW." Offline basis: 7F (`p7f_prefetch.py`, calibrated
forecast noise) — 2-step horizon-OPT + prefetch vs LRU: A40 30% -17% (bs1
K2), -20% (bs2), -26% (bs4); A10 10% -22% / -39% / -30%; eviction alone
-2.5% / -7% / -18% (A40). Measured today: every expert load is serial with
compute (fitted miss cost 0.27 / 0.25 ms = the H2D bandwidth test).

### How loads work today (constraints the design must respect)
- One copy stream (`_GlobalExpertCache._copy_stream`), FIFO. A demand load
  enqueued behind a prefetch waits for it: DMA copies cannot be preempted,
  and stream priorities do not apply to copy engines.
- The host is in lockstep with the GPU per MoE layer: `iter_expert_waves`
  synchronizes on the routing readback (B2) before it knows `needed`. At
  layer l's entry the GPU is at layer l's router; the copy stream holds only
  what was enqueued at layers < l.
- `load()` records a fork event on the main stream so a copy never
  overwrites a slot an already-enqueued kernel may read; victims are never
  this step's pinned keys.
- The old predictor-driven prefetch (`_issue_prefetch`, `_transfer_budget`)
  is disabled by the Phase 6 lean path (`capable` requires predict_k = 0,
  prefetch_horizon = 0) and needs timing events lean removed. 7G is a new,
  lean-compatible path; the old one stays untouched.

### Design
1. **Where:** in `iter_expert_waves`, decode steps only, right after this
   layer's demand `load()` and before its compute is launched (`yield`).
   Prefetch copies therefore sit BEHIND this layer's demand copies on the
   copy stream and run during this layer's MoE compute and the gap to the
   next layer's router (the copy engine's idle window). Issued before the
   compute launch, their fork event orders them after earlier layers'
   kernels only — safe, since victims are never this step's pinned keys.
2. **Priority = budget, not preemption.** Per layer-step budget
   `B = floor(s * W_l / c)` experts: `W_l` = EMA (per layer index, decode
   steps) of the host-measured idle window = time from layer l's entry to
   layer l+1's entry minus layer l's demand copy time (misses x c); `c` =
   the startup PCIe calibration (`_t_per_expert_ms`); `s` = safety factor
   (default 0.8). Prefetches issued at layer l must finish before layer
   l+1's demand copies arrive; worst-case priority inversion is bounded by
   one layer's budget overshoot.
3. **Blocked-demand guard (AIMD).** At each layer entry, before enqueuing
   demand, `event.query()` on the last prefetch batch: if it has not
   finished and this layer has misses, demand is blocked -> count it, set
   this layer's budget to 0 and `s *= 0.8` (floor 0.2); every clean
   layer-step `s = min(s_max, s + 0.01)`. Sampled timing events (1 in 64
   layer-steps) measure the blocked time for the stats.
4. **Candidates** (host numpy, O(E) per target layer): the installed
   forecast's next predicted tick per key (`HorizonOPTEviction._q1` via
   `next_tick`), for target layers l+1 .. l+A (lookahead `A`, default 4,
   wrapping into the next iteration's layers 0.. at layer 39 — the V4
   forecast covers the next step), keys whose next tick is exactly that
   layer's next execution tick, not resident, nearest layer first. No
   forecast installed -> no prefetch.
5. **Drafter window (step end).** After layer 39 the step's serial tail
   (sampling, drafts 1..K, scheduler) leaves the copy engine idle (the
   drafter's MTP experts are permanent, not in the pool). The only
   forecast for the next step then is the previous install's deeper
   drafts (V4 depths K+1..2K+1 -> next step; the fresh forecast needs the
   drafts being made). Budget `W_tail` (EMA of layer-39 exit -> next
   decode layer-0 entry), candidates = next iteration's layers 0..A,
   nearest first; unfinished candidates carry into the next step's layers
   0..(install layer) until the new forecast installs. 7F (user question
   "prefetching while the draft layer is running"): confining next-step
   prefetch to this window loses nothing vs unlimited lookahead (A40 bs1
   -17.5 vs -17.4%, bs4 -26.4 vs -26.4%; A10 same) and a 2.9 ms window
   suffices (-21.4 vs -21.3%, in-layer share .9): the next step's first
   2-3 layers need ~10 experts. Next-step forecast total (protection +
   this prefetch) = +3.6 pt bs1, +5.4 bs2, +7.8 bs4 over h1+pf (A40 K2).
   Optional later: a fresh partial forecast from drafts 1..K at the start
   of this window (7F lam 0 vs 2: ~+1 pt).
6. **Victims: unpredicted only.** A prefetch may evict only keys with no
   predicted tick (the LRU tier of horizon-OPT); if the unpredicted
   candidates run out, the batch is truncated (never evicts a predicted
   expert, never raises "pool exhausted"). A prefetched expert is itself
   predicted, so protected until its tick; if unused it keeps its old
   `last_used` and leaves first. (7F: at cache < ~2 steps of demand, a
   full-step-ahead prefetch churned the cache — the lookahead `A` and this
   rule bound it.)
7a. **Changing forecasts** (user question, 2026-09-30). The engine keeps
   ONE forecast in force: each install replaces the previous block (older
   pending blocks are superseded), and a request that finishes or is
   preempted is removed by a rebuild. Prefetch candidates are re-derived
   from the in-force block at every layer-step, so a withdrawn prediction
   stops producing prefetches at once; a copy already issued cannot be
   cancelled — it completes and the expert is an unpredicted resident with
   its old `last_used` (evicted first; counted wasted). A predicted key's
   tick is consumed when its layer-step passes, used or not (`on_step`);
   it then moves to its next predicted tick in the same block or becomes
   unpredicted; `last_used` changes only on real use. 7F check
   (`--replace`, engine semantics, vs keeping the old next-step prediction
   beside the new one): -0.2 to -1.5 pt less gain; keep replace.
7. **Correctness plumbing.** Prefetched keys enter `key_to_slot` at issue;
   `_wait_for_pending_prefetch` (already on the lean path when the deque is
   non-empty) makes a layer's compute wait for any in-flight prefetch it
   uses (a "late" prefetch: counted). Disabled during prefill / mixed
   steps, CUDA-graph capture, dummy/profile runs, and when the policy is
   not horizon-OPT.
8. **Knobs** (default off = today): `VLLM_EC_FC_PREFETCH=1`,
   `VLLM_EC_FC_PREFETCH_SAFETY` (0.8), `VLLM_EC_FC_PREFETCH_AHEAD` (4),
   `VLLM_EC_FC_PREFETCH_TAIL` (1). New arm `V4p` in `run_cell.py` = V4 +
   prefetch (`--verify-k` as V4).
9. **Stats** (basic_stats -> cell.json): issued, used (first hit),
   wasted (evicted unused), late (waited for), budget sum / zero-budget
   layer-steps, candidates, truncated-by-victims, **demand_blocked**
   (count, sampled ms), `s` trajectory summary.

### Decision log: G4 settings (user, 2026-09-30, after G3)
Supersedes design items 2 (safety default), 4 (lookahead) and 6 (victims):
- **Safety `s` = 0.95** (`VLLM_EC_FC_PREFETCH_SAFETY` default; AIMD unchanged).
- **Lookahead = the whole in-force forecast**: every not-yet-run predicted
  expert of every drafted iteration the block covers (V4 verify 2 / draft
  6: base + 6 drafts = 3 verify steps of depth bits), nearest tick first,
  vectorized over all L x E keys (`fc_prefetch_candidates(q1, now,
  resident_mask, limit, max_tick)`). `VLLM_EC_FC_PREFETCH_AHEAD` default 0
  (= all; >0 caps in layer-steps); `_NEXT_MIN_RATIO` default 0 (off).
- **Victims (prefetch only; demand eviction unchanged horizon-OPT):**
  first unpredicted residents (LRU); then predicted residents farthest
  next tick first, allowed only if that tick lies in a LATER iteration
  than the target's (target used in relative iteration s -> victim's next
  use in s+1 or later; iteration 0 = the executing one;
  `fc_prefetch_victim_floor`). No allowed victim -> stop prefetching at
  this layer-step (later targets are no nearer). Lean path: the victim
  queue holds the 128 oldest unpredicted, then (only if that covers all
  unpredicted) the 128 farthest predicted; re-validated per pop (same key,
  unpinned; unpredicted: unused since and still unpredicted; predicted:
  same next tick); one rebuild per layer-step when spent. Non-lean
  `load(spare_until=...)` pairs `_pick_victims`' set sorted the same way.
  Stats: `evict_unpredicted`, `evict_predicted`, `stop_no_victim`,
  `ahead_ticks_sum`.
- Measured on validation as G4 (V4 vs V4p, bs 1/2/4, `phase7/g4`).

### Decision log: live copy cost (2026-10-01, bug found in the A10 test grid)
The budget and the window divided by the start-up PCIe calibration
(`_calibrate_pcie`: 16 cold first copies). It reads 0.31-0.33 ms/expert on
the A40 and **1.11 ms on the A10**, against 0.245-0.25 ms measured (G2
profile, `p7e_h2d_bw`). On the copy-bound A10 the window (entry-to-entry
minus misses x cost) went negative (mean -4.75 ms) -> budget 0 on 97% of
layer-steps, V4p == V4. Fix: about 1 in 32 decode layer-steps with misses,
`load()` brackets its demand copies with timing events on the copy stream
(start fires once the stream is free and the fork met, so end - start is
those copies alone); `_FcPrefetchState.on_copy_sample` replaces the
calibration with the first sample, then EMA. Stats: `ms_per_expert`,
`ms_per_expert_startup`, `copy_samples`. Test-grid V4p cells rerun with it
(A40; A10 v4p-b1 via the grid's retry pass; old cells kept as
`*_startcal`).

### Gates
- G0 (CPU): unit tests — budget and AIMD math; candidate selection from a
  synthetic forecast (right layers/ticks, nearest first, residents
  skipped); unpredicted-only victims and truncation; no prefetch in
  prefill/mixed/capture; existing expert-cache + forecast suites pass.
- G1 exactness (A40 GPU 1, bs1, 2 requests x 256): `V4p` text == `V4`
  text, 0 errors; prefetch issued > 0, used > 0.
- G2 priority: demand_blocked <= 2% of decode layer-steps with misses and
  its sampled blocked time < 5% of copy time; one nsys profile (bs1,
  ~20 steps) showing per layer: demand copies, then prefetch copies, the
  next layer's demand not queued behind prefetch.
- G3 validation (8 validation requests, 30%, bs 1/2/4, K2): `V4p` vs `V4`
  vs `V1-lru` paired; compare with 7F (predicted -17% / -20% / -26% vs
  LRU before forecast overhead). Tune only `s` / `A` on validation.
- G4 (on user decision): test grid A40 (and A10 10% on Gilbreth).

### Risks
- Host cost: candidate selection + extra `load()` per layer-step (~0.05-
  0.15 ms?) on the critical path — measure in G1; if large, move candidate
  selection to once per step (all layers) at forecast install.
- Window estimate wrong (layer times vary: full-attention every 4th
  layer, V4 side-stream drafter contends for the GPU) -> per-layer EMA +
  AIMD guard; G2 measures the residual inversion.
- PCIe shared with the V4 drafter's side stream? (drafter reads no host
  memory; forecast D2H is tiny) — check in the G2 profile.
- Real predictor precision may differ in verify mode from the draft-only
  calibration (7F used it); G3 measures used/wasted directly.
- 7F A10 bs4 K>=3 (cache ~0.3-0.4 steps of demand): looking 2 steps ahead
  hurts — h2 -4..-9% vs h1 -13..-15%, h2+pf -11..-16% vs h1+pf -20..-21%.
  Proposed rule: when the live ratio (slots / distinct experts per decode
  step, EMA) < 1, protect and prefetch only the current step's forecast.

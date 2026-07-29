# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-level unit tests for layered prefill (arXiv:2510.08055) --
see agents_verticle_slicing/PLAN.md sec 3/10 for the design.

Phase 2/3 validated the single-in-flight version entirely through
collective_rpc/e2e scripts against a real (tiny) model, with no scheduler
unit test. This file adds direct, model-free tests against the `Scheduler`
object itself -- covering both the pre-existing single-in-flight behavior
(`layered_max_inflight=1`, the default) and Phase 6 Stage 1's cohort
admission (`layered_max_inflight>1`).
"""

from vllm.config import SchedulerConfig, VllmConfig
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler as _create_scheduler_base


def create_layered_scheduler(
    layered_max_inflight: int = 1,
    layered_layers_per_group: int = 4,
    layered_min_prompt_tokens: int = 8,
    max_num_seqs: int = 16,
):
    """Like `tests.v1.core.utils.create_scheduler`, but with layered prefill
    enabled -- that helper has no layered-prefill kwargs, so build the
    scheduler directly here instead of threading new parameters through a
    shared helper other suites don't need."""
    scheduler = _create_scheduler_base(
        model="facebook/opt-125m", max_num_seqs=max_num_seqs
    )
    # `create_scheduler` already built a full VllmConfig; layered prefill's
    # config lives on `scheduler_config`, which the Scheduler reads directly
    # in __init__ (`self.layered_max_inflight = self.scheduler_config....`).
    # Rebuilding the scheduler from a modified config is simplest and keeps
    # this test independent of `create_scheduler`'s internals.
    vllm_config: VllmConfig = scheduler.vllm_config
    vllm_config.scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
        max_model_len=vllm_config.model_config.max_model_len,
        enable_chunked_prefill=vllm_config.scheduler_config.enable_chunked_prefill,
        is_encoder_decoder=vllm_config.model_config.is_encoder_decoder,
        watermark=0.0,
        enable_layered_prefill=True,
        layered_layers_per_group=layered_layers_per_group,
        layered_min_prompt_tokens=layered_min_prompt_tokens,
        layered_max_inflight=layered_max_inflight,
    )
    from vllm.v1.core.sched.scheduler import Scheduler

    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=scheduler.kv_cache_manager.kv_cache_config,
        block_size=scheduler.block_size,
        log_stats=True,
        structured_output_manager=scheduler.structured_output_manager,
    )


def test_single_inflight_admits_one_at_a_time():
    """Default `layered_max_inflight=1`: even with several eligible
    requests waiting, only one is ever in `layered_inflight` at once --
    the pre-Phase-6 behavior must be unchanged."""
    scheduler = create_layered_scheduler(layered_max_inflight=1)
    requests = create_requests(num_requests=3, num_tokens=40, max_tokens=1)
    for req in requests:
        scheduler.add_request(req)
        assert req.status == RequestStatus.LAYERED_PREFILLING

    assert len(scheduler.layered_waiting) == 3
    assert len(scheduler.layered_inflight) == 0

    scheduler.schedule()
    assert len(scheduler.layered_inflight) == 1
    assert len(scheduler.layered_waiting) == 2


def test_cohort_admits_multiple_together():
    """`layered_max_inflight=3` with 3 eligible requests waiting: all three
    are admitted into `layered_inflight` in the SAME `schedule()` call, at
    group_idx 0 together (PLAN.md sec 10.2's cohort-admission design) --
    this is the actual N>1 concurrency Phase 6 Stage 1 adds."""
    scheduler = create_layered_scheduler(layered_max_inflight=3)
    requests = create_requests(num_requests=3, num_tokens=40, max_tokens=1)
    for req in requests:
        scheduler.add_request(req)

    assert len(scheduler.layered_waiting) == 3
    assert len(scheduler.layered_inflight) == 0

    output = scheduler.schedule()
    assert len(scheduler.layered_inflight) == 3, (
        "cohort admission should admit all 3 eligible requests in one step, "
        f"got {len(scheduler.layered_inflight)}"
    )
    assert len(scheduler.layered_waiting) == 0
    assert len(output.scheduled_new_layered_reqs) == 3
    for state in scheduler.layered_inflight.values():
        assert state.group_idx == 0


def test_cohort_advances_in_lockstep():
    """Once a cohort is admitted, every member's `group_idx` advances by
    exactly one per `schedule()` call and all members stay equal to each
    other -- the alignment property the whole design depends on (PLAN.md
    sec 10.2: cohort members must run the SAME layer group every
    iteration, or the expert-cache warm-reuse benefit doesn't apply)."""
    scheduler = create_layered_scheduler(
        layered_max_inflight=3, layered_layers_per_group=4
    )
    requests = create_requests(num_requests=3, num_tokens=40, max_tokens=1)
    for req in requests:
        scheduler.add_request(req)

    scheduler.schedule()  # admits the cohort at group_idx 0
    assert len(scheduler.layered_inflight) == 3

    # 12 layers / 4 per group = 3 groups; step through the remaining 2.
    for expected_group_idx in (1, 2):
        output = scheduler.schedule()
        group_idxs = {
            state.group_idx for state in scheduler.layered_inflight.values()
        }
        assert group_idxs == {expected_group_idx}, (
            f"cohort members diverged: {group_idxs}"
        )
        assert set(output.layered_prefill_group_idx.values()) == {
            expected_group_idx
        }

    # One more step finishes all 3 together (num_groups=3 reached).
    output = scheduler.schedule()
    assert len(scheduler.layered_inflight) == 0
    assert len(output.finished_layered_req_ids) == 3


def test_finish_step_scheduled_in_same_step_as_retirement():
    """The finish step (last prompt token, sampled through the normal path)
    must be scheduled in the SAME `schedule()` call that retires the request
    from `layered_inflight` -- not the one after it.

    `_retire_layered_cohort` runs at the start of `schedule()` precisely so
    the retired request is sitting in `self.waiting` before the waiting loop
    picks its batch. Retiring from `_schedule_layered` instead (which runs
    after that loop) costs a full engine iteration of TTFT per request, so
    this asserts the scheduling actually lands in the same step."""
    scheduler = create_layered_scheduler(
        layered_max_inflight=2, layered_layers_per_group=4
    )
    requests = create_requests(num_requests=2, num_tokens=40, max_tokens=1)
    for req in requests:
        scheduler.add_request(req)

    # 12 layers / 4 per group = 3 groups: admit, then two advances.
    scheduler.schedule()
    scheduler.schedule()
    output = scheduler.schedule()
    assert all(s.group_idx == 2 for s in scheduler.layered_inflight.values())
    # Last group runs this step; nothing retired yet.
    assert not output.finished_layered_req_ids

    output = scheduler.schedule()
    assert len(scheduler.layered_inflight) == 0
    assert len(output.finished_layered_req_ids) == 2
    for req in requests:
        assert output.num_scheduled_tokens.get(req.request_id) == 1, (
            "the finish step must be scheduled in the same step the request "
            "is retired, otherwise a whole engine iteration is wasted"
        )


def test_abort_midflight_tells_runner_to_drop_state():
    """Aborting a request mid-layered-prefill must put its id on
    `finished_layered_req_ids` so the runner drops the stashed
    hidden_states/residual.

    Those are O(prompt_len x hidden) GPU tensors and the runner's only
    cleanup path is that wire field -- an aborted request never reaches
    `_retire_layered_cohort`, so without this the state leaks for the
    lifetime of the process."""
    scheduler = create_layered_scheduler(
        layered_max_inflight=2, layered_layers_per_group=4
    )
    requests = create_requests(num_requests=2, num_tokens=40, max_tokens=1)
    for req in requests:
        scheduler.add_request(req)
    scheduler.schedule()
    assert len(scheduler.layered_inflight) == 2

    victim = requests[0]
    scheduler.finish_requests(victim.request_id, RequestStatus.FINISHED_ABORTED)
    assert victim.request_id not in scheduler.layered_inflight

    output = scheduler.schedule()
    assert victim.request_id in output.finished_layered_req_ids, (
        "aborted mid-prefill request never signalled to the runner; its "
        "stashed GPU tensors would leak"
    )
    # The surviving member is unaffected and keeps advancing.
    assert requests[1].request_id in scheduler.layered_inflight


def test_cohort_respects_max_inflight_cap():
    """5 eligible requests waiting, `layered_max_inflight=2`: only 2 are
    admitted per cohort, not all 5 -- the knob actually bounds cohort
    size."""
    scheduler = create_layered_scheduler(layered_max_inflight=2)
    requests = create_requests(num_requests=5, num_tokens=40, max_tokens=1)
    for req in requests:
        scheduler.add_request(req)

    scheduler.schedule()
    assert len(scheduler.layered_inflight) == 2
    assert len(scheduler.layered_waiting) == 3


def test_new_cohort_waits_for_previous_to_drain():
    """A 6th request arrives while a 2-member cohort is still in flight
    (mid-lifecycle, group_idx>0): it must sit in `layered_waiting` and NOT
    join the in-flight cohort at a misaligned group offset (PLAN.md sec
    10.2's core invariant)."""
    scheduler = create_layered_scheduler(
        layered_max_inflight=2, layered_layers_per_group=4
    )
    requests = create_requests(num_requests=2, num_tokens=40, max_tokens=1)
    for req in requests:
        scheduler.add_request(req)
    scheduler.schedule()
    assert len(scheduler.layered_inflight) == 2

    scheduler.schedule()  # cohort now at group_idx 1 (mid-lifecycle)
    assert all(s.group_idx == 1 for s in scheduler.layered_inflight.values())

    (late_req,) = create_requests(
        num_requests=1, num_tokens=40, max_tokens=1, req_ids=["late"]
    )
    scheduler.add_request(late_req)
    assert late_req.request_id in {
        r.request_id for r in scheduler.layered_waiting
    }

    scheduler.schedule()
    assert late_req.request_id not in scheduler.layered_inflight, (
        "a request arriving mid-cohort must not join at a misaligned "
        "group offset"
    )
    # still exactly the original 2 members in flight, now at group_idx 2
    assert all(s.group_idx == 2 for s in scheduler.layered_inflight.values())
    assert len(scheduler.layered_inflight) == 2


def test_cohort_bounded_by_max_num_seqs_budget():
    """`layered_max_inflight` is generous (4) but `max_num_seqs` is tight
    (2) and `self.running` already holds normal requests filling that
    budget: cohort admission must not push total concurrent work past
    `max_num_seqs` (PLAN.md sec 10.4 risk 2 -- layered in-flight requests
    are invisible to `len(self.running)`, so this has to be enforced
    explicitly in `_schedule_layered`)."""
    scheduler = create_layered_scheduler(
        layered_max_inflight=4, max_num_seqs=2, layered_min_prompt_tokens=8
    )
    # Fill the running budget with a normal (short, ineligible) request.
    (normal_req,) = create_requests(
        num_requests=1, num_tokens=4, max_tokens=1, req_ids=["normal"]
    )
    scheduler.add_request(normal_req)
    scheduler.schedule()
    assert len(scheduler.running) == 1

    layered_reqs = create_requests(
        num_requests=4, num_tokens=40, max_tokens=1, req_ids=["l0", "l1", "l2", "l3"]
    )
    for req in layered_reqs:
        scheduler.add_request(req)

    scheduler.schedule()
    assert len(scheduler.layered_inflight) + len(scheduler.running) <= 2, (
        "cohort admission exceeded the max_num_seqs budget: "
        f"running={len(scheduler.running)} "
        f"layered_inflight={len(scheduler.layered_inflight)}"
    )

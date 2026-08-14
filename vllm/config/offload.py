# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for model weight offloading."""

import warnings
from typing import Literal

from pydantic import Field, model_validator

from vllm.config.utils import config

OffloadBackend = Literal["auto", "uva", "prefetch", "expert_cache"]
# "lfu" | "lru" | "mru" | "opt", or "module.path:ClassName" naming a custom
# EvictionPolicy subclass (see expert_cache.py's create_eviction /
# _load_custom_eviction). Not a Literal: custom policies are user-defined by
# name and can't be enumerated at config-definition time -- create_eviction()
# is the actual validator, at offloader construction time.
EvictionPolicy = str


@config
class UVAOffloadConfig:
    """Configuration for UVA (Unified Virtual Addressing) CPU offloading.

    Uses zero-copy access from CPU-pinned memory. Simple but requires
    fast CPU-GPU interconnect.
    """

    cpu_offload_gb: float = Field(default=0, ge=0)
    """The space in GiB to offload to CPU, per GPU. Default is 0, which means
    no offloading. Intuitively, this argument can be seen as a virtual way to
    increase the GPU memory size. For example, if you have one 24 GB GPU and
    set this to 10, virtually you can think of it as a 34 GB GPU. Then you can
    load a 13B model with BF16 weight, which requires at least 26GB GPU memory.
    Note that this requires fast CPU-GPU interconnect, as part of the model is
    loaded from CPU memory to GPU memory on the fly in each model forward pass.
    This uses UVA (Unified Virtual Addressing) for zero-copy access.
    """

    cpu_offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for CPU offloading.
    Unmatched parameters are not offloaded. If this set is empty, parameters
    are offloaded non-selectively until the memory limit defined by
    `cpu_offload_gb` is reached.
    Examples:
        - For parameter name "mlp.experts.w2_weight":
            - "experts" or "experts.w2_weight" will match.
            - "expert" or "w2" will NOT match (must be exact segments).
    This allows distinguishing parameters like "w2_weight" and "w2_weight_scale".
    """


@config
class PrefetchOffloadConfig:
    """Configuration for prefetch-based CPU offloading.

    Groups layers and uses async H2D prefetch to hide transfer latency.
    """

    offload_group_size: int = Field(default=0, ge=0)
    """Group every N layers together. Offload last `offload_num_in_group`
    layers of each group. Default is 0 (disabled).
    Example: group_size=8, num_in_group=2 offloads layers 6,7,14,15,22,23,...
    Unlike cpu_offload_gb, this uses explicit async prefetching to hide transfer
    latency.
    """

    offload_num_in_group: int = Field(default=1, ge=1)
    """Number of layers to offload per group.
    Must be <= offload_group_size. Default is 1."""

    offload_prefetch_step: int = Field(default=1, ge=0)
    """Number of layers to prefetch ahead.
    Higher values hide more latency but use more GPU memory. Default is 1."""

    offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for prefetch offloading.
    Unmatched parameters are not offloaded. If this set is empty, ALL
    parameters of each offloaded layer are offloaded.
    Uses segment matching: "w13_weight" matches "mlp.experts.w13_weight"
    but not "mlp.experts.w13_weight_scale".
    """


@config
class ExpertCacheOffloadConfig:
    """Configuration for the global cross-layer expert cache offloader.

    One GPU pool of expert rows is shared across *all* MoE layers (only one runs
    at a time). Experts a step needs that are already resident ("hits") cost no
    transfer; the rest ("misses") are loaded on demand, evicting the
    least-valuable resident experts (graded LFU). Because one layer's full
    working set (`<= global_num_experts`) always fits the pool, a layer is
    computed in a fixed 1 or 2 "waves" rather than `ceil(cold/width)`: `waves=1`
    stalls on all misses then runs one kernel; `waves=2` computes the resident
    hits while the misses stream in, then computes the misses. Predicted
    upcoming-layer experts are prefetched within a measured PCIe budget. Requires
    `enforce_eager` (wave/eviction decisions inspect runtime `topk_ids`) and the
    Triton MoE kernel.
    """

    cache_capacity: int = Field(default=0, ge=0)
    """Total experts the shared GPU pool holds across ALL layers (not per-layer).
    This is the entire GPU-resident footprint. Must be `>= global_num_experts` so
    any single layer's working set fits. Default 0 means disabled."""

    waves: int = Field(default=2)
    """Wave count per layer-step. 1 = stall (load all misses, then one kernel
    over hits+misses). 2 = overlap (compute resident hits while misses stream
    in, then compute misses; the runner sums the two). 0 = adaptive: choose per
    layer-step by comparing the modelled overlap gain against `wave_split_ms`,
    so the choice tracks cache pressure as batch size moves."""

    horizon_protect: bool = Field(default=True)
    """Hold predicted upcoming-layer experts back as a last-resort eviction
    tier. Measured DEAD on this workload (round 7: 0 horizon-tier evictions out
    of 8.1M, at both 30% and 50% capacity) -- a load needs 2-3 victims out of
    ~2900 unpinned candidates, so the tier is never reached. Turning it off
    also lets the prediction be deferred past both waves, hiding its latency
    behind compute. Unrelated to the current step's working-set pin, which is a
    correctness invariant and is always enforced."""

    wave_split_ms: float = Field(default=1.0, ge=0.0)
    """Modelled cost of splitting one MoE kernel into two, in ms. Only read
    when `waves=0`. Env override: `VLLM_EXPERT_CACHE_WAVE_SPLIT_MS`. Must stay
    equal to `expert_cache._DEFAULT_WAVE_SPLIT_MS`, which carries the
    derivation; importing it here would be circular, so the two are pinned
    together by `test_wave_split_ms_config_default_matches_module_default`."""

    max_transient_experts: int = Field(default=0, ge=0)
    """Deprecated no-op, retained only so existing command lines / scripts do not
    break. The old per-wave streaming scratch no longer exists (misses stream
    directly into the shared pool); this value is ignored."""

    predict_k: int = Field(default=-1, ge=-1)
    """Number of experts the predictor proposes per upcoming layer for
    prefetch. `-1` (default, auto): size to a per-bucket (prefill/decode)
    EMA of the *observed* true working-set size (`len(unique(topk_ids))`)
    once warmed, falling back to the raw upper bound (`num_tokens * top_k`)
    before that -- always capped at the model's experts/layer. A static k
    under-covers larger batches (measured 107%/64%/44% coverage of the true
    working set at batch 2/4/8 with the old static default of 16, degrading
    both eviction-horizon protection and prefetch-queue supply as batch size
    grows); the raw upper bound alone overshoots it (64 proposed vs 36.2
    truly needed at batch=8), which measurably cost ITL/TPOT by moving more
    experts through the cache than needed -- tracking the observed size
    instead closes most of that gap. `0` disables prefetch prediction
    entirely. A positive integer is a static override, mainly for ablation.
    """

    prefetch_horizon: int = Field(default=1, ge=0)
    """How many layers ahead to prefetch predicted experts. 0 disables
    prefetch."""

    budget_gb: float = Field(default=0, ge=0)
    """If > 0, verify the measured GPU-resident pool footprint is within 15% of
    this target and fail fast otherwise. Use it to pin real memory parity with a
    UVA baseline's `--cpu-offload-gb` budget instead of deriving `cache_capacity`
    by hand. Default 0 disables the check."""

    eviction_policy: EvictionPolicy = "lru"
    """Eviction policy for the shared pool. "lru"/"lfu"/"mru" keep
    predicted-soon ("horizon") experts as a last resort (evicted only if
    every other resident expert is exhausted first) and can never evict the
    current step's working set -- no other eviction restriction applies.
    "lru" (default): graded least-recently-used (recency in layer-steps, not
    wall-clock); beat graded "lfu" on both decode hit_rate and ITL in the
    Phase 6 eviction ablation. "lfu": graded least-frequently-used, using
    GLOBAL (all-layer, hit+miss) frequency, not a residency-scoped count.
    "mru": most-recently-used (the mirror image of "lru"; no distance
    awareness, see `eviction_distance_weight`). "opt": offline-optimal
    eviction from a pre-recorded routing trace of a prior identical run
    (requires `VLLM_EXPERT_CACHE_ORACLE_TABLE` to point at a next-use table
    built from that trace); the upper bound the other three are measured
    against, not a deployable policy."""

    predictor: str = "hybrid"
    """Predictor identifier. "first_k" statically predicts global expert ids
    0..predict_k-1 for every layer and request, with no router-logit
    awareness. "hybrid" predicts layer L's experts from an MLP conditioned on
    layer L-1's hidden state (see `predictor_artifacts`), falling back to a
    per-layer unconditional expert-frequency marginal wherever no L-1 hidden
    has been observed yet (layer 0, or a layer beyond the 1-hop lookahead the
    MLP was trained for). Default "hybrid": at budget_safety=0.9 it beat
    "first_k" decisively (+4.8pp hit_rate, -14% ITL; see exp17) once the
    prefetch channel is open. Requires `predictor_artifacts`."""

    predictor_artifacts: str = ""
    """Directory of trained predictor artifacts, required when `predictor`
    is "hybrid". Expects `<dir>/markov_table.npz` (per-layer expert-frequency
    marginals) and `<dir>/mlp_ckpts/raw_hidden/layer_{L:02d}/best_model.pt`
    for each layer L with a trained MLP. Ignored by "first_k"."""

    budget_safety: float = Field(default=0.9, gt=0)
    """Fraction of the estimated copy-free window (this layer's last-wave
    compute time plus the measured inter-layer gap until the next layer's
    router output) trusted for speculative prefetch; `1 - budget_safety` is
    held back as an unused buffer against the estimate being wrong. Swept
    empirically (exp16/exp17): ~0.1-0.3 leaves the prefetch channel almost
    entirely closed regardless of predictor; ~0.7-0.9 opens it fully, where
    "hybrid" pulls decisively ahead of "first_k" on both hit_rate and
    latency. Default 0.9 (the value used in that winning trial)."""

    eviction_distance_weight: float = Field(default=0.0, ge=0, le=1)
    """Blend weight for layer-distance awareness in "lfu"/"lru" (ignored by
    "mru"). 0 (default) is the textbook policy. >0 additionally protects
    experts whose layer is about to execute (small forward distance from the
    currently-executing layer) and prioritizes evicting experts whose layer
    just executed (maximal forward distance, i.e. one full pass away)."""

    eviction_freq_decay: float = Field(default=1.0, gt=0, le=1)
    """Geometric decay applied to all "lfu" frequency counts periodically
    (see `_GlobalExpertCache._DECAY_INTERVAL`). 1.0 (default) disables decay,
    reproducing the original never-decaying lifetime counts. Ignored by
    "lru"/"mru"."""

    eviction_policy_prefill: EvictionPolicy | None = None
    """(P7.8) Eviction policy used only for steps that contain at least one
    prefill token; `None` (default) reuses `eviction_policy` for both
    prefill and decode, preserving prior behavior. During prefill, a chunk
    touches nearly every expert of the upcoming layer (see
    `predict_k`/prefetch stream-ahead), which puts eviction pressure almost
    entirely on the predicted-soon ("horizon") tier -- a regime where plain
    recency (as `eviction_policy="lru"`'s tie-break) can correlate poorly
    with each expert's actual per-token need order. Set to try a distinct
    policy (e.g. "mru") for that regime specifically."""

    eviction_distance_weight_prefill: float | None = Field(
        default=None, ge=0, le=1
    )
    """Distance-weight override paired with `eviction_policy_prefill`; `None`
    (default) reuses `eviction_distance_weight`. Ignored if
    `eviction_policy_prefill` is unset or "mru"."""

    offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for expert caching.
    Unmatched parameters are not cached. If this set is empty, ALL per-expert
    parameters of each MoE layer are targeted. Uses the same segment-matching
    semantics as `PrefetchOffloadConfig.offload_params`."""

    eviction_by_btype: str | None = None
    """agents_isolation/PLAN_STUDY2_BTYPE.md Stage 4: per-btype eviction
    policy override, `"mixed=X,decode_only=Y"` (comma-separated
    `btype=policy` pairs; `policy` accepts anything `eviction_policy` does,
    including a `module.path:ClassName` custom spec). `None` (default)
    disables this entirely -- `eviction_policy`/`eviction_policy_prefill`'s
    existing 2-way bucket split is unchanged. A btype with no entry here
    (including "prefill_only"/"unclassified") falls back to that existing
    bucket-based selection. Requires `_detailed_stats` to be active (the
    same `_compute_btype()` host-device sync Phase 8's stats already pay,
    measured +5.8% TPOT / +7.1% ITL when unconditional -- NOT separately
    re-measured for this feature, since every comparison in Study 2 already
    ran with it on) -- a btype named here that's never computed (detailed
    stats off) silently falls back to the bucket-based default rather than
    erroring, since "unclassified" is already a legitimate btype value."""


@config
class OffloadConfig:
    """Configuration for model weight offloading to reduce GPU memory usage."""

    offload_backend: OffloadBackend = "auto"
    """The backend for weight offloading. Options:
    - "auto": Selects based on which sub-config has non-default values
      (expert_cache if cache_capacity > 0, else prefetch if
      offload_group_size > 0, else uva if cpu_offload_gb > 0).
    - "uva": UVA (Unified Virtual Addressing) zero-copy offloading.
    - "prefetch": Async prefetch with group-based layer offloading.
    - "expert_cache": Global cross-layer expert cache with single-pass
      (selectable 1/2 wave) compute and budgeted prefetch. Requires
      `enforce_eager=True` (see `ExpertCacheOffloadConfig`).
    """

    uva: UVAOffloadConfig = Field(default_factory=UVAOffloadConfig)
    """Parameters for UVA offloading backend."""

    prefetch: PrefetchOffloadConfig = Field(default_factory=PrefetchOffloadConfig)
    """Parameters for prefetch offloading backend."""

    expert_cache: ExpertCacheOffloadConfig = Field(
        default_factory=ExpertCacheOffloadConfig
    )
    """Parameters for the expert-cache offloading backend."""

    @model_validator(mode="after")
    def validate_offload_config(self) -> "OffloadConfig":
        """Validate offload configuration constraints."""
        if self.offload_backend == "prefetch" or self.prefetch.offload_group_size > 0:
            if self.prefetch.offload_num_in_group > self.prefetch.offload_group_size:
                raise ValueError(
                    f"offload_num_in_group ({self.prefetch.offload_num_in_group})"
                    f" must be <= offload_group_size"
                    f" ({self.prefetch.offload_group_size})"
                )
            if self.prefetch.offload_prefetch_step < 1:
                raise ValueError(
                    f"offload_prefetch_step"
                    f" ({self.prefetch.offload_prefetch_step})"
                    f" must be >= 1 when prefetch offloading is enabled"
                    f" (offload_group_size > 0)"
                )

        if (
            self.offload_backend == "expert_cache"
            or self.expert_cache.cache_capacity > 0
        ):
            if self.expert_cache.waves not in (0, 1, 2):
                raise ValueError(
                    f"expert_cache.waves ({self.expert_cache.waves}) must be "
                    "0 (adaptive), 1 or 2"
                )

        # Warn if multiple backends have non-default values
        uva_active = self.uva.cpu_offload_gb > 0
        prefetch_active = self.prefetch.offload_group_size > 0
        expert_cache_active = self.expert_cache.cache_capacity > 0
        # Listed in "auto" priority order (expert_cache > prefetch > uva) so
        # active_backends[0] below is actually the one that gets selected.
        active_backends = [
            name
            for name, active in (
                ("expert_cache", expert_cache_active),
                ("prefetch", prefetch_active),
                ("uva", uva_active),
            )
            if active
        ]
        if self.offload_backend != "auto":
            other_active = [b for b in active_backends if b != self.offload_backend]
            if other_active:
                warnings.warn(
                    f"{other_active} offload fields are set but "
                    f"offload_backend='{self.offload_backend}'. "
                    f"{other_active} settings will be ignored.",
                    stacklevel=2,
                )
        elif len(active_backends) > 1:
            warnings.warn(
                f"Multiple offload backends have fields set "
                f"({active_backends}) with offload_backend='auto'. "
                f"'{active_backends[0]}' will be selected (expert_cache takes "
                f"priority over prefetch, which takes priority over uva). "
                f"Set offload_backend explicitly to suppress this warning.",
                stacklevel=2,
            )
        return self

    def compute_hash(self) -> str:
        """
        Provide a hash that uniquely identifies all the offload configs.

        All fields are included because PrefetchOffloader patches module
        forwards and inserts custom ops (wait_prefetch, start_prefetch)
        into the computation graph, and ExpertCacheOffloader mutates weight
        buffers/expert maps in a data-dependent way each step. Changing any
        offload setting can alter which layers are hooked and how prefetch
        or cache-fill decisions are computed, so the compilation cache must
        distinguish them.
        """
        from vllm.config.utils import get_hash_factors, hash_factors

        factors = get_hash_factors(self, ignored_factors=set())
        hash_str = hash_factors(factors)
        return hash_str

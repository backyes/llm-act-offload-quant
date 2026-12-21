"""Abstract base analyzer protocol and shared pipeline/sharding mathematical helpers."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from ..core.schemas import (
    ArchitectureAnalysisResult,
    DistributedConfig,
    HardwareConfig,
    ModelConfig,
)
from ..modeling.params_flops import compute_layer_flops_per_rank


class BaseDistributedAnalyzer(ABC):
    """Strategy interface implemented by every distributed training framework analyzer."""

    framework_name: str

    @abstractmethod
    def analyze(
        self,
        model: ModelConfig,
        hw: HardwareConfig,
        dist: DistributedConfig,
    ) -> ArchitectureAnalysisResult:
        """Analyze memory, communication windows, and DDR offload traffic for the workload."""


def compute_grad_accum_steps(model: ModelConfig, dp_size: int) -> int:
    """Compute gradient accumulation microbatches per DP rank."""
    denom = model.micro_batch_size * dp_size
    return max(1, math.ceil(model.global_batch_size / denom))


def compute_pp_inflight_and_bubble(
    pp_size: int,
    grad_accum: int,
    schedule: str,
    virtual_stages: int,
) -> tuple[float, float, str]:
    """Return (peak_inflight_microbatch_equivalent, bubble_fraction, schedule_note)."""
    if pp_size <= 1:
        return 1.0, 0.0, "Single-stage (PP=1): sequential Fwd->Bwd per microbatch, 1 microbatch in-flight"

    m = float(grad_accum)
    p = float(pp_size)

    if schedule == "gpipe":
        inflight = m
        bubble = (p - 1.0) / (m + p - 1.0)
        note = f"GPipe (PP={pp_size}): all M={grad_accum} microbatches in-flight -> burst D2H then burst H2D"
    elif schedule == "1f1b":
        inflight = min(m, p)
        bubble = (p - 1.0) / (m + p - 1.0)
        note = (
            f"1F1B (PP={pp_size}): {int(inflight)} in-flight microbatches on Stage 0; "
            f"warmup=pure D2H write, steady-state=alternating F/B (duplex), cooldown=pure H2D read"
        )
    elif schedule == "interleaved_1f1b":
        v = max(1, virtual_stages)
        total_chunks = grad_accum * v
        warmup_chunks = min(total_chunks, (pp_size - 1) * 2 + (v - 1) * pp_size)
        peak_chunks = min(total_chunks, warmup_chunks + 1)
        inflight = peak_chunks / float(v)
        bubble = ((p - 1.0) / float(v)) / (m + (p - 1.0) / float(v))
        note = (
            f"Interleaved 1F1B (PP={pp_size}, v={v}): {inflight:.2f}x stage microbatches in-flight "
            f"on Stage 0; reduced bubble ({bubble * 100:.1f}%) at higher DDR capacity"
        )
    elif schedule == "zerobubble_h2":
        inflight = min(m, 2.0 * p)
        bubble = 0.02
        note = (
            f"ZeroBubble-H2 (PP={pp_size}): {int(inflight)} in-flight microbatches (~2x 1F1B DDR capacity) "
            f"to eliminate pipeline bubble via B/W split"
        )
    else:
        raise ValueError(f"Unsupported PP schedule: {schedule}")

    return inflight, bubble, note


def compute_useful_step_flops(
    model: ModelConfig,
    dist: DistributedConfig,
    grad_accum: int,
) -> float:
    """Compute useful (non-recomputed) model FLOPs per GPU per optimizer step (for MFU)."""
    fwd_f, bwd_f = compute_layer_flops_per_rank(model, dist)
    eff_layers_per_rank = model.effective_num_layers / float(dist.pp_size)
    return (fwd_f + bwd_f) * eff_layers_per_rank * grad_accum


def sharded_param_count_per_rank(
    model: ModelConfig,
    total_params: float,
    tp: int,
    pp: int,
    ep: int,
) -> float:
    """Compute unique physical parameters owned by a rank before DP/FSDP/ZeRO sharding."""
    if not (model.is_moe and model.num_experts > 1 and ep > 1):
        return total_params / float(tp * pp)

    num_moe = int(round(model.num_layers * model.moe_layer_freq))
    h_routed = model.routed_expert_hidden_size or model.hidden_size
    mlp_mats = 3 if model.use_swiglu else 2
    expert_params_total = float(num_moe * model.num_experts * mlp_mats * h_routed * model.ffn_hidden_size)
    non_expert_params = max(0.0, total_params - expert_params_total)

    return (non_expert_params / float(tp * pp)) + (expert_params_total / float(tp * pp * ep))

"""Intra-layer collective communication and compute timing window models."""

from __future__ import annotations

from ..core.constants import GB
from ..core.schemas import (
    DistributedConfig,
    HardwareConfig,
    LayerActivationBreakdown,
    ModelConfig,
)
from .params_flops import compute_layer_flops_per_rank


def estimate_layer_comm_time_ms(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> tuple[float, float]:
    """Estimate non-overlapped intra-layer collective communication time (fwd_ms, bwd_ms)."""
    b = model.micro_batch_size
    effective_cp = dist.effective_cp_size
    s_local = model.seq_len / float(effective_cp)
    h = model.hidden_size
    h_kv = model.kv_hidden_size
    dt = model.dtype_bytes
    tp = dist.tp_size

    def link_bw(group_size: int) -> float:
        if group_size <= hw.gpus_per_node:
            return hw.intra_node_bw_gb_s * 0.80
        return hw.inter_node_bw_gb_s * 0.85

    fwd_comm_ms = 0.0
    bwd_comm_ms = 0.0

    # 1. TP / SP communication
    if tp > 1:
        tensor_bytes = b * s_local * h * dt
        tp_vol_bytes = 4.0 * ((tp - 1) / float(tp)) * tensor_bytes
        tp_time_ms = (tp_vol_bytes / (link_bw(tp) * GB)) * 1000.0
        fwd_comm_ms += tp_time_ms * 0.35
        bwd_comm_ms += tp_time_ms * 0.35

    # 2. CP Ring Attention / Ulysses SP All-to-All
    if effective_cp > 1:
        if dist.framework == "deepspeed" and dist.ulysses_sp_size > 1:
            q_dim = model.num_attention_heads * model.head_dim
            vol = (2.0 * q_dim + 2.0 * h_kv) * b * s_local * dt * ((effective_cp - 1) / float(effective_cp)) / tp
            cp_time_ms = (vol / (link_bw(effective_cp) * GB)) * 1000.0
            fwd_comm_ms += cp_time_ms * 0.65
            bwd_comm_ms += cp_time_ms * 0.65
        else:
            kv_comm_dim = model.kv_lora_rank if model.kv_lora_rank > 0 else h_kv
            vol = 2.0 * b * s_local * kv_comm_dim * dt * (effective_cp - 1) / tp
            cp_time_ms = (vol / (link_bw(effective_cp) * GB)) * 1000.0
            fwd_comm_ms += cp_time_ms * 0.15
            bwd_comm_ms += cp_time_ms * 0.20

    # 3. EP MoE All-to-All dispatch & combine
    if model.is_moe and dist.ep_size > 1:
        ep = dist.ep_size
        h_routed = model.routed_expert_hidden_size or h
        ep_vol = (
            2.0
            * b
            * s_local
            * model.moe_top_k
            * h_routed
            * dt
            * ((ep - 1) / float(ep))
            * model.moe_layer_freq
        )
        ep_time_ms = (ep_vol / (link_bw(ep) * GB)) * 1000.0
        fwd_comm_ms += ep_time_ms * 0.45
        bwd_comm_ms += ep_time_ms * 0.45

    return fwd_comm_ms, bwd_comm_ms


def compute_layer_times_ms(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    act: LayerActivationBreakdown,
) -> tuple[float, float, float, float]:
    """Return (fwd_compute_ms, fwd_comm_ms, bwd_compute_ms, bwd_comm_ms) for 1 effective layer."""
    fwd_flops, bwd_flops = compute_layer_flops_per_rank(model, dist)

    fwd_flops_eff = fwd_flops * (1.0 + act.quant_overhead_ratio)
    bwd_flops_eff = bwd_flops * (1.0 + act.recompute_bwd_flops_ratio + act.quant_overhead_ratio)

    achieved_flops_s = hw.achieved_tflops_for_precision(dist.compute_dtype) * 1e12
    fwd_compute_ms = (fwd_flops_eff / achieved_flops_s) * 1000.0
    bwd_compute_ms = (bwd_flops_eff / achieved_flops_s) * 1000.0

    fwd_comm_ms, bwd_comm_ms = estimate_layer_comm_time_ms(model, hw, dist)
    return fwd_compute_ms, fwd_comm_ms, bwd_compute_ms, bwd_comm_ms

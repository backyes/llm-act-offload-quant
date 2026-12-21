"""Distributed training architecture analyzers for FSDP, Megatron-LM, and DeepSpeed.

Each analyzer accurately models:
  - Parameter, gradient, optimizer, and communication workspace HBM footprints
  - Pipeline parallelism in-flight microbatch schedules (1F1B, Interleaved 1F1B, GPipe, ZB-H2)
  - Loop Transformer effective layer depth vs physical weight layer sharding
  - Activation offload DDR capacity & per-layer async overlap timing windows
  - DDR & PCIe bandwidth contention with FSDP CPUOffload / DeepSpeed ZeRO-Offload & CPU-Adam
"""

from __future__ import annotations

import math

from .memory_compute import (
    GB,
    GIB,
    MB,
    compute_layer_activations,
    compute_layer_flops_per_rank,
    compute_layer_times_ms,
    compute_model_params,
)
from .models import (
    ArchitectureAnalysisResult,
    DistributedConfig,
    HardwareConfig,
    ModelConfig,
)


def _compute_grad_accum_steps(model: ModelConfig, dp_size: int) -> int:
    """Compute gradient accumulation microbatches per DP rank."""
    denom = model.micro_batch_size * dp_size
    return max(1, math.ceil(model.global_batch_size / denom))


def _compute_pp_inflight_and_bubble(
    pp_size: int,
    grad_accum: int,
    schedule: str,
    virtual_stages: int,
) -> tuple[float, float, str]:
    """Return (peak_inflight_microbatch_equivalent, bubble_fraction, schedule_note).

    `peak_inflight_microbatch_equivalent` is the peak number of FULL-STAGE microbatches
    concurrently stored in memory on Stage 0 (the worst-case pipeline stage).
    """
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
        # Each chunk holds 1/v of a stage's layers -> full-stage equivalent = peak_chunks / v
        inflight = peak_chunks / float(v)
        bubble = ((p - 1.0) / float(v)) / (m + (p - 1.0) / float(v))
        note = (
            f"Interleaved 1F1B (PP={pp_size}, v={v}): {inflight:.2f}x stage microbatches in-flight "
            f"on Stage 0; reduced bubble ({bubble * 100:.1f}%) at higher DDR capacity"
        )
    elif schedule == "zerobubble_h2":
        inflight = min(m, 2.0 * p)
        bubble = 0.02  # Near-zero bubble (small sync/fill residue)
        note = (
            f"ZeroBubble-H2 (PP={pp_size}): {int(inflight)} in-flight microbatches (~2x 1F1B DDR capacity) "
            f"to eliminate pipeline bubble via B/W split"
        )
    else:
        raise ValueError(f"Unsupported PP schedule: {schedule}")

    return inflight, bubble, note


def _compute_useful_step_flops(model: ModelConfig, dist: DistributedConfig, grad_accum: int) -> float:
    """Compute useful (non-recomputed) model FLOPs per GPU per optimizer step (for MFU)."""
    fwd_f, bwd_f = compute_layer_flops_per_rank(model, dist)
    eff_layers_per_rank = model.effective_num_layers / float(dist.pp_size)
    return (fwd_f + bwd_f) * eff_layers_per_rank * grad_accum


def _sharded_param_count_per_rank(
    model: ModelConfig,
    total_params: float,
    dense_layer_params: float,
    moe_layer_params: float,
    tp: int,
    pp: int,
    ep: int,
) -> float:
    """Compute unique physical parameters owned by a rank before DP/FSDP/ZeRO sharding."""
    if not (model.is_moe and model.num_experts > 1 and ep > 1):
        return total_params / float(tp * pp)

    # Separate expert params (sharded by EP * TP * PP) from non-expert params (sharded by TP * PP)
    num_moe = int(round(model.num_layers * model.moe_layer_freq))
    h_routed = model.routed_expert_hidden_size or model.hidden_size
    mlp_mats = 3 if model.use_swiglu else 2
    expert_params_total = float(num_moe * model.num_experts * mlp_mats * h_routed * model.ffn_hidden_size)
    non_expert_params = max(0.0, total_params - expert_params_total)

    return (non_expert_params / float(tp * pp)) + (expert_params_total / float(tp * pp * ep))


def analyze_fsdp(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> ArchitectureAnalysisResult:
    """Analyze PyTorch FSDP (FULL_SHARD / SHARD_GRAD_OP / HYBRID_SHARD) with activation management.

    Key FSDP architectural properties:
      - Typically PP=1 (every rank runs all effective layers sequentially -> 1 in-flight microbatch).
      - Shards params/grads/optimizer across FSDP group (FULL_SHARD = ZeRO-3, SHARD_GRAD_OP = ZeRO-2).
      - Maintains unsharded prefetch buffers for active + next FSDP unit (default 2 physical layers).
      - Per-layer AllGather (Fwd & Bwd) + ReduceScatter (Bwd) exposed comm shifts overlap window.
      - Optional `fsdp_cpu_offload` offloads sharded params/grads to Host DDR, contending with activation DMA.
    """
    dp = dist.resolve_dp(hw.total_gpus)
    grad_accum = _compute_grad_accum_steps(model, dp)
    total_params, active_params, dense_lp, moe_lp = compute_model_params(model)
    act = compute_layer_activations(model, dist)
    fwd_comp, fwd_comm, bwd_comp, bwd_comm = compute_layer_times_ms(model, hw, dist, act)

    # Determine FSDP sharding group size
    if dist.fsdp_sharding_strategy == "HYBRID_SHARD":
        shard_group = min(dp, max(1, dist.fsdp_hybrid_group_size))
    else:
        shard_group = dp

    # Effective per-rank physical params before FSDP DP-sharding (accounts for TP, PP, EP)
    rank_base_params = _sharded_param_count_per_rank(
        model, total_params, dense_lp, moe_lp, dist.tp_size, dist.pp_size, dist.ep_size
    )
    avg_layer_params_tp = (
        (total_params - model.vocab_size * model.hidden_size * (1 if model.tie_word_embeddings else 2))
        / float(model.num_layers * dist.tp_size * (dist.ep_size if model.is_moe else 1))
    )

    # HBM parameter / grad / optimizer states
    if dist.fsdp_sharding_strategy in ("FULL_SHARD", "HYBRID_SHARD"):
        w_sharded = rank_base_params * 2.0 / shard_group
        g_sharded = rank_base_params * 2.0 / shard_group
        opt_sharded = rank_base_params * 12.0 / shard_group  # FP32 master(4) + m(4) + v(4)
        # Unsharded active + prefetched FSDP units in HBM
        unsharded_buf = dist.fsdp_prefetch_units * avg_layer_params_tp * 2.0
    else:  # SHARD_GRAD_OP (ZeRO-2)
        w_sharded = rank_base_params * 2.0
        g_sharded = rank_base_params * 2.0 / shard_group
        opt_sharded = rank_base_params * 12.0 / shard_group
        unsharded_buf = avg_layer_params_tp * 2.0  # single active grad buffer

    # FSDP AllGather / ReduceScatter per-layer comm overhead
    fsdp_bw = (
        hw.intra_node_bw_gb_s * 0.78
        if shard_group <= hw.gpus_per_node
        else hw.inter_node_bw_gb_s * 0.80
    )
    layer_param_bytes = avg_layer_params_tp * 2.0
    ag_time_ms = (layer_param_bytes * ((shard_group - 1) / float(shard_group)) / (fsdp_bw * GB)) * 1000.0
    rs_time_ms = ag_time_ms

    if dist.fsdp_sharding_strategy in ("FULL_SHARD", "HYBRID_SHARD"):
        # Fwd: AllGather; Bwd: AllGather + ReduceScatter (~75% overlapped with compute)
        fsdp_fwd_exposed = ag_time_ms * 0.25
        fsdp_bwd_exposed = (ag_time_ms + rs_time_ms) * 0.25
    else:
        fsdp_fwd_exposed = 0.0
        fsdp_bwd_exposed = rs_time_ms * 0.25

    fwd_comm_total = fwd_comm + fsdp_fwd_exposed
    bwd_comm_total = bwd_comm + fsdp_bwd_exposed

    # Optional FSDP CPUOffload contention (params/grads moved to Host DDR)
    co_offload_ddr_gb = 0.0
    co_fwd_h2d_gb_s = 0.0
    co_bwd_h2d_gb_s = 0.0
    co_bwd_d2h_gb_s = 0.0
    cpu_adam_bytes = 0.0

    layer_fwd_window = fwd_comp + fwd_comm_total
    layer_bwd_window = bwd_comp + bwd_comm_total

    if dist.fsdp_cpu_offload:
        # Sharded weights + grads + optimizer live in Host DDR
        co_offload_ddr_gb = (w_sharded + g_sharded + opt_sharded) / GIB
        w_hbm = unsharded_buf
        g_hbm = avg_layer_params_tp * 2.0
        opt_hbm = 0.0
        # Sharded params fetched H2D each layer in fwd & bwd; sharded grads sent D2H in bwd
        sharded_layer_bytes = layer_param_bytes / float(shard_group)
        co_fwd_h2d_gb_s = (sharded_layer_bytes / GB) / max(layer_fwd_window / 1000.0, 1e-6)
        co_bwd_h2d_gb_s = (sharded_layer_bytes / GB) / max(layer_bwd_window / 1000.0, 1e-6)
        co_bwd_d2h_gb_s = (sharded_layer_bytes / GB) / max(layer_bwd_window / 1000.0, 1e-6)
        # CPU optimizer step reads FP32 w, m, v + BF16 g (14B) and writes w, m, v, BF16 w (14B) = 28B/param
        cpu_adam_bytes = (rank_base_params / float(shard_group)) * 28.0
    else:
        w_hbm = w_sharded + unsharded_buf
        g_hbm = g_sharded
        opt_hbm = opt_sharded

    # Activation memory & PP schedule (FSDP usually PP=1, but supports hybrid PP>1)
    inflight, pp_bubble, pp_note = _compute_pp_inflight_and_bubble(
        dist.pp_size, grad_accum, dist.pp_schedule, dist.virtual_pipeline_stages
    )
    phys_layers_rank = model.num_layers / float(dist.pp_size)
    eff_layers_rank = model.effective_num_layers / float(dist.pp_size)

    offload_enabled = dist.resolved_offload_enabled
    offloaded_layers = eff_layers_rank * dist.offload_ratio if offload_enabled else 0.0
    resident_layers = eff_layers_rank - offloaded_layers

    hbm_act_no_opt = (act.total_layer_bytes * eff_layers_rank * inflight) / GIB
    if offload_enabled:
        staging_bytes = min(float(dist.prefetch_depth), offloaded_layers) * act.offloadable_bytes
        hbm_act_current = (
            resident_layers * inflight * act.saved_after_recomp_bytes
            + offloaded_layers * inflight * act.hbm_retained_per_offloaded_layer_bytes
            + staging_bytes
        ) / GIB
        ddr_act_net_gb = (offloaded_layers * inflight * act.offloadable_bytes) / GIB
    else:
        hbm_act_current = (eff_layers_rank * inflight * act.saved_after_recomp_bytes) / GIB
        ddr_act_net_gb = 0.0

    # NCCL / PyTorch allocator & comm workspace (~2.5-4.5 GB)
    hbm_comm_ws = 2.5 + (unsharded_buf / GIB) * 0.25

    hbm_w_gb = w_hbm / GIB
    hbm_g_gb = g_hbm / GIB
    hbm_opt_gb = opt_hbm / GIB
    hbm_total_no_opt = hbm_w_gb + hbm_g_gb + hbm_opt_gb + hbm_comm_ws + hbm_act_no_opt
    hbm_total_current = hbm_w_gb + hbm_g_gb + hbm_opt_gb + hbm_comm_ws + hbm_act_current

    # Step time (excl. offload stall)
    microbatch_time_ms = eff_layers_rank * (layer_fwd_window + layer_bwd_window)
    base_step_time_ms = (microbatch_time_ms * grad_accum) / max(1.0 - pp_bubble, 0.05)

    traffic_note = (
        f"FSDP ({dist.fsdp_sharding_strategy}, shard_grp={shard_group}): {pp_note}; "
        f"sequential Fwd(D2H write) -> Bwd(H2D read)"
        + (" + FSDP CPUOffload PCIe/DDR contention!" if dist.fsdp_cpu_offload else "")
    )
    notes = []
    if model.loop_layers > 0 and model.loop_iterations > 1:
        notes.append(
            f"Loop Transformer ({model.num_layers} physical -> {model.effective_num_layers} effective layers): "
            f"weights stay 1.0x while activations scale {model.loop_activation_multiplier:.2f}x."
        )

    return ArchitectureAnalysisResult(
        framework="fsdp",
        model_name=model.name,
        hardware_name=hw.name,
        activation_strategy=dist.activation_strategy,
        dp_size=dp,
        tp_size=dist.tp_size,
        pp_size=dist.pp_size,
        cp_size=dist.effective_cp_size,
        ep_size=dist.ep_size,
        total_gpus=hw.total_gpus,
        physical_layers_per_rank=phys_layers_rank,
        effective_layers_per_rank=eff_layers_rank,
        offloaded_layers_per_rank=offloaded_layers,
        in_flight_microbatches_peak=inflight,
        grad_accum_steps=grad_accum,
        total_params_b=total_params / 1e9,
        active_params_b=active_params / 1e9,
        hbm_weights_gb=hbm_w_gb,
        hbm_grads_gb=hbm_g_gb,
        hbm_optimizer_gb=hbm_opt_gb,
        hbm_comm_workspace_gb=hbm_comm_ws,
        hbm_act_no_opt_gb=hbm_act_no_opt,
        hbm_act_current_gb=hbm_act_current,
        hbm_total_no_opt_gb=hbm_total_no_opt,
        hbm_total_current_gb=hbm_total_current,
        hbm_saved_vs_no_opt_gb=max(0.0, hbm_total_no_opt - hbm_total_current),
        offload_enabled=offload_enabled,
        act_offload_per_layer_mb=act.offloadable_bytes / MB,
        ddr_act_net_per_gpu_gb=ddr_act_net_gb,
        ddr_co_offload_per_gpu_gb=co_offload_ddr_gb,
        layer_fwd_compute_ms=fwd_comp,
        layer_fwd_comm_ms=fwd_comm_total,
        layer_bwd_compute_ms=bwd_comp,
        layer_bwd_comm_ms=bwd_comm_total,
        layer_fwd_window_ms=layer_fwd_window,
        layer_bwd_window_ms=layer_bwd_window,
        co_offload_fwd_d2h_gb_s=0.0,
        co_offload_fwd_h2d_gb_s=co_fwd_h2d_gb_s,
        co_offload_bwd_d2h_gb_s=co_bwd_d2h_gb_s,
        co_offload_bwd_h2d_gb_s=co_bwd_h2d_gb_s,
        cpu_adam_step_ddr_bytes_per_gpu=cpu_adam_bytes,
        pp_bubble_fraction=pp_bubble,
        effective_model_flops_per_step=_compute_useful_step_flops(model, dist, grad_accum),
        base_step_time_ms=base_step_time_ms,
        recompute_bwd_flops_ratio=act.recompute_bwd_flops_ratio,
        traffic_pattern_note=traffic_note,
        extra_notes=notes,
    )


def analyze_megatron(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> ArchitectureAnalysisResult:
    """Analyze Megatron-LM (3D/4D/5D Parallelism: TP + SP + PP + CP + EP + DistOpt).

    Key Megatron-LM architectural properties:
      - Pipeline Parallelism multiplies Stage-0 peak in-flight activation storage in DDR
        by `inflight` (PP for 1F1B, ~PP*(1+(v-1)/v) for Interleaved, 2*PP for ZB-H2).
      - Distributed Optimizer (ZeRO-1) shards FP32 optimizer states across DP (and EP-DP for experts).
      - Sequence Parallelism (SP) divides norm/residual activations (including mHC!) by TP.
      - Warmup phase = pure D2H DDR writes; 1F1B steady-state = alternating Fwd/Bwd (mixed R/W);
        Cooldown phase = pure H2D DDR reads.
    """
    dp = dist.resolve_dp(hw.total_gpus)
    grad_accum = _compute_grad_accum_steps(model, dp)
    total_params, active_params, dense_lp, moe_lp = compute_model_params(model)
    act = compute_layer_activations(model, dist)
    fwd_comp, fwd_comm, bwd_comp, bwd_comm = compute_layer_times_ms(model, hw, dist, act)

    rank_params = _sharded_param_count_per_rank(
        model, total_params, dense_lp, moe_lp, dist.tp_size, dist.pp_size, dist.ep_size
    )

    # Weights (BF16 = 2B), Grads (FP32 main grad buffer = 4B in Megatron, or BF16 2B)
    w_hbm = rank_params * 2.0
    g_hbm = rank_params * 4.0  # Megatron FP32 gradient accumulation buffer
    if dist.distributed_optimizer:
        # Shards 12B FP32 optimizer states across DP (for experts, across DP/EP if EP<=DP)
        opt_dp_div = max(1, dp // dist.ep_size) if (model.is_moe and dist.ep_size > 1) else dp
        opt_hbm = rank_params * 12.0 / float(max(1, opt_dp_div))
    else:
        opt_hbm = rank_params * 12.0

    # PP in-flight microbatches & bubble
    inflight, pp_bubble, pp_note = _compute_pp_inflight_and_bubble(
        dist.pp_size, grad_accum, dist.pp_schedule, dist.virtual_pipeline_stages
    )
    phys_layers_rank = model.num_layers / float(dist.pp_size)
    eff_layers_rank = model.effective_num_layers / float(dist.pp_size)

    offload_enabled = dist.resolved_offload_enabled
    offloaded_layers = eff_layers_rank * dist.offload_ratio if offload_enabled else 0.0
    resident_layers = eff_layers_rank - offloaded_layers

    hbm_act_no_opt = (act.total_layer_bytes * eff_layers_rank * inflight) / GIB
    if offload_enabled:
        staging_bytes = min(float(dist.prefetch_depth), offloaded_layers) * act.offloadable_bytes
        hbm_act_current = (
            resident_layers * inflight * act.saved_after_recomp_bytes
            + offloaded_layers * inflight * act.hbm_retained_per_offloaded_layer_bytes
            + staging_bytes
        ) / GIB
        ddr_act_net_gb = (offloaded_layers * inflight * act.offloadable_bytes) / GIB
    else:
        hbm_act_current = (eff_layers_rank * inflight * act.saved_after_recomp_bytes) / GIB
        ddr_act_net_gb = 0.0

    # Distributed Optimizer / DP AllReduce (mostly overlapped with backward; small exposed tail)
    dp_comm_bw = hw.inter_node_bw_gb_s * 0.82
    dp_grad_bytes = rank_params * 2.0
    dp_exposed_ms = (2.0 * dp_grad_bytes / (dp_comm_bw * GB)) * 1000.0 * 0.08 if dp > 1 else 0.0

    layer_fwd_window = fwd_comp + fwd_comm
    layer_bwd_window = bwd_comp + bwd_comm

    microbatch_time_ms = eff_layers_rank * (layer_fwd_window + layer_bwd_window)
    base_step_time_ms = (microbatch_time_ms * grad_accum) / max(1.0 - pp_bubble, 0.05) + dp_exposed_ms

    hbm_comm_ws = 3.0 + (0.5 if dist.pp_size > 1 else 0.0) + (1.0 if dist.ep_size > 1 else 0.0)
    hbm_w_gb = w_hbm / GIB
    hbm_g_gb = g_hbm / GIB
    hbm_opt_gb = opt_hbm / GIB
    hbm_total_no_opt = hbm_w_gb + hbm_g_gb + hbm_opt_gb + hbm_comm_ws + hbm_act_no_opt
    hbm_total_current = hbm_w_gb + hbm_g_gb + hbm_opt_gb + hbm_comm_ws + hbm_act_current

    notes = []
    if dist.tp_size > 1 and not dist.sequence_parallel:
        notes.append(
            "Warning: Megatron TP>1 without Sequence Parallelism (SP) replicates norm/mHC "
            "activations across TP ranks, increasing per-GPU DDR bandwidth demand."
        )
    if model.loop_layers > 0 and model.loop_iterations > 1:
        notes.append(
            f"Loop Transformer ({model.num_layers} physical -> {model.effective_num_layers} effective layers): "
            f"activations multiply by {model.loop_activation_multiplier:.2f}x on top of PP inflight={inflight:.1f}."
        )

    return ArchitectureAnalysisResult(
        framework="megatron",
        model_name=model.name,
        hardware_name=hw.name,
        activation_strategy=dist.activation_strategy,
        dp_size=dp,
        tp_size=dist.tp_size,
        pp_size=dist.pp_size,
        cp_size=dist.effective_cp_size,
        ep_size=dist.ep_size,
        total_gpus=hw.total_gpus,
        physical_layers_per_rank=phys_layers_rank,
        effective_layers_per_rank=eff_layers_rank,
        offloaded_layers_per_rank=offloaded_layers,
        in_flight_microbatches_peak=inflight,
        grad_accum_steps=grad_accum,
        total_params_b=total_params / 1e9,
        active_params_b=active_params / 1e9,
        hbm_weights_gb=hbm_w_gb,
        hbm_grads_gb=hbm_g_gb,
        hbm_optimizer_gb=hbm_opt_gb,
        hbm_comm_workspace_gb=hbm_comm_ws,
        hbm_act_no_opt_gb=hbm_act_no_opt,
        hbm_act_current_gb=hbm_act_current,
        hbm_total_no_opt_gb=hbm_total_no_opt,
        hbm_total_current_gb=hbm_total_current,
        hbm_saved_vs_no_opt_gb=max(0.0, hbm_total_no_opt - hbm_total_current),
        offload_enabled=offload_enabled,
        act_offload_per_layer_mb=act.offloadable_bytes / MB,
        ddr_act_net_per_gpu_gb=ddr_act_net_gb,
        ddr_co_offload_per_gpu_gb=0.0,
        layer_fwd_compute_ms=fwd_comp,
        layer_fwd_comm_ms=fwd_comm,
        layer_bwd_compute_ms=bwd_comp,
        layer_bwd_comm_ms=bwd_comm,
        layer_fwd_window_ms=layer_fwd_window,
        layer_bwd_window_ms=layer_bwd_window,
        co_offload_fwd_d2h_gb_s=0.0,
        co_offload_fwd_h2d_gb_s=0.0,
        co_offload_bwd_d2h_gb_s=0.0,
        co_offload_bwd_h2d_gb_s=0.0,
        cpu_adam_step_ddr_bytes_per_gpu=0.0,
        pp_bubble_fraction=pp_bubble,
        effective_model_flops_per_step=_compute_useful_step_flops(model, dist, grad_accum),
        base_step_time_ms=base_step_time_ms,
        recompute_bwd_flops_ratio=act.recompute_bwd_flops_ratio,
        traffic_pattern_note=f"Megatron-LM (TP={dist.tp_size}/SP={dist.sequence_parallel}/EP={dist.ep_size}): {pp_note}",
        extra_notes=notes,
    )


def analyze_deepspeed(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> ArchitectureAnalysisResult:
    """Analyze DeepSpeed (ZeRO-1/2/3 + Ulysses SP + Optional PP + ZeRO-Offload/CPU-Adam).

    Key DeepSpeed architectural properties:
      - ZeRO Stage 1 (opt sharded), Stage 2 (opt+grad sharded), Stage 3 (opt+grad+param sharded).
      - DeepSpeed-Ulysses Sequence Parallelism (`ulysses_sp_size`) uses All-to-All across heads/seq.
      - Co-offload contention: when `zero_offload_optimizer` or `zero_offload_param` is enabled
        alongside activation offloading, Host DDR must simultaneously serve activation D2H/H2D,
        gradient D2H, parameter H2D (ZeRO-3), AND memory-bandwidth-bound CPU-Adam updates!
      - `ds_cpu_checkpointing` enforces checkpoint-boundary activation offloading to Host DDR.
    """
    dp = dist.resolve_dp(hw.total_gpus)
    grad_accum = _compute_grad_accum_steps(model, dp)
    total_params, active_params, dense_lp, moe_lp = compute_model_params(model)
    act = compute_layer_activations(model, dist)
    fwd_comp, fwd_comm, bwd_comp, bwd_comm = compute_layer_times_ms(model, hw, dist, act)

    rank_base_params = _sharded_param_count_per_rank(
        model, total_params, dense_lp, moe_lp, dist.tp_size, dist.pp_size, dist.ep_size
    )
    avg_layer_params_tp = (
        (total_params - model.vocab_size * model.hidden_size * (1 if model.tie_word_embeddings else 2))
        / float(model.num_layers * dist.tp_size * (dist.ep_size if model.is_moe else 1))
    )
    layer_param_bytes = avg_layer_params_tp * 2.0

    # ZeRO sharding across DP
    opt_sharded = rank_base_params * 12.0 / float(dp)
    g_sharded = rank_base_params * 2.0 / float(dp) if dist.zero_stage >= 2 else rank_base_params * 2.0
    w_sharded = rank_base_params * 2.0 / float(dp) if dist.zero_stage == 3 else rank_base_params * 2.0
    unsharded_buf = (2.0 * layer_param_bytes) if dist.zero_stage == 3 else 0.0

    # ZeRO-3 AllGather/ReduceScatter exposed comm
    zero_bw = hw.intra_node_bw_gb_s * 0.78 if dp <= hw.gpus_per_node else hw.inter_node_bw_gb_s * 0.80
    ag_ms = (layer_param_bytes * ((dp - 1) / float(dp)) / (zero_bw * GB)) * 1000.0 if dp > 1 else 0.0

    if dist.zero_stage == 3:
        zero_fwd_exposed = ag_ms * 0.25
        zero_bwd_exposed = (2.0 * ag_ms) * 0.25
    elif dist.zero_stage == 2:
        zero_fwd_exposed = 0.0
        zero_bwd_exposed = ag_ms * 0.20
    else:
        zero_fwd_exposed = 0.0
        zero_bwd_exposed = ag_ms * 0.15

    fwd_comm_total = fwd_comm + zero_fwd_exposed
    bwd_comm_total = bwd_comm + zero_bwd_exposed
    layer_fwd_window = fwd_comp + fwd_comm_total
    layer_bwd_window = bwd_comp + bwd_comm_total

    # ZeRO-Offload (Optimizer & Param) DDR capacity and PCIe/DDR bandwidth contention
    co_offload_ddr_gb = 0.0
    co_fwd_h2d_gb_s = 0.0
    co_bwd_h2d_gb_s = 0.0
    co_bwd_d2h_gb_s = 0.0
    cpu_adam_bytes = 0.0

    w_hbm = w_sharded + unsharded_buf
    g_hbm = g_sharded
    opt_hbm = opt_sharded

    if dist.zero_offload_optimizer:
        # FP32 master weights + m + v + offloaded reduced grads reside in Host DDR
        co_offload_ddr_gb += (opt_sharded + g_sharded) / GIB
        opt_hbm = 0.0
        g_hbm = layer_param_bytes  # small HBM reduction bucket
        # Gradients streamed D2H during backward (only on final grad_accum microbatch, amortized)
        sharded_layer_grad = layer_param_bytes / float(dp)
        co_bwd_d2h_gb_s += (sharded_layer_grad / GB) / max((layer_bwd_window * grad_accum) / 1000.0, 1e-6)
        # CPU-Adam reads/writes 28B per sharded parameter in DDR once per step
        cpu_adam_bytes = (rank_base_params / float(dp)) * 28.0

    if dist.zero_offload_param and dist.zero_stage == 3:
        co_offload_ddr_gb += w_sharded / GIB
        w_hbm = unsharded_buf  # only active+prefetch buffer in HBM
        sharded_layer_w = layer_param_bytes / float(dp)
        co_fwd_h2d_gb_s += (sharded_layer_w / GB) / max(layer_fwd_window / 1000.0, 1e-6)
        co_bwd_h2d_gb_s += (sharded_layer_w / GB) / max(layer_bwd_window / 1000.0, 1e-6)

    # PP schedule & activations
    inflight, pp_bubble, pp_note = _compute_pp_inflight_and_bubble(
        dist.pp_size, grad_accum, dist.pp_schedule, dist.virtual_pipeline_stages
    )
    phys_layers_rank = model.num_layers / float(dist.pp_size)
    eff_layers_rank = model.effective_num_layers / float(dist.pp_size)

    offload_enabled = dist.resolved_offload_enabled
    offloaded_layers = eff_layers_rank * dist.offload_ratio if offload_enabled else 0.0
    resident_layers = eff_layers_rank - offloaded_layers

    hbm_act_no_opt = (act.total_layer_bytes * eff_layers_rank * inflight) / GIB
    if offload_enabled:
        staging_bytes = min(float(dist.prefetch_depth), offloaded_layers) * act.offloadable_bytes
        hbm_act_current = (
            resident_layers * inflight * act.saved_after_recomp_bytes
            + offloaded_layers * inflight * act.hbm_retained_per_offloaded_layer_bytes
            + staging_bytes
        ) / GIB
        ddr_act_net_gb = (offloaded_layers * inflight * act.offloadable_bytes) / GIB
    else:
        hbm_act_current = (eff_layers_rank * inflight * act.saved_after_recomp_bytes) / GIB
        ddr_act_net_gb = 0.0

    hbm_comm_ws = 2.8 + (unsharded_buf / GIB) * 0.25
    hbm_w_gb = w_hbm / GIB
    hbm_g_gb = g_hbm / GIB
    hbm_opt_gb = opt_hbm / GIB
    hbm_total_no_opt = hbm_w_gb + hbm_g_gb + hbm_opt_gb + hbm_comm_ws + hbm_act_no_opt
    hbm_total_current = hbm_w_gb + hbm_g_gb + hbm_opt_gb + hbm_comm_ws + hbm_act_current

    microbatch_time_ms = eff_layers_rank * (layer_fwd_window + layer_bwd_window)
    base_step_time_ms = (microbatch_time_ms * grad_accum) / max(1.0 - pp_bubble, 0.05)

    notes = []
    if dist.zero_offload_optimizer:
        notes.append(
            "DeepSpeed ZeRO-Offload Optimizer active: CPU-Adam step consumes host DDR bandwidth "
            "and adds synchronous step latency after backward."
        )
    if dist.ds_cpu_checkpointing:
        notes.append("DeepSpeed cpu_checkpointing active: checkpoint boundaries offloaded to DDR.")

    traffic_note = (
        f"DeepSpeed (ZeRO-{dist.zero_stage}, Ulysses={dist.ulysses_sp_size}): {pp_note}"
        + (" + ZeRO-Offload DDR contention" if (dist.zero_offload_optimizer or dist.zero_offload_param) else "")
    )

    return ArchitectureAnalysisResult(
        framework="deepspeed",
        model_name=model.name,
        hardware_name=hw.name,
        activation_strategy=dist.activation_strategy,
        dp_size=dp,
        tp_size=dist.tp_size,
        pp_size=dist.pp_size,
        cp_size=dist.effective_cp_size,
        ep_size=dist.ep_size,
        total_gpus=hw.total_gpus,
        physical_layers_per_rank=phys_layers_rank,
        effective_layers_per_rank=eff_layers_rank,
        offloaded_layers_per_rank=offloaded_layers,
        in_flight_microbatches_peak=inflight,
        grad_accum_steps=grad_accum,
        total_params_b=total_params / 1e9,
        active_params_b=active_params / 1e9,
        hbm_weights_gb=hbm_w_gb,
        hbm_grads_gb=hbm_g_gb,
        hbm_optimizer_gb=hbm_opt_gb,
        hbm_comm_workspace_gb=hbm_comm_ws,
        hbm_act_no_opt_gb=hbm_act_no_opt,
        hbm_act_current_gb=hbm_act_current,
        hbm_total_no_opt_gb=hbm_total_no_opt,
        hbm_total_current_gb=hbm_total_current,
        hbm_saved_vs_no_opt_gb=max(0.0, hbm_total_no_opt - hbm_total_current),
        offload_enabled=offload_enabled,
        act_offload_per_layer_mb=act.offloadable_bytes / MB,
        ddr_act_net_per_gpu_gb=ddr_act_net_gb,
        ddr_co_offload_per_gpu_gb=co_offload_ddr_gb,
        layer_fwd_compute_ms=fwd_comp,
        layer_fwd_comm_ms=fwd_comm_total,
        layer_bwd_compute_ms=bwd_comp,
        layer_bwd_comm_ms=bwd_comm_total,
        layer_fwd_window_ms=layer_fwd_window,
        layer_bwd_window_ms=layer_bwd_window,
        co_offload_fwd_d2h_gb_s=0.0,
        co_offload_fwd_h2d_gb_s=co_fwd_h2d_gb_s,
        co_offload_bwd_d2h_gb_s=co_bwd_d2h_gb_s,
        co_offload_bwd_h2d_gb_s=co_bwd_h2d_gb_s,
        cpu_adam_step_ddr_bytes_per_gpu=cpu_adam_bytes,
        pp_bubble_fraction=pp_bubble,
        effective_model_flops_per_step=_compute_useful_step_flops(model, dist, grad_accum),
        base_step_time_ms=base_step_time_ms,
        recompute_bwd_flops_ratio=act.recompute_bwd_flops_ratio,
        traffic_pattern_note=traffic_note,
        extra_notes=notes,
    )


def analyze_architecture(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> ArchitectureAnalysisResult:
    """Dispatch to the requested distributed training architecture analyzer."""
    if dist.framework == "fsdp":
        return analyze_fsdp(model, hw, dist)
    if dist.framework == "megatron":
        return analyze_megatron(model, hw, dist)
    if dist.framework == "deepspeed":
        return analyze_deepspeed(model, hw, dist)
    raise ValueError(f"Unknown distributed framework: {dist.framework}")

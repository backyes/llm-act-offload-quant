"""Bridge converting dynamic TorchTitan ExecutionTraces directly into DDR & TCO evaluations.

Allows dynamic compute, communication, and saved-activation features traced from a real
TorchTitan model (via FakePG+Meta, GraphTrainer FX, or symbolic DeepSeek-V4 dry-run)
to serve directly as the primary input to:
  - `evaluate_ddr_requirements()` (all 7 DDR media characteristic dimensions)
  - `evaluate_strategy_tco()` (CAPEX / OPEX / RAS / DMA Stall TCO & ROI)
"""

from __future__ import annotations

from ..catalog.topologies import get_default_cost_config
from ..core.constants import GB, GIB
from ..core.schemas import (
    ArchitectureAnalysisResult,
    CostConfig,
    DDRRequirementsReport,
    DistributedConfig,
    HardwareConfig,
    ModelConfig,
    StrategyTCOResult,
)
from ..distributed.base import compute_pp_inflight_and_bubble, compute_useful_step_flops
from ..modeling.params_flops import compute_model_params
from ..tracing.stream_simulator import TraceOffloadReport, simulate_trace_offload
from ..tracing.trace_ir import ExecutionTrace
from .cost_benefit import evaluate_strategy_tco
from .ddr_media import evaluate_ddr_requirements


def trace_to_architecture_result(
    trace: ExecutionTrace,
    sim: TraceOffloadReport,
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> ArchitectureAnalysisResult:
    """Convert `(ExecutionTrace, TraceOffloadReport)` into an `ArchitectureAnalysisResult`."""
    dp = dist.resolve_dp(hw.total_gpus)
    total_params, active_params, _, _ = compute_model_params(model)
    inflight, pp_bubble, pp_note = compute_pp_inflight_and_bubble(
        trace.pp_size, trace.grad_accum_steps, dist.pp_schedule, dist.virtual_pipeline_stages
    )

    n_eff = max(1, len(sim.layer_summaries))
    offloaded_summaries = [s for s in sim.layer_summaries if s.offload_act_mb > 0]
    offloaded_layers = float(len(offloaded_summaries)) if dist.resolved_offload_enabled else 0.0

    # Per-layer means from traced summaries
    mean_fwd_comp = sum(s.fwd_compute_ms for s in sim.layer_summaries) / float(n_eff)
    mean_fwd_comm = sum(s.fwd_exposed_comm_ms for s in sim.layer_summaries) / float(n_eff)
    mean_bwd_comp = sum(s.bwd_compute_ms for s in sim.layer_summaries) / float(n_eff)
    mean_bwd_comm = sum(s.bwd_exposed_comm_ms for s in sim.layer_summaries) / float(n_eff)

    # For zero-stall sizing, use effective per-offloaded-layer mean payload and timing window
    act_offload_mb = (
        sum(s.offload_act_mb for s in offloaded_summaries) / float(len(offloaded_summaries))
        if offloaded_summaries
        else 0.0
    )
    fwd_window = mean_fwd_comp + mean_fwd_comm
    bwd_window = mean_bwd_comp + mean_bwd_comm

    # HBM state from traced parameters/grads/optimizer
    hbm_w_gb = trace.param_bytes_on_rank / GIB
    hbm_g_gb = trace.grad_bytes_on_rank / GIB
    hbm_opt_gb = trace.optimizer_bytes_on_rank / GIB
    hbm_comm_ws = 3.0
    base_state = hbm_w_gb + hbm_g_gb + hbm_opt_gb + hbm_comm_ws
    hbm_act_no_opt = max(0.0, sim.hbm_peak_no_offload_gb - base_state)
    hbm_act_curr = max(0.0, sim.hbm_peak_with_offload_gb - base_state)

    # Optional FSDP CPU parameter offload co-traffic
    co_ddr_gb = 0.0
    co_fwd_h2d = 0.0
    co_bwd_h2d = 0.0
    co_bwd_d2h = 0.0
    cpu_adam_bytes = 0.0
    if dist.fsdp_cpu_offload and trace.param_bytes_on_rank > 0:
        co_ddr_gb = (trace.param_bytes_on_rank + trace.grad_bytes_on_rank + trace.optimizer_bytes_on_rank) / GIB
        layer_shard_gb = (trace.param_bytes_on_rank / float(n_eff)) / GB
        co_fwd_h2d = layer_shard_gb / max(fwd_window / 1000.0, 1e-6)
        co_bwd_h2d = layer_shard_gb / max(bwd_window / 1000.0, 1e-6)
        co_bwd_d2h = co_bwd_h2d
        cpu_adam_bytes = float(trace.param_bytes_on_rank) * 14.0
        hbm_opt_gb = 0.0

    # Useful (non-recomputed) model FLOPs per GPU per step from traced ops (fallback to analytical if zero)
    traced_mb_flops = sum(
        op.flops
        for ly in trace.layers
        for op in (*ly.forward_ops, *ly.backward_ops)
    )
    useful_step_flops = (
        traced_mb_flops * trace.grad_accum_steps
        if traced_mb_flops > 0
        else compute_useful_step_flops(model, dist, trace.grad_accum_steps)
    )

    if dist.remat_policy == "default_w13_recomp":
        recomp_ratio = 0.14
    elif dist.remat_policy == "full" or dist.resolved_granularity == "checkpoint_boundary":
        recomp_ratio = 0.50
    elif dist.resolved_granularity == "selective_attn_recompute":
        recomp_ratio = 0.16
    else:
        recomp_ratio = 0.0

    base_step_ms = (sim.microbatch_base_ms * trace.grad_accum_steps) / max(1.0 - pp_bubble, 0.05)

    notes = [
        f"Trace-driven bridge ({trace.trace_backend}): {trace.total_compute_ops} compute ops, "
        f"{trace.total_comm_ops} comm ops, {trace.total_saved_activations} saved tensors.",
        f"Dual Roofline diagnostics: {sim.compute_bound_ops_pct:.1f}% compute-bound ops | "
        f"{sim.comm_latency_bound_ops_pct:.1f}% latency-bound comms | "
        f"DAG comm overlap={'ON' if sim.dag_driven_comm_overlap else 'fallback'}.",
    ]
    if sim.pinned_pool_overhead_ratio > 1.01:
        notes.append(
            f"TorchTitan _PinnedBufferPool power-of-two rounding overhead: "
            f"{sim.pinned_pool_overhead_ratio:.2f}x over net offloaded bytes."
        )

    return ArchitectureAnalysisResult(
        framework=trace.framework,
        model_name=trace.model_name,
        hardware_name=hw.name,
        activation_strategy=dist.activation_strategy,
        dp_size=dp,
        tp_size=trace.tp_size,
        pp_size=trace.pp_size,
        cp_size=trace.cp_size,
        ep_size=trace.ep_size,
        total_gpus=hw.total_gpus,
        physical_layers_per_rank=float(trace.physical_layers_on_rank),
        effective_layers_per_rank=float(trace.effective_layers_on_rank),
        offloaded_layers_per_rank=offloaded_layers,
        in_flight_microbatches_peak=inflight,
        grad_accum_steps=trace.grad_accum_steps,
        total_params_b=total_params / 1e9,
        active_params_b=active_params / 1e9,
        hbm_weights_gb=hbm_w_gb,
        hbm_grads_gb=hbm_g_gb,
        hbm_optimizer_gb=hbm_opt_gb,
        hbm_comm_workspace_gb=hbm_comm_ws,
        hbm_act_no_opt_gb=hbm_act_no_opt,
        hbm_act_current_gb=hbm_act_curr,
        hbm_total_no_opt_gb=sim.hbm_peak_no_offload_gb,
        hbm_total_current_gb=sim.hbm_peak_with_offload_gb,
        hbm_saved_vs_no_opt_gb=sim.hbm_saved_gb,
        offload_enabled=dist.resolved_offload_enabled,
        act_offload_per_layer_mb=act_offload_mb,
        ddr_act_net_per_gpu_gb=sim.ddr_act_net_per_gpu_gb,
        ddr_co_offload_per_gpu_gb=co_ddr_gb,
        layer_fwd_compute_ms=mean_fwd_comp,
        layer_fwd_comm_ms=mean_fwd_comm,
        layer_bwd_compute_ms=mean_bwd_comp,
        layer_bwd_comm_ms=mean_bwd_comm,
        layer_fwd_window_ms=fwd_window,
        layer_bwd_window_ms=bwd_window,
        co_offload_fwd_d2h_gb_s=0.0,
        co_offload_fwd_h2d_gb_s=co_fwd_h2d,
        co_offload_bwd_d2h_gb_s=co_bwd_d2h,
        co_offload_bwd_h2d_gb_s=co_bwd_h2d,
        cpu_adam_step_ddr_bytes_per_gpu=cpu_adam_bytes,
        pp_bubble_fraction=pp_bubble,
        effective_model_flops_per_step=useful_step_flops,
        base_step_time_ms=base_step_ms,
        recompute_bwd_flops_ratio=recomp_ratio,
        traffic_pattern_note=f"Trace-driven ({trace.trace_backend}, edp_shard={trace.edp_shard}): {pp_note}",
        extra_notes=notes,
    )


def evaluate_trace_ddr_and_tco(
    trace: ExecutionTrace,
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    cost: CostConfig | None = None,
) -> tuple[TraceOffloadReport, DDRRequirementsReport, StrategyTCOResult]:
    """End-to-end trace-driven evaluation: `ExecutionTrace` -> 3-Stream Sim -> 7-Dim DDR -> TCO."""
    sim = simulate_trace_offload(trace, hw, dist)
    arch = trace_to_architecture_result(trace, sim, model, hw, dist)
    ddr_report = evaluate_ddr_requirements(model, hw, dist, arch=arch)
    cost_cfg = cost if cost is not None else get_default_cost_config()
    tco_result = evaluate_strategy_tco(model, hw, dist, cost_cfg, report=ddr_report)
    return sim, ddr_report, tco_result

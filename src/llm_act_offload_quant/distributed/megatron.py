"""Megatron-LM (3D/4D/5D Parallelism: TP + SP + PP + CP + EP + DistOpt) analyzer."""

from __future__ import annotations

from ..core.constants import GB, GIB, MB
from ..core.schemas import (
    ArchitectureAnalysisResult,
    DistributedConfig,
    HardwareConfig,
    ModelConfig,
)
from ..modeling import (
    compute_layer_activations,
    compute_layer_times_ms,
    compute_model_params,
)
from .base import (
    BaseDistributedAnalyzer,
    compute_grad_accum_steps,
    compute_pp_inflight_and_bubble,
    compute_useful_step_flops,
    sharded_param_count_per_rank,
)


class MegatronAnalyzer(BaseDistributedAnalyzer):
    """Analyzer for Megatron-LM 3D/4D/5D parallelism and pipeline schedules."""

    framework_name = "megatron"

    def analyze(
        self,
        model: ModelConfig,
        hw: HardwareConfig,
        dist: DistributedConfig,
    ) -> ArchitectureAnalysisResult:
        dp = dist.resolve_dp(hw.total_gpus)
        grad_accum = compute_grad_accum_steps(model, dp)
        total_params, active_params, _, _ = compute_model_params(model)
        act = compute_layer_activations(model, dist)
        fwd_comp, fwd_comm, bwd_comp, bwd_comm = compute_layer_times_ms(model, hw, dist, act)

        rank_params = sharded_param_count_per_rank(
            model, total_params, dist.tp_size, dist.pp_size, dist.ep_size
        )

        w_hbm = rank_params * 2.0
        g_hbm = rank_params * 4.0
        if dist.distributed_optimizer:
            opt_dp_div = max(1, dp // dist.ep_size) if (model.is_moe and dist.ep_size > 1) else dp
            opt_hbm = rank_params * 12.0 / float(max(1, opt_dp_div))
        else:
            opt_hbm = rank_params * 12.0

        inflight, pp_bubble, pp_note = compute_pp_inflight_and_bubble(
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
            framework=self.framework_name,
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
            effective_model_flops_per_step=compute_useful_step_flops(model, dist, grad_accum),
            base_step_time_ms=base_step_time_ms,
            recompute_bwd_flops_ratio=act.recompute_bwd_flops_ratio,
            traffic_pattern_note=f"Megatron-LM (TP={dist.tp_size}/SP={dist.sequence_parallel}/EP={dist.ep_size}): {pp_note}",
            extra_notes=notes,
        )


def analyze_megatron(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> ArchitectureAnalysisResult:
    """Functional helper delegating to `MegatronAnalyzer`."""
    return MegatronAnalyzer().analyze(model, hw, dist)

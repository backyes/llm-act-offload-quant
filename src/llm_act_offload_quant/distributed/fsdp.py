"""PyTorch FSDP1 / FSDP2 / HSDP2 (TorchTitan) distributed architecture analyzer."""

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


class FSDPAnalyzer(BaseDistributedAnalyzer):
    """Analyzer for PyTorch FSDP / TorchTitan FSDP2 & HSDP2 composable parallelism."""

    framework_name = "fsdp"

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

        if dist.fsdp_sharding_strategy == "HYBRID_SHARD":
            shard_group = min(dp, max(1, dist.fsdp_hybrid_group_size))
        else:
            shard_group = dp

        rank_base_params = sharded_param_count_per_rank(
            model, total_params, dist.tp_size, dist.pp_size, dist.ep_size
        )
        avg_layer_params_tp = (
            (total_params - model.vocab_size * model.hidden_size * (1 if model.tie_word_embeddings else 2))
            / float(model.num_layers * dist.tp_size * (dist.ep_size if model.is_moe else 1))
        )

        if dist.fsdp_sharding_strategy in ("FULL_SHARD", "HYBRID_SHARD"):
            w_sharded = rank_base_params * 2.0 / shard_group
            g_sharded = rank_base_params * 2.0 / shard_group
            opt_sharded = rank_base_params * 12.0 / shard_group
            unsharded_buf = dist.fsdp_prefetch_units * avg_layer_params_tp * 2.0
        else:
            w_sharded = rank_base_params * 2.0
            g_sharded = rank_base_params * 2.0 / shard_group
            opt_sharded = rank_base_params * 12.0 / shard_group
            unsharded_buf = avg_layer_params_tp * 2.0

        fsdp_bw = (
            hw.intra_node_bw_gb_s * 0.78
            if shard_group <= hw.gpus_per_node
            else hw.inter_node_bw_gb_s * 0.80
        )
        layer_param_bytes = avg_layer_params_tp * 2.0
        ag_time_ms = (layer_param_bytes * ((shard_group - 1) / float(shard_group)) / (fsdp_bw * GB)) * 1000.0
        rs_time_ms = ag_time_ms

        if dist.fsdp_sharding_strategy in ("FULL_SHARD", "HYBRID_SHARD"):
            fsdp_fwd_exposed = ag_time_ms * 0.25
            fsdp_bwd_exposed = (ag_time_ms + rs_time_ms) * 0.25
        else:
            fsdp_fwd_exposed = 0.0
            fsdp_bwd_exposed = rs_time_ms * 0.25

        fwd_comm_total = fwd_comm + fsdp_fwd_exposed
        bwd_comm_total = bwd_comm + fsdp_bwd_exposed

        co_offload_ddr_gb = 0.0
        co_fwd_h2d_gb_s = 0.0
        co_bwd_h2d_gb_s = 0.0
        co_bwd_d2h_gb_s = 0.0
        cpu_adam_bytes = 0.0

        layer_fwd_window = fwd_comp + fwd_comm_total
        layer_bwd_window = bwd_comp + bwd_comm_total

        if dist.fsdp_cpu_offload:
            co_offload_ddr_gb = (w_sharded + g_sharded + opt_sharded) / GIB
            w_hbm = unsharded_buf
            g_hbm = avg_layer_params_tp * 2.0
            opt_hbm = 0.0
            sharded_layer_bytes = layer_param_bytes / float(shard_group)
            co_fwd_h2d_gb_s = (sharded_layer_bytes / GB) / max(layer_fwd_window / 1000.0, 1e-6)
            co_bwd_h2d_gb_s = (sharded_layer_bytes / GB) / max(layer_bwd_window / 1000.0, 1e-6)
            co_bwd_d2h_gb_s = (sharded_layer_bytes / GB) / max(layer_bwd_window / 1000.0, 1e-6)
            cpu_adam_bytes = (rank_base_params / float(shard_group)) * 28.0
        else:
            w_hbm = w_sharded + unsharded_buf
            g_hbm = g_sharded
            opt_hbm = opt_sharded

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

        hbm_comm_ws = 2.5 + (unsharded_buf / GIB) * 0.25
        hbm_w_gb = w_hbm / GIB
        hbm_g_gb = g_hbm / GIB
        hbm_opt_gb = opt_hbm / GIB
        hbm_total_no_opt = hbm_w_gb + hbm_g_gb + hbm_opt_gb + hbm_comm_ws + hbm_act_no_opt
        hbm_total_current = hbm_w_gb + hbm_g_gb + hbm_opt_gb + hbm_comm_ws + hbm_act_current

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
            effective_model_flops_per_step=compute_useful_step_flops(model, dist, grad_accum),
            base_step_time_ms=base_step_time_ms,
            recompute_bwd_flops_ratio=act.recompute_bwd_flops_ratio,
            traffic_pattern_note=traffic_note,
            extra_notes=notes,
        )


def analyze_fsdp(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> ArchitectureAnalysisResult:
    """Functional helper delegating to `FSDPAnalyzer`."""
    return FSDPAnalyzer().analyze(model, hw, dist)

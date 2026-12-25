"""Unit tests for `validation.comparator` (Trace vs. Analytical MAE/MAPE validation)."""

from __future__ import annotations

from llm_act_offload_quant.core import DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.validation import compare_trace_vs_analytical


def test_comparator_validates_dsv4_pro_trace_vs_fsdp_analyzer(
    deepseek_v4_pro: ModelConfig,
    h200_cluster: HardwareConfig,
) -> None:
    dist = DistributedConfig(
        framework="fsdp",
        tp_size=4,
        pp_size=1,
        cp_size=1,
        ep_size=32,
        compute_dtype="bf16",
        activation_strategy="ddr_offload_fp8",
        remat_policy="default_w13_recomp",
        keep_last_block_on_gpu=True,
        torchtitan_activation_store_mode=True,
    )
    rep = compare_trace_vs_analytical(deepseek_v4_pro, h200_cluster, dist, driver_backend="symbolic")

    assert rep.world_size == h200_cluster.total_gpus
    assert "offload_act_per_layer_mb" in rep.metrics
    assert "peak_d2h_bw_gb_s" in rep.metrics
    assert "req_node_ddr_gb" in rep.metrics
    assert rep.mean_abs_pct_error >= 0.0
    assert rep.metrics["offload_act_per_layer_mb"].trace_value > 0
    assert rep.metrics["offload_act_per_layer_mb"].analytical_value > 0

    md = rep.format_markdown()
    assert "Dynamic Trace vs. Analytical Validation" in md
    assert "Core MAPE" in md

"""Unit tests for `evaluation.trace_bridge` (ExecutionTrace -> DDR & TCO bridge)."""

from __future__ import annotations

from llm_act_offload_quant.catalog import get_default_cost_config
from llm_act_offload_quant.core import DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.evaluation import (
    evaluate_trace_ddr_and_tco,
    trace_to_architecture_result,
)
from llm_act_offload_quant.tracing import run_torchtitan_dsv4_trace, simulate_trace_offload


def test_trace_bridge_feeds_7dim_ddr_and_tco(
    deepseek_v4_pro: ModelConfig,
    h200_cluster: HardwareConfig,
) -> None:
    dist = DistributedConfig(
        framework="fsdp",
        tp_size=4,
        pp_size=1,
        cp_size=1,
        ep_size=32,
        compute_dtype="fp8",
        activation_strategy="ddr_offload_fp8",
        remat_policy="default_w13_recomp",
        keep_last_block_on_gpu=True,
        pinned_pool_pow2_rounding=True,
        torchtitan_activation_store_mode=True,
    )
    trace, _ = run_torchtitan_dsv4_trace(deepseek_v4_pro, h200_cluster, dist, backend="symbolic")
    cost = get_default_cost_config("h200_pcie5_ddr5_6400")

    sim, ddr_rep, tco_res = evaluate_trace_ddr_and_tco(trace, deepseek_v4_pro, h200_cluster, dist, cost)
    assert sim.total_traced_compute_ops > 0
    assert ddr_rep.req_ddr_cap_per_node_gb > 0
    assert ddr_rep.req_d2h_bw_per_gpu_gb_s > 0
    assert ddr_rep.avg_write_gb_s_per_gpu > 0
    assert ddr_rep.mfu_pct > 0
    assert tco_res.total_training_tco_usd > 0
    assert "Trace-driven" in ddr_rep.arch.traffic_pattern_note

    arch = trace_to_architecture_result(trace, simulate_trace_offload(trace, h200_cluster, dist), deepseek_v4_pro, h200_cluster, dist)
    assert arch.effective_layers_per_rank == 61.0
    assert arch.offloaded_layers_per_rank == 60.0  # last block kept on GPU override!

"""Unit tests for `core.schemas` and `core.constants`."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.core import (
    FRONTIER_MODEL_KEYS,
    CostConfig,
    DistributedConfig,
    HardwareConfig,
    ModelConfig,
)


def test_frontier_model_keys_constant() -> None:
    assert len(FRONTIER_MODEL_KEYS) == 6
    assert "kimi_k3" in FRONTIER_MODEL_KEYS and "glm_54" in FRONTIER_MODEL_KEYS


def test_model_config_loop_transformer_depth() -> None:
    m = ModelConfig(
        name="GLM-5.4-Test",
        num_layers=78,
        hidden_size=6144,
        ffn_hidden_size=2048,
        num_attention_heads=64,
        num_kv_heads=64,
        loop_layers=28,
        loop_iterations=2,
    )
    assert m.effective_num_layers == 106
    assert pytest.approx(m.loop_activation_multiplier, rel=1e-4) == 106.0 / 78.0


def test_model_config_validation_errors() -> None:
    with pytest.raises(ValueError, match="num_layers"):
        ModelConfig("bad", 0, 4096, 8192, 32, 8)
    with pytest.raises(ValueError, match="hc_mult"):
        ModelConfig("bad", 32, 4096, 8192, 32, 8, hc_mult=0)
    with pytest.raises(ValueError, match="loop_layers"):
        ModelConfig("bad", 32, 4096, 8192, 32, 8, loop_layers=40)


def test_hardware_config_ddr_bandwidth_math() -> None:
    hw = HardwareConfig(
        name="test-hw",
        gpu_name="H200",
        gpu_hbm_gb=141.0,
        gpu_bf16_tflops=989.0,
        numa_sockets_per_node=2,
        ddr_channels_per_socket=12,
        ddr_mt_s=6400.0,
        ddr_read_eff=0.80,
        ddr_write_eff=0.65,
    )
    assert pytest.approx(hw.ddr_peak_bw_per_socket_gb_s, rel=1e-6) == 614.4
    assert pytest.approx(hw.ddr_peak_bw_per_node_gb_s, rel=1e-6) == 1228.8
    assert pytest.approx(hw.ddr_eff_write_bw_per_node_gb_s, rel=1e-6) == 1228.8 * 0.65
    assert hw.ddr_eff_read_bw_per_node_gb_s > hw.ddr_eff_write_bw_per_node_gb_s


def test_distributed_config_dp_resolution_and_strategy_mapping() -> None:
    d_fp8 = DistributedConfig(
        framework="megatron", tp_size=4, pp_size=4, cp_size=2, activation_strategy="ddr_offload_fp8"
    )
    assert d_fp8.resolve_dp(256) == 8
    assert d_fp8.resolved_offload_enabled is True
    assert d_fp8.resolved_offload_dtype_bytes == 1.0
    assert d_fp8.resolved_granularity == "full_layer"

    d_ac = DistributedConfig(framework="fsdp", tp_size=2, pp_size=1, activation_strategy="full_ac")
    assert d_ac.resolved_offload_enabled is False
    assert d_ac.resolved_granularity == "checkpoint_boundary"

    with pytest.raises(ValueError, match="not divisible"):
        d_fp8.resolve_dp(30)


def test_cost_config_validation() -> None:
    c = CostConfig(gpu_hour_usd=3.4, hardware_amortization_years=3.0, cluster_utilization_factor=0.85)
    assert pytest.approx(c.amortization_effective_hours, rel=1e-6) == 3.0 * 365.0 * 24.0 * 0.85
    with pytest.raises(ValueError):
        CostConfig(gpu_hour_usd=-1.0)

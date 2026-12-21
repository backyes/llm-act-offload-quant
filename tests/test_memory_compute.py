"""Unit tests for Module 2: memory_compute.py."""

from __future__ import annotations

import copy

import pytest

from llm_act_offload_quant.memory_compute import (
    compute_layer_activations,
    compute_layer_flops_per_rank,
    compute_layer_times_ms,
    compute_model_params,
)
from llm_act_offload_quant.models import DistributedConfig, HardwareConfig, ModelConfig


def test_frontier_model_param_counts_in_expected_ballpark(
    kimi_k3: ModelConfig,
    deepseek_v4_pro: ModelConfig,
    glm_53: ModelConfig,
    glm_54: ModelConfig,
) -> None:
    k_tot, k_act, _, _ = compute_model_params(kimi_k3)
    assert 2.4e12 <= k_tot <= 3.1e12, f"Kimi-K3 total params unexpected: {k_tot / 1e12:.2f}T"
    assert 75e9 <= k_act <= 130e9, f"Kimi-K3 active params unexpected: {k_act / 1e9:.1f}B"

    d_tot, d_act, _, _ = compute_model_params(deepseek_v4_pro)
    assert 1.4e12 <= d_tot <= 1.85e12, f"DS-V4 Pro total params unexpected: {d_tot / 1e12:.2f}T"
    assert 35e9 <= d_act <= 65e9, f"DS-V4 Pro active params unexpected: {d_act / 1e9:.1f}B"

    g53_tot, g53_act, _, _ = compute_model_params(glm_53)
    g54_tot, g54_act, _, _ = compute_model_params(glm_54)
    assert 680e9 <= g53_tot <= 820e9
    # GLM-5.4 has identical physical weights to GLM-5.3, but higher effective active params due to 28-layer loop!
    assert pytest.approx(g54_tot, rel=1e-6) == g53_tot
    assert g54_act > g53_act * 1.30


def test_mhc_quadruples_norm_residual_activation(deepseek_v4_pro: ModelConfig) -> None:
    d_mhc1 = copy.deepcopy(deepseek_v4_pro)
    d_mhc1.hc_mult = 1
    dist = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, cp_size=2, activation_strategy="ddr_offload_bf16")
    act_mhc4 = compute_layer_activations(deepseek_v4_pro, dist)
    act_mhc1 = compute_layer_activations(d_mhc1, dist)
    # norm_residual_factor: 2*4+2=10 vs 2*1+2=4 -> 2.5x larger norm/residual stream
    assert pytest.approx(act_mhc4.norm_residual_bytes / act_mhc1.norm_residual_bytes, rel=1e-5) == 2.5


def test_fp8_offload_halves_offloadable_bytes_and_adds_tiny_quant_overhead(
    deepseek_v4_pro: ModelConfig,
) -> None:
    d_bf16 = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, activation_strategy="ddr_offload_bf16")
    d_fp8 = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, activation_strategy="ddr_offload_fp8")
    a_bf16 = compute_layer_activations(deepseek_v4_pro, d_bf16)
    a_fp8 = compute_layer_activations(deepseek_v4_pro, d_fp8)
    assert pytest.approx(a_fp8.offloadable_bytes, rel=1e-6) == 0.5 * a_bf16.offloadable_bytes
    assert a_fp8.quant_overhead_ratio > 0.0
    assert a_bf16.recompute_bwd_flops_ratio == 0.0


def test_sequence_parallel_reduces_norm_activation_by_tp(glm_53: ModelConfig) -> None:
    d_sp = DistributedConfig(framework="megatron", tp_size=8, pp_size=4, sequence_parallel=True)
    d_nosp = DistributedConfig(framework="megatron", tp_size=8, pp_size=4, sequence_parallel=False)
    a_sp = compute_layer_activations(glm_53, d_sp)
    a_nosp = compute_layer_activations(glm_53, d_nosp)
    assert pytest.approx(a_nosp.norm_residual_bytes / a_sp.norm_residual_bytes, rel=1e-5) == 8.0


def test_recomputation_increases_backward_time(
    glm_53: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    d_off = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, activation_strategy="ddr_offload_bf16")
    d_sac = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, activation_strategy="selective_ac")
    d_fac = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, activation_strategy="full_ac")

    t_off = compute_layer_times_ms(glm_53, h200_cluster, d_off, compute_layer_activations(glm_53, d_off))
    t_sac = compute_layer_times_ms(glm_53, h200_cluster, d_sac, compute_layer_activations(glm_53, d_sac))
    t_fac = compute_layer_times_ms(glm_53, h200_cluster, d_fac, compute_layer_activations(glm_53, d_fac))

    # Backward compute time strictly increases: offload < selective_ac < full_ac
    assert t_off[2] < t_sac[2] < t_fac[2]
    assert pytest.approx(t_fac[2] / t_off[2], rel=1e-4) == 1.50
    # Forward FLOPs scale inversely with TP*CP
    f1, _ = compute_layer_flops_per_rank(glm_53, DistributedConfig(tp_size=2, cp_size=1))
    f2, _ = compute_layer_flops_per_rank(glm_53, DistributedConfig(tp_size=4, cp_size=2))
    assert pytest.approx(f1 / f2, rel=1e-5) == 4.0

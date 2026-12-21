"""Unit tests for `modeling.activations`."""

from __future__ import annotations

import copy

import pytest

from llm_act_offload_quant.core import DistributedConfig, ModelConfig
from llm_act_offload_quant.modeling import compute_layer_activations


def test_mhc_amplifies_norm_residual_activations(deepseek_v4_pro: ModelConfig) -> None:
    d_mhc1 = copy.deepcopy(deepseek_v4_pro)
    d_mhc1.hc_mult = 1
    dist = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, cp_size=2, activation_strategy="ddr_offload_bf16")
    act_mhc4 = compute_layer_activations(deepseek_v4_pro, dist)
    act_mhc1 = compute_layer_activations(d_mhc1, dist)
    assert pytest.approx(act_mhc4.norm_residual_bytes / act_mhc1.norm_residual_bytes, rel=1e-5) == 2.5


def test_fp8_offload_halves_bytes_and_adds_quant_overhead(deepseek_v4_pro: ModelConfig) -> None:
    d_bf16 = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, activation_strategy="ddr_offload_bf16")
    d_fp8 = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, activation_strategy="ddr_offload_fp8")
    a_bf16 = compute_layer_activations(deepseek_v4_pro, d_bf16)
    a_fp8 = compute_layer_activations(deepseek_v4_pro, d_fp8)
    assert pytest.approx(a_fp8.offloadable_bytes, rel=1e-6) == 0.5 * a_bf16.offloadable_bytes
    assert a_fp8.quant_overhead_ratio > 0.0
    assert a_bf16.recompute_bwd_flops_ratio == 0.0


def test_sequence_parallel_divides_norm_activations_by_tp(glm_53: ModelConfig) -> None:
    d_sp = DistributedConfig(framework="megatron", tp_size=8, pp_size=4, sequence_parallel=True)
    d_nosp = DistributedConfig(framework="megatron", tp_size=8, pp_size=4, sequence_parallel=False)
    a_sp = compute_layer_activations(glm_53, d_sp)
    a_nosp = compute_layer_activations(glm_53, d_nosp)
    assert pytest.approx(a_nosp.norm_residual_bytes / a_sp.norm_residual_bytes, rel=1e-5) == 8.0

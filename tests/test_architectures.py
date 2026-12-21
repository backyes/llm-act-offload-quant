"""Unit tests for Module 3: architectures.py (FSDP, Megatron-LM, DeepSpeed)."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.architectures import (
    analyze_architecture,
    analyze_deepspeed,
    analyze_fsdp,
    analyze_megatron,
)
from llm_act_offload_quant.models import DistributedConfig, HardwareConfig, ModelConfig


def test_megatron_pp_schedules_scale_ddr_capacity(
    deepseek_v4_pro: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    d_1f1b = DistributedConfig(
        framework="megatron", tp_size=4, pp_size=4, cp_size=2, ep_size=16,
        activation_strategy="ddr_offload_bf16", pp_schedule="1f1b",
    )
    d_zb = DistributedConfig(
        framework="megatron", tp_size=4, pp_size=4, cp_size=2, ep_size=16,
        activation_strategy="ddr_offload_bf16", pp_schedule="zerobubble_h2",
    )
    r_1f1b = analyze_megatron(deepseek_v4_pro, h200_cluster, d_1f1b)
    r_zb = analyze_megatron(deepseek_v4_pro, h200_cluster, d_zb)

    assert r_1f1b.in_flight_microbatches_peak == 4.0
    assert r_zb.in_flight_microbatches_peak == 8.0
    assert pytest.approx(r_zb.ddr_act_net_per_gpu_gb, rel=1e-4) == 2.0 * r_1f1b.ddr_act_net_per_gpu_gb
    assert r_zb.pp_bubble_fraction < r_1f1b.pp_bubble_fraction


def test_glm54_loop_transformer_has_same_weights_but_higher_activations_than_glm53(
    glm_53: ModelConfig, glm_54: ModelConfig, h200_cluster: HardwareConfig, megatron_dist: DistributedConfig
) -> None:
    r53 = analyze_megatron(glm_53, h200_cluster, megatron_dist)
    r54 = analyze_megatron(glm_54, h200_cluster, megatron_dist)

    assert pytest.approx(r54.hbm_weights_gb, rel=1e-5) == r53.hbm_weights_gb
    assert pytest.approx(r54.hbm_act_no_opt_gb / r53.hbm_act_no_opt_gb, rel=1e-4) == 106.0 / 78.0
    assert pytest.approx(r54.ddr_act_net_per_gpu_gb / r53.ddr_act_net_per_gpu_gb, rel=1e-4) == 106.0 / 78.0


def test_fsdp_full_shard_vs_cpu_offload_contention(
    glm_53: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    d_no_cpu = DistributedConfig(
        framework="fsdp", tp_size=2, pp_size=1, cp_size=2, ep_size=16,
        activation_strategy="ddr_offload_bf16", fsdp_cpu_offload=False,
    )
    d_cpu = DistributedConfig(
        framework="fsdp", tp_size=2, pp_size=1, cp_size=2, ep_size=16,
        activation_strategy="ddr_offload_bf16", fsdp_cpu_offload=True,
    )
    r_no = analyze_fsdp(glm_53, h200_cluster, d_no_cpu)
    r_yes = analyze_fsdp(glm_53, h200_cluster, d_cpu)

    assert r_no.in_flight_microbatches_peak == 1.0
    assert r_yes.ddr_co_offload_per_gpu_gb > 0.0
    assert r_yes.hbm_optimizer_gb == 0.0
    assert r_yes.co_offload_fwd_h2d_gb_s > 0.0
    assert r_yes.cpu_adam_step_ddr_bytes_per_gpu > 0.0


def test_deepspeed_zero_stages_and_zero_offload_contention(
    deepseek_v4_pro: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    d_z3 = DistributedConfig(
        framework="deepspeed", tp_size=4, pp_size=1, ulysses_sp_size=2, ep_size=32,
        zero_stage=3, zero_offload_optimizer=False, activation_strategy="ddr_offload_bf16",
    )
    d_z3_off = DistributedConfig(
        framework="deepspeed", tp_size=4, pp_size=1, ulysses_sp_size=2, ep_size=32,
        zero_stage=3, zero_offload_optimizer=True, zero_offload_param=True,
        activation_strategy="ddr_offload_bf16",
    )
    r_z3 = analyze_deepspeed(deepseek_v4_pro, h200_cluster, d_z3)
    r_off = analyze_deepspeed(deepseek_v4_pro, h200_cluster, d_z3_off)

    assert r_z3.cp_size == 2
    assert r_off.ddr_co_offload_per_gpu_gb > 0.0
    assert r_off.cpu_adam_step_ddr_bytes_per_gpu > 0.0
    assert r_off.hbm_weights_gb < r_z3.hbm_weights_gb


def test_dispatcher_rejects_unknown_framework(glm_53: ModelConfig, h200_cluster: HardwareConfig) -> None:
    d = DistributedConfig(framework="megatron")
    d.framework = "unknown"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="Unknown distributed framework"):
        analyze_architecture(glm_53, h200_cluster, d)

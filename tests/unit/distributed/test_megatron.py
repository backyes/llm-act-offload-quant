"""Unit tests for `distributed.megatron`."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.core import DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.distributed import MegatronAnalyzer, analyze_megatron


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
    r_zb = MegatronAnalyzer().analyze(deepseek_v4_pro, h200_cluster, d_zb)

    assert r_1f1b.in_flight_microbatches_peak == 4.0
    assert r_zb.in_flight_microbatches_peak == 8.0
    assert pytest.approx(r_zb.ddr_act_net_per_gpu_gb, rel=1e-4) == 2.0 * r_1f1b.ddr_act_net_per_gpu_gb
    assert r_zb.pp_bubble_fraction < r_1f1b.pp_bubble_fraction


def test_glm54_loop_transformer_has_same_weights_but_higher_activations(
    glm_53: ModelConfig, glm_54: ModelConfig, h200_cluster: HardwareConfig, megatron_dist: DistributedConfig
) -> None:
    r53 = analyze_megatron(glm_53, h200_cluster, megatron_dist)
    r54 = analyze_megatron(glm_54, h200_cluster, megatron_dist)

    assert pytest.approx(r54.hbm_weights_gb, rel=1e-5) == r53.hbm_weights_gb
    assert pytest.approx(r54.hbm_act_no_opt_gb / r53.hbm_act_no_opt_gb, rel=1e-4) == 106.0 / 78.0
    assert pytest.approx(r54.ddr_act_net_per_gpu_gb / r53.ddr_act_net_per_gpu_gb, rel=1e-4) == 106.0 / 78.0

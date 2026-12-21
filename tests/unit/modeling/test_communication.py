"""Unit tests for `modeling.communication`."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.core import DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.modeling import (
    compute_layer_activations,
    compute_layer_times_ms,
    estimate_layer_comm_time_ms,
)


def test_recomputation_increases_backward_compute_time(
    glm_53: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    d_off = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, activation_strategy="ddr_offload_bf16")
    d_sac = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, activation_strategy="selective_ac")
    d_fac = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, activation_strategy="full_ac")

    t_off = compute_layer_times_ms(glm_53, h200_cluster, d_off, compute_layer_activations(glm_53, d_off))
    t_sac = compute_layer_times_ms(glm_53, h200_cluster, d_sac, compute_layer_activations(glm_53, d_sac))
    t_fac = compute_layer_times_ms(glm_53, h200_cluster, d_fac, compute_layer_activations(glm_53, d_fac))

    assert t_off[2] < t_sac[2] < t_fac[2]
    assert pytest.approx(t_fac[2] / t_off[2], rel=1e-4) == 1.50


def test_inter_node_ep_comm_exceeds_intra_node_ep_comm(
    glm_53: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    d_intra = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, ep_size=8)
    d_inter = DistributedConfig(framework="megatron", tp_size=4, pp_size=4, ep_size=16)
    c_intra = estimate_layer_comm_time_ms(glm_53, h200_cluster, d_intra)
    c_inter = estimate_layer_comm_time_ms(glm_53, h200_cluster, d_inter)
    assert c_inter[0] > c_intra[0]

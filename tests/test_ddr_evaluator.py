"""Unit tests for Module 4: ddr_evaluator.py."""

from __future__ import annotations

import copy

from llm_act_offload_quant.ddr_evaluator import evaluate_ddr_requirements, evaluate_media_matrix
from llm_act_offload_quant.models import DistributedConfig, HardwareConfig, ModelConfig


def test_forward_write_bw_exceeds_backward_read_bw(
    deepseek_v4_pro: ModelConfig, h200_cluster: HardwareConfig, megatron_dist: DistributedConfig
) -> None:
    rep = evaluate_ddr_requirements(deepseek_v4_pro, h200_cluster, megatron_dist)
    # Forward compute window is ~half of backward compute window -> W/R asymmetry ~ 1.8x-2.2x
    assert rep.req_d2h_bw_per_gpu_gb_s > rep.req_h2d_bw_per_gpu_gb_s
    assert 1.4 <= rep.rw_asymmetry_ratio <= 2.5
    assert rep.node_tbw_per_day > 0.0
    assert rep.dma_chunk_size_mb > 0.0


def test_bottleneck_detection_pcie_vs_ddr_write_vs_capacity(
    glm_54: ModelConfig, h200_cluster: HardwareConfig, megatron_dist: DistributedConfig
) -> None:
    # 1. Artificially constrain DDR capacity -> DDR_CAPACITY_BOUND
    hw_small_cap = copy.deepcopy(h200_cluster)
    hw_small_cap.ddr_capacity_per_node_gb = 128.0
    rep_cap = evaluate_ddr_requirements(glm_54, hw_small_cap, megatron_dist)
    assert rep_cap.primary_bottleneck == "DDR_CAPACITY_BOUND"
    assert rep_cap.ddr_cap_sufficient is False

    # 2. Artificially constrain PCIe BW -> PCIE_INTERCONNECT_BOUND
    hw_slow_pcie = copy.deepcopy(h200_cluster)
    hw_slow_pcie.ddr_capacity_per_node_gb = 16384.0
    hw_slow_pcie.pcie_bw_gb_s_unidir = 4.0
    rep_pcie = evaluate_ddr_requirements(glm_54, hw_slow_pcie, megatron_dist)
    assert rep_pcie.primary_bottleneck == "PCIE_INTERCONNECT_BOUND"
    assert rep_pcie.step_slowdown_vs_base_pct > 0.0

    # 3. Artificially constrain DDR channel BW while PCIe is fast -> DDR_WRITE_BW_BOUND
    hw_slow_ddr = copy.deepcopy(h200_cluster)
    hw_slow_ddr.ddr_capacity_per_node_gb = 16384.0
    hw_slow_ddr.pcie_bw_gb_s_unidir = 400.0
    hw_slow_ddr.ddr_channels_per_socket = 1
    hw_slow_ddr.ddr_mt_s = 2400.0
    rep_ddr = evaluate_ddr_requirements(glm_54, hw_slow_ddr, megatron_dist)
    assert rep_ddr.primary_bottleneck == "DDR_WRITE_BW_BOUND"
    assert rep_ddr.fwd_stall_per_layer_ms > 0.0


def test_media_matrix_returns_all_6_tiers_and_c2c_has_highest_overlap(
    deepseek_v4_pro: ModelConfig, h200_cluster: HardwareConfig, megatron_dist: DistributedConfig
) -> None:
    tiers = evaluate_media_matrix(deepseek_v4_pro, h200_cluster, megatron_dist)
    assert len(tiers) == 6
    c2c = next(t for t in tiers if "NVLink-C2C" in t.tier_name)
    pcie4 = next(t for t in tiers if "PCIe4" in t.tier_name)
    assert c2c.overlap_pct >= pcie4.overlap_pct
    assert c2c.mfu_pct >= pcie4.mfu_pct

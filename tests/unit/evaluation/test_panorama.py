"""Unit tests for `evaluation.panorama`, multi-precision GPU compute, and R/W I/O telemetry."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.catalog import clone_preset_hw, clone_preset_model
from llm_act_offload_quant.core import DistributedConfig
from llm_act_offload_quant.evaluation import (
    evaluate_ddr_requirements,
    generate_panorama_dataset,
)


def test_precision_scaling_and_granular_rw_telemetry() -> None:
    model = clone_preset_model("deepseek_v4_pro", seq_len=32768)
    hw_b200 = clone_preset_hw("b200_pcie6_mrdimm8800", num_nodes=32)

    d_bf16 = DistributedConfig(
        framework="megatron", tp_size=4, pp_size=4, cp_size=2, ep_size=32,
        compute_dtype="bf16", activation_dtype="bf16", activation_strategy="ddr_offload_bf16",
    )
    d_fp8_comp_fp8_act = DistributedConfig(
        framework="megatron", tp_size=4, pp_size=4, cp_size=2, ep_size=32,
        compute_dtype="fp8", activation_dtype="fp8", activation_strategy="ddr_offload_fp8",
    )
    d_fp4_comp_fp4_act = DistributedConfig(
        framework="megatron", tp_size=4, pp_size=4, cp_size=2, ep_size=32,
        compute_dtype="fp4", activation_dtype="fp4", activation_strategy="ddr_offload_fp4",
    )

    r_bf16 = evaluate_ddr_requirements(model, hw_b200, d_bf16)
    r_fp8 = evaluate_ddr_requirements(model, hw_b200, d_fp8_comp_fp8_act)
    r_fp4 = evaluate_ddr_requirements(model, hw_b200, d_fp4_comp_fp4_act)

    # Check explicit GPU TFLOPS per compute precision
    assert r_bf16.effective_gpu_peak_tflops == 2250.0
    assert r_fp8.effective_gpu_peak_tflops == 4500.0
    assert r_fp4.effective_gpu_peak_tflops == 9000.0

    # Check per-write size halves BF16 -> FP8 -> FP4
    assert pytest.approx(r_fp8.write_size_per_layer_mb, rel=1e-4) == 0.5 * r_bf16.write_size_per_layer_mb
    assert pytest.approx(r_fp4.write_size_per_layer_mb, rel=1e-4) == 0.25 * r_bf16.write_size_per_layer_mb
    assert r_bf16.avg_write_size_per_tensor_mb > 0.0
    assert r_bf16.avg_write_size_per_tensor_mb < r_bf16.write_size_per_layer_mb

    # Check sustained average write/read data rates & explicit R/W bandwidth separation
    assert r_fp8.avg_write_gb_s_per_gpu > 0.0
    assert r_fp8.avg_read_gb_s_per_gpu > 0.0
    assert r_fp8.req_d2h_bw_per_gpu_gb_s > r_fp8.avg_write_gb_s_per_gpu  # Burst > step-averaged rate
    assert r_fp8.write_bw_utilization_pct > r_fp8.read_bw_utilization_pct


def test_panorama_dataset_generation_and_pareto_markers() -> None:
    data = generate_panorama_dataset(
        model_keys=("deepseek_v4_pro", "glm_54"),
        hw_keys=("h200_pcie5_ddr5_6400", "b200_pcie6_mrdimm8800"),
        frameworks=("megatron",),
    )
    pts = data["points"]
    assert len(pts) > 30
    # H200 does not support FP4 compute -> zero H200 points should have compute_dtype == "fp4"
    assert not any(p["hw_key"] == "h200_pcie5_ddr5_6400" and p["compute_dtype"] == "fp4" for p in pts)
    # B200 supports FP4 compute
    assert any(p["hw_key"] == "b200_pcie6_mrdimm8800" and p["compute_dtype"] == "fp4" for p in pts)
    # Pareto frontier points marked
    assert any(p["is_pareto_frontier"] for p in pts)

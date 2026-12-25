"""Unit tests for `tracing.op_cost_model`."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.core import HardwareConfig
from llm_act_offload_quant.tracing import CommOpRecord, ComputeOpRecord, RooflineOpCostModel


def test_roofline_compute_op_timing_and_override(h200_cluster: HardwareConfig) -> None:
    op = ComputeOpRecord(
        op_id=1,
        layer_idx=0,
        phase="forward",
        op_name="aten.mm::q_proj",
        op_category="gemm",
        input_shapes=[(16384, 7168), (7168, 4096)],
        output_shapes=[(16384, 4096)],
        flops=2.0 * 16384 * 7168 * 4096,
        hbm_bytes=float((16384 * 7168 + 7168 * 4096 + 16384 * 4096) * 2),
    )
    model = RooflineOpCostModel(h200_cluster)
    dur, src = model.estimate_compute_op_ms(op)
    assert src == "roofline"
    assert dur > 0.5

    # Empirical single-GPU CUDA-Event override takes precedence
    key = f"{op.op_name}|{op.input_shapes}"
    model_ov = RooflineOpCostModel(h200_cluster, override_op_times_ms={key: 1.234})
    dur_ov, src_ov = model_ov.estimate_compute_op_ms(op)
    assert src_ov == "cuda_event_measured"
    assert pytest.approx(dur_ov, rel=1e-6) == 1.234


def test_comm_cost_model_intra_vs_inter_node(h200_cluster: HardwareConfig) -> None:
    model = RooflineOpCostModel(h200_cluster)
    c_intra = CommOpRecord(
        comm_id=1, layer_idx=0, phase="forward", primitive="all_gather", mesh_dim="tp",
        group_size=4, tensor_shape=(16384, 7168), dtype_bytes=2, payload_bytes=2e8, algo_bytes=1.5e8,
    )
    c_inter = CommOpRecord(
        comm_id=2, layer_idx=0, phase="forward", primitive="all_gather", mesh_dim="dp_shard",
        group_size=32, tensor_shape=(16384, 7168), dtype_bytes=2, payload_bytes=2e8, algo_bytes=1.5e8,
    )
    assert model.estimate_comm_op_ms(c_inter) > model.estimate_comm_op_ms(c_intra) * 4.0


def test_compute_roofline_precision_and_gemm_shape_utilization(h200_cluster: HardwareConfig) -> None:
    from llm_act_offload_quant.tracing import gemm_shape_utilization

    big_util = gemm_shape_utilization([(4096, 7168), (7168, 3072)])
    small_util = gemm_shape_utilization([(16, 16, 256), (16, 256, 256)])
    assert big_util > 0.94
    assert small_util < 0.35

    gemm_op = ComputeOpRecord(
        op_id=10, layer_idx=0, phase="forward", op_name="aten.mm::wo_b", op_category="gemm",
        input_shapes=[(16384, 16384), (16384, 7168)], output_shapes=[(16384, 7168)],
        flops=2.0 * 16384 * 16384 * 7168, hbm_bytes=float((16384 * 16384 + 16384 * 7168 + 16384 * 7168) * 2),
        compute_dtype="bf16",
    )
    bf16_ms, _ = RooflineOpCostModel(h200_cluster, compute_dtype="bf16").estimate_compute_op_ms(gemm_op)
    fp8_ms, _ = RooflineOpCostModel(h200_cluster, compute_dtype="fp8").estimate_compute_op_ms(gemm_op)
    assert gemm_op.roofline_regime == "compute_bound"
    assert fp8_ms < bf16_ms * 0.65

    fp32_op = ComputeOpRecord(
        op_id=11, layer_idx=0, phase="forward", op_name="aten.mm::compressor_fp32", op_category="gemm",
        input_shapes=[(8192, 7168), (7168, 1024)], output_shapes=[(8192, 1024)],
        flops=2.0 * 8192 * 7168 * 1024, hbm_bytes=float((8192 * 7168 + 7168 * 1024 + 8192 * 1024) * 4),
        compute_dtype="fp32",
    )
    fp32_ms, _ = RooflineOpCostModel(h200_cluster, compute_dtype="fp8").estimate_compute_op_ms(fp32_op)
    # FP32 Compressor must NOT silently inherit FP8 Tensor Core speed!
    assert fp32_ms > 0.5

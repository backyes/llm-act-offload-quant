"""Unit tests for `tracing.trace_ir`."""

from __future__ import annotations

from pathlib import Path

from llm_act_offload_quant.core import DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.tracing import ExecutionTrace, TensorMeta, trace_symbolic_dryrun


def test_tensor_meta_nbytes_calculation() -> None:
    t = TensorMeta(name="q", shape=(2, 4096, 1024), dtype="bf16", dtype_bytes=2, mesh_placement="Shard(2)")
    assert t.numel == 2 * 4096 * 1024
    assert t.nbytes == 2 * 4096 * 1024 * 2


def test_execution_trace_json_roundtrip(
    glm_54: ModelConfig, h200_cluster: HardwareConfig, tmp_path: Path
) -> None:
    dist = DistributedConfig(
        framework="fsdp", tp_size=2, pp_size=1, cp_size=2, ep_size=16,
        activation_strategy="ddr_offload_fp8",
    )
    tr = trace_symbolic_dryrun(glm_54, h200_cluster, dist)
    out_file = tmp_path / "glm54_trace.json"
    tr.save_json(out_file)

    loaded = ExecutionTrace.load_json(out_file)
    assert loaded.model_name == tr.model_name
    assert loaded.effective_layers_on_rank == 106
    assert loaded.physical_layers_on_rank == 78
    assert loaded.total_compute_ops == tr.total_compute_ops
    assert loaded.total_comm_ops == tr.total_comm_ops
    assert loaded.total_saved_activations == tr.total_saved_activations
    assert loaded.layers[0].forward_ops[0].input_shapes == tr.layers[0].forward_ops[0].input_shapes

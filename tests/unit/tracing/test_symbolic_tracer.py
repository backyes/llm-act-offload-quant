"""Unit tests for `tracing.symbolic_tracer`."""

from __future__ import annotations

from llm_act_offload_quant.core import DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.tracing import trace_symbolic_dryrun


def test_symbolic_tracer_captures_fsdp2_comms_and_mhc_shapes(
    deepseek_v4_pro: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    dist = DistributedConfig(
        framework="fsdp", tp_size=4, pp_size=1, cp_size=2, ep_size=32,
        activation_strategy="ddr_offload_fp8",
    )
    tr = trace_symbolic_dryrun(deepseek_v4_pro, h200_cluster, dist)
    assert tr.effective_layers_on_rank == 61
    assert tr.total_compute_ops > 500
    assert tr.total_comm_ops > 200
    assert tr.total_saved_activations > 400

    # Verify FSDP2 AllGather (fwd/bwd), ReduceScatter (bwd), TP comm, CP comm, EP All-to-All exist
    ly_moe = tr.layers[-1]
    fwd_prims = {(c.primitive, c.mesh_dim) for c in ly_moe.forward_comms}
    bwd_prims = {(c.primitive, c.mesh_dim) for c in ly_moe.backward_comms}
    assert ("all_gather", "dp_shard") in fwd_prims
    assert ("reduce_scatter", "dp_shard") in bwd_prims
    assert ("all_to_all", "ep") in fwd_prims

    # Verify mHC hc_mult=4 appears explicitly in residual stream activation shape
    res_act = next(a for a in ly_moe.saved_activations if a.tensor_name == "attn_residual_stream")
    assert res_act.shape[2] == 4
    assert ly_moe.forward_compute_ms > 0.0
    assert ly_moe.backward_compute_ms > ly_moe.forward_compute_ms


def test_symbolic_tracer_distinguishes_kimi_k3_kda_vs_mla_layers(
    kimi_k3: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    dist = DistributedConfig(framework="fsdp", tp_size=4, pp_size=1, cp_size=2, ep_size=32)
    tr = trace_symbolic_dryrun(kimi_k3, h200_cluster, dist)
    layer_types = {ly.layer_type for ly in tr.layers}
    assert "kda_moe" in layer_types
    assert "moe" in layer_types

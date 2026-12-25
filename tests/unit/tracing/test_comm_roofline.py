"""Unit tests for `tracing.comm_roofline` (alpha-beta latency/BW + hierarchical collectives)."""

from __future__ import annotations

from llm_act_offload_quant.core import HardwareConfig
from llm_act_offload_quant.tracing import CommOpRecord, CommRooflineModel


def test_comm_roofline_classifies_latency_vs_bw_bound(h200_cluster: HardwareConfig) -> None:
    model = CommRooflineModel(h200_cluster)

    small_comm = CommOpRecord(
        comm_id=1,
        layer_idx=0,
        phase="forward",
        primitive="all_reduce",
        mesh_dim="tp",
        group_size=4,
        tensor_shape=(64, 16),
        dtype_bytes=4,
        payload_bytes=4096.0,
        algo_bytes=6144.0,
    )
    pt_small = model.annotate_comm(small_comm)
    assert pt_small.topology == "intra_node"
    assert pt_small.regime == "latency_bound"
    assert pt_small.alpha_ms > pt_small.transfer_ms
    assert pt_small.effective_bw_gb_s < h200_cluster.intra_node_bw_gb_s * 0.2

    large_comm = CommOpRecord(
        comm_id=2,
        layer_idx=0,
        phase="forward",
        primitive="all_gather",
        mesh_dim="dp_shard",
        group_size=64,
        tensor_shape=(200_000_000,),
        dtype_bytes=2,
        payload_bytes=400e6,
        algo_bytes=393.75e6,
    )
    pt_large = model.annotate_comm(large_comm)
    assert pt_large.topology == "hierarchical"
    assert pt_large.regime == "bw_bound"
    assert pt_large.transfer_ms > pt_large.alpha_ms
    assert large_comm.duration_ms == pt_large.duration_ms
    assert large_comm.effective_bw_gb_s > 10.0


def test_comm_roofline_hierarchical_ep_all_to_all_scales_with_group(h200_cluster: HardwareConfig) -> None:
    model = CommRooflineModel(h200_cluster)
    ep_intra = CommOpRecord(
        comm_id=1, layer_idx=0, phase="forward", primitive="all_to_all",
        mesh_dim="ep", group_size=8, tensor_shape=(65536, 7168), dtype_bytes=2,
        payload_bytes=64e6, algo_bytes=112e6,
    )
    ep_inter = CommOpRecord(
        comm_id=2, layer_idx=0, phase="forward", primitive="all_to_all",
        mesh_dim="ep", group_size=32, tensor_shape=(65536, 7168), dtype_bytes=2,
        payload_bytes=64e6, algo_bytes=124e6,
    )
    pt_intra = model.estimate_comm(ep_intra)
    pt_inter = model.estimate_comm(ep_inter)
    assert pt_intra.topology == "intra_node"
    assert pt_inter.topology == "hierarchical"
    # Crossing nodes via IB rails is significantly slower than pure NVLink intra-node
    assert pt_inter.duration_ms > pt_intra.duration_ms * 3.0

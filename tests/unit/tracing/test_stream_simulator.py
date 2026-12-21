"""Unit tests for `tracing.stream_simulator`."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from llm_act_offload_quant.core import DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.tracing import simulate_trace_offload, trace_symbolic_dryrun


def test_stream_simulator_overlap_vs_pcie_stall_and_chrome_export(
    deepseek_v4_pro: ModelConfig, h200_cluster: HardwareConfig, tmp_path: Path
) -> None:
    dist_fp8 = DistributedConfig(
        framework="fsdp", tp_size=4, pp_size=1, cp_size=2, ep_size=32,
        activation_strategy="ddr_offload_fp8",
    )
    tr = trace_symbolic_dryrun(deepseek_v4_pro, h200_cluster, dist_fp8)
    sim_fast = simulate_trace_offload(tr, h200_cluster, dist_fp8)

    assert sim_fast.hbm_saved_gb > 0.0
    assert sim_fast.req_ddr_cap_per_node_gb > 0.0
    assert sim_fast.overlap_ratio_pct >= 90.0
    assert len(sim_fast.layer_summaries) == tr.effective_layers_on_rank

    # Constrain PCIe bandwidth -> backpressure/prefetch stalls must appear!
    hw_slow = copy.deepcopy(h200_cluster)
    hw_slow.pcie_bw_gb_s_unidir = 4.0
    sim_slow = simulate_trace_offload(tr, hw_slow, dist_fp8)
    assert sim_slow.total_exposed_dma_stall_ms > sim_fast.total_exposed_dma_stall_ms
    assert sim_slow.slowdown_pct > 20.0
    assert sim_slow.overlap_ratio_pct < sim_fast.overlap_ratio_pct

    # Verify Perfetto / Chrome Trace JSON export structure
    chrome_path = tmp_path / "perfetto_trace.json"
    sim_fast.export_chrome_trace(chrome_path)
    ct = json.loads(chrome_path.read_text(encoding="utf-8"))
    assert "traceEvents" in ct
    assert len(ct["traceEvents"]) > 100
    track_names = {e["args"]["name"] for e in ct["traceEvents"] if e.get("ph") == "M"}
    assert "Compute Stream (GPU)" in track_names
    assert "DMA D2H Offload (HBM->DDR)" in track_names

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


def test_activation_store_float8_blockwise128_dedup_and_pow2_pool(
    deepseek_v4_pro: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    from llm_act_offload_quant.tracing import (
        ExecutionTrace,
        LayerTrace,
        SavedActivationRecord,
        next_power_of_two,
    )

    assert next_power_of_two(3 * 1024 * 1024) == 4 * 1024 * 1024

    # Construct a 2-layer trace with duplicate storage_id view, <1MiB tensor, CHECKPOINT_INPUT, and FP32 tensor
    ly0 = LayerTrace(
        layer_idx=0, physical_layer_idx=0, layer_type="csa_moe",
        saved_activations=[
            SavedActivationRecord(
                1, 0, "block_in", "hc_attn_pre", (1, 1024, 4, 2048), "bf16", 2, 16 * 1024 * 1024,
                offloadable=True, storage_id=101, remat_kind="CHECKPOINT_INPUT", quantizable=False,
            ),
            SavedActivationRecord(
                2, 0, "q_view_1", "wq_b", (1, 1024, 4096), "bf16", 2, 8 * 1024 * 1024,
                offloadable=True, storage_id=202, remat_kind="BACKWARD", quantizable=True,
            ),
            SavedActivationRecord(
                3, 0, "q_view_2_dup", "wq_b", (1, 1024, 4096), "bf16", 2, 8 * 1024 * 1024,
                offloadable=True, storage_id=202, remat_kind="BACKWARD", quantizable=True,
            ),
            SavedActivationRecord(
                4, 0, "comp_fp32", "compressor", (1, 1024, 2048), "fp32", 4, 8 * 1024 * 1024,
                offloadable=True, storage_id=303, remat_kind="SAVE_OUTPUT", quantizable=False,
            ),
            SavedActivationRecord(
                5, 0, "tiny_meta", "router", (1024, 64), "fp32", 4, 256 * 1024,
                offloadable=True, storage_id=404, remat_kind="BACKWARD", quantizable=False,
            ),
        ],
    )
    ly1 = copy.deepcopy(ly0)
    ly1.layer_idx = 1
    tr = ExecutionTrace(
        model_name="SyntheticDSV4", framework="torchtitan", trace_backend="symbolic_dryrun",
        world_size=h200_cluster.total_gpus, dp_shard=8, dp_replicate=1, tp_size=4, pp_size=1,
        cp_size=1, ep_size=8, seq_len=1024, micro_batch_size=1, global_batch_size=32,
        physical_layers_on_rank=2, effective_layers_on_rank=2, in_flight_microbatches_peak=1.0,
        grad_accum_steps=1, param_bytes_on_rank=10**9, grad_bytes_on_rank=10**9, optimizer_bytes_on_rank=6 * 10**9,
        layers=[ly0, ly1],
    )
    dist_tt = DistributedConfig(
        framework="fsdp", tp_size=4, pp_size=1, cp_size=1, ep_size=8,
        activation_strategy="ddr_offload_fp8",
        remat_policy="none",
        offload_min_bytes=1 << 20,
        keep_last_block_on_gpu=True,
        quantize_block_input=False,
        fp8_blockwise_scale_overhead=True,
        pinned_pool_pow2_rounding=True,
        torchtitan_activation_store_mode=True,
    )
    sim = simulate_trace_offload(tr, h200_cluster, dist_tt)
    # Layer 1 is last block -> kept on GPU (0 offload)
    assert sim.layer_summaries[1].kept_on_gpu_override is True
    assert sim.layer_summaries[1].offload_act_mb == 0.0
    # Layer 0 offloads: 16 MiB (block_in BF16) + 8 MiB * (1.03125/2) (q_view deduped!) + 8 MiB (comp_fp32 unquantized)
    # tiny_meta (256 KiB < 1 MiB) stays on GPU!
    expected_bytes = (16 * 1024 * 1024) + round((4 * 1024 * 1024) * 1.03125) + (8 * 1024 * 1024)
    assert abs(sim.layer_summaries[0].offload_act_mb - expected_bytes / 1e6) < 0.05
    # Power-of-two pinned pool rounds 4.125 MiB up to 8 MiB -> overhead > 1.0
    assert sim.pinned_pool_overhead_ratio > 1.05

    # PP > 1 triggers duplex host-link contention (lower avail D2H/H2D than PP == 1)
    tr_pp = copy.deepcopy(tr)
    tr_pp.pp_size = 2
    sim_pp = simulate_trace_offload(tr_pp, h200_cluster, dist_tt)
    assert sim_pp.avail_d2h_bw_per_gpu_gb_s < sim.avail_d2h_bw_per_gpu_gb_s


def test_workload_access_profile_granularity_filtering_and_pp_turnaround(
    h200_cluster: HardwareConfig,
) -> None:
    from llm_act_offload_quant.catalog import clone_preset_model

    deepseek_v4_flash = clone_preset_model("deepseek_v4_flash", seq_len=32768)
    # 1. TorchTitan ActivationStore (PP=1, <1MiB filtering ON, Float8Blockwise128 + pow2 pool)
    dist_tt = DistributedConfig(
        framework="fsdp",
        tp_size=2,
        pp_size=1,
        cp_size=1,
        ep_size=8,
        activation_strategy="ddr_offload_fp8",
        remat_policy="default_w13_recomp",
        offload_min_bytes=1 << 20,
        keep_last_block_on_gpu=True,
        quantize_block_input=False,
        fp8_blockwise_scale_overhead=True,
        pinned_pool_pow2_rounding=True,
        torchtitan_activation_store_mode=True,
    )
    tr_fsdp = trace_symbolic_dryrun(deepseek_v4_flash, h200_cluster, dist_tt)
    sim_fsdp = simulate_trace_offload(tr_fsdp, h200_cluster, dist_tt)
    ap = sim_fsdp.access_profile
    assert ap is not None

    # Quantiles & layer group ordering
    assert ap.offloaded_tensor_count > 100
    assert 0.0 < ap.tensor_size_min_mb <= ap.tensor_size_p50_mb <= ap.tensor_size_p90_mb <= ap.tensor_size_max_mb
    assert 0.0 < ap.layer_group_min_mb <= ap.layer_group_mean_mb <= ap.layer_group_max_mb
    assert ap.layer_heterogeneity_ratio >= 1.05
    assert abs(sum(ap.size_bucket_bytes_pct.values()) - 100.0) < 0.2

    # <1 MiB filtering separated cleanly from non-offloadable HBM metadata
    assert ap.filtered_small_tensor_count > 0
    assert ap.filtered_small_tensor_mb > 0.0
    assert ap.hbm_pinned_meta_count > 0
    assert ap.tensor_size_min_mb >= 1.0  # all <1 MiB filtered out!

    # DeepSeek-V4 Flash heterogeneous SWA / CSA / HCA layers tracked in breakdown
    assert {"swa_moe", "csa_moe", "hca_moe"}.issubset(ap.layer_type_breakdown.keys())
    assert ap.layer_type_breakdown["swa_moe"]["peak_d2h_gb_s"] > ap.layer_type_breakdown["csa_moe"]["peak_d2h_gb_s"]
    assert 90.0 <= ap.pcie_dma_efficiency_pct <= 96.0

    # 2. Naive legacy mode (min_bytes=0) offloads tiny <1 MiB tensors -> lower min size & higher DMA OPS
    dist_naive = copy.deepcopy(dist_tt)
    dist_naive.torchtitan_activation_store_mode = False
    dist_naive.remat_policy = "legacy"
    dist_naive.keep_last_block_on_gpu = False
    sim_naive = simulate_trace_offload(tr_fsdp, h200_cluster, dist_naive)
    ap_naive = sim_naive.access_profile
    assert ap_naive is not None
    assert ap_naive.filtered_small_tensor_count == 0
    assert ap_naive.tensor_size_min_mb < 1.0
    assert ap_naive.tensor_dma_ops_per_sec_per_node > ap.tensor_dma_ops_per_sec_per_node

    # 3. Megatron PP > 1 (1F1B interleaved) has much higher R/W turnaround Hz and lower DRAM Row-Hit than PP == 1
    dist_pp = DistributedConfig(
        framework="megatron",
        tp_size=2,
        pp_size=2,
        cp_size=2,
        ep_size=8,
        activation_strategy="ddr_offload_fp8",
    )
    tr_pp = trace_symbolic_dryrun(deepseek_v4_flash, h200_cluster, dist_pp)
    sim_pp = simulate_trace_offload(tr_pp, h200_cluster, dist_pp)
    ap_pp = sim_pp.access_profile
    assert ap_pp is not None
    assert ap_pp.rw_turnaround_hz_per_gpu > ap.rw_turnaround_hz_per_gpu * 5.0
    assert ap_pp.estimated_dram_row_hit_pct < ap.estimated_dram_row_hit_pct


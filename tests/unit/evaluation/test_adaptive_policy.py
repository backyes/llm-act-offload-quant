"""Unit tests for `evaluation.adaptive_policy` (per-layer bandwidth & adaptive offload/recompute)."""

from __future__ import annotations

import copy

from llm_act_offload_quant.catalog import (
    build_recommended_distributed_config,
    clone_preset_hw,
    clone_preset_model,
)
from llm_act_offload_quant.core import DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.evaluation import (
    analyze_bandwidth_matrix,
    optimize_adaptive_offload_recompute,
    profile_layer_bandwidth_and_density,
)


def test_profile_layer_bandwidth_and_density_heterogeneous_layers(
    h200_cluster: HardwareConfig,
) -> None:
    # DeepSeek-V4 Flash has 3 heterogeneous attention layer types: SWA, HCA, CSA
    flash = clone_preset_model("deepseek_v4_flash", seq_len=32768)
    dist_f = build_recommended_distributed_config("deepseek_v4_flash", "fsdp", h200_cluster.total_gpus)
    dist_f.activation_strategy = "ddr_offload_fp8"
    _, _, profiles, type_summary = profile_layer_bandwidth_and_density(flash, h200_cluster, dist_f)

    assert len(profiles) == flash.num_layers
    assert {"swa_moe", "hca_moe", "csa_moe"}.issubset(type_summary.keys())
    # CSA has highest compute density & offload value; SWA has lowest density & highest D2H burst BW
    assert type_summary["csa_moe"]["mean_compute_density_gflops_per_mb"] > type_summary["swa_moe"]["mean_compute_density_gflops_per_mb"]
    assert type_summary["csa_moe"]["mean_offload_value_ms_per_gb"] > type_summary["swa_moe"]["mean_offload_value_ms_per_gb"]
    assert type_summary["swa_moe"]["mean_req_d2h_gb_s"] > type_summary["csa_moe"]["mean_req_d2h_gb_s"]

    # Kimi-K3: MLA (`moe`) layers have higher compute density & lower req D2H BW than KDA (`kda_moe`)
    kimi = clone_preset_model("kimi_k3", seq_len=32768)
    dist_k = build_recommended_distributed_config("kimi_k3", "fsdp", h200_cluster.total_gpus)
    dist_k.activation_strategy = "ddr_offload_bf16"
    _, _, _, k_summary = profile_layer_bandwidth_and_density(kimi, h200_cluster, dist_k)
    assert {"kda_moe", "moe"}.issubset(k_summary.keys())
    assert k_summary["moe"]["mean_compute_density_gflops_per_mb"] > k_summary["kda_moe"]["mean_compute_density_gflops_per_mb"]
    assert k_summary["kda_moe"]["mean_req_d2h_gb_s"] > k_summary["moe"]["mean_req_d2h_gb_s"]


def test_adaptive_optimizer_beats_both_pure_offload_and_pure_recompute(
    deepseek_v4_pro: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    # Bandwidth-stressed regime: DeepSeek-V4 Pro BF16 on Megatron PP=4 (AvailD2H=45.9 GB/s vs ReqD2H~76 GB/s)
    dist = build_recommended_distributed_config("deepseek_v4_pro", "megatron", h200_cluster.total_gpus)
    dist.activation_strategy = "ddr_offload_bf16"

    rep = optimize_adaptive_offload_recompute(
        deepseek_v4_pro, h200_cluster, dist, allow_keep_hbm=False
    )
    p_off = rep.policies["all_offload"]
    p_rec = rep.policies["all_recomp"]
    p_adp = rep.policies["adaptive_optimal"]

    # Adaptive mix must strictly beat BOTH 100% Offload and 100% Recompute
    assert p_adp.mfu_pct > p_off.mfu_pct
    assert p_adp.mfu_pct > p_rec.mfu_pct
    assert p_adp.speedup_vs_all_offload_pct > 15.0
    assert p_adp.speedup_vs_all_recomp_pct > 5.0
    assert p_adp.total_exposed_dma_stall_ms < p_off.total_exposed_dma_stall_ms * 0.1
    assert 20.0 < p_adp.offload_pct < 80.0
    assert 20.0 < p_adp.recomp_pct < 80.0

    # Higher compute-density CSA layers must be offloaded ahead of lower-density HCA layers
    csa_off = p_adp.action_by_layer_type["csa_moe"].get("offload_ddr", 0)
    hca_rec = p_adp.action_by_layer_type["hca_moe"].get("recomp_full", 0)
    assert csa_off == int(rep.layer_type_summary["csa_moe"]["layer_count"])
    assert hca_rec > 0

    # Ratio curve spans 0% -> 100% offload cleanly
    assert rep.ratio_curve[0].actual_offload_pct == 0.0
    assert rep.ratio_curve[-1].actual_offload_pct == 100.0


def test_adaptive_optimizer_responds_to_chip_bandwidth_and_hbm_ddr_budgets(
    h200_cluster: HardwareConfig,
) -> None:
    flash = clone_preset_model("deepseek_v4_flash", seq_len=32768)
    gb200 = clone_preset_hw("gb200_nvl_c2c_lpddr5x", num_nodes=32)

    dist_fsdp = DistributedConfig(
        framework="fsdp", tp_size=2, pp_size=1, cp_size=1, ep_size=8,
        activation_strategy="ddr_offload_fp8",
    )

    # On H200 PCIe5 (54 GB/s): pure adaptive picks mixed offload/recompute; keep_hbm boosts further within HBM cap
    rep_h200_pure = optimize_adaptive_offload_recompute(flash, h200_cluster, dist_fsdp, allow_keep_hbm=False)
    rep_h200_hbm = optimize_adaptive_offload_recompute(flash, h200_cluster, dist_fsdp, allow_keep_hbm=True)
    assert rep_h200_pure.policies["adaptive_optimal"].recomp_pct > 30.0
    assert rep_h200_pure.policies["adaptive_optimal"].offload_pct > 25.0
    assert rep_h200_hbm.policies["adaptive_optimal"].hbm_peak_gb <= rep_h200_hbm.hbm_budget_gb + 1e-6
    assert rep_h200_hbm.policies["adaptive_optimal"].mfu_pct >= rep_h200_pure.policies["adaptive_optimal"].mfu_pct

    # On GB200 NVLink-C2C + Grace LPDDR5X (213 GB/s/GPU eff write): 100% offload wins by ~20% vs All-Recomp!
    rep_gb200 = optimize_adaptive_offload_recompute(flash, gb200, dist_fsdp, allow_keep_hbm=False)
    gb_adp = rep_gb200.policies["adaptive_optimal"]
    assert gb_adp.offload_pct == 100.0
    assert gb_adp.recomp_pct == 0.0
    assert gb_adp.overlap_ratio_pct >= 90.0
    assert gb_adp.speedup_vs_all_recomp_pct > 15.0
    assert gb_adp.total_exposed_dma_stall_ms < rep_h200_pure.policies["all_offload"].total_exposed_dma_stall_ms * 0.1

    # Strict DDR capacity cap enforcement
    hw_tight_ddr = copy.deepcopy(h200_cluster)
    hw_tight_ddr.ddr_capacity_per_node_gb = 512.0
    rep_cap = optimize_adaptive_offload_recompute(
        flash, hw_tight_ddr, dist_fsdp, respect_ddr_capacity=True, allow_keep_hbm=False
    )
    assert rep_cap.policies["adaptive_optimal"].ddr_feasible is True
    assert rep_cap.policies["adaptive_optimal"].req_ddr_cap_per_node_gb <= 512.0


def test_analyze_bandwidth_matrix_spans_chips_and_parallelisms() -> None:
    rows = analyze_bandwidth_matrix(
        model_keys=("deepseek_v4_pro", "deepseek_v4_flash"),
        hw_keys=("h200_pcie5_ddr5_6400", "gb200_nvl_c2c_lpddr5x"),
        frameworks=("fsdp", "megatron"),
        seq_len=32768,
        num_nodes=32,
        offload_strategy="ddr_offload_fp8",
        allow_keep_hbm=False,
    )
    assert len(rows) == 8
    for r in rows:
        assert r.avail_d2h_gb_s > 0.0
        assert r.all_off_peak_d2h_gb_s > 0.0
        assert r.adaptive_mfu_pct >= r.all_off_mfu_pct - 1e-4
        assert r.adaptive_mfu_pct >= r.all_recomp_mfu_pct - 1e-4

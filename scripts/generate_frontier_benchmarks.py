#!/usr/bin/env python3
"""Reproducible benchmark generator for Kimi-K3, DeepSeek-V4*, and GLM-5.3/5.4.

Executes full Recomputation vs. DDR Activation Offloading TCO/ROI & DDR media sizing
benchmarks across Megatron-LM, FSDP (TorchTitan), and DeepSpeed on H200+PCIe5+DDR5-6400
and B200+PCIe6+MRDIMM-8800 clusters.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_act_offload_quant.catalog import (
    build_recommended_distributed_config,
    clone_preset_hw,
    clone_preset_model,
    get_default_cost_config,
)
from llm_act_offload_quant.cli.formatting import format_table
from llm_act_offload_quant.core.constants import FRONTIER_MODEL_KEYS
from llm_act_offload_quant.evaluation import (
    analyze_bandwidth_matrix,
    compare_recomp_vs_offload,
    evaluate_ddr_requirements,
    evaluate_media_matrix,
    optimize_adaptive_offload_recompute,
)
from llm_act_offload_quant.tracing import simulate_trace_offload, trace_symbolic_dryrun
from llm_act_offload_quant.validation import calibrate_across_scales_and_workloads


def run_all_benchmarks() -> None:
    hw_h200 = clone_preset_hw("h200_pcie5_ddr5_6400", num_nodes=32)  # 256 GPUs
    cost_h200 = get_default_cost_config("h200_pcie5_ddr5_6400")
    cost_h200.training_tokens_t = 15.0

    print("==========================================================================")
    print("1. FRONTIER MODELS: RECOMPUTATION vs DDR OFFLOAD (MEGATRON-LM, 256xH200, seq=32K, 15T tok)")
    print("==========================================================================")
    rows = []
    for mkey in FRONTIER_MODEL_KEYS:
        model = clone_preset_model(mkey, seq_len=32768)
        dist = build_recommended_distributed_config(mkey, "megatron", hw_h200.total_gpus)
        comp = compare_recomp_vs_offload(model, hw_h200, dist, cost_h200)
        no = comp.strategies["no_opt"]
        fac = comp.strategies["full_ac"]
        sac = comp.strategies["selective_ac"]
        bf16 = comp.strategies["ddr_offload_bf16"]
        fp8 = comp.strategies["ddr_offload_fp8"]
        hyb = comp.strategies["hybrid_sac_offload"]
        best = comp.strategies[comp.best_tco_strategy]
        save_vs_fac = (fac.total_training_tco_usd - best.total_training_tco_usd) / 1e6
        save_pct = (fac.total_training_tco_usd - best.total_training_tco_usd) / fac.total_training_tco_usd * 100.0
        rows.append([
            mkey,
            f"{no.report.arch.total_params_b:.0f}B/{no.report.arch.active_params_b:.0f}B",
            f"{no.hbm_peak_gb:.0f}G",
            f"{fac.mfu_pct:.1f}%/${fac.total_training_tco_usd/1e6:.2f}M",
            f"{sac.mfu_pct:.1f}%/{'OK' if sac.feasible else 'OOM'}",
            f"{bf16.mfu_pct:.1f}%/{bf16.report.primary_bottleneck[:11]}",
            f"{fp8.mfu_pct:.1f}%/${fp8.total_training_tco_usd/1e6:.2f}M",
            f"{hyb.mfu_pct:.1f}%",
            f"{best.strategy}",
            f"-${save_vs_fac:.2f}M ({save_pct:.1f}%)",
        ])
    print(format_table(
        ["Model", "Tot/Act", "NoOptHBM", "FullAC(MFU/TCO)", "SelAC", "BF16Off(MFU/BN)", "FP8Off(MFU/TCO)", "Hybrid", "BestTCO", "SaveVsFullAC"],
        rows,
    ))

    print("\n==========================================================================")
    print("2. INCREMENTAL COST BREAKDOWN FOR DDR OFFLOAD (FP8 & BF16, MEGATRON-LM, 256xH200, 15T tok)")
    print("==========================================================================")
    c_rows = []
    for mkey in FRONTIER_MODEL_KEYS:
        model = clone_preset_model(mkey, seq_len=32768)
        dist = build_recommended_distributed_config(mkey, "megatron", hw_h200.total_gpus)
        comp = compare_recomp_vs_offload(model, hw_h200, dist, cost_h200)
        fac = comp.strategies["full_ac"]
        for strat in ("ddr_offload_bf16", "ddr_offload_fp8"):
            r = comp.strategies[strat]
            gpu_save_m = (fac.gpu_compute_cost_usd - r.gpu_compute_cost_usd) / 1e6
            roi = (fac.gpu_compute_cost_usd - r.gpu_compute_cost_usd) / max(r.total_incremental_offload_cost_usd, 1.0)
            c_rows.append([
                f"{mkey}:{strat.replace('ddr_offload_', '')}",
                f"{r.report.req_ddr_cap_per_node_gb:.0f}->{r.report.recommended_node_ddr_gb}G",
                f"+{r.incremental_ddr_per_node_gb:.0f}G",
                f"{r.report.req_d2h_bw_per_gpu_gb_s:.1f}GB/s",
                f"{r.report.overlap_efficiency_achieved_pct:.1f}%",
                f"${r.ddr_capex_amortized_usd/1e3:.1f}K",
                f"${r.ddr_power_opex_usd/1e3:.1f}K",
                f"${r.ras_downtime_cost_usd/1e3:.1f}K",
                f"${r.stall_hidden_cost_usd/1e3:.1f}K",
                f"+${gpu_save_m:.2f}M",
                f"{roi:.1f}x",
            ])
    print(format_table(
        ["Model:Mode", "NodeDDR", "IncrDDR", "ReqD2H/GPU", "Overlap", "DDR_CAPEX", "Pwr_OPEX", "RAS_Risk", "StallCost", "GPU_Save", "ROI"],
        c_rows,
    ))

    print("\n==========================================================================")
    print("3. FRAMEWORK COMPARISON: FSDP (TorchTitan) vs MEGATRON-LM vs DEEPSPEED (FP8 Offload, seq=32K)")
    print("==========================================================================")
    fw_rows = []
    for mkey in ("kimi_k3", "deepseek_v4_pro", "deepseek_v4_flash", "glm_53", "glm_54"):
        model = clone_preset_model(mkey, seq_len=32768)
        for fw in ("fsdp", "megatron", "deepspeed"):
            dist = build_recommended_distributed_config(mkey, fw, hw_h200.total_gpus)
            dist.activation_strategy = "ddr_offload_fp8"
            rep = evaluate_ddr_requirements(model, hw_h200, dist)
            fw_rows.append([
                mkey,
                fw.upper(),
                f"TP{rep.arch.tp_size}/PP{rep.arch.pp_size}/CP{rep.arch.cp_size}/EP{rep.arch.ep_size}",
                f"{rep.arch.in_flight_microbatches_peak:.0f}",
                f"{rep.arch.hbm_total_current_gb:.1f}G",
                f"{rep.req_ddr_cap_per_node_gb:.0f}G",
                f"{rep.req_d2h_bw_per_gpu_gb_s:.1f}",
                f"{rep.req_node_ddr_write_bw_gb_s:.0f}",
                f"{rep.node_tbw_per_day:.0f}TB",
                rep.primary_bottleneck,
                f"{rep.mfu_pct:.2f}%",
            ])
    print(format_table(
        ["Model", "Framework", "Topology", "InFlt", "HBM", "NodeDDR", "D2H/GPU", "NodeWr", "TBW/day", "Bottleneck", "MFU"],
        fw_rows,
    ))

    print("\n==========================================================================")
    print("4. DDR MEDIA TIER MATRIX FOR GLM-5.4 (Loop-106L) & DeepSeek-V4-Pro (BF16 Offload, Megatron)")
    print("==========================================================================")
    for mkey in ("deepseek_v4_pro", "glm_54"):
        model = clone_preset_model(mkey, seq_len=32768)
        dist = build_recommended_distributed_config(mkey, "megatron", hw_h200.total_gpus)
        dist.activation_strategy = "ddr_offload_bf16"
        tiers = evaluate_media_matrix(model, hw_h200, dist)
        print(f"\n--- {model.name} ---")
        t_rows = [
            [
                t.tier_name,
                f"{t.node_ddr_gb:.0f}G",
                f"{t.node_eff_write_bw_gb_s:.0f} GB/s",
                t.bottleneck,
                f"{t.overlap_pct:.1f}%",
                f"+{t.slowdown_pct:.1f}%",
                f"{t.mfu_pct:.2f}%",
            ]
            for t in tiers
        ]
        print(format_table(["Media Tier", "Cap", "EffWrBW", "Bottleneck", "Overlap", "Slowdown", "MFU"], t_rows))

    print("\n==========================================================================")
    print("5. NEXT-GEN B200 (2250 TFLOPS, PCIe6, MRDIMM-8800) vs H200 COMPUTE-WINDOW EFFECT")
    print("==========================================================================")
    hw_b200 = clone_preset_hw("b200_pcie6_mrdimm8800", num_nodes=32)
    cost_b200 = get_default_cost_config("b200_pcie6_mrdimm8800")
    b_rows = []
    for mkey in ("kimi_k3", "deepseek_v4_pro", "deepseek_v4_flash", "glm_54"):
        model = clone_preset_model(mkey, seq_len=32768)
        dist = build_recommended_distributed_config(mkey, "megatron", hw_b200.total_gpus)
        comp = compare_recomp_vs_offload(model, hw_b200, dist, cost_b200)
        fac = comp.strategies["full_ac"]
        bf16 = comp.strategies["ddr_offload_bf16"]
        fp8 = comp.strategies["ddr_offload_fp8"]
        best = comp.strategies[comp.best_tco_strategy]
        save_m = (fac.total_training_tco_usd - best.total_training_tco_usd) / 1e6
        b_rows.append([
            mkey,
            f"{bf16.report.req_d2h_bw_per_gpu_gb_s:.1f} GB/s",
            f"{fp8.report.req_d2h_bw_per_gpu_gb_s:.1f} GB/s",
            f"{fac.mfu_pct:.1f}%",
            f"{bf16.mfu_pct:.1f}% ({bf16.report.primary_bottleneck[:10]})",
            f"{fp8.mfu_pct:.1f}% ({fp8.report.primary_bottleneck[:10]})",
            comp.best_tco_strategy,
            f"-${save_m:.2f}M",
        ])
    print(format_table(
        ["Model(B200)", "BF16 D2H/GPU", "FP8 D2H/GPU", "FullAC MFU", "BF16Off MFU", "FP8Off MFU", "Best TCO", "Save vs FullAC"],
        b_rows,
    ))

    print("\n==========================================================================")
    print("6. MEMORY ACCESS GRANULARITY & DDR WORKLOAD DYNAMICS (TRACE-DRIVEN, 256xH200, seq=32K)")
    print("==========================================================================")
    g_rows = []
    for mkey in FRONTIER_MODEL_KEYS:
        model = clone_preset_model(mkey, seq_len=32768)
        for fw, strat, tt_store in (
            ("megatron", "ddr_offload_fp8", False),
            ("fsdp", "ddr_offload_fp8", True),
        ):
            dist = build_recommended_distributed_config(mkey, fw, hw_h200.total_gpus)
            dist.activation_strategy = strat
            if tt_store:
                dist.torchtitan_activation_store_mode = True
                dist.remat_policy = "default_w13_recomp" if "deepseek_v4" in mkey else "none"
                dist.keep_last_block_on_gpu = True
                dist.quantize_block_input = False
                dist.fp8_blockwise_scale_overhead = True
                dist.pinned_pool_pow2_rounding = True
            tr = trace_symbolic_dryrun(model, hw_h200, dist, calibrate_timing=True)
            sim = simulate_trace_offload(tr, hw_h200, dist)
            ap = sim.access_profile
            assert ap is not None
            g_rows.append([
                f"{mkey}:{'TT-FSDP' if tt_store else 'Meg-PP'}",
                f"{ap.layer_group_min_mb:.0f}/{ap.layer_group_mean_mb:.0f}/{ap.layer_group_max_mb:.0f}M",
                f"{ap.layer_heterogeneity_ratio:.2f}x",
                f"{ap.tensor_size_min_mb:.1f}/{ap.tensor_size_p50_mb:.1f}/{ap.tensor_size_p90_mb:.1f}/{ap.tensor_size_max_mb:.1f}M",
                f"{ap.filtered_small_tensor_count}({ap.filtered_small_tensor_mb:.0f}M)",
                f"{sim.pinned_pool_overhead_ratio:.2f}x",
                f"{ap.tensor_dma_ops_per_sec_per_gpu:.0f}/{ap.tensor_dma_ops_per_sec_per_node:.0f}",
                f"{ap.burst_to_avg_write_ratio:.2f}x",
                f"{ap.rw_turnaround_hz_per_gpu:.1f}Hz",
                f"{ap.pcie_dma_efficiency_pct:.1f}%",
                f"{ap.estimated_dram_row_hit_pct:.1f}%",
            ])
    print(format_table(
        [
            "Model:Mode", "LayerGrp(Min/Avg/Max)", "Het", "Tensor(Min/P50/P90/Max)",
            "Filt<1M", "Pow2Pool", "DMA_OPS(GPU/Node)", "Burst/Avg", "RW_Hz", "PCIeEff", "RowHit",
        ],
        g_rows,
    ))

    print("\n--- 6B. DeepSeek-V4 Pro & Flash Heterogeneous Layer Breakdown & Slab Buckets (TorchTitan ActivationStore FP8) ---")
    for mkey in ("deepseek_v4_pro", "deepseek_v4_flash"):
        model = clone_preset_model(mkey, seq_len=32768)
        dist = build_recommended_distributed_config(mkey, "fsdp", hw_h200.total_gpus)
        dist.cp_size = 1
        dist.activation_strategy = "ddr_offload_fp8"
        dist.torchtitan_activation_store_mode = True
        dist.remat_policy = "default_w13_recomp"
        dist.keep_last_block_on_gpu = True
        dist.quantize_block_input = False
        dist.fp8_blockwise_scale_overhead = True
        dist.pinned_pool_pow2_rounding = True
        tr = trace_symbolic_dryrun(model, hw_h200, dist, calibrate_timing=True)
        sim = simulate_trace_offload(tr, hw_h200, dist)
        ap = sim.access_profile
        assert ap is not None
        print(
            f"\n[{mkey}] HBM: {sim.hbm_peak_no_offload_gb:.1f} -> {sim.hbm_peak_with_offload_gb:.1f} GB | "
            f"NodeDDR: {sim.req_ddr_cap_per_node_gb:.0f} -> {sim.recommended_node_ddr_gb} GB "
            f"(Pow2={sim.pinned_pool_overhead_ratio:.2f}x) | PeakD2H={sim.peak_d2h_bw_per_gpu_gb_s:.1f} GB/s | "
            f"AvgWr={sim.avg_write_gb_s_per_gpu:.1f} GB/s | Slowdown=+{sim.slowdown_pct:.2f}%"
        )
        lt_rows = [
            [
                ltype,
                f"{int(st['layer_count'])}",
                f"{int(st['offloaded_layers'])}",
                f"{st['mean_saved_mb']:.1f} MB",
                f"{st['mean_offload_mb']:.1f} MB",
                f"{st['peak_d2h_gb_s']:.1f} GB/s",
            ]
            for ltype, st in ap.layer_type_breakdown.items()
        ]
        print(format_table(["LayerType", "Layers", "Offloaded", "MeanSaved", "MeanOffload", "PeakD2H/GPU"], lt_rows))
        bk_rows = [
            [bk, str(ap.size_bucket_counts[bk]), f"{ap.size_bucket_bytes_pct[bk]:.2f}%"]
            for bk in ap.size_bucket_counts
        ]
        print(format_table(["SlabBucket", "TensorCount", "BytesShare"], bk_rows))

    print("\n==========================================================================")
    print("7. DUAL ROOFLINE & MULTI-SCALE CALIBRATION (DeepSeek-V4 Pro/Flash: 8..1024 GPUs x seq 4K/32K x MoE skew)")
    print("==========================================================================")
    cal_rows = []
    for mkey in ("deepseek_v4_pro", "deepseek_v4_flash"):
        model = clone_preset_model(mkey, seq_len=32768)
        prof = calibrate_across_scales_and_workloads(
            model,
            hw_h200,
            node_counts=(1, 8, 32, 128),
            seq_lens=(4096, 32768),
            skew_factors=(1.0, 1.25),
            compute_dtypes=("bf16", "fp8"),
            activation_strategy="ddr_offload_fp8",
        )
        cal_rows.append([
            mkey,
            str(prof.num_samples),
            f"{prof.compute_time_scale:.3f}x",
            f"{prof.comm_exposure_scale:.3f}x",
            f"{prof.activation_bytes_scale:.3f}x",
            f"{prof.d2h_bandwidth_scale:.3f}x",
            f"{prof.pinned_ddr_scale:.3f}x",
            f"{prof.pre_calibration_mape_pct:.2f}% -> {prof.post_calibration_mape_pct:.2f}%",
        ])
    print(format_table(
        ["Model", "Samples", "CompScale", "CommScale", "ActBytes", "D2H_Scale", "PoolScale", "MAPE(Pre->Post)"],
        cal_rows,
    ))

    print("\n==========================================================================")
    print("8. MULTI-CHIP x PARALLELISM x PER-LAYER BANDWIDTH & ADAPTIVE OFFLOAD/RECOMPUTE OPTIMIZATION")
    print("==========================================================================")
    print("\n--- 8A. Cross-Chip x Cross-Parallelism Matrix (BF16 Offload & FP8 Offload, Pure Offload/Recompute Split) ---")
    for strat_label, strat_key, mkeys in (
        ("BF16 Offload (Bandwidth-Stressed Regime)", "ddr_offload_bf16", ("deepseek_v4_pro", "kimi_k3", "glm_54")),
        ("FP8 Offload (High-Act-Ratio Regime)", "ddr_offload_fp8", ("deepseek_v4_pro", "deepseek_v4_flash")),
    ):
        print(f"\n[{strat_label}]")
        m_rows = analyze_bandwidth_matrix(
            model_keys=mkeys,
            hw_keys=("h100_pcie5_ddr5_5600", "h200_pcie5_ddr5_6400", "b200_pcie6_mrdimm8800", "gb200_nvl_c2c_lpddr5x"),
            frameworks=("fsdp", "megatron"),
            seq_len=32768,
            num_nodes=32,
            offload_strategy=strat_key,
            allow_keep_hbm=False,
        )
        tbl = [
            [
                r.model_key,
                r.hw_key.split("_")[0].upper(),
                f"{r.framework}({r.topology})",
                f"{r.avail_d2h_gb_s:.0f}",
                f"{r.all_off_peak_d2h_gb_s:.0f}",
                f"{r.all_off_mfu_pct:.2f}%",
                f"{r.all_recomp_mfu_pct:.2f}%",
                f"{r.density_thresh_offload_pct:.0f}%/{r.density_thresh_mfu_pct:.2f}%",
                f"{r.adaptive_offload_pct:.0f}%{'w13' if r.adaptive_w13_hybrid_pct > 0 else ''}/{r.adaptive_recomp_pct:.0f}%",
                f"{r.adaptive_mfu_pct:.2f}%",
                f"{r.adaptive_vs_all_off_pct:+.1f}%/{r.adaptive_vs_all_recomp_pct:+.1f}%",
                f"{r.adaptive_node_ddr_gb:.0f}G",
            ]
            for r in m_rows
        ]
        print(format_table(
            [
                "Model", "Chip", "Parallelism", "Avail", "PeakD2H",
                "AllOff", "AllRec", "Thresh(O/MFU)", "Adapt(O/R)", "AdaptMFU", "Gain(vO/vR)", "AdaptDDR",
            ],
            tbl,
        ))

    print("\n--- 8B. HBM-Headroom-Aware Adaptive Optimization (Keep-HBM + Offload + Recompute on H200 & B200) ---")
    hb_rows = []
    for mkey, hw_key, fw, strat in (
        ("deepseek_v4_pro", "h200_pcie5_ddr5_6400", "megatron", "ddr_offload_bf16"),
        ("deepseek_v4_flash", "h200_pcie5_ddr5_6400", "fsdp", "ddr_offload_fp8"),
        ("deepseek_v4_flash", "b200_pcie6_mrdimm8800", "megatron", "ddr_offload_fp8"),
        ("kimi_k3", "b200_pcie6_mrdimm8800", "megatron", "ddr_offload_bf16"),
        ("glm_54", "h200_pcie5_ddr5_6400", "fsdp", "ddr_offload_bf16"),
    ):
        model = clone_preset_model(mkey, seq_len=32768)
        hw_i = clone_preset_hw(hw_key, num_nodes=32)
        dist_i = build_recommended_distributed_config(mkey, fw, hw_i.total_gpus)
        dist_i.activation_strategy = strat
        rep_i = optimize_adaptive_offload_recompute(model, hw_i, dist_i, allow_keep_hbm=True)
        p_off = rep_i.policies["all_offload"]
        p_rec = rep_i.policies["all_recomp"]
        p_adp = rep_i.policies["adaptive_optimal"]
        hb_rows.append([
            f"{mkey}:{hw_key.split('_')[0].upper()}:{fw.upper()}",
            strat.replace("ddr_offload_", "").upper(),
            f"{p_adp.keep_hbm_pct:.0f}%/{p_adp.offload_pct:.0f}%/{p_adp.recomp_pct:.0f}%",
            f"{p_off.mfu_pct:.2f}%",
            f"{p_rec.mfu_pct:.2f}%",
            f"{p_adp.mfu_pct:.2f}%",
            f"{p_adp.speedup_vs_all_offload_pct:+.1f}%/{p_adp.speedup_vs_all_recomp_pct:+.1f}%",
            f"{p_adp.hbm_peak_gb:.0f}/{hw_i.gpu_hbm_gb:.0f}G",
            f"{p_adp.req_ddr_cap_per_node_gb:.0f}G",
        ])
    print(format_table(
        ["Scenario", "OffDT", "Keep/Off/Rec", "AllOff", "AllRec", "AdaptMFU", "Gain(vO/vR)", "HBM", "NodeDDR"],
        hb_rows,
    ))


if __name__ == "__main__":
    run_all_benchmarks()



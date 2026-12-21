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
    compare_recomp_vs_offload,
    evaluate_ddr_requirements,
    evaluate_media_matrix,
)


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


if __name__ == "__main__":
    run_all_benchmarks()

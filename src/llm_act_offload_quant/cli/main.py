"""CLI subcommand router supporting presets, HuggingFace JSON, and TorchTitan TOML."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
from typing import Any

from ..adapters import (
    distributed_config_from_torchtitan_toml,
    distributed_config_to_torchtitan_python_recipe,
    model_config_from_hf_json,
)
from ..catalog import (
    build_recommended_distributed_config,
    clone_preset_hw,
    clone_preset_model,
    get_default_cost_config,
    get_hardware_presets,
    get_model_presets,
)
from ..core.constants import FRONTIER_MODEL_KEYS
from ..evaluation import (
    analyze_bandwidth_matrix,
    compare_recomp_vs_offload,
    evaluate_ddr_requirements,
    evaluate_media_matrix,
    evaluate_trace_ddr_and_tco,
    export_panorama_json,
    generate_panorama_dataset,
    optimize_adaptive_offload_recompute,
)
from ..tracing import (
    resolve_dsv4_flavor_and_preset,
    run_torchtitan_dsv4_trace,
    simulate_trace_offload,
    trace_symbolic_dryrun,
)
from ..validation import (
    calibrate_across_scales_and_workloads,
    compare_trace_vs_analytical,
)
from .formatting import format_ddr_report, format_strategy_comparison, format_table


def _resolve_model_hw_dist(args: argparse.Namespace):
    if getattr(args, "hf_config", None):
        model = model_config_from_hf_json(
            args.hf_config,
            seq_len=args.seq_len or 32768,
            micro_batch_size=args.mbs or 1,
            global_batch_size=args.gbs or 1024,
        )
        model_key = "custom_hf"
    else:
        model_key = args.model
        model = clone_preset_model(
            model_key,
            seq_len=args.seq_len,
            micro_batch_size=args.mbs,
            global_batch_size=args.gbs,
        )

    hw = clone_preset_hw(args.hw, num_nodes=args.num_nodes)

    if getattr(args, "torchtitan_config", None):
        dist = distributed_config_from_torchtitan_toml(
            args.torchtitan_config, total_gpus=hw.total_gpus
        )
    else:
        dist = build_recommended_distributed_config(model_key, args.framework, hw.total_gpus)

    if args.tp is not None:
        dist.tp_size = args.tp
    if args.pp is not None:
        dist.pp_size = args.pp
    if args.cp is not None:
        dist.cp_size = args.cp
        if dist.framework == "deepspeed":
            dist.ulysses_sp_size = args.cp
    if args.ep is not None:
        dist.ep_size = args.ep
    if getattr(args, "compute_dtype", None):
        dist.compute_dtype = args.compute_dtype
    if getattr(args, "act_dtype", None):
        dist.activation_dtype = args.act_dtype
    if getattr(args, "strategy", None) and not getattr(args, "torchtitan_config", None):
        dist.activation_strategy = args.strategy
    if getattr(args, "offload_ratio", None) is not None:
        dist.offload_ratio = args.offload_ratio
    if getattr(args, "pp_schedule", None):
        dist.pp_schedule = args.pp_schedule
    if getattr(args, "zero_offload_opt", False):
        dist.zero_offload_optimizer = True
    if getattr(args, "fsdp_cpu_offload", False):
        dist.fsdp_cpu_offload = True

    cost = get_default_cost_config(args.hw)
    if getattr(args, "tokens_t", None) is not None:
        cost.training_tokens_t = args.tokens_t
    return model, hw, dist, cost


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="act-offload-quant",
        description="Quantitative DDR media & TCO/ROI analyzer for LLM activation offloading vs. recomputation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default="deepseek_v4_pro", choices=list(get_model_presets()))
        p.add_argument("--hf-config", default=None, help="Path to HuggingFace config.json (overrides --model)")
        p.add_argument("--torchtitan-config", default=None, help="Path to TorchTitan TOML config (overrides topology)")
        p.add_argument("--hw", default="h200_pcie5_ddr5_6400", choices=list(get_hardware_presets()))
        p.add_argument("--num-nodes", type=int, default=32, help="Number of 8-GPU nodes (default: 32 = 256 GPUs)")
        p.add_argument("--framework", default="megatron", choices=["fsdp", "megatron", "deepspeed"])
        p.add_argument("--compute-dtype", default="bf16", choices=["bf16", "fp8", "fp4"])
        p.add_argument("--act-dtype", default=None, choices=["bf16", "fp8", "fp4"])
        p.add_argument("--seq-len", type=int, default=None)
        p.add_argument("--mbs", type=int, default=None)
        p.add_argument("--gbs", type=int, default=None)
        p.add_argument("--tp", type=int, default=None)
        p.add_argument("--pp", type=int, default=None)
        p.add_argument("--cp", type=int, default=None)
        p.add_argument("--ep", type=int, default=None)
        p.add_argument("--pp-schedule", default=None, choices=["1f1b", "interleaved_1f1b", "gpipe", "zerobubble_h2"])
        p.add_argument("--zero-offload-opt", action="store_true")
        p.add_argument("--fsdp-cpu-offload", action="store_true")
        p.add_argument("--tokens-t", type=float, default=15.0, help="Training budget in Trillion tokens")
        p.add_argument("--json", action="store_true", help="Emit JSON output")

    p_an = sub.add_parser("analyze", help="Analyze 7-dimension DDR requirements for one config")
    add_common(p_an)
    p_an.add_argument(
        "--strategy",
        default="ddr_offload_bf16",
        choices=["no_opt", "full_ac", "selective_ac", "ddr_offload_bf16", "ddr_offload_fp8", "ddr_offload_fp4", "hybrid_sac_offload"],
    )
    p_an.add_argument("--offload-ratio", type=float, default=1.0)

    p_cs = sub.add_parser("compare-strategies", help="Compare Recomputation vs. DDR Offload TCO & ROI")
    add_common(p_cs)

    p_cf = sub.add_parser("compare-frameworks", help="Compare FSDP vs. Megatron-LM vs. DeepSpeed")
    add_common(p_cf)
    p_cf.add_argument("--strategy", default="ddr_offload_bf16")

    p_bf = sub.add_parser("benchmark-frontier", help="Benchmark all 6 frontier models (Kimi-K3, DS-V4*, GLM-5.3/5.4)")
    p_bf.add_argument("--hw", default="h200_pcie5_ddr5_6400", choices=list(get_hardware_presets()))
    p_bf.add_argument("--num-nodes", type=int, default=32)
    p_bf.add_argument("--framework", default="megatron", choices=["fsdp", "megatron", "deepspeed"])
    p_bf.add_argument("--seq-len", type=int, default=32768)
    p_bf.add_argument("--tokens-t", type=float, default=15.0)
    p_bf.add_argument("--json", action="store_true")

    p_sw = sub.add_parser("sweep", help="Sensitivity sweep over seq_len, mbs, or offload_ratio")
    add_common(p_sw)
    p_sw.add_argument("--param", required=True, choices=["seq_len", "mbs", "offload_ratio"])
    p_sw.add_argument("--values", required=True, help="Comma-separated values, e.g. 8192,16384,32768,65536")
    p_sw.add_argument("--strategy", default="ddr_offload_bf16")

    p_mx = sub.add_parser("matrix", help="Evaluate 6 DDR/Interconnect media tiers")
    add_common(p_mx)
    p_mx.add_argument("--strategy", default="ddr_offload_bf16")

    p_tr = sub.add_parser(
        "trace",
        help="Single-machine TorchTitan/HF dry-run trace: inspect op shapes, comm/compute streams, and 3-stream offload",
    )
    add_common(p_tr)
    p_tr.add_argument(
        "--strategy",
        default="ddr_offload_fp8",
        choices=["no_opt", "full_ac", "selective_ac", "ddr_offload_bf16", "ddr_offload_fp8", "ddr_offload_fp4", "hybrid_sac_offload"],
    )
    p_tr.add_argument("--export-trace-ir", default=None, help="Save ExecutionTrace IR JSON to file")
    p_tr.add_argument("--export-chrome-trace", default=None, help="Export Perfetto/Chrome Trace timeline JSON")
    p_tr.add_argument("--show-layer-ops", action="store_true", help="Print layer-0 compute ops, comms, and saved tensors")

    p_pan = sub.add_parser(
        "panorama",
        help="Generate multi-model x multi-GPU x compute/activation precision Pareto panorama dataset",
    )
    p_pan.add_argument("--seq-len", type=int, default=32768)
    p_pan.add_argument("--num-nodes", type=int, default=32)
    p_pan.add_argument("--tokens-t", type=float, default=15.0)
    p_pan.add_argument("--output-json", default=None, help="Write panoramic JSON dataset to file")

    p_dsv4 = sub.add_parser(
        "trace-dsv4",
        help="Run TorchTitan DeepSeek-V4 branch trace (FakePG+Meta or symbolic) + Dual Roofline + ActivationStore",
    )
    p_dsv4.add_argument(
        "--flavor",
        default="deepseek_v4_pro",
        choices=["deepseek_v4_pro", "deepseek_v4_flash", "deepseek_v4_debug", "debugmodel"],
    )
    p_dsv4.add_argument("--hw", default="h200_pcie5_ddr5_6400", choices=list(get_hardware_presets()))
    p_dsv4.add_argument("--num-nodes", type=int, default=32)
    p_dsv4.add_argument("--compute-dtype", default="bf16", choices=["bf16", "fp8", "fp4"])
    p_dsv4.add_argument("--act-dtype", default=None, choices=["bf16", "fp8", "fp4"])
    p_dsv4.add_argument(
        "--strategy",
        default="ddr_offload_fp8",
        choices=["no_opt", "full_ac", "selective_ac", "ddr_offload_bf16", "ddr_offload_fp8", "ddr_offload_fp4", "hybrid_sac_offload"],
    )
    p_dsv4.add_argument("--remat-policy", default="default_w13_recomp", choices=["legacy", "default_w13_recomp", "full", "none"])
    p_dsv4.add_argument("--seq-len", type=int, default=None)
    p_dsv4.add_argument("--mbs", type=int, default=None)
    p_dsv4.add_argument("--gbs", type=int, default=None)
    p_dsv4.add_argument("--tp", type=int, default=None)
    p_dsv4.add_argument("--pp", type=int, default=None)
    p_dsv4.add_argument("--cp", type=int, default=None)
    p_dsv4.add_argument("--ep", type=int, default=None)
    p_dsv4.add_argument("--skew-factor", type=float, default=1.0, help="MoE routing load-skew factor (>=1.0)")
    p_dsv4.add_argument("--backend", default="auto", choices=["auto", "live", "symbolic"])
    p_dsv4.add_argument("--torchtitan-store", action="store_true", default=True, help="Apply exact TorchTitan ActivationStore rules")
    p_dsv4.add_argument("--evaluate-tco", action="store_true", help="Feed traced metrics directly into 7-dim DDR & TCO evaluator")
    p_dsv4.add_argument("--tokens-t", type=float, default=15.0)
    p_dsv4.add_argument("--export-trace-ir", default=None)
    p_dsv4.add_argument("--export-chrome-trace", default=None)
    p_dsv4.add_argument("--export-python-recipe", default=None, help="Export 2026 TorchTitan Python recipe snippet")
    p_dsv4.add_argument("--json", action="store_true")

    p_val = sub.add_parser(
        "validate",
        help="Validate Dual-Roofline dynamic trace vs. analytical analyzer & fit multi-scale CalibrationProfile",
    )
    add_common(p_val)
    p_val.add_argument(
        "--strategy",
        default="ddr_offload_fp8",
        choices=["no_opt", "full_ac", "selective_ac", "ddr_offload_bf16", "ddr_offload_fp8", "ddr_offload_fp4", "hybrid_sac_offload"],
    )
    p_val.add_argument("--calibrate", action="store_true", help="Run multi-scale x multi-workload calibration sweep")
    p_val.add_argument("--node-counts", default="1,8,32", help="Comma-separated node counts for calibration sweep")
    p_val.add_argument("--seq-lens", default="4096,32768", help="Comma-separated seq lengths for calibration sweep")
    p_val.add_argument("--skew-factors", default="1.0,1.25", help="Comma-separated MoE skew factors for calibration sweep")
    p_val.add_argument("--export-profile", default=None, help="Write fitted CalibrationProfile JSON to file")

    p_opt = sub.add_parser(
        "optimize-offload",
        help="Analyze per-layer bandwidth/compute-density & solve adaptive offload/recompute ratio across chips and parallelisms",
    )
    add_common(p_opt)
    p_opt.add_argument(
        "--strategy",
        default="ddr_offload_fp8",
        choices=["ddr_offload_bf16", "ddr_offload_fp8", "ddr_offload_fp4"],
    )
    p_opt.add_argument("--respect-ddr-cap", action="store_true", help="Enforce physical node DDR capacity budget")
    p_opt.add_argument("--no-keep-hbm", action="store_true", help="Disable keep_hbm headroom allocation (pure offload/recompute split)")
    p_opt.add_argument("--no-w13-hybrid", action="store_true", help="Disable hybrid w13-recomp+offload tier")
    p_opt.add_argument("--show-layers", action="store_true", help="Print per-layer compute density, req D2H BW, and assigned action")
    p_opt.add_argument("--show-curve", action="store_true", help="Print 0%->100% Offload-vs-Recompute ratio throughput curve")
    p_opt.add_argument("--matrix", action="store_true", help="Run cross-chip x cross-parallelism x policy bandwidth matrix")
    p_opt.add_argument("--models", default="kimi_k3,deepseek_v4_pro,deepseek_v4_flash,glm_54", help="Comma-separated models for --matrix")
    p_opt.add_argument(
        "--hws",
        default="h100_pcie5_ddr5_5600,h200_pcie5_ddr5_6400,b200_pcie6_mrdimm8800,gb200_nvl_c2c_lpddr5x",
        help="Comma-separated hardware presets for --matrix",
    )
    p_opt.add_argument("--frameworks", default="fsdp,megatron", help="Comma-separated frameworks for --matrix")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        model, hw, dist, _ = _resolve_model_hw_dist(args)
        rep = evaluate_ddr_requirements(model, hw, dist)
        if args.json:
            print(json.dumps(dataclasses.asdict(rep), indent=2))
        else:
            print(format_ddr_report(rep))
        return 0

    if args.command == "compare-strategies":
        model, hw, dist, cost = _resolve_model_hw_dist(args)
        comp = compare_recomp_vs_offload(model, hw, dist, cost)
        if args.json:
            print(json.dumps(dataclasses.asdict(comp), indent=2))
        else:
            print(format_strategy_comparison(comp))
        return 0

    if args.command == "compare-frameworks":
        rows = []
        payload: dict[str, Any] = {}
        for fw in ("fsdp", "megatron", "deepspeed"):
            a_copy = copy.copy(args)
            a_copy.framework = fw
            model, hw, dist, _ = _resolve_model_hw_dist(a_copy)
            rep = evaluate_ddr_requirements(model, hw, dist)
            payload[fw] = dataclasses.asdict(rep)
            rows.append([
                fw.upper(),
                f"TP{rep.arch.tp_size}/PP{rep.arch.pp_size}/CP{rep.arch.cp_size}/EP{rep.arch.ep_size}",
                f"{rep.arch.in_flight_microbatches_peak:.1f}",
                f"{rep.arch.hbm_total_current_gb:.1f}",
                f"{rep.req_ddr_cap_per_node_gb:.0f}",
                f"{rep.req_d2h_bw_per_gpu_gb_s:.1f}",
                f"{rep.req_node_ddr_write_bw_gb_s:.0f}",
                rep.primary_bottleneck,
                f"{rep.mfu_pct:.2f}%",
            ])
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(format_table(
                ["Framework", "Topology", "InFlight", "HBM(GB)", "NodeDDR(GB)", "D2H/GPU(GB/s)", "NodeWr(GB/s)", "Bottleneck", "MFU"],
                rows,
            ))
        return 0

    if args.command == "benchmark-frontier":
        hw = clone_preset_hw(args.hw, num_nodes=args.num_nodes)
        cost = get_default_cost_config(args.hw)
        cost.training_tokens_t = args.tokens_t
        rows = []
        payload = {}
        for mkey in FRONTIER_MODEL_KEYS:
            model = clone_preset_model(mkey, seq_len=args.seq_len)
            dist = build_recommended_distributed_config(mkey, args.framework, hw.total_gpus)
            comp = compare_recomp_vs_offload(model, hw, dist, cost)
            payload[mkey] = dataclasses.asdict(comp)
            fac = comp.strategies["full_ac"]
            bf16 = comp.strategies["ddr_offload_bf16"]
            fp8 = comp.strategies["ddr_offload_fp8"]
            best = comp.strategies[comp.best_tco_strategy]
            tco_delta_m = (fac.total_training_tco_usd - best.total_training_tco_usd) / 1e6
            rows.append([
                mkey,
                f"{fac.report.arch.total_params_b:.0f}B/{fac.report.arch.active_params_b:.0f}B",
                f"{fac.mfu_pct:.1f}%",
                f"{bf16.mfu_pct:.1f}%",
                f"{fp8.mfu_pct:.1f}%",
                f"{bf16.report.req_d2h_bw_per_gpu_gb_s:.1f}",
                f"{bf16.report.recommended_node_ddr_gb}GB",
                comp.best_tco_strategy,
                f"+${tco_delta_m:.2f}M",
            ])
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"### 2026 Frontier Models Benchmark ({args.framework.upper()} | {hw.name} | seq={args.seq_len} | {args.tokens_t}T tok)")
            print(format_table(
                ["Model", "Total/Act", "FullAC MFU", "BF16Off MFU", "FP8Off MFU", "BF16 D2H(GB/s)", "Rec NodeDDR", "Best TCO", "Save vs FullAC"],
                rows,
            ))
        return 0

    if args.command == "sweep":
        vals = [float(x.strip()) for x in args.values.split(",") if x.strip()]
        rows = []
        out_list = []
        for v in vals:
            a_copy = copy.copy(args)
            if args.param == "seq_len":
                a_copy.seq_len = int(v)
            elif args.param == "mbs":
                a_copy.mbs = int(v)
            elif args.param == "offload_ratio":
                a_copy.offload_ratio = v
            model, hw, dist, _ = _resolve_model_hw_dist(a_copy)
            rep = evaluate_ddr_requirements(model, hw, dist)
            out_list.append({"value": v, "report": dataclasses.asdict(rep)})
            rows.append([
                f"{v:g}",
                f"{rep.arch.hbm_total_current_gb:.1f}",
                f"{rep.req_ddr_cap_per_node_gb:.0f}",
                f"{rep.req_d2h_bw_per_gpu_gb_s:.1f}",
                f"{rep.req_node_ddr_write_bw_gb_s:.0f}",
                f"{rep.overlap_efficiency_achieved_pct:.1f}%",
                rep.primary_bottleneck,
                f"{rep.mfu_pct:.2f}%",
            ])
        if args.json:
            print(json.dumps(out_list, indent=2))
        else:
            print(format_table(
                [args.param, "HBM(GB)", "NodeDDR(GB)", "D2H/GPU(GB/s)", "NodeWr(GB/s)", "Overlap", "Bottleneck", "MFU"],
                rows,
            ))
        return 0

    if args.command == "matrix":
        model, hw, dist, _ = _resolve_model_hw_dist(args)
        tiers = evaluate_media_matrix(model, hw, dist)
        if args.json:
            print(json.dumps([dataclasses.asdict(t) for t in tiers], indent=2))
        else:
            rows = [
                [
                    t.tier_name,
                    f"{t.node_ddr_gb:.0f}GB",
                    f"{t.node_eff_write_bw_gb_s:.0f} GB/s",
                    t.bottleneck,
                    f"{t.overlap_pct:.1f}%",
                    f"+{t.slowdown_pct:.1f}%",
                    f"{t.mfu_pct:.2f}%",
                    "PASS" if t.pass_zero_stall else "STALL/FAIL",
                ]
                for t in tiers
            ]
            print(format_table(
                ["Media Tier", "Node Cap", "Eff Write BW", "Bottleneck", "Overlap", "Slowdown", "MFU", "Zero-Stall"],
                rows,
            ))
        return 0

    if args.command == "trace":
        model, hw, dist, _ = _resolve_model_hw_dist(args)
        trace = trace_symbolic_dryrun(model, hw, dist, calibrate_timing=True)
        sim = simulate_trace_offload(trace, hw, dist)

        if args.export_trace_ir:
            trace.save_json(args.export_trace_ir)
        if args.export_chrome_trace:
            sim.export_chrome_trace(args.export_chrome_trace)

        if args.json:
            payload = dataclasses.asdict(sim)
            payload.pop("events", None)  # keep JSON compact; full timeline via --export-chrome-trace
            print(json.dumps(payload, indent=2))
            return 0

        print(f"=== Single-Machine Dry-Run Trace Report: {sim.model_name} [{sim.framework.upper()} | {sim.activation_strategy}] ===")
        print(
            f"Backend: {sim.trace_backend} | Virtual World: {sim.world_size} GPUs "
            f"(DP_shard={trace.dp_shard}, DP_rep={trace.dp_replicate}, TP={trace.tp_size}, PP={trace.pp_size}, CP={trace.cp_size}, EP={trace.ep_size})"
        )
        print(
            f"Traced Metadata: {sim.effective_layers_on_rank} eff layers/rank | "
            f"{sim.total_traced_compute_ops} Compute Ops | {sim.total_traced_comm_ops} Comm Ops | "
            f"{sim.total_traced_saved_tensors} Saved Activation Tensors"
        )
        print(
            f"HBM Peak (No-Offload -> Offload): {sim.hbm_peak_no_offload_gb:.1f} GB -> {sim.hbm_peak_with_offload_gb:.1f} GB "
            f"(Saved: {sim.hbm_saved_gb:.1f} GB)"
        )
        print(
            f"DDR Capacity Req (GPU / Node -> Rec Tier): {sim.req_ddr_cap_per_gpu_gb:.1f} GB / "
            f"{sim.req_ddr_cap_per_node_gb:.0f} GB -> {sim.recommended_node_ddr_gb} GB"
        )
        print(
            f"Offload Bandwidth Req (Avg / Peak D2H Write): {sim.avg_d2h_bw_per_gpu_gb_s:.1f} / "
            f"{sim.peak_d2h_bw_per_gpu_gb_s:.1f} GB/s per GPU (Node Peak Write: {sim.req_node_ddr_write_bw_gb_s:.0f} GB/s | "
            f"Avail D2H: {sim.avail_d2h_bw_per_gpu_gb_s:.1f} GB/s)"
        )
        print(
            f"3-Stream Timeline (1 MB): Compute={sim.total_compute_ms:.1f} ms | ExposedComm={sim.total_exposed_comm_ms:.1f} ms | "
            f"TotalDMA={sim.total_dma_transfer_ms:.1f} ms | ExposedStall={sim.total_exposed_dma_stall_ms:.2f} ms | "
            f"Overlap={sim.overlap_ratio_pct:.1f}% | Slowdown=+{sim.slowdown_pct:.2f}%"
        )
        if sim.access_profile is not None:
            ap = sim.access_profile
            print(
                f"Access Granularity: Layer Group Min/Mean/Max={ap.layer_group_min_mb:.0f}/{ap.layer_group_mean_mb:.0f}/{ap.layer_group_max_mb:.0f} MB "
                f"(Het={ap.layer_heterogeneity_ratio:.2f}x) | Micro Tensor Min/P50/P90/Max="
                f"{ap.tensor_size_min_mb:.1f}/{ap.tensor_size_p50_mb:.1f}/{ap.tensor_size_p90_mb:.1f}/{ap.tensor_size_max_mb:.1f} MB"
            )
            print(
                f"Workload I/O Dynamics: Tensor DMA={ap.tensor_dma_ops_per_sec_per_gpu:.0f} ops/s/GPU "
                f"({ap.tensor_dma_ops_per_sec_per_node:.0f}/node) | Burst/Avg={ap.burst_to_avg_write_ratio:.2f}x | "
                f"R/W Turnaround={ap.rw_turnaround_hz_per_gpu:.2f} Hz | PCIe DMA Eff={ap.pcie_dma_efficiency_pct:.1f}% | "
                f"DRAM Row-Hit~{ap.estimated_dram_row_hit_pct:.1f}%"
            )

        if args.show_layer_ops and trace.layers:
            ly = trace.layers[0]
            print(f"\n--- Layer 0 Traced Compute Stream (Forward, {len(ly.forward_ops)} ops) ---")
            op_rows = [
                [op.op_name, op.op_category, str(op.input_shapes), str(op.output_shapes), f"{op.flops / 1e9:.1f}G", f"{op.duration_ms:.3f}ms"]
                for op in ly.forward_ops
            ]
            print(format_table(["Op", "Cat", "Input Shapes", "Output Shapes", "FLOPs", "Time"], op_rows))

            print(f"\n--- Layer 0 Traced Comm Stream (Fwd+Bwd, {len(ly.forward_comms) + len(ly.backward_comms)} ops) ---")
            c_rows = [
                [c.phase, c.primitive, c.mesh_dim, f"G={c.group_size}", str(c.tensor_shape), f"{c.algo_bytes / 1e6:.1f}MB", f"{c.duration_ms:.3f}ms"]
                for c in (*ly.forward_comms, *ly.backward_comms)
            ]
            print(format_table(["Phase", "Primitive", "MeshDim", "Group", "Shape", "AlgoVol", "Time"], c_rows))

            print(f"\n--- Layer 0 Saved Autograd Activations ({len(ly.saved_activations)} tensors, {ly.total_saved_activation_bytes / 1e6:.1f} MB) ---")
            a_rows = [
                [a.tensor_name, a.producer_op, str(a.shape), a.dtype, f"{a.nbytes / 1e6:.2f}MB", "YES" if a.offloadable else "HBM"]
                for a in ly.saved_activations
            ]
            print(format_table(["Tensor", "Producer", "Local Shape", "Dtype", "Size", "Offload"], a_rows))

        return 0

    if args.command == "panorama":
        if args.output_json:
            data = export_panorama_json(
                args.output_json,
                seq_len=args.seq_len,
                num_nodes=args.num_nodes,
                training_tokens_t=args.tokens_t,
            )
            print(
                f"Exported {len(data['points'])} panoramic benchmark points to {args.output_json}"
            )
        else:
            data = generate_panorama_dataset(
                seq_len=args.seq_len,
                num_nodes=args.num_nodes,
                training_tokens_t=args.tokens_t,
            )
            print(json.dumps(data, indent=2))
        return 0

    if args.command == "trace-dsv4":
        from pathlib import Path

        tt_flavor, model = resolve_dsv4_flavor_and_preset(args.flavor)
        if args.seq_len is not None:
            model.seq_len = args.seq_len
        if args.mbs is not None:
            model.micro_batch_size = args.mbs
        if args.gbs is not None:
            model.global_batch_size = args.gbs
        hw = clone_preset_hw(args.hw, num_nodes=args.num_nodes)
        preset_key = "deepseek_v4_debug" if tt_flavor == "debugmodel" else tt_flavor
        dist = build_recommended_distributed_config(preset_key, "fsdp", hw.total_gpus)
        dist.cp_size = 1
        if args.tp is not None:
            dist.tp_size = args.tp
        if args.pp is not None:
            dist.pp_size = args.pp
        if args.cp is not None:
            dist.cp_size = args.cp
        if args.ep is not None:
            dist.ep_size = args.ep
        dist.compute_dtype = args.compute_dtype
        if args.act_dtype is not None:
            dist.activation_dtype = args.act_dtype
        dist.activation_strategy = args.strategy
        dist.remat_policy = args.remat_policy
        if args.torchtitan_store:
            dist.torchtitan_activation_store_mode = True
            dist.keep_last_block_on_gpu = True
            dist.quantize_block_input = False
            dist.fp8_blockwise_scale_overhead = dist.resolved_activation_dtype_name == "fp8"
            dist.pinned_pool_pow2_rounding = True

        trace, diagnostics = run_torchtitan_dsv4_trace(
            model,
            hw,
            dist,
            skew_factor=args.skew_factor,
            backend=args.backend,
            calibrate_timing=True,
        )
        cost = get_default_cost_config(args.hw)
        cost.training_tokens_t = args.tokens_t
        sim, ddr_rep, tco_res = evaluate_trace_ddr_and_tco(trace, model, hw, dist, cost)

        if args.export_trace_ir:
            trace.save_json(args.export_trace_ir)
        if args.export_chrome_trace:
            sim.export_chrome_trace(args.export_chrome_trace)
        if args.export_python_recipe:
            Path(args.export_python_recipe).write_text(
                distributed_config_to_torchtitan_python_recipe(dist, model, flavor=tt_flavor),
                encoding="utf-8",
            )

        if args.json:
            payload = {
                "flavor": tt_flavor,
                "diagnostics": diagnostics,
                "trace_sim": {k: v for k, v in dataclasses.asdict(sim).items() if k != "events"},
            }
            if args.evaluate_tco:
                payload["ddr_report"] = dataclasses.asdict(ddr_rep)
                payload["tco_result"] = {
                    "feasible": tco_res.feasible,
                    "mfu_pct": tco_res.mfu_pct,
                    "tokens_per_sec": tco_res.tokens_per_sec,
                    "total_training_tco_usd": tco_res.total_training_tco_usd,
                    "stall_hidden_cost_usd": tco_res.stall_hidden_cost_usd,
                    "total_incremental_offload_cost_usd": tco_res.total_incremental_offload_cost_usd,
                }
            print(json.dumps(payload, indent=2))
            return 0

        print(
            f"=== TorchTitan DeepSeek-V4 Trace ({tt_flavor} | {sim.trace_backend} | "
            f"{dist.compute_dtype.upper()} / {dist.activation_strategy} / remat={dist.remat_policy}) ==="
        )
        print(
            f"World: {sim.world_size} GPUs | Mesh: DP_shard={trace.dp_shard}, EDP_shard={trace.edp_shard}, "
            f"TP={trace.tp_size}, PP={trace.pp_size}, CP={trace.cp_size}, EP={trace.ep_size}"
        )
        print(
            f"Dual Roofline: {sim.compute_bound_ops_pct:.1f}% compute-bound ops | "
            f"{sim.comm_latency_bound_ops_pct:.1f}% latency-bound comms | "
            f"DAG comm overlap={'ON' if sim.dag_driven_comm_overlap else 'OFF'} | "
            f"PinnedPool pow2 overhead={sim.pinned_pool_overhead_ratio:.2f}x"
        )
        print(
            f"HBM Peak: {sim.hbm_peak_no_offload_gb:.1f} GB -> {sim.hbm_peak_with_offload_gb:.1f} GB "
            f"| Node DDR Req: {sim.req_ddr_cap_per_node_gb:.0f} GB -> {sim.recommended_node_ddr_gb} GB"
        )
        print(
            f"Offload BW (Avg/Peak D2H | Avg/Peak H2D): "
            f"{sim.avg_d2h_bw_per_gpu_gb_s:.1f}/{sim.peak_d2h_bw_per_gpu_gb_s:.1f} GB/s | "
            f"{sim.avg_h2d_bw_per_gpu_gb_s:.1f}/{sim.peak_h2d_bw_per_gpu_gb_s:.1f} GB/s "
            f"(Avail D2H/H2D: {sim.avail_d2h_bw_per_gpu_gb_s:.1f}/{sim.avail_h2d_bw_per_gpu_gb_s:.1f} GB/s)"
        )
        print(
            f"3-Stream Timeline: Compute={sim.total_compute_ms:.1f}ms | ExposedComm={sim.total_exposed_comm_ms:.1f}ms | "
            f"Stall={sim.total_exposed_dma_stall_ms:.2f}ms | Overlap={sim.overlap_ratio_pct:.1f}% | "
            f"Slowdown=+{sim.slowdown_pct:.2f}%"
        )
        if sim.access_profile is not None:
            ap = sim.access_profile
            print(
                f"Access Granularity: Layer Group Min/Mean/Max={ap.layer_group_min_mb:.0f}/{ap.layer_group_mean_mb:.0f}/{ap.layer_group_max_mb:.0f} MB "
                f"(Het={ap.layer_heterogeneity_ratio:.2f}x) | Micro Tensor Min/P50/P90/Max="
                f"{ap.tensor_size_min_mb:.1f}/{ap.tensor_size_p50_mb:.1f}/{ap.tensor_size_p90_mb:.1f}/{ap.tensor_size_max_mb:.1f} MB"
            )
            print(
                f"Workload I/O Dynamics: Tensor DMA={ap.tensor_dma_ops_per_sec_per_gpu:.0f} ops/s/GPU "
                f"({ap.tensor_dma_ops_per_sec_per_node:.0f}/node) | Burst/Avg={ap.burst_to_avg_write_ratio:.2f}x | "
                f"R/W Turnaround={ap.rw_turnaround_hz_per_gpu:.2f} Hz | PCIe DMA Eff={ap.pcie_dma_efficiency_pct:.1f}% | "
                f"DRAM Row-Hit~{ap.estimated_dram_row_hit_pct:.1f}% | Small(<1MiB) Filtered={ap.filtered_small_tensor_count} ({ap.filtered_small_tensor_mb:.1f} MB)"
            )
        if args.evaluate_tco:
            print(
                f"Trace-Bridged TCO ({cost.training_tokens_t}T tok): MFU={tco_res.mfu_pct:.2f}% | "
                f"TCO=${tco_res.total_training_tco_usd / 1e6:.2f}M | "
                f"OffloadIncCost=${tco_res.total_incremental_offload_cost_usd / 1e6:.3f}M | "
                f"StallCost=${tco_res.stall_hidden_cost_usd / 1e6:.3f}M | Bottleneck={ddr_rep.primary_bottleneck}"
            )
        return 0

    if args.command == "validate":
        model, hw, dist, _ = _resolve_model_hw_dist(args)
        if args.calibrate:
            node_counts = [int(x.strip()) for x in args.node_counts.split(",") if x.strip()]
            seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]
            skew_factors = [float(x.strip()) for x in args.skew_factors.split(",") if x.strip()]
            profile = calibrate_across_scales_and_workloads(
                model,
                hw,
                node_counts=node_counts,
                seq_lens=seq_lens,
                skew_factors=skew_factors,
                compute_dtypes=(dist.compute_dtype,),
                activation_strategy=dist.activation_strategy,
            )
            if args.export_profile:
                profile.save_json(args.export_profile)
            if args.json:
                print(json.dumps(profile.to_dict(), indent=2))
            else:
                print(f"=== Multi-Scale TorchTitan Calibration Profile: {profile.model_name} ({profile.num_samples} samples) ===")
                print(
                    f"Scales Fitted -> compute_time={profile.compute_time_scale:.3f}x | "
                    f"comm_exposure={profile.comm_exposure_scale:.3f}x | "
                    f"act_bytes={profile.activation_bytes_scale:.3f}x | "
                    f"d2h_bw={profile.d2h_bandwidth_scale:.3f}x | "
                    f"pinned_ddr={profile.pinned_ddr_scale:.3f}x"
                )
                print(
                    f"MAPE: pre-calibration={profile.pre_calibration_mape_pct:.2f}% -> "
                    f"post-calibration={profile.post_calibration_mape_pct:.2f}%"
                )
            return 0

        rep = compare_trace_vs_analytical(model, hw, dist)
        if args.json:
            payload = dataclasses.asdict(rep)
            payload.pop("trace_sim", None)
            print(json.dumps(payload, indent=2))
        else:
            print(rep.format_markdown())
        return 0

    if args.command == "optimize-offload":
        if args.matrix:
            mkeys = tuple(x.strip() for x in args.models.split(",") if x.strip())
            hkeys = tuple(x.strip() for x in args.hws.split(",") if x.strip())
            fws = tuple(x.strip() for x in args.frameworks.split(",") if x.strip())
            m_rows = analyze_bandwidth_matrix(
                model_keys=mkeys,
                hw_keys=hkeys,
                frameworks=fws,
                seq_len=args.seq_len or 32768,
                num_nodes=args.num_nodes,
                offload_strategy=args.strategy,
                compute_dtype=args.compute_dtype,
                respect_ddr_capacity=args.respect_ddr_cap,
                allow_keep_hbm=not args.no_keep_hbm,
            )
            if args.json:
                print(json.dumps([dataclasses.asdict(r) for r in m_rows], indent=2))
                return 0
            print(
                f"=== Cross-Chip x Cross-Parallelism Bandwidth & Adaptive Offload/Recompute Matrix "
                f"({args.compute_dtype.upper()} compute | {args.strategy} | seq={args.seq_len or 32768}) ==="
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
                    f"{r.adaptive_keep_hbm_pct:.0f}/{r.adaptive_offload_pct:.0f}{'w13' if r.adaptive_w13_hybrid_pct > 0 else ''}/{r.adaptive_recomp_pct:.0f}%",
                    f"{r.adaptive_mfu_pct:.2f}%",
                    f"{r.adaptive_vs_all_off_pct:+.1f}%/{r.adaptive_vs_all_recomp_pct:+.1f}%",
                ]
                for r in m_rows
            ]
            print(format_table(
                [
                    "Model", "Chip", "Parallelism", "AvailD2H", "PeakD2H",
                    "AllOff MFU", "AllRec MFU", "Thresh(Off/MFU)",
                    "Adapt(HBM/Off/Rec)", "Adapt MFU", "Gain(vsOff/vsRec)",
                ],
                tbl,
            ))
            return 0

        model, hw, dist, _ = _resolve_model_hw_dist(args)
        rep = optimize_adaptive_offload_recompute(
            model,
            hw,
            dist,
            respect_ddr_capacity=args.respect_ddr_cap,
            allow_keep_hbm=not args.no_keep_hbm,
            allow_w13_hybrid=not args.no_w13_hybrid,
        )
        if args.json:
            print(json.dumps(dataclasses.asdict(rep), indent=2))
            return 0

        print(
            f"=== Layer-Aware Bandwidth & Adaptive Offload/Recompute Report: {rep.model_name} ===\n"
            f"Platform: {rep.gpu_name} ({rep.interconnect_type}) | {rep.framework.upper()} ({rep.topology_summary}) | "
            f"Compute={rep.compute_dtype.upper()} / Offload={rep.offload_dtype.upper()}\n"
            f"Avail Link BW (D2H/H2D): {rep.avail_d2h_bw_per_gpu_gb_s:.1f} / {rep.avail_h2d_bw_per_gpu_gb_s:.1f} GB/s/GPU | "
            f"HBM Budget: {rep.hbm_budget_gb:.1f} GB | Node DDR Budget: {rep.ddr_budget_node_gb:.0f} GB "
            f"({'ENFORCED' if rep.respect_ddr_capacity else 'UNCONSTRAINED'})"
        )
        print("\n--- 1. Per-Layer-Type Compute Density & All-Layer Offload Bandwidth Profile ---")
        lt_rows = [
            [
                ltype,
                str(int(st["layer_count"])),
                f"{st['mean_fwd_flops_g']:.0f} GF",
                f"{st['mean_offload_mb']:.0f} MB",
                f"{st['mean_compute_density_gflops_per_mb']:.2f} GF/MB",
                f"{st['mean_req_d2h_gb_s']:.1f} GB/s",
                f"{st['mean_recompute_cost_ms']:.1f} ms",
                f"{st['mean_offload_value_ms_per_gb']:.2f} ms/GB",
                f"{st['hideable_pct']:.0f}%",
            ]
            for ltype, st in rep.layer_type_summary.items()
        ]
        print(format_table(
            ["LayerType", "Count", "FwdFLOPs", "OffloadMB", "Density", "ReqD2H", "RecompMs", "OffValue", "Hideable"],
            lt_rows,
        ))

        print("\n--- 2. Policy Comparison: All-Offload vs All-Recomp vs Density-Threshold vs Adaptive-Optimal ---")
        p_rows = []
        for pname in ("all_offload", "all_recomp", "density_threshold", "adaptive_optimal"):
            pr = rep.policies[pname]
            p_rows.append([
                pname,
                f"{pr.keep_hbm_pct:.1f}%/{pr.offload_pct:.1f}%/{pr.recomp_pct:.1f}%",
                f"{pr.microbatch_wall_ms:.1f}ms",
                f"{pr.total_exposed_dma_stall_ms:.1f}ms",
                f"{pr.hbm_peak_gb:.1f}G",
                f"{pr.req_ddr_cap_per_node_gb:.0f}G",
                f"{pr.peak_d2h_bw_per_gpu_gb_s:.1f}",
                f"{pr.mfu_pct:.2f}%",
                f"{pr.speedup_vs_all_offload_pct:+.2f}%",
                f"{pr.speedup_vs_all_recomp_pct:+.2f}%",
            ])
        print(format_table(
            ["Policy", "HBM/Off/Rec(%)", "Wall(1MB)", "DMAStall", "HBM", "NodeDDR", "PeakD2H", "MFU", "vsAllOff", "vsAllRec"],
            p_rows,
        ))
        print(f"Adaptive Action by Layer Type: {rep.policies['adaptive_optimal'].action_by_layer_type}")
        for ins in rep.insights:
            print(f"- {ins}")

        if args.show_curve:
            print("\n--- 3. Offload-vs-Recompute Ratio Throughput Trade-Off Curve ---")
            c_rows = [
                [
                    f"{pt.actual_offload_pct:.1f}%",
                    f"{pt.actual_recomp_pct:.1f}%",
                    f"{pt.microbatch_wall_ms:.1f}ms",
                    f"{pt.exposed_dma_stall_ms:.1f}ms",
                    f"{pt.mfu_pct:.2f}%",
                    f"{pt.tokens_per_sec:,.0f}",
                    f"{pt.hbm_peak_gb:.1f}G",
                    f"{pt.req_ddr_cap_per_node_gb:.0f}G",
                ]
                for pt in rep.ratio_curve
            ]
            print(format_table(["Offload%", "Recomp%", "Wall(1MB)", "DMAStall", "MFU", "Tok/s", "HBM", "NodeDDR"], c_rows))

        if args.show_layers:
            print("\n--- 4. Per-Layer Profile & Adaptive Assignment ---")
            adp_acts = rep.policies["adaptive_optimal"].layer_actions
            l_rows = [
                [
                    f"L{p.layer_idx}",
                    p.layer_type,
                    f"{p.offload_act_mb:.0f}MB",
                    f"{p.compute_density_gflops_per_mb:.2f}",
                    f"{p.req_d2h_bw_gb_s:.1f}",
                    f"{p.bw_margin_gb_s:+.1f}",
                    f"{p.offload_value_ms_per_gb:.2f}",
                    adp_acts.get(p.layer_idx, "offload_ddr"),
                ]
                for p in rep.layer_profiles
            ]
            print(format_table(["Layer", "Type", "OffMB", "GF/MB", "ReqD2H", "Margin", "ms/GB", "AdaptiveAction"], l_rows))

        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

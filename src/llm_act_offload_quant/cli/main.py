"""CLI subcommand router supporting presets, HuggingFace JSON, and TorchTitan TOML."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
from typing import Any

from ..adapters import distributed_config_from_torchtitan_toml, model_config_from_hf_json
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
    compare_recomp_vs_offload,
    evaluate_ddr_requirements,
    evaluate_media_matrix,
    export_panorama_json,
    generate_panorama_dataset,
)
from ..tracing import simulate_trace_offload, trace_symbolic_dryrun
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

    return 1


if __name__ == "__main__":
    sys.exit(main())

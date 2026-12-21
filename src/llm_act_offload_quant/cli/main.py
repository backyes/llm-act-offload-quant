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
        choices=["no_opt", "full_ac", "selective_ac", "ddr_offload_bf16", "ddr_offload_fp8", "hybrid_sac_offload"],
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

    return 1


if __name__ == "__main__":
    sys.exit(main())

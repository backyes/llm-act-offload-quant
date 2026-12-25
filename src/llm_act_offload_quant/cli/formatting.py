"""Markdown table and human-readable CLI report renderers."""

from __future__ import annotations

from ..core.schemas import DDRRequirementsReport, StrategyComparisonReport


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a clean Markdown-compatible table."""
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    hdr = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    body = ["| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |" for r in rows]
    return "\n".join([hdr, sep, *body])


def format_ddr_report(rep: DDRRequirementsReport) -> str:
    """Format a single DDRRequirementsReport into a readable terminal/Markdown summary."""
    a = rep.arch
    lines = [
        f"=== DDR Activation Offload Report: {a.model_name} [{a.framework.upper()} | {a.activation_strategy}] ===",
        f"Hardware: {a.hardware_name} | Compute={rep.compute_dtype.upper()} ({rep.effective_gpu_peak_tflops:.0f} TFLOPS/GPU) | "
        f"ActOffload={rep.activation_dtype.upper()} | Total GPUs: {a.total_gpus} "
        f"(DP={a.dp_size}, TP={a.tp_size}, PP={a.pp_size}, CP={a.cp_size}, EP={a.ep_size})",
        f"Model Params: {a.total_params_b:.1f}B Total / {a.active_params_b:.1f}B Active | "
        f"Layers/Rank: {a.physical_layers_per_rank:.1f} phys -> {a.effective_layers_per_rank:.1f} eff | "
        f"Peak In-Flight MBs: {a.in_flight_microbatches_peak:.1f}",
        "",
        "[1. HBM & DDR Capacity]",
        f"  HBM Peak (No-Opt -> Current): {a.hbm_total_no_opt_gb:.1f} GB -> {a.hbm_total_current_gb:.1f} GB "
        f"(Saved: {a.hbm_saved_vs_no_opt_gb:.1f} GB | Fits HBM: {rep.hbm_fits_current})",
        f"  DDR Req per GPU / Node:       {rep.req_ddr_cap_per_gpu_gb:.1f} GB / {rep.req_ddr_cap_per_node_gb:.1f} GB "
        f"(Recommended Node DIMM Tier: {rep.recommended_node_ddr_gb} GB | Util: {rep.ddr_cap_utilization_pct:.1f}%)",
        "",
        "[2. Read vs. Write Bandwidth & Average Data Rate]",
        f"  Peak Burst Write (D2H) / Read (H2D) per GPU: {rep.req_d2h_bw_per_gpu_gb_s:.1f} / {rep.req_h2d_bw_per_gpu_gb_s:.1f} GB/s "
        f"(W/R Asymmetry: {rep.rw_asymmetry_ratio:.2f}x)",
        f"  Sustained Avg Write / Read Rate per GPU:     {rep.avg_write_gb_s_per_gpu:.2f} / {rep.avg_read_gb_s_per_gpu:.2f} GB/s "
        f"(Node Avg Write / Read: {rep.node_write_bw_sustained_gb_s:.1f} / {rep.avg_read_gb_s_per_node:.1f} GB/s)",
        f"  Per-Write / Per-Read Transfer Size (Layer):  {rep.write_size_per_layer_mb:.1f} / {rep.read_size_per_layer_mb:.1f} MB "
        f"(Per-Tensor Avg Write: {rep.avg_write_size_per_tensor_mb:.2f} MB | {rep.writes_per_sec_per_gpu:.1f} writes/s/GPU)",
        f"  Avail Eff Write / Read BW per GPU:           {rep.effective_d2h_bw_per_gpu_gb_s:.1f} / {rep.effective_h2d_bw_per_gpu_gb_s:.1f} GB/s "
        f"(Write Util: {rep.write_bw_utilization_pct:.1f}% | Read Util: {rep.read_bw_utilization_pct:.1f}%)",
        f"  Req Node DDR Peak Write / Read / Mixed:      {rep.req_node_ddr_write_bw_gb_s:.1f} / "
        f"{rep.req_node_ddr_read_bw_gb_s:.1f} / {rep.req_node_ddr_mixed_bw_gb_s:.1f} GB/s "
        f"(Peak DDR Spec Needed: {rep.req_node_ddr_peak_bw_gb_s:.0f} GB/s)",
        "",
        "[3. Performance & Bottleneck Diagnosis]",
        f"  Primary Bottleneck: {rep.primary_bottleneck} | Overlap Hidden: {rep.overlap_efficiency_achieved_pct:.1f}%",
        f"  Step Time: {rep.final_step_time_ms:.1f} ms (Stall: {rep.total_offload_stall_per_step_ms:.1f} ms, "
        f"Slowdown: +{rep.step_slowdown_vs_base_pct:.2f}%) | MFU: {rep.mfu_pct:.2f}% | Tput: {rep.tokens_per_sec:,.0f} tok/s",
        "",
        "[4. Access Granularity, Burstiness, Latency, Endurance & RAS]",
        f"  Macro Layer Chunk / Micro Tensor Avg: {rep.dma_chunk_size_mb:.1f} MB / {rep.avg_write_size_per_tensor_mb:.2f} MB "
        f"| Burst/Avg Write Ratio: {(rep.req_d2h_bw_per_gpu_gb_s / max(rep.avg_write_gb_s_per_gpu, 1e-6)) if rep.avg_write_gb_s_per_gpu > 0 else 0.0:.2f}x",
        f"  Node Layer DMA OPS: {rep.dma_ops_per_sec_per_node:,.0f}/s | R/W Pattern: "
        f"{'Interleaved 1F1B (tWTR mixed)' if a.pp_size > 1 else 'Phase-Separated Sequential (Fwd Write -> Bwd Read)'}",
        f"  Min Prefetch Depth: {rep.min_prefetch_depth_layers} layers | Max P99 Jitter: {rep.max_tolerable_tail_latency_ms:.3f} ms "
        f"| Page/Bus Target: {'1GB' if rep.dma_chunk_size_mb >= 512.0 else '2MB'} HugePages, PCIe MPS=512B/MRRS=4KB",
        f"  Sustained Node Write: {rep.node_write_bw_sustained_gb_s:.1f} GB/s ({rep.node_tbw_per_day:,.1f} TBW/day/node, "
        f"{rep.dimm_tbw_per_day:,.1f} TBW/day/DIMM)",
        f"  Cluster DDR: {rep.cluster_total_ddr_tb:.1f} TB | RAS Tier: {rep.recommended_ras_tier}",
        f"  Thermal Risk: {rep.thermal_throttling_risk}",
        f"  Min Hardware: >= {rep.min_ddr_channels_per_socket_ddr5_6400}ch DDR5-6400/socket, {rep.min_pcie_gen_recommendation}",
    ]
    if rep.recommendations:
        lines.append("\n[Recommendations]")
        for rec in rep.recommendations:
            lines.append(f"  - {rec}")
    return "\n".join(lines)


def format_strategy_comparison(comp: StrategyComparisonReport) -> str:
    """Format Recomputation vs. Offloading strategy comparison table and cost breakdown."""
    headers = [
        "Strategy", "Feasible", "HBM(GB)", "NodeDDR(GB)", "ReqD2H(GB/s)",
        "Bottleneck", "MFU(%)", "Days(15T)", "GPUCost($M)", "IncrCost($K)", "TotalTCO($M)", "$/MTok",
    ]
    rows = [
        [
            strat,
            "YES" if res.feasible else "OOM",
            f"{res.hbm_peak_gb:.1f}",
            f"{res.report.recommended_node_ddr_gb}",
            f"{res.report.req_d2h_bw_per_gpu_gb_s:.1f}",
            res.report.primary_bottleneck,
            f"{res.mfu_pct:.2f}",
            f"{res.training_days:.1f}",
            f"{res.gpu_compute_cost_usd / 1e6:.2f}",
            f"{res.total_incremental_offload_cost_usd / 1e3:.1f}",
            f"{res.total_training_tco_usd / 1e6:.2f}",
            f"{res.cost_per_million_tokens_usd:.3f}",
        ]
        for strat, res in comp.strategies.items()
    ]
    out = [
        f"### Strategy Comparison: {comp.model_name} | {comp.framework.upper()} | {comp.hardware_name}",
        format_table(headers, rows),
        f"\nBest TCO Strategy: `{comp.best_tco_strategy}` | Best Throughput: `{comp.best_throughput_strategy}`",
    ]
    for ins in comp.summary_insights:
        out.append(f"- {ins}")
    return "\n".join(out)

"""System benefit & incremental cost (CAPEX / OPEX / TCO / ROI) analyzer.

Compares Activation Recomputation (Full AC, Selective AC) vs. Activation Offloading
(DDR Offload BF16, DDR Offload FP8, Hybrid Selective-AC + DDR Offload) across:
  - System Gains: MFU lift, step speedup, training days saved, GPU-hours saved, HBM freed
  - Incremental Costs:
      1. Incremental DDR5/MRDIMM/CXL hardware CAPEX (amortized over cluster lifetime)
      2. Interconnect/platform upgrade CAPEX (amortized)
      3. Incremental DDR active power + PUE cooling OPEX
      4. Cluster-scale DDR RAS / downtime risk overhead
      5. Hidden system stall cost (exposed DMA stall + CPU-Adam contention)
  - Decision Metrics: Total Training TCO ($), Cost per Million Tokens ($/MTok), Net ROI ($)
"""

from __future__ import annotations

import copy
import math
from typing import Iterable

from .ddr_evaluator import evaluate_ddr_requirements
from .models import (
    ActivationStrategy,
    CostConfig,
    DDRRequirementsReport,
    DistributedConfig,
    HardwareConfig,
    ModelConfig,
    StrategyComparisonReport,
    StrategyTCOResult,
)

ALL_STRATEGIES: tuple[ActivationStrategy, ...] = (
    "no_opt",
    "full_ac",
    "selective_ac",
    "ddr_offload_bf16",
    "ddr_offload_fp8",
    "hybrid_sac_offload",
)


def evaluate_strategy_tco(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    cost: CostConfig,
    report: DDRRequirementsReport | None = None,
    auto_provision_ddr: bool = True,
) -> StrategyTCOResult:
    """Compute complete system-benefit and incremental-cost breakdown for one activation strategy.

    Args:
        model: Target LLM configuration.
        hw: Hardware platform configuration.
        dist: Distributed training configuration (with target `activation_strategy`).
        cost: Economic and TCO parameters.
        report: Optional precomputed DDRRequirementsReport.
        auto_provision_ddr: If True, size the node DDR capacity up to `recommended_node_ddr_gb`
            when calculating incremental DDR CAPEX & power OPEX (so TCO reflects real provisioning).
    """
    if report is None:
        report = evaluate_ddr_requirements(model, hw, dist)

    # If auto_provision_ddr is enabled and capacity was the only failure, re-evaluate with provisioned DDR
    provisioned_node_ddr = max(hw.ddr_capacity_per_node_gb, float(report.recommended_node_ddr_gb))
    if auto_provision_ddr and not report.ddr_cap_sufficient and report.arch.offload_enabled:
        hw_sized = copy.copy(hw)
        hw_sized.ddr_capacity_per_node_gb = provisioned_node_ddr
        report = evaluate_ddr_requirements(model, hw_sized, dist)

    total_tokens = cost.training_tokens_t * 1e12
    training_seconds = total_tokens / max(report.tokens_per_sec, 1e-6)
    training_hours = training_seconds / 3600.0
    training_days = training_hours / 24.0

    # 1. Base GPU compute cost for the full training run
    gpu_compute_cost = hw.total_gpus * training_hours * cost.gpu_hour_usd

    # Decompose hidden stall & recomputation cost embedded inside gpu_compute_cost
    stall_frac = report.total_offload_stall_per_step_ms / max(report.final_step_time_ms, 1e-6)
    stall_hidden_cost = gpu_compute_cost * stall_frac

    # Recomputation cost fraction: extra bwd FLOPs / total executed FLOPs
    # Note: without recompute, fwd+bwd ≈ 1 + 2 = 3 units; with ratio r, bwd becomes 2*(1+r) -> total = 3 + 2r
    r = report.arch.recompute_bwd_flops_ratio
    recomp_frac = (2.0 * r) / (3.0 + 2.0 * r) if r > 0 else 0.0
    recompute_compute_cost = gpu_compute_cost * recomp_frac * (1.0 - stall_frac)

    # 2. Incremental DDR Hardware CAPEX (amortized to training_hours)
    required_for_pricing = float(report.recommended_node_ddr_gb) if report.arch.offload_enabled else cost.baseline_node_ddr_gb
    incremental_ddr_gb = max(0.0, required_for_pricing - cost.baseline_node_ddr_gb)
    incremental_dimms = int(math.ceil(incremental_ddr_gb / max(cost.dimm_capacity_gb, 1.0))) if incremental_ddr_gb > 0 else 0

    ddr_unit_price = cost.ddr_price_per_gb_usd if cost.ddr_price_per_gb_usd is not None else hw.ddr_price_per_gb_usd
    ddr_capex_total_cluster = incremental_ddr_gb * ddr_unit_price * hw.num_nodes
    amort_frac = training_hours / cost.amortization_effective_hours
    ddr_capex_amort = ddr_capex_total_cluster * amort_frac

    # 3. Interconnect / Platform Upgrade CAPEX (amortized)
    ic_capex_amort = (
        hw.interconnect_upgrade_per_node_usd * hw.num_nodes * amort_frac
        if report.arch.offload_enabled
        else 0.0
    )

    # 4. Incremental DDR Power + PUE Cooling OPEX
    dimm_w = cost.dimm_extra_power_w if cost.dimm_extra_power_w is not None else hw.dimm_active_extra_power_w
    # Active write power premium on baseline DIMMs when offloading + full power of added DIMMs
    if report.arch.offload_enabled:
        active_baseline_extra_w = (hw.ddr_dimms_per_node * 2.5)  # ~2.5W extra dynamic write power/DIMM
        node_extra_w = incremental_dimms * dimm_w + active_baseline_extra_w
        ddr_power_kwh = (node_extra_w * hw.num_nodes * cost.pue / 1000.0) * training_hours
        ddr_power_opex = ddr_power_kwh * cost.electricity_usd_per_kwh
    else:
        ddr_power_opex = 0.0

    # 5. Cluster-scale DDR RAS / Downtime Risk Overhead
    if report.arch.offload_enabled and incremental_ddr_gb > 0:
        added_cluster_pb = (incremental_ddr_gb * hw.num_nodes) / (1024.0 * 1024.0)
        ras_downtime_frac = (added_cluster_pb * cost.ras_downtime_pct_per_pb_ddr) / 100.0
        ras_downtime_cost = gpu_compute_cost * ras_downtime_frac
    else:
        ras_downtime_cost = 0.0

    total_incremental_offload_cost = ddr_capex_amort + ic_capex_amort + ddr_power_opex + ras_downtime_cost
    total_tco = gpu_compute_cost + total_incremental_offload_cost
    cost_per_mtok = total_tco / (total_tokens / 1e6)

    feasible = report.hbm_fits_current and (report.ddr_cap_sufficient or auto_provision_ddr)

    return StrategyTCOResult(
        strategy=dist.activation_strategy,
        report=report,
        feasible=feasible,
        hbm_peak_gb=report.arch.hbm_total_current_gb,
        hbm_headroom_gb=hw.gpu_hbm_gb - report.arch.hbm_total_current_gb,
        mfu_pct=report.mfu_pct,
        tokens_per_sec=report.tokens_per_sec,
        step_time_ms=report.final_step_time_ms,
        training_hours=training_hours,
        training_days=training_days,
        incremental_ddr_per_node_gb=incremental_ddr_gb,
        incremental_dimms_per_node=incremental_dimms,
        gpu_compute_cost_usd=gpu_compute_cost,
        ddr_capex_amortized_usd=ddr_capex_amort,
        interconnect_capex_amortized_usd=ic_capex_amort,
        ddr_power_opex_usd=ddr_power_opex,
        ras_downtime_cost_usd=ras_downtime_cost,
        stall_hidden_cost_usd=stall_hidden_cost,
        recompute_compute_cost_usd=recompute_compute_cost,
        total_incremental_offload_cost_usd=total_incremental_offload_cost,
        total_training_tco_usd=total_tco,
        cost_per_million_tokens_usd=cost_per_mtok,
    )


def compare_recomp_vs_offload(
    model: ModelConfig,
    hw: HardwareConfig,
    base_dist: DistributedConfig,
    cost: CostConfig,
    strategies: Iterable[ActivationStrategy] = ALL_STRATEGIES,
    baseline_strategy: ActivationStrategy = "full_ac",
    auto_provision_ddr: bool = True,
) -> StrategyComparisonReport:
    """Evaluate and compare all activation strategies (Recomputation vs. DDR Offloading).

    Returns a StrategyComparisonReport identifying optimal TCO and throughput strategies,
    along with quantified net savings and breakeven insights against `baseline_strategy`.
    """
    results: dict[str, StrategyTCOResult] = {}
    for strat in strategies:
        d = copy.copy(base_dist)
        d.activation_strategy = strat
        d.offload_granularity = None
        d.offload_dtype_bytes = None
        d.ds_cpu_checkpointing = False
        results[strat] = evaluate_strategy_tco(
            model, hw, d, cost, auto_provision_ddr=auto_provision_ddr
        )

    feasible_list = [res for res in results.values() if res.feasible]
    if feasible_list:
        best_tco = min(feasible_list, key=lambda x: x.total_training_tco_usd).strategy
        best_tput = max(feasible_list, key=lambda x: x.tokens_per_sec).strategy
    else:
        best_tco = "NONE_FEASIBLE"
        best_tput = "NONE_FEASIBLE"

    insights: list[str] = []
    base = results.get(baseline_strategy)
    if base and best_tco in results and best_tco != baseline_strategy:
        best = results[best_tco]
        tco_saved = base.total_training_tco_usd - best.total_training_tco_usd
        tco_saved_pct = (tco_saved / max(base.total_training_tco_usd, 1.0)) * 100.0
        mfu_delta = best.mfu_pct - base.mfu_pct
        days_saved = base.training_days - best.training_days
        insights.append(
            f"Best TCO strategy is '{best_tco}': saves ${tco_saved:,.0f} ({tco_saved_pct:+.1f}%) vs "
            f"'{baseline_strategy}', MFU {mfu_delta:+.2f}pp, training time {days_saved:+.1f} days."
        )
        if best.total_incremental_offload_cost_usd > 0:
            roi = (base.gpu_compute_cost_usd - best.gpu_compute_cost_usd) / best.total_incremental_offload_cost_usd
            insights.append(
                f"Offload ROI: ${best.total_incremental_offload_cost_usd:,.0f} incremental DDR+power+RAS cost "
                f"yields ${base.gpu_compute_cost_usd - best.gpu_compute_cost_usd:,.0f} GPU compute savings ({roi:.1f}x ROI)."
            )

    no_opt = results.get("no_opt")
    if no_opt and not no_opt.feasible:
        insights.append(
            f"Baseline 'no_opt' OOMs HBM ({no_opt.hbm_peak_gb:.1f} GB > {hw.gpu_hbm_gb:.0f} GB); "
            f"recomputation or DDR offloading is mandatory."
        )

    bf16_off = results.get("ddr_offload_bf16")
    fp8_off = results.get("ddr_offload_fp8")
    if bf16_off and fp8_off and bf16_off.report.step_slowdown_vs_base_pct > 3.0:
        insights.append(
            f"BF16 offload experiences {bf16_off.report.step_slowdown_vs_base_pct:.1f}% DMA stall "
            f"({bf16_off.report.primary_bottleneck}); FP8 offload cuts stall to "
            f"{fp8_off.report.step_slowdown_vs_base_pct:.1f}% and halves DDR capacity."
        )

    return StrategyComparisonReport(
        model_name=model.name,
        framework=base_dist.framework,
        hardware_name=hw.name,
        baseline_strategy=baseline_strategy,
        strategies=results,
        best_tco_strategy=best_tco,
        best_throughput_strategy=best_tput,
        summary_insights=insights,
    )

"""Layer-aware bandwidth profiling and adaptive offload/recompute throughput optimizer.

Jointly analyzes offload bandwidth requirements across:
  - Different accelerator & host-memory platforms (H100/H200/B200/GB200/CXL3)
  - Different distributed parallelism strategies (FSDP PP=1, Megatron PP>1, DeepSpeed, TP/CP/EP)
  - Heterogeneous Transformer layers (SWA/CSA/HCA in DeepSeek-V4, KDA/MLA in Kimi-K3, Dense/MoE in GLM-5.4)
  - Offload policies:
      1. `all_offload`: Offload all layers to DDR (observing exact per-layer bandwidth & stalls)
      2. `all_recomp`: Full activation checkpointing on all layers (zero DDR bandwidth baseline)
      3. `density_threshold`: Offload high-compute-density layers (`req_d2h <= avail_d2h`),
         recompute low-compute-density layers (`req_d2h > avail_d2h`)
      4. `adaptive_optimal`: Throughput-maximizing adaptive optimizer solving for the optimal
         per-layer mix of Keep-HBM / DDR-Offload / W13-Hybrid-Offload / Full-Recompute via
         knapsack compute-density ranking + Bresenham cross-layer DMA drain interleaving.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from ..catalog.hardware import clone_preset_hw
from ..catalog.models import clone_preset_model
from ..catalog.topologies import build_recommended_distributed_config
from ..core.constants import GIB, MB
from ..core.schemas import DistributedConfig, HardwareConfig, ModelConfig
from ..distributed.base import compute_pp_inflight_and_bubble
from ..tracing.stream_simulator import (
    LayerAction,
    TraceOffloadReport,
    simulate_trace_offload,
)
from ..tracing.symbolic_tracer import trace_symbolic_dryrun
from ..tracing.trace_ir import ExecutionTrace


@dataclass
class LayerBandwidthProfile:
    """Per-layer compute density and offload bandwidth profile observed under All-Layer Offload."""

    layer_idx: int
    layer_type: str
    fwd_flops_g: float
    saved_act_mb: float
    offload_act_mb: float
    compute_density_gflops_per_mb: float
    fwd_window_ms: float
    bwd_window_ms: float
    recompute_cost_ms: float
    req_d2h_bw_gb_s: float
    req_h2d_bw_gb_s: float
    avail_d2h_bw_gb_s: float
    bw_margin_gb_s: float
    offload_value_ms_per_gb: float
    hideable_in_isolation: bool


@dataclass
class PolicyEvaluationResult:
    """Exact 3-stream simulation result for one concrete per-layer offload/recompute policy."""

    policy_name: str
    keep_hbm_layers: int
    offload_layers: int
    w13_recomp_offload_layers: int
    recomp_layers: int
    total_layers: int
    keep_hbm_pct: float
    offload_pct: float
    w13_hybrid_pct: float
    recomp_pct: float
    hbm_peak_gb: float
    hbm_feasible: bool
    req_ddr_cap_per_node_gb: float
    ddr_feasible: bool
    avg_d2h_bw_per_gpu_gb_s: float
    peak_d2h_bw_per_gpu_gb_s: float
    avail_d2h_bw_per_gpu_gb_s: float
    avg_write_gb_s_per_gpu: float
    microbatch_wall_ms: float
    total_compute_ms: float
    total_exposed_comm_ms: float
    total_exposed_dma_stall_ms: float
    overlap_ratio_pct: float
    tokens_per_sec: float
    mfu_pct: float
    speedup_vs_all_offload_pct: float = 0.0
    speedup_vs_all_recomp_pct: float = 0.0
    layer_actions: dict[int, LayerAction] = field(default_factory=dict)
    action_by_layer_type: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass
class AdaptiveRatioPoint:
    """One sampled point on the Offload-vs-Recompute Ratio vs. Throughput Pareto trade-off curve."""

    target_offload_ratio_pct: float
    actual_offload_pct: float
    actual_recomp_pct: float
    actual_keep_hbm_pct: float
    mode: str
    microbatch_wall_ms: float
    tokens_per_sec: float
    mfu_pct: float
    hbm_peak_gb: float
    req_ddr_cap_per_node_gb: float
    exposed_dma_stall_ms: float
    feasible: bool


@dataclass
class AdaptiveOffloadReport:
    """Complete per-layer bandwidth analysis and adaptive offload/recompute optimization report."""

    model_name: str
    hardware_name: str
    gpu_name: str
    interconnect_type: str
    framework: str
    topology_summary: str
    compute_dtype: str
    offload_dtype: str
    hbm_budget_gb: float
    ddr_budget_node_gb: float
    respect_ddr_capacity: bool
    avail_d2h_bw_per_gpu_gb_s: float
    avail_h2d_bw_per_gpu_gb_s: float
    layer_profiles: list[LayerBandwidthProfile] = field(default_factory=list)
    layer_type_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    policies: dict[str, PolicyEvaluationResult] = field(default_factory=dict)
    ratio_curve: list[AdaptiveRatioPoint] = field(default_factory=list)
    insights: list[str] = field(default_factory=list)


@dataclass
class BandwidthMatrixRow:
    """Compact summary row for cross-chip × cross-parallelism × policy comparison tables."""

    model_key: str
    model_name: str
    hw_key: str
    gpu_name: str
    interconnect_type: str
    framework: str
    topology: str
    offload_dtype: str
    avail_d2h_gb_s: float
    all_off_peak_d2h_gb_s: float
    all_off_avg_d2h_gb_s: float
    all_off_mfu_pct: float
    all_off_stall_ms: float
    all_recomp_mfu_pct: float
    density_thresh_offload_pct: float
    density_thresh_mfu_pct: float
    adaptive_keep_hbm_pct: float
    adaptive_offload_pct: float
    adaptive_w13_hybrid_pct: float
    adaptive_recomp_pct: float
    adaptive_mfu_pct: float
    adaptive_hbm_gb: float
    adaptive_node_ddr_gb: float
    adaptive_vs_all_off_pct: float
    adaptive_vs_all_recomp_pct: float


def _ensure_offload_dist(dist: DistributedConfig) -> DistributedConfig:
    """Ensure `dist` carries a concrete offload dtype while preserving user precision choices."""
    d = copy.deepcopy(dist)
    if not d.resolved_offload_enabled:
        d.activation_strategy = "ddr_offload_fp8" if d.resolved_activation_dtype_name == "fp8" else "ddr_offload_bf16"
    return d


def _compute_throughput_and_mfu(
    trace: ExecutionTrace,
    sim: TraceOffloadReport,
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> tuple[float, float]:
    """Compute cluster tokens/s and useful MFU (%) strictly monotonic with `1 / microbatch_wall_ms`."""
    _, pp_bubble, _ = compute_pp_inflight_and_bubble(
        trace.pp_size, trace.grad_accum_steps, dist.pp_schedule, dist.virtual_pipeline_stages
    )
    step_wall_s = ((sim.microbatch_wall_ms * trace.grad_accum_steps) / max(1.0 - pp_bubble, 0.05)) / 1000.0
    tokens_per_step = float(model.global_batch_size * model.seq_len)
    tps = tokens_per_step / max(step_wall_s, 1e-6)

    traced_mb_flops = sum(
        op.flops for ly in trace.layers for op in (*ly.forward_ops, *ly.backward_ops)
    )
    useful_step_flops = traced_mb_flops * trace.grad_accum_steps
    peak_flops_per_s = hw.peak_tflops_for_precision(dist.compute_dtype) * 1e12
    mfu = (useful_step_flops / max(step_wall_s, 1e-6)) / max(peak_flops_per_s, 1e-6) * 100.0
    return tps, mfu


def _evaluate_policy(
    policy_name: str,
    layer_actions: dict[int, LayerAction],
    trace: ExecutionTrace,
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    *,
    hbm_budget_gb: float,
    ddr_budget_node_gb: float,
    respect_ddr_capacity: bool,
) -> tuple[PolicyEvaluationResult, TraceOffloadReport]:
    sim = simulate_trace_offload(trace, hw, dist, layer_policies=layer_actions)
    tps, mfu = _compute_throughput_and_mfu(trace, sim, model, hw, dist)

    n_tot = max(1, len(trace.layers))
    n_keep = sum(1 for a in layer_actions.values() if a == "keep_hbm")
    n_off = sum(1 for a in layer_actions.values() if a == "offload_ddr")
    n_w13 = sum(1 for a in layer_actions.values() if a == "recomp_w13_offload")
    n_rec = sum(1 for a in layer_actions.values() if a in ("recomp_full", "recomp_selective"))

    by_type: dict[str, dict[str, int]] = {}
    for ly in trace.layers:
        act = layer_actions.get(ly.layer_idx, "offload_ddr")
        bucket = by_type.setdefault(ly.layer_type, {})
        bucket[act] = bucket.get(act, 0) + 1

    hbm_ok = sim.hbm_peak_with_offload_gb <= hbm_budget_gb + 1e-6
    ddr_ok = (not respect_ddr_capacity) or (sim.req_ddr_cap_per_node_gb <= ddr_budget_node_gb + 1e-6)

    res = PolicyEvaluationResult(
        policy_name=policy_name,
        keep_hbm_layers=n_keep,
        offload_layers=n_off,
        w13_recomp_offload_layers=n_w13,
        recomp_layers=n_rec,
        total_layers=len(trace.layers),
        keep_hbm_pct=(n_keep / float(n_tot)) * 100.0,
        offload_pct=((n_off + n_w13) / float(n_tot)) * 100.0,
        w13_hybrid_pct=(n_w13 / float(n_tot)) * 100.0,
        recomp_pct=(n_rec / float(n_tot)) * 100.0,
        hbm_peak_gb=sim.hbm_peak_with_offload_gb,
        hbm_feasible=hbm_ok,
        req_ddr_cap_per_node_gb=sim.req_ddr_cap_per_node_gb,
        ddr_feasible=ddr_ok,
        avg_d2h_bw_per_gpu_gb_s=sim.avg_d2h_bw_per_gpu_gb_s,
        peak_d2h_bw_per_gpu_gb_s=sim.peak_d2h_bw_per_gpu_gb_s,
        avail_d2h_bw_per_gpu_gb_s=sim.avail_d2h_bw_per_gpu_gb_s,
        avg_write_gb_s_per_gpu=sim.avg_write_gb_s_per_gpu,
        microbatch_wall_ms=sim.microbatch_wall_ms,
        total_compute_ms=sim.total_compute_ms,
        total_exposed_comm_ms=sim.total_exposed_comm_ms,
        total_exposed_dma_stall_ms=sim.total_exposed_dma_stall_ms,
        overlap_ratio_pct=sim.overlap_ratio_pct,
        tokens_per_sec=tps,
        mfu_pct=mfu,
        layer_actions=dict(layer_actions),
        action_by_layer_type=by_type,
    )
    return res, sim


def _bresenham_select(ordered_indices: list[int], count: int) -> set[int]:
    """Select `count` evenly spaced items from `ordered_indices` to maximize cross-layer DMA drain."""
    n = len(ordered_indices)
    if count <= 0 or n == 0:
        return set()
    if count >= n:
        return set(ordered_indices)
    chosen: set[int] = set()
    # Bresenham accumulator ensures maximum temporal spread between offloaded & recomputed layers
    acc = n // 2
    for idx in ordered_indices:
        acc += count
        if acc >= n:
            acc -= n
            chosen.add(idx)
            if len(chosen) == count:
                break
    return chosen


def _build_density_interleaved_policy(
    profiles: list[LayerBandwidthProfile],
    num_offload: int,
    off_action: LayerAction,
) -> dict[int, LayerAction]:
    """Assign top-`num_offload` highest compute-density layers to `off_action` with Bresenham interleaving."""
    if num_offload <= 0:
        return {p.layer_idx: "recomp_full" for p in profiles}
    if num_offload >= len(profiles):
        return {p.layer_idx: off_action for p in profiles}

    # Group layers into compute-density tiers (within 3% of tier anchor value) sorted descending
    sorted_by_val = sorted(
        profiles,
        key=lambda p: (round(p.offload_value_ms_per_gb, 4), p.compute_density_gflops_per_mb),
        reverse=True,
    )
    tiers: list[list[LayerBandwidthProfile]] = []
    for p in sorted_by_val:
        if not tiers:
            tiers.append([p])
            continue
        anchor = tiers[-1][0].offload_value_ms_per_gb
        if anchor > 0 and abs(p.offload_value_ms_per_gb - anchor) / anchor <= 0.03:
            tiers[-1].append(p)
        else:
            tiers.append([p])

    policy: dict[int, LayerAction] = {p.layer_idx: "recomp_full" for p in profiles}
    remaining = num_offload
    for tier in tiers:
        if remaining <= 0:
            break
        # Order within equal-density tier by execution order so Bresenham interleaves evenly across time
        tier_ordered = [p.layer_idx for p in sorted(tier, key=lambda x: x.layer_idx)]
        if remaining >= len(tier_ordered):
            for lidx in tier_ordered:
                policy[lidx] = off_action
            remaining -= len(tier_ordered)
        else:
            picked = _bresenham_select(tier_ordered, remaining)
            for lidx in picked:
                policy[lidx] = off_action
            remaining = 0
    return policy


def _augment_with_keep_hbm_headroom(
    base_policy: dict[int, LayerAction],
    profiles: list[LayerBandwidthProfile],
    trace: ExecutionTrace,
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    *,
    hbm_budget_gb: float,
    ddr_budget_node_gb: float,
    respect_ddr_capacity: bool,
) -> dict[int, LayerAction]:
    """Upgrade recomputed or high-BW-pressure layers to `keep_hbm` while respecting `hbm_budget_gb`."""
    policy = dict(base_policy)
    res, sim = _evaluate_policy(
        "probe", policy, trace, model, hw, dist,
        hbm_budget_gb=hbm_budget_gb, ddr_budget_node_gb=ddr_budget_node_gb,
        respect_ddr_capacity=respect_ddr_capacity,
    )
    if not res.hbm_feasible:
        return policy

    inflight = trace.in_flight_microbatches_peak
    by_idx = {p.layer_idx: p for p in profiles}
    spare_gb = hbm_budget_gb - sim.hbm_peak_with_offload_gb
    if spare_gb <= 0.5:
        return policy

    # 1) First upgrade recomputed layers with highest recompute-ms saved per GB of HBM consumed
    recomp_candidates = [
        p for p in profiles if policy.get(p.layer_idx) in ("recomp_full", "recomp_selective")
    ]
    recomp_candidates.sort(
        key=lambda p: p.recompute_cost_ms / max((p.saved_act_mb / 1024.0) * inflight, 1e-4),
        reverse=True,
    )
    for p in recomp_candidates:
        est_delta_gb = (p.saved_act_mb * MB * inflight) / GIB
        if est_delta_gb <= spare_gb * 0.98:
            trial = dict(policy)
            trial[p.layer_idx] = "keep_hbm"
            t_res, _ = _evaluate_policy(
                "probe", trial, trace, model, hw, dist,
                hbm_budget_gb=hbm_budget_gb, ddr_budget_node_gb=ddr_budget_node_gb,
                respect_ddr_capacity=respect_ddr_capacity,
            )
            if t_res.hbm_feasible and t_res.microbatch_wall_ms < res.microbatch_wall_ms:
                policy = trial
                res = t_res
                spare_gb = hbm_budget_gb - res.hbm_peak_gb
                if spare_gb <= 0.5:
                    return policy

    # 2) Next, if DMA stall remains (or DDR exceeds budget), upgrade worst-BW offloaded layers to keep_hbm
    if res.total_exposed_dma_stall_ms > 0.05 or not res.ddr_feasible:
        off_candidates = [
            by_idx[lidx]
            for lidx, act in policy.items()
            if act in ("offload_ddr", "recomp_w13_offload")
        ]
        # Highest required D2H bandwidth (lowest compute density) first -> eliminates worst PCIe spikes!
        off_candidates.sort(key=lambda p: p.req_d2h_bw_gb_s, reverse=True)
        for p in off_candidates:
            est_delta_gb = (p.saved_act_mb * MB * inflight) / GIB
            if est_delta_gb <= spare_gb * 0.98:
                trial = dict(policy)
                trial[p.layer_idx] = "keep_hbm"
                t_res, _ = _evaluate_policy(
                    "probe", trial, trace, model, hw, dist,
                    hbm_budget_gb=hbm_budget_gb, ddr_budget_node_gb=ddr_budget_node_gb,
                    respect_ddr_capacity=respect_ddr_capacity,
                )
                if t_res.hbm_feasible and (
                    t_res.microbatch_wall_ms <= res.microbatch_wall_ms + 1e-6
                    or (not res.ddr_feasible and t_res.ddr_feasible)
                ):
                    policy = trial
                    res = t_res
                    spare_gb = hbm_budget_gb - res.hbm_peak_gb
                    if spare_gb <= 0.5 or (res.total_exposed_dma_stall_ms <= 0.01 and res.ddr_feasible):
                        break

    return policy


def profile_layer_bandwidth_and_density(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    *,
    trace: ExecutionTrace | None = None,
) -> tuple[ExecutionTrace, TraceOffloadReport, list[LayerBandwidthProfile], dict[str, dict[str, float]]]:
    """Run All-Layer Offload trace simulation and return per-layer bandwidth & compute-density profiles."""
    off_dist = _ensure_offload_dist(dist)
    tr = trace if trace is not None else trace_symbolic_dryrun(model, hw, off_dist, calibrate_timing=True)
    all_off_actions: dict[int, LayerAction] = {ly.layer_idx: "offload_ddr" for ly in tr.layers}
    sim = simulate_trace_offload(tr, hw, off_dist, layer_policies=all_off_actions)

    profiles: list[LayerBandwidthProfile] = []
    for sm in sim.layer_summaries:
        off_gb = max(sm.offload_act_mb / 1000.0, 1e-6)
        off_val = sm.recompute_cost_ms / off_gb
        profiles.append(
            LayerBandwidthProfile(
                layer_idx=sm.layer_idx,
                layer_type=sm.layer_type,
                fwd_flops_g=sm.fwd_flops_g,
                saved_act_mb=sm.saved_act_mb,
                offload_act_mb=sm.offload_act_mb,
                compute_density_gflops_per_mb=sm.compute_density_gflops_per_mb,
                fwd_window_ms=sm.fwd_compute_ms + sm.fwd_exposed_comm_ms,
                bwd_window_ms=sm.bwd_compute_ms + sm.bwd_exposed_comm_ms,
                recompute_cost_ms=sm.recompute_cost_ms,
                req_d2h_bw_gb_s=sm.req_d2h_bw_gb_s,
                req_h2d_bw_gb_s=sm.req_h2d_bw_gb_s,
                avail_d2h_bw_gb_s=sim.avail_d2h_bw_per_gpu_gb_s,
                bw_margin_gb_s=sim.avail_d2h_bw_per_gpu_gb_s - sm.req_d2h_bw_gb_s,
                offload_value_ms_per_gb=off_val,
                hideable_in_isolation=(sm.req_d2h_bw_gb_s <= sim.avail_d2h_bw_per_gpu_gb_s + 1e-6),
            )
        )

    # Aggregate per layer_type summary
    grouped: dict[str, list[LayerBandwidthProfile]] = {}
    for p in profiles:
        grouped.setdefault(p.layer_type, []).append(p)
    type_summary: dict[str, dict[str, float]] = {}
    for ltype, items in grouped.items():
        n = float(len(items))
        type_summary[ltype] = {
            "layer_count": n,
            "mean_fwd_flops_g": round(sum(x.fwd_flops_g for x in items) / n, 1),
            "mean_offload_mb": round(sum(x.offload_act_mb for x in items) / n, 1),
            "mean_compute_density_gflops_per_mb": round(
                sum(x.compute_density_gflops_per_mb for x in items) / n, 2
            ),
            "mean_req_d2h_gb_s": round(sum(x.req_d2h_bw_gb_s for x in items) / n, 1),
            "peak_req_d2h_gb_s": round(max(x.req_d2h_bw_gb_s for x in items), 1),
            "mean_recompute_cost_ms": round(sum(x.recompute_cost_ms for x in items) / n, 2),
            "mean_offload_value_ms_per_gb": round(sum(x.offload_value_ms_per_gb for x in items) / n, 2),
            "hideable_pct": round(100.0 * sum(1 for x in items if x.hideable_in_isolation) / n, 1),
        }

    return tr, sim, profiles, type_summary


def optimize_adaptive_offload_recompute(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    *,
    trace: ExecutionTrace | None = None,
    hbm_utilization_cap: float = 0.92,
    respect_ddr_capacity: bool = False,
    allow_keep_hbm: bool = True,
    allow_w13_hybrid: bool = True,
    num_curve_steps: int = 20,
) -> AdaptiveOffloadReport:
    """Compare All-Offload, All-Recomp, Compute-Density Threshold, and Adaptive Optimal policies."""
    off_dist = _ensure_offload_dist(dist)
    tr, sim_all_off, profiles, type_summary = profile_layer_bandwidth_and_density(
        model, hw, off_dist, trace=trace
    )
    hbm_budget = hw.gpu_hbm_gb * hbm_utilization_cap
    ddr_budget = hw.ddr_capacity_per_node_gb
    n_layers = len(profiles)

    # 1. Policy: All-Layer Offload
    act_all_off: dict[int, LayerAction] = {p.layer_idx: "offload_ddr" for p in profiles}
    res_all_off, _ = _evaluate_policy(
        "all_offload", act_all_off, tr, model, hw, off_dist,
        hbm_budget_gb=hbm_budget, ddr_budget_node_gb=ddr_budget, respect_ddr_capacity=respect_ddr_capacity,
    )

    # 2. Policy: All-Layer Full Recomputation
    act_all_rec: dict[int, LayerAction] = {p.layer_idx: "recomp_full" for p in profiles}
    res_all_rec, _ = _evaluate_policy(
        "all_recomp", act_all_rec, tr, model, hw, off_dist,
        hbm_budget_gb=hbm_budget, ddr_budget_node_gb=ddr_budget, respect_ddr_capacity=respect_ddr_capacity,
    )

    # 3. Policy: Compute-Density Threshold (offload hideable high-density layers, recompute low-density layers)
    act_thresh: dict[int, LayerAction] = {
        p.layer_idx: ("offload_ddr" if p.hideable_in_isolation else "recomp_full")
        for p in profiles
    }
    res_thresh, _ = _evaluate_policy(
        "density_threshold", act_thresh, tr, model, hw, off_dist,
        hbm_budget_gb=hbm_budget, ddr_budget_node_gb=ddr_budget, respect_ddr_capacity=respect_ddr_capacity,
    )
    if respect_ddr_capacity and not res_thresh.ddr_feasible:
        # Demote lowest-density offloaded layers to recompute until DDR budget fits
        off_sorted = sorted(
            [p for p in profiles if act_thresh[p.layer_idx] == "offload_ddr"],
            key=lambda p: p.offload_value_ms_per_gb,
        )
        for p in off_sorted:
            act_thresh[p.layer_idx] = "recomp_full"
            res_thresh, _ = _evaluate_policy(
                "density_threshold", act_thresh, tr, model, hw, off_dist,
                hbm_budget_gb=hbm_budget, ddr_budget_node_gb=ddr_budget, respect_ddr_capacity=respect_ddr_capacity,
            )
            if res_thresh.ddr_feasible:
                break

    # 4. Policy: Adaptive Throughput-Maximizing Optimizer (Ratio Sweep + Density Ranking + Interleaving + HBM Headroom)
    candidate_ks: set[int] = {0, n_layers}
    for step in range(1, num_curve_steps):
        candidate_ks.add(int(round(n_layers * (step / float(num_curve_steps)))))
    # Include exact layer-type count boundaries (e.g. all CSA, all MLA, all MoE)
    cum = 0
    for info in sorted(
        type_summary.values(),
        key=lambda d: d["mean_offload_value_ms_per_gb"],
        reverse=True,
    ):
        cum += int(info["layer_count"])
        candidate_ks.add(min(n_layers, cum))
    sorted_ks = sorted(candidate_ks)

    ratio_curve: list[AdaptiveRatioPoint] = []
    best_res: PolicyEvaluationResult | None = None

    def _consider(cand_res: PolicyEvaluationResult) -> None:
        nonlocal best_res
        cand_ok = cand_res.hbm_feasible and cand_res.ddr_feasible
        if best_res is None:
            best_res = cand_res
            return
        best_ok = best_res.hbm_feasible and best_res.ddr_feasible
        if cand_ok and not best_ok:
            best_res = cand_res
        elif cand_ok == best_ok:
            if cand_res.microbatch_wall_ms < best_res.microbatch_wall_ms - 1e-6:
                best_res = cand_res
            elif (
                abs(cand_res.microbatch_wall_ms - best_res.microbatch_wall_ms) <= 1e-6
                and cand_res.req_ddr_cap_per_node_gb < best_res.req_ddr_cap_per_node_gb
            ):
                best_res = cand_res

    modes: list[tuple[str, LayerAction]] = [("pure_offload_vs_recomp", "offload_ddr")]
    if allow_w13_hybrid and model.num_experts > 1:
        modes.append(("w13_hybrid_vs_recomp", "recomp_w13_offload"))

    best_base_by_mode: dict[str, PolicyEvaluationResult] = {}
    for mode_name, off_action in modes:
        for k in sorted_ks:
            cand_actions = _build_density_interleaved_policy(profiles, k, off_action)
            c_res, _ = _evaluate_policy(
                "adaptive_candidate", cand_actions, tr, model, hw, off_dist,
                hbm_budget_gb=hbm_budget, ddr_budget_node_gb=ddr_budget,
                respect_ddr_capacity=respect_ddr_capacity,
            )
            if mode_name == "pure_offload_vs_recomp":
                ratio_curve.append(
                    AdaptiveRatioPoint(
                        target_offload_ratio_pct=round((k / float(max(1, n_layers))) * 100.0, 1),
                        actual_offload_pct=round(c_res.offload_pct, 1),
                        actual_recomp_pct=round(c_res.recomp_pct, 1),
                        actual_keep_hbm_pct=round(c_res.keep_hbm_pct, 1),
                        mode=mode_name,
                        microbatch_wall_ms=round(c_res.microbatch_wall_ms, 2),
                        tokens_per_sec=round(c_res.tokens_per_sec, 1),
                        mfu_pct=round(c_res.mfu_pct, 2),
                        hbm_peak_gb=round(c_res.hbm_peak_gb, 1),
                        req_ddr_cap_per_node_gb=round(c_res.req_ddr_cap_per_node_gb, 0),
                        exposed_dma_stall_ms=round(c_res.total_exposed_dma_stall_ms, 2),
                        feasible=c_res.hbm_feasible and c_res.ddr_feasible,
                    )
                )
            _consider(c_res)
            prev_m = best_base_by_mode.get(mode_name)
            if prev_m is None or (
                (c_res.hbm_feasible and c_res.ddr_feasible)
                and (
                    not (prev_m.hbm_feasible and prev_m.ddr_feasible)
                    or c_res.microbatch_wall_ms < prev_m.microbatch_wall_ms
                )
            ):
                best_base_by_mode[mode_name] = c_res

    # Optional HBM headroom upgrade pass (`keep_hbm`) on the top base schedules + all_recomp + all_offload
    if allow_keep_hbm:
        seeds: list[dict[int, LayerAction]] = [act_all_rec, act_all_off, act_thresh]
        for bres in best_base_by_mode.values():
            seeds.append(bres.layer_actions)
        for seed in seeds:
            aug_actions = _augment_with_keep_hbm_headroom(
                seed, profiles, tr, model, hw, off_dist,
                hbm_budget_gb=hbm_budget, ddr_budget_node_gb=ddr_budget,
                respect_ddr_capacity=respect_ddr_capacity,
            )
            aug_res, _ = _evaluate_policy(
                "adaptive_optimal", aug_actions, tr, model, hw, off_dist,
                hbm_budget_gb=hbm_budget, ddr_budget_node_gb=ddr_budget,
                respect_ddr_capacity=respect_ddr_capacity,
            )
            _consider(aug_res)

    assert best_res is not None
    best_res.policy_name = "adaptive_optimal"

    policies: dict[str, PolicyEvaluationResult] = {
        "all_offload": res_all_off,
        "all_recomp": res_all_rec,
        "density_threshold": res_thresh,
        "adaptive_optimal": best_res,
    }

    # Compute relative throughput speedups vs both pure baselines
    for p_res in policies.values():
        p_res.speedup_vs_all_offload_pct = (
            (p_res.tokens_per_sec / max(res_all_off.tokens_per_sec, 1e-6) - 1.0) * 100.0
        )
        p_res.speedup_vs_all_recomp_pct = (
            (p_res.tokens_per_sec / max(res_all_rec.tokens_per_sec, 1e-6) - 1.0) * 100.0
        )

    # Generate actionable architectural insights
    insights: list[str] = []
    if len(type_summary) > 1:
        hi_t = max(type_summary.items(), key=lambda kv: kv[1]["mean_compute_density_gflops_per_mb"])
        lo_t = min(type_summary.items(), key=lambda kv: kv[1]["mean_compute_density_gflops_per_mb"])
        insights.append(
            f"Layer heterogeneity: `{hi_t[0]}` has highest compute density "
            f"({hi_t[1]['mean_compute_density_gflops_per_mb']:.1f} GFLOPs/MB, D2H={hi_t[1]['mean_req_d2h_gb_s']:.1f} GB/s) "
            f"vs `{lo_t[0]}` ({lo_t[1]['mean_compute_density_gflops_per_mb']:.1f} GFLOPs/MB, D2H={lo_t[1]['mean_req_d2h_gb_s']:.1f} GB/s)."
        )
    insights.append(
        f"Adaptive optimal split: Keep-HBM={best_res.keep_hbm_pct:.1f}% ({best_res.keep_hbm_layers}L) | "
        f"DDR-Offload={best_res.offload_pct:.1f}% ({best_res.offload_layers + best_res.w13_recomp_offload_layers}L"
        f"{f', incl {best_res.w13_recomp_offload_layers}L w13-hybrid' if best_res.w13_recomp_offload_layers else ''}) | "
        f"Recompute={best_res.recomp_pct:.1f}% ({best_res.recomp_layers}L) -> MFU={best_res.mfu_pct:.2f}% "
        f"({best_res.speedup_vs_all_offload_pct:+.2f}% vs All-Offload, {best_res.speedup_vs_all_recomp_pct:+.2f}% vs All-Recomp)."
    )
    if res_all_off.total_exposed_dma_stall_ms > 1.0 and best_res.total_exposed_dma_stall_ms < res_all_off.total_exposed_dma_stall_ms * 0.5:
        insights.append(
            f"Cross-layer DMA drain eliminated {res_all_off.total_exposed_dma_stall_ms - best_res.total_exposed_dma_stall_ms:.1f} ms "
            f"of PCIe/DDR stall per microbatch ({res_all_off.total_exposed_dma_stall_ms:.1f}ms -> {best_res.total_exposed_dma_stall_ms:.1f}ms)."
        )

    topo_str = f"TP{tr.tp_size}/PP{tr.pp_size}/CP{tr.cp_size}/EP{tr.ep_size}"
    return AdaptiveOffloadReport(
        model_name=model.name,
        hardware_name=hw.name,
        gpu_name=hw.gpu_name,
        interconnect_type=hw.interconnect_type,
        framework=off_dist.framework,
        topology_summary=topo_str,
        compute_dtype=off_dist.compute_dtype,
        offload_dtype=off_dist.resolved_activation_dtype_name,
        hbm_budget_gb=hbm_budget,
        ddr_budget_node_gb=ddr_budget,
        respect_ddr_capacity=respect_ddr_capacity,
        avail_d2h_bw_per_gpu_gb_s=sim_all_off.avail_d2h_bw_per_gpu_gb_s,
        avail_h2d_bw_per_gpu_gb_s=sim_all_off.avail_h2d_bw_per_gpu_gb_s,
        layer_profiles=profiles,
        layer_type_summary=type_summary,
        policies=policies,
        ratio_curve=ratio_curve,
        insights=insights,
    )


def analyze_bandwidth_matrix(
    model_keys: tuple[str, ...] = ("kimi_k3", "deepseek_v4_pro", "deepseek_v4_flash", "glm_54"),
    hw_keys: tuple[str, ...] = (
        "h100_pcie5_ddr5_5600",
        "h200_pcie5_ddr5_6400",
        "b200_pcie6_mrdimm8800",
        "gb200_nvl_c2c_lpddr5x",
    ),
    frameworks: tuple[str, ...] = ("fsdp", "megatron"),
    *,
    seq_len: int = 32768,
    num_nodes: int = 32,
    offload_strategy: str = "ddr_offload_fp8",
    compute_dtype: str = "bf16",
    respect_ddr_capacity: bool = False,
    allow_keep_hbm: bool = True,
) -> list[BandwidthMatrixRow]:
    """Run multi-dimensional (Chips × Parallelism × Models × Policies) bandwidth & adaptive optimization matrix."""
    rows: list[BandwidthMatrixRow] = []
    for mkey in model_keys:
        model = clone_preset_model(mkey, seq_len=seq_len)
        for hw_key in hw_keys:
            hw = clone_preset_hw(hw_key, num_nodes=num_nodes)
            for fw in frameworks:
                dist = build_recommended_distributed_config(mkey, fw, hw.total_gpus)
                dist.activation_strategy = offload_strategy
                dist.compute_dtype = compute_dtype
                rep = optimize_adaptive_offload_recompute(
                    model,
                    hw,
                    dist,
                    respect_ddr_capacity=respect_ddr_capacity,
                    allow_keep_hbm=allow_keep_hbm,
                    num_curve_steps=16,
                )
                p_off = rep.policies["all_offload"]
                p_rec = rep.policies["all_recomp"]
                p_thr = rep.policies["density_threshold"]
                p_adp = rep.policies["adaptive_optimal"]
                rows.append(
                    BandwidthMatrixRow(
                        model_key=mkey,
                        model_name=model.name,
                        hw_key=hw_key,
                        gpu_name=hw.gpu_name,
                        interconnect_type=hw.interconnect_type,
                        framework=fw.upper(),
                        topology=rep.topology_summary,
                        offload_dtype=rep.offload_dtype.upper(),
                        avail_d2h_gb_s=rep.avail_d2h_bw_per_gpu_gb_s,
                        all_off_peak_d2h_gb_s=p_off.peak_d2h_bw_per_gpu_gb_s,
                        all_off_avg_d2h_gb_s=p_off.avg_d2h_bw_per_gpu_gb_s,
                        all_off_mfu_pct=p_off.mfu_pct,
                        all_off_stall_ms=p_off.total_exposed_dma_stall_ms,
                        all_recomp_mfu_pct=p_rec.mfu_pct,
                        density_thresh_offload_pct=p_thr.offload_pct,
                        density_thresh_mfu_pct=p_thr.mfu_pct,
                        adaptive_keep_hbm_pct=p_adp.keep_hbm_pct,
                        adaptive_offload_pct=p_adp.offload_pct,
                        adaptive_w13_hybrid_pct=p_adp.w13_hybrid_pct,
                        adaptive_recomp_pct=p_adp.recomp_pct,
                        adaptive_mfu_pct=p_adp.mfu_pct,
                        adaptive_hbm_gb=p_adp.hbm_peak_gb,
                        adaptive_node_ddr_gb=p_adp.req_ddr_cap_per_node_gb,
                        adaptive_vs_all_off_pct=p_adp.speedup_vs_all_offload_pct,
                        adaptive_vs_all_recomp_pct=p_adp.speedup_vs_all_recomp_pct,
                    )
                )
    return rows

"""Panoramic multi-model x multi-GPU x compute/activation precision sweep & Pareto frontier engine.

Produces the structured benchmark dataset powering both CLI panoramic analysis and the
InferenceX-style interactive activation-offload performance dashboard.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ..catalog import (
    build_recommended_distributed_config,
    clone_preset_hw,
    clone_preset_model,
    get_default_cost_config,
)
from ..core.constants import FRONTIER_MODEL_KEYS
from ..core.schemas import (
    ActivationPrecision,
    ActivationStrategy,
    ComputePrecision,
    FrameworkType,
)
from .cost_benefit import evaluate_strategy_tco

DEFAULT_PANORAMA_HW_KEYS: tuple[str, ...] = (
    "h200_pcie5_ddr5_6400",
    "custom_4000t_pcie6_mrdimm",
    "b200_pcie6_mrdimm8800",
    "gb200_nvl_c2c_lpddr5x",
)

DEFAULT_PANORAMA_FRAMEWORKS: tuple[FrameworkType, ...] = (
    "megatron",
    "fsdp",
    "deepspeed",
)

# (strategy, compute_dtype, activation_dtype, display_label)
DEFAULT_PRECISION_RECIPES: tuple[
    tuple[ActivationStrategy, ComputePrecision, ActivationPrecision, str], ...
] = (
    ("full_ac", "bf16", "bf16", "BF16 Comp · Full-AC"),
    ("full_ac", "fp8", "bf16", "FP8 Comp · Full-AC"),
    ("full_ac", "fp4", "bf16", "FP4 Comp · Full-AC"),
    ("selective_ac", "bf16", "bf16", "BF16 Comp · Sel-AC"),
    ("selective_ac", "fp8", "bf16", "FP8 Comp · Sel-AC"),
    ("ddr_offload_bf16", "bf16", "bf16", "BF16 Comp · BF16 Offload"),
    ("ddr_offload_fp8", "bf16", "fp8", "BF16 Comp · FP8 Offload"),
    ("ddr_offload_fp4", "bf16", "fp4", "BF16 Comp · FP4 Offload"),
    ("ddr_offload_bf16", "fp8", "bf16", "FP8 Comp · BF16 Offload"),
    ("ddr_offload_fp8", "fp8", "fp8", "FP8 Comp · FP8 Offload"),
    ("ddr_offload_fp4", "fp8", "fp4", "FP8 Comp · FP4 Offload"),
    ("ddr_offload_fp8", "fp4", "fp8", "FP4 Comp · FP8 Offload"),
    ("ddr_offload_fp4", "fp4", "fp4", "FP4 Comp · FP4 Offload"),
    ("hybrid_sac_offload", "fp8", "fp8", "FP8 Comp · Hybrid SAC+FP8"),
    ("hybrid_sac_offload", "fp4", "fp4", "FP4 Comp · Hybrid SAC+FP4"),
)


@dataclass
class PanoramaPoint:
    """Single evaluated configuration point in the multi-dimensional offload performance space."""

    model_key: str
    model_label: str
    total_params_b: float
    active_params_b: float
    hw_key: str
    hw_short: str
    gpu_name: str
    interconnect_type: str
    ddr_type: str
    framework: str
    strategy: str
    compute_dtype: str
    activation_dtype: str
    recipe_label: str
    gpu_peak_tflops: float
    gpu_hbm_gb: float
    feasible: bool
    hbm_peak_gb: float
    hbm_saved_gb: float
    req_ddr_gpu_gb: float
    req_ddr_node_gb: float
    rec_node_ddr_gb: int
    # Explicit Read vs Write BW & Average Data Rate & Per-Write Size
    peak_write_bw_gpu: float
    peak_read_bw_gpu: float
    avail_write_bw_gpu: float
    avail_read_bw_gpu: float
    avg_write_gb_s_gpu: float
    avg_read_gb_s_gpu: float
    avg_write_gb_s_node: float
    avg_read_gb_s_node: float
    write_size_layer_mb: float
    read_size_layer_mb: float
    avg_write_tensor_mb: float
    writes_per_sec_gpu: float
    rw_asymmetry: float
    write_bw_util_pct: float
    read_bw_util_pct: float
    node_tbw_day: float
    # Performance & TCO
    bottleneck: str
    overlap_pct: float
    slowdown_pct: float
    mfu_pct: float
    tokens_per_sec_cluster: float
    tokens_per_sec_per_gpu: float
    training_days: float
    gpu_compute_cost_m: float
    ddr_capex_k: float
    power_opex_k: float
    ras_risk_k: float
    stall_cost_k: float
    recomp_cost_k: float
    total_incr_cost_k: float
    total_tco_m: float
    cost_per_mtok: float
    speedup_vs_full_ac: float = 1.0
    tco_save_vs_full_ac_pct: float = 0.0
    is_pareto_frontier: bool = False


def _short_hw_label(hw_key: str) -> str:
    return {
        "h200_pcie5_ddr5_6400": "H200 (989T/1979T · PCIe5 · DDR5-6400)",
        "custom_4000t_pcie6_mrdimm": "NextGen XPU (2000T/4000T/8000T · PCIe6 · MRDIMM)",
        "b200_pcie6_mrdimm8800": "B200 (2250T/4500T/9000T · PCIe6 · MRDIMM-8800)",
        "gb200_nvl_c2c_lpddr5x": "GB200 (2500T/5000T/10000T · NVLink-C2C)",
        "h100_pcie5_ddr5_5600": "H100 (989T/1979T · PCIe5 · DDR5-5600)",
        "cxl3_ddr5_pool_node": "H200 + CXL 3.0 Pool",
    }.get(hw_key, hw_key)


def _mark_pareto_frontier(points: list[PanoramaPoint]) -> None:
    """Mark Pareto-optimal points per (model_key, framework): maximize tokens/s/GPU, minimize $/MTok."""
    groups: dict[tuple[str, str], list[PanoramaPoint]] = {}
    for p in points:
        if p.feasible:
            groups.setdefault((p.model_key, p.framework), []).append(p)

    for grp in groups.values():
        # Sort by cost_per_mtok ascending (cheaper is better), then tokens_per_sec_per_gpu descending
        grp.sort(key=lambda x: (x.cost_per_mtok, -x.tokens_per_sec_per_gpu))
        best_tput = -1.0
        for pt in grp:
            if pt.tokens_per_sec_per_gpu > best_tput:
                pt.is_pareto_frontier = True
                best_tput = pt.tokens_per_sec_per_gpu


def generate_panorama_dataset(
    *,
    model_keys: Iterable[str] = FRONTIER_MODEL_KEYS,
    hw_keys: Iterable[str] = DEFAULT_PANORAMA_HW_KEYS,
    frameworks: Iterable[FrameworkType] = DEFAULT_PANORAMA_FRAMEWORKS,
    seq_len: int = 32768,
    num_nodes: int = 32,
    training_tokens_t: float = 15.0,
) -> dict[str, Any]:
    """Evaluate the full multi-axis panorama matrix and return JSON-serializable payload."""
    points: list[PanoramaPoint] = []

    for mkey in model_keys:
        model = clone_preset_model(mkey, seq_len=seq_len)
        for hkey in hw_keys:
            hw = clone_preset_hw(hkey, num_nodes=num_nodes)
            cost = get_default_cost_config(hkey)
            cost.training_tokens_t = training_tokens_t

            for fw in frameworks:
                # Baseline Full-AC references keyed by compute_dtype
                fac_refs: dict[str, tuple[float, float]] = {}

                for strat, comp_dt, act_dt, label in DEFAULT_PRECISION_RECIPES:
                    if not hw.supports_compute_precision(comp_dt):
                        continue

                    dist = build_recommended_distributed_config(mkey, fw, hw.total_gpus)
                    dist.activation_strategy = strat
                    dist.compute_dtype = comp_dt
                    dist.activation_dtype = act_dt if strat not in ("full_ac", "selective_ac", "no_opt") else None

                    tco = evaluate_strategy_tco(model, hw, dist, cost, auto_provision_ddr=True)
                    rep = tco.report

                    if strat == "full_ac":
                        fac_refs[comp_dt] = (tco.tokens_per_sec, tco.total_training_tco_usd)

                    base_tput, base_tco = fac_refs.get(comp_dt, (tco.tokens_per_sec, tco.total_training_tco_usd))
                    speedup = tco.tokens_per_sec / max(base_tput, 1e-6)
                    save_pct = ((base_tco - tco.total_training_tco_usd) / max(base_tco, 1e-6)) * 100.0

                    points.append(
                        PanoramaPoint(
                            model_key=mkey,
                            model_label=model.name,
                            total_params_b=round(rep.arch.total_params_b, 1),
                            active_params_b=round(rep.arch.active_params_b, 1),
                            hw_key=hkey,
                            hw_short=_short_hw_label(hkey),
                            gpu_name=hw.gpu_name,
                            interconnect_type=hw.interconnect_type,
                            ddr_type=hw.ddr_type,
                            framework=fw,
                            strategy=strat,
                            compute_dtype=comp_dt,
                            activation_dtype=rep.activation_dtype,
                            recipe_label=label,
                            gpu_peak_tflops=round(rep.effective_gpu_peak_tflops, 0),
                            gpu_hbm_gb=hw.gpu_hbm_gb,
                            feasible=tco.feasible,
                            hbm_peak_gb=round(tco.hbm_peak_gb, 1),
                            hbm_saved_gb=round(rep.arch.hbm_saved_vs_no_opt_gb, 1),
                            req_ddr_gpu_gb=round(rep.req_ddr_cap_per_gpu_gb, 1),
                            req_ddr_node_gb=round(rep.req_ddr_cap_per_node_gb, 1),
                            rec_node_ddr_gb=rep.recommended_node_ddr_gb,
                            peak_write_bw_gpu=round(rep.req_d2h_bw_per_gpu_gb_s, 1),
                            peak_read_bw_gpu=round(rep.req_h2d_bw_per_gpu_gb_s, 1),
                            avail_write_bw_gpu=round(rep.effective_d2h_bw_per_gpu_gb_s, 1),
                            avail_read_bw_gpu=round(rep.effective_h2d_bw_per_gpu_gb_s, 1),
                            avg_write_gb_s_gpu=round(rep.avg_write_gb_s_per_gpu, 2),
                            avg_read_gb_s_gpu=round(rep.avg_read_gb_s_per_gpu, 2),
                            avg_write_gb_s_node=round(rep.node_write_bw_sustained_gb_s, 1),
                            avg_read_gb_s_node=round(rep.avg_read_gb_s_per_node, 1),
                            write_size_layer_mb=round(rep.write_size_per_layer_mb, 1),
                            read_size_layer_mb=round(rep.read_size_per_layer_mb, 1),
                            avg_write_tensor_mb=round(rep.avg_write_size_per_tensor_mb, 2),
                            writes_per_sec_gpu=round(rep.writes_per_sec_per_gpu, 1),
                            rw_asymmetry=round(rep.rw_asymmetry_ratio, 2),
                            write_bw_util_pct=round(rep.write_bw_utilization_pct, 1),
                            read_bw_util_pct=round(rep.read_bw_utilization_pct, 1),
                            node_tbw_day=round(rep.node_tbw_per_day, 0),
                            bottleneck=rep.primary_bottleneck,
                            overlap_pct=round(rep.overlap_efficiency_achieved_pct, 1),
                            slowdown_pct=round(rep.step_slowdown_vs_base_pct, 2),
                            mfu_pct=round(rep.mfu_pct, 2),
                            tokens_per_sec_cluster=round(rep.tokens_per_sec, 0),
                            tokens_per_sec_per_gpu=round(rep.tokens_per_sec / float(hw.total_gpus), 1),
                            training_days=round(tco.training_days, 1),
                            gpu_compute_cost_m=round(tco.gpu_compute_cost_usd / 1e6, 3),
                            ddr_capex_k=round(tco.ddr_capex_amortized_usd / 1e3, 1),
                            power_opex_k=round(tco.ddr_power_opex_usd / 1e3, 1),
                            ras_risk_k=round(tco.ras_downtime_cost_usd / 1e3, 1),
                            stall_cost_k=round(tco.stall_hidden_cost_usd / 1e3, 1),
                            recomp_cost_k=round(tco.recompute_compute_cost_usd / 1e3, 1),
                            total_incr_cost_k=round(tco.total_incremental_offload_cost_usd / 1e3, 1),
                            total_tco_m=round(tco.total_training_tco_usd / 1e6, 3),
                            cost_per_mtok=round(tco.cost_per_million_tokens_usd, 4),
                            speedup_vs_full_ac=round(speedup, 3),
                            tco_save_vs_full_ac_pct=round(save_pct, 2),
                        )
                    )

    _mark_pareto_frontier(points)

    return {
        "meta": {
            "seq_len": seq_len,
            "num_nodes": num_nodes,
            "total_gpus": num_nodes * 8,
            "training_tokens_t": training_tokens_t,
            "models": list(model_keys),
            "hardwares": [{"key": k, "label": _short_hw_label(k)} for k in hw_keys],
            "frameworks": list(frameworks),
        },
        "points": [dataclasses.asdict(p) for p in points],
    }


def export_panorama_json(path: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Generate panoramic dataset and write formatted JSON to `path`."""
    data = generate_panorama_dataset(**kwargs)
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data

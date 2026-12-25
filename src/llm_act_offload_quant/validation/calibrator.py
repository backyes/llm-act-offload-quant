"""Multi-scale x multi-workload TorchTitan dynamic-trace calibrator.

Sweeps across cluster GPU counts (e.g. 8, 64, 256, 1024 GPUs), sequence lengths,
MoE routing skew factors, and compute precisions to fit a reusable `CalibrationProfile`
that bridges analytical estimates (`FSDPAnalyzer`) with dynamic Dual-Roofline traces.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..core.schemas import (
    ActivationStrategy,
    ComputePrecision,
    DistributedConfig,
    HardwareConfig,
    ModelConfig,
)
from ..tracing.torchtitan_driver import DriverBackend, resolve_dsv4_flavor_and_preset
from .comparator import compare_trace_vs_analytical


@dataclass
class CalibrationSample:
    """Single scale x workload calibration observation."""

    world_size: int
    num_nodes: int
    seq_len: int
    skew_factor: float
    compute_dtype: str
    activation_strategy: str
    tp_size: int
    pp_size: int
    ep_size: int
    trace_fwd_compute_ms: float
    analytical_fwd_compute_ms: float
    trace_exposed_comm_ms: float
    analytical_exposed_comm_ms: float
    trace_offload_mb: float
    analytical_offload_mb: float
    trace_peak_d2h_bw_gb_s: float
    analytical_d2h_bw_gb_s: float
    trace_node_ddr_gb: float
    analytical_node_ddr_gb: float
    pre_cal_mape_pct: float


@dataclass
class CalibrationProfile:
    """Empirical correction factors fitted from TorchTitan dynamic traces across scales."""

    model_name: str
    hardware_name: str
    framework: str
    num_samples: int
    compute_time_scale: float
    comm_exposure_scale: float
    activation_bytes_scale: float
    d2h_bandwidth_scale: float
    pinned_ddr_scale: float
    pre_calibration_mape_pct: float
    post_calibration_mape_pct: float
    samples: list[CalibrationSample] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> CalibrationProfile:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        samples = [CalibrationSample(**s) for s in data.get("samples", [])]
        kwargs = {k: v for k, v in data.items() if k != "samples"}
        return cls(**kwargs, samples=samples)


def _geometric_mean_ratio(pairs: list[tuple[float, float]]) -> float:
    """Compute robust geometric mean of `trace / analytical` ratios over positive pairs."""
    logs: list[float] = []
    for t_val, a_val in pairs:
        if t_val > 1e-6 and a_val > 1e-6:
            logs.append(math.log(t_val / a_val))
    if not logs:
        return 1.0
    return math.exp(sum(logs) / float(len(logs)))


def _choose_valid_torchtitan_dsv4_topology(
    model: ModelConfig,
    total_gpus: int,
    *,
    compute_dtype: ComputePrecision,
    activation_strategy: ActivationStrategy,
) -> DistributedConfig:
    """Select a valid TorchTitan DeepSeek-V4 FSDP2+TP+EP topology for arbitrary `total_gpus`."""
    # Choose largest TP in (4, 2, 1) dividing total_gpus, n_heads, and o_lora_n_groups
    tp = 1
    for cand in (4, 2, 1):
        if (
            total_gpus % cand == 0
            and model.num_attention_heads % cand == 0
            and (model.o_lora_n_groups <= 1 or model.o_lora_n_groups % cand == 0)
        ):
            tp = cand
            break

    # EP borrows ranks from dense (dp_shard * cp * tp) region and must divide total_gpus (when pp=1)
    max_ep = min(32, model.num_experts, total_gpus)
    ep = 1
    for cand in (32, 16, 8, 4, 2, 1):
        if cand <= max_ep and total_gpus % cand == 0 and cand >= tp:
            ep = cand
            break

    return DistributedConfig(
        framework="fsdp",
        tp_size=tp,
        pp_size=1,
        cp_size=1,
        ep_size=ep,
        sequence_parallel=True,
        compute_dtype=compute_dtype,
        activation_strategy=activation_strategy,
        fsdp_sharding_strategy="FULL_SHARD",
        remat_policy="default_w13_recomp" if activation_strategy in ("ddr_offload_fp8", "ddr_offload_bf16") else "legacy",
        keep_last_block_on_gpu=True,
        quantize_block_input=False,
        fp8_blockwise_scale_overhead=(activation_strategy == "ddr_offload_fp8"),
        pinned_pool_pow2_rounding=True,
        torchtitan_activation_store_mode=True,
    )


def calibrate_across_scales_and_workloads(
    flavor_or_model: str | ModelConfig,
    hw_base: HardwareConfig,
    *,
    node_counts: Sequence[int] = (1, 8, 32, 128),
    seq_lens: Sequence[int] = (4096, 32768),
    skew_factors: Sequence[float] = (1.0, 1.25),
    compute_dtypes: Sequence[ComputePrecision] = ("bf16", "fp8"),
    activation_strategy: ActivationStrategy = "ddr_offload_fp8",
    driver_backend: DriverBackend = "auto",
) -> CalibrationProfile:
    """Sweep GPU scales & workload features to fit an analytical `CalibrationProfile`."""
    _tt_flavor, base_model = resolve_dsv4_flavor_and_preset(flavor_or_model)
    samples: list[CalibrationSample] = []

    for n_nodes in node_counts:
        hw = copy.deepcopy(hw_base)
        hw.num_nodes = n_nodes
        for seq_len in seq_lens:
            for skew in skew_factors:
                for c_dtype in compute_dtypes:
                    m = copy.deepcopy(base_model)
                    m.seq_len = seq_len
                    m.moe_capacity_factor = skew
                    dist = _choose_valid_torchtitan_dsv4_topology(
                        m,
                        hw.total_gpus,
                        compute_dtype=c_dtype,
                        activation_strategy=activation_strategy,
                    )
                    rep = compare_trace_vs_analytical(
                        m, hw, dist, driver_backend=driver_backend
                    )
                    metrics = rep.metrics
                    samples.append(
                        CalibrationSample(
                            world_size=hw.total_gpus,
                            num_nodes=n_nodes,
                            seq_len=seq_len,
                            skew_factor=skew,
                            compute_dtype=c_dtype,
                            activation_strategy=activation_strategy,
                            tp_size=dist.tp_size,
                            pp_size=dist.pp_size,
                            ep_size=dist.ep_size,
                            trace_fwd_compute_ms=metrics["layer_fwd_compute_ms"].trace_value,
                            analytical_fwd_compute_ms=metrics["layer_fwd_compute_ms"].analytical_value,
                            trace_exposed_comm_ms=metrics["layer_fwd_exposed_comm_ms"].trace_value,
                            analytical_exposed_comm_ms=metrics["layer_fwd_exposed_comm_ms"].analytical_value,
                            trace_offload_mb=metrics["offload_act_per_layer_mb"].trace_value,
                            analytical_offload_mb=metrics["offload_act_per_layer_mb"].analytical_value,
                            trace_peak_d2h_bw_gb_s=metrics["peak_d2h_bw_gb_s"].trace_value,
                            analytical_d2h_bw_gb_s=metrics["peak_d2h_bw_gb_s"].analytical_value,
                            trace_node_ddr_gb=metrics["req_node_ddr_gb"].trace_value,
                            analytical_node_ddr_gb=metrics["req_node_ddr_gb"].analytical_value,
                            pre_cal_mape_pct=rep.mean_abs_pct_error,
                        )
                    )

    comp_scale = _geometric_mean_ratio(
        [(s.trace_fwd_compute_ms, s.analytical_fwd_compute_ms) for s in samples]
    )
    comm_scale = _geometric_mean_ratio(
        [(s.trace_exposed_comm_ms, s.analytical_exposed_comm_ms) for s in samples]
    )
    act_scale = _geometric_mean_ratio(
        [(s.trace_offload_mb, s.analytical_offload_mb) for s in samples]
    )
    bw_scale = _geometric_mean_ratio(
        [(s.trace_peak_d2h_bw_gb_s, s.analytical_d2h_bw_gb_s) for s in samples]
    )
    ddr_scale = _geometric_mean_ratio(
        [(s.trace_node_ddr_gb, s.analytical_node_ddr_gb) for s in samples]
    )

    pre_mape = sum(s.pre_cal_mape_pct for s in samples) / float(max(1, len(samples)))

    # Evaluate post-calibration residual MAPE across all samples
    post_errs: list[float] = []
    for s in samples:
        sample_errs = []
        for t_val, a_val, factor in (
            (s.trace_fwd_compute_ms, s.analytical_fwd_compute_ms, comp_scale),
            (s.trace_offload_mb, s.analytical_offload_mb, act_scale),
            (s.trace_peak_d2h_bw_gb_s, s.analytical_d2h_bw_gb_s, bw_scale),
            (s.trace_node_ddr_gb, s.analytical_node_ddr_gb, ddr_scale),
        ):
            if t_val > 1e-6 and a_val > 1e-6:
                cal_a = a_val * factor
                sample_errs.append((abs(t_val - cal_a) / max(t_val, cal_a)) * 100.0)
        if sample_errs:
            post_errs.append(sum(sample_errs) / float(len(sample_errs)))
    post_mape = sum(post_errs) / float(max(1, len(post_errs)))

    return CalibrationProfile(
        model_name=base_model.name,
        hardware_name=hw_base.name,
        framework="fsdp",
        num_samples=len(samples),
        compute_time_scale=comp_scale,
        comm_exposure_scale=comm_scale,
        activation_bytes_scale=act_scale,
        d2h_bandwidth_scale=bw_scale,
        pinned_ddr_scale=ddr_scale,
        pre_calibration_mape_pct=pre_mape,
        post_calibration_mape_pct=post_mape,
        samples=samples,
    )

"""Dynamic Trace vs. Analytical Analyzer validation comparator (MAE / MAPE diagnostics)."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core.schemas import DistributedConfig, HardwareConfig, ModelConfig
from ..distributed.registry import analyze_architecture
from ..evaluation.ddr_media import evaluate_ddr_requirements
from ..evaluation.trace_bridge import trace_to_architecture_result
from ..tracing.stream_simulator import TraceOffloadReport, simulate_trace_offload
from ..tracing.symbolic_tracer import trace_symbolic_dryrun
from ..tracing.torchtitan_driver import DriverBackend, run_torchtitan_dsv4_trace
from ..tracing.trace_ir import ExecutionTrace


@dataclass(frozen=True)
class MetricDelta:
    """Side-by-side deviation between dynamic trace and analytical modeling for one metric."""

    metric: str
    unit: str
    trace_value: float
    analytical_value: float
    abs_error: float
    rel_error_pct: float


@dataclass
class TraceValidationReport:
    """Comprehensive Trace vs. Analytical validation report with MAE/MAPE summaries."""

    model_name: str
    framework: str
    trace_backend: str
    hardware_name: str
    world_size: int
    topology: str
    compute_dtype: str
    activation_strategy: str
    metrics: dict[str, MetricDelta]
    mean_abs_pct_error: float
    max_abs_pct_error: float
    within_tolerance: bool
    tolerance_pct: float
    trace_sim: TraceOffloadReport
    diagnostics: list[str] = field(default_factory=list)

    def format_markdown(self) -> str:
        """Render a Markdown validation scorecard table."""
        lines = [
            f"### Dynamic Trace vs. Analytical Validation: {self.model_name}",
            f"- Backend: `{self.trace_backend}` | Framework: `{self.framework.upper()}` | "
            f"World: `{self.world_size}` GPUs (`{self.topology}`) | "
            f"Precision: `{self.compute_dtype.upper()}` | Strategy: `{self.activation_strategy}`",
            f"- Core MAPE: **{self.mean_abs_pct_error:.2f}%** | Max Rel Error: **{self.max_abs_pct_error:.2f}%** | "
            f"Status: **{'PASS' if self.within_tolerance else 'NEEDS_CALIBRATION'}** (tol <= {self.tolerance_pct:.1f}%)",
            "",
            "| Metric | Unit | Dynamic Trace (Roofline) | Analytical Model | Abs Error | Rel Error (%) |",
            "| :--- | :---: | ---: | ---: | ---: | ---: |",
        ]
        for m in self.metrics.values():
            lines.append(
                f"| `{m.metric}` | {m.unit} | {m.trace_value:.2f} | {m.analytical_value:.2f} | "
                f"{m.abs_error:.2f} | {m.rel_error_pct:.2f}% |"
            )
        return "\n".join(lines)


def _metric_delta(name: str, unit: str, trace_val: float, anal_val: float) -> MetricDelta:
    abs_err = abs(trace_val - anal_val)
    denom = max(abs(trace_val), abs(anal_val), 1e-6)
    rel_pct = 0.0 if (abs(trace_val) < 1e-6 and abs(anal_val) < 1e-6) else (abs_err / denom) * 100.0
    return MetricDelta(
        metric=name,
        unit=unit,
        trace_value=trace_val,
        analytical_value=anal_val,
        abs_error=abs_err,
        rel_error_pct=rel_pct,
    )


def compare_trace_vs_analytical(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    *,
    trace: ExecutionTrace | None = None,
    tolerance_pct: float = 35.0,
    driver_backend: DriverBackend = "auto",
) -> TraceValidationReport:
    """Compare dynamic Dual-Roofline trace outputs against the analytical framework analyzer."""
    diagnostics: list[str] = []
    if trace is None:
        if model.attention_type == "csa_hca_mqa":
            trace, diagnostics = run_torchtitan_dsv4_trace(
                model, hw, dist, backend=driver_backend, calibrate_timing=True
            )
        else:
            trace = trace_symbolic_dryrun(model, hw, dist, calibrate_timing=True)

    sim = simulate_trace_offload(trace, hw, dist)
    traced_arch = trace_to_architecture_result(trace, sim, model, hw, dist)
    traced_ddr = evaluate_ddr_requirements(model, hw, dist, arch=traced_arch)

    anal_arch = analyze_architecture(model, hw, dist)
    anal_ddr = evaluate_ddr_requirements(model, hw, dist, arch=anal_arch)

    n_ly = max(1, len(sim.layer_summaries))
    trace_saved_mb = sum(s.saved_act_mb for s in sim.layer_summaries) / float(n_ly)
    anal_saved_mb = (anal_arch.hbm_act_no_opt_gb * 1024.0) / max(
        anal_arch.effective_layers_per_rank * anal_arch.in_flight_microbatches_peak, 1.0
    )

    metrics = {
        "saved_act_per_layer_mb": _metric_delta(
            "saved_act_per_layer_mb", "MB", trace_saved_mb, anal_saved_mb
        ),
        "offload_act_per_layer_mb": _metric_delta(
            "offload_act_per_layer_mb", "MB", traced_arch.act_offload_per_layer_mb, anal_arch.act_offload_per_layer_mb
        ),
        "layer_fwd_compute_ms": _metric_delta(
            "layer_fwd_compute_ms", "ms", traced_arch.layer_fwd_compute_ms, anal_arch.layer_fwd_compute_ms
        ),
        "layer_fwd_exposed_comm_ms": _metric_delta(
            "layer_fwd_exposed_comm_ms", "ms", traced_arch.layer_fwd_comm_ms, anal_arch.layer_fwd_comm_ms
        ),
        "layer_bwd_compute_ms": _metric_delta(
            "layer_bwd_compute_ms", "ms", traced_arch.layer_bwd_compute_ms, anal_arch.layer_bwd_compute_ms
        ),
        "layer_bwd_exposed_comm_ms": _metric_delta(
            "layer_bwd_exposed_comm_ms", "ms", traced_arch.layer_bwd_comm_ms, anal_arch.layer_bwd_comm_ms
        ),
        "peak_d2h_bw_gb_s": _metric_delta(
            "peak_d2h_bw_gb_s", "GB/s", sim.peak_d2h_bw_per_gpu_gb_s, anal_ddr.req_d2h_bw_per_gpu_gb_s
        ),
        "req_node_ddr_gb": _metric_delta(
            "req_node_ddr_gb", "GB", sim.req_ddr_cap_per_node_gb, anal_ddr.req_ddr_cap_per_node_gb
        ),
        "base_step_time_ms": _metric_delta(
            "base_step_time_ms", "ms", traced_arch.base_step_time_ms, anal_arch.base_step_time_ms
        ),
        "mfu_pct": _metric_delta(
            "mfu_pct", "%", traced_ddr.mfu_pct, anal_ddr.mfu_pct
        ),
    }

    # Core headline metrics used to compute overall MAPE
    core_keys = (
        "offload_act_per_layer_mb",
        "layer_fwd_compute_ms",
        "layer_bwd_compute_ms",
        "peak_d2h_bw_gb_s",
        "req_node_ddr_gb",
    )
    active_errs = [
        metrics[k].rel_error_pct
        for k in core_keys
        if (metrics[k].trace_value > 1e-6 or metrics[k].analytical_value > 1e-6)
    ]
    mape = sum(active_errs) / float(len(active_errs)) if active_errs else 0.0
    max_err = max(active_errs) if active_errs else 0.0

    topo_str = f"TP{dist.tp_size}/PP{dist.pp_size}/CP{dist.effective_cp_size}/EP{dist.ep_size}"
    return TraceValidationReport(
        model_name=model.name,
        framework=dist.framework,
        trace_backend=trace.trace_backend,
        hardware_name=hw.name,
        world_size=hw.total_gpus,
        topology=topo_str,
        compute_dtype=dist.compute_dtype,
        activation_strategy=dist.activation_strategy,
        metrics=metrics,
        mean_abs_pct_error=mape,
        max_abs_pct_error=max_err,
        within_tolerance=(mape <= tolerance_pct),
        tolerance_pct=tolerance_pct,
        trace_sim=sim,
        diagnostics=diagnostics,
    )

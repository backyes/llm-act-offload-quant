"""3-Stream (Compute || Comm || DMA Offload/Prefetch) timeline simulator & Perfetto exporter.

Consumes an `ExecutionTrace` (from live single-machine TorchTitan FakePG+Meta dry-run
OR zero-dependency symbolic dry-run) and computes exact trace-driven:
  - Per-layer & peak D2H write bandwidth and H2D read bandwidth requirements
  - Exact DDR storage capacity (traced saved activations x PP in-flight x fragmentation)
  - True stream-level overlap ratio, backpressure/prefetch stalls, and wall-clock time
  - Perfetto / `chrome://tracing` JSON timeline export
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.constants import GIB, MB
from ..core.schemas import DistributedConfig, HardwareConfig
from ..evaluation.ddr_media import snap_node_ddr_gb
from .trace_ir import ExecutionTrace, LayerTrace


@dataclass
class StreamEvent:
    """Single timed event on Compute, Comm, or DMA Offload/Prefetch stream."""

    stream: str                        # "compute" | "comm" | "dma_d2h" | "dma_h2d"
    layer_idx: int
    phase: str                         # "forward" | "backward"
    name: str
    start_ms: float
    end_ms: float
    bytes_transferred: int = 0

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_ms - self.start_ms)


@dataclass
class LayerStreamSummary:
    """Trace-derived per-layer timing, activation size, bandwidth, and stall breakdown."""

    layer_idx: int
    layer_type: str
    num_compute_ops: int
    num_comm_ops: int
    num_saved_tensors: int
    saved_act_mb: float
    offload_act_mb: float
    fwd_compute_ms: float
    fwd_exposed_comm_ms: float
    bwd_compute_ms: float
    bwd_exposed_comm_ms: float
    req_d2h_bw_gb_s: float
    req_h2d_bw_gb_s: float
    fwd_dma_ms: float
    bwd_dma_ms: float
    fwd_stall_ms: float
    bwd_stall_ms: float


@dataclass
class TraceOffloadReport:
    """Complete trace-driven DDR offload bandwidth, capacity, and 3-stream timeline report."""

    model_name: str
    framework: str
    trace_backend: str
    activation_strategy: str
    world_size: int
    effective_layers_on_rank: int
    total_traced_compute_ops: int
    total_traced_comm_ops: int
    total_traced_saved_tensors: int
    # Capacity (GiB)
    hbm_peak_no_offload_gb: float
    hbm_peak_with_offload_gb: float
    hbm_saved_gb: float
    ddr_act_net_per_gpu_gb: float
    req_ddr_cap_per_gpu_gb: float
    req_ddr_cap_per_node_gb: float
    recommended_node_ddr_gb: int
    # Bandwidth (GB/s)
    avg_d2h_bw_per_gpu_gb_s: float
    peak_d2h_bw_per_gpu_gb_s: float
    avg_h2d_bw_per_gpu_gb_s: float
    peak_h2d_bw_per_gpu_gb_s: float
    req_node_ddr_write_bw_gb_s: float
    avail_d2h_bw_per_gpu_gb_s: float
    avail_h2d_bw_per_gpu_gb_s: float
    # 3-Stream Timeline Metrics (per microbatch on rank, ms)
    total_compute_ms: float
    total_exposed_comm_ms: float
    total_dma_transfer_ms: float
    total_exposed_dma_stall_ms: float
    microbatch_base_ms: float
    microbatch_wall_ms: float
    overlap_ratio_pct: float
    slowdown_pct: float
    layer_summaries: list[LayerStreamSummary] = field(default_factory=list)
    events: list[StreamEvent] = field(default_factory=list)

    def to_chrome_trace(self) -> dict[str, Any]:
        """Convert 3-stream timeline into Perfetto / `chrome://tracing` JSON format."""
        tid_map = {
            "compute": 1,
            "comm": 2,
            "dma_d2h": 3,
            "dma_h2d": 4,
        }
        trace_events: list[dict[str, Any]] = [
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": 1, "args": {"name": "Compute Stream (GPU)"}},
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": 2, "args": {"name": "Comm Stream (NCCL)"}},
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": 3, "args": {"name": "DMA D2H Offload (HBM->DDR)"}},
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": 4, "args": {"name": "DMA H2D Prefetch (DDR->HBM)"}},
        ]
        for ev in self.events:
            if ev.duration_ms <= 0:
                continue
            trace_events.append(
                {
                    "name": ev.name,
                    "cat": f"{ev.stream},{ev.phase}",
                    "ph": "X",
                    "pid": 1,
                    "tid": tid_map.get(ev.stream, 5),
                    "ts": round(ev.start_ms * 1000.0, 2),       # microseconds
                    "dur": round(ev.duration_ms * 1000.0, 2),
                    "args": {
                        "layer": ev.layer_idx,
                        "phase": ev.phase,
                        "bytes": ev.bytes_transferred,
                    },
                }
            )
        return {"traceEvents": trace_events, "displayTimeUnit": "ms"}

    def export_chrome_trace(self, path: str | Path) -> None:
        """Write Perfetto / `chrome://tracing` JSON file to disk."""
        Path(path).write_text(json.dumps(self.to_chrome_trace(), indent=2), encoding="utf-8")


def _select_offload_bytes_for_layer(layer: LayerTrace, dist: DistributedConfig) -> tuple[int, int]:
    """Return (offload_dma_bytes, hbm_retained_bytes) for one traced layer under `dist` strategy."""
    gran = dist.resolved_granularity
    offload_on = dist.resolved_offload_enabled
    compress = dist.resolved_offload_dtype_bytes / 2.0

    if gran == "none":
        return 0, layer.total_saved_activation_bytes

    if gran == "checkpoint_boundary":
        # Keep/offload only the first boundary residual tensor per layer
        boundary_b = layer.saved_activations[0].nbytes if layer.saved_activations else 0
        if offload_on:
            return int(boundary_b * compress), 0
        return 0, boundary_b

    if gran == "selective_attn_recompute":
        kept = [a for a in layer.saved_activations if not a.recomputable_in_selective_ac]
        off_b = sum(a.nbytes for a in kept if a.offloadable)
        ret_b = sum(a.nbytes for a in kept if not a.offloadable)
        if offload_on:
            return int(off_b * compress), ret_b
        return 0, off_b + ret_b

    # full_layer
    off_b = layer.offloadable_activation_bytes
    ret_b = layer.total_saved_activation_bytes - off_b
    if offload_on:
        return int(off_b * compress), ret_b
    return 0, layer.total_saved_activation_bytes


def simulate_trace_offload(
    trace: ExecutionTrace,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> TraceOffloadReport:
    """Run exact 3-stream (Compute || Comm || DMA) timeline simulation over `ExecutionTrace`."""
    avail_ddr_write_gpu = hw.ddr_eff_write_bw_per_node_gb_s / float(hw.gpus_per_node)
    avail_ddr_read_gpu = hw.ddr_eff_read_bw_per_node_gb_s / float(hw.gpus_per_node)
    avail_d2h_gpu = min(hw.pcie_bw_gb_s_unidir, avail_ddr_write_gpu)
    avail_h2d_gpu = min(hw.pcie_bw_gb_s_unidir, avail_ddr_read_gpu)
    dma_jitter_ms = (hw.ddr_p99_jitter_us / 1000.0) + (0.04 if hw.ddr_is_cxl else 0.015)

    recomp_bwd_mult = (
        1.50 if dist.resolved_granularity == "checkpoint_boundary"
        else (1.16 if dist.resolved_granularity == "selective_attn_recompute" else 1.0)
    )
    quant_mult = 1.025 if (dist.resolved_offload_enabled and dist.resolved_offload_dtype_bytes < 2.0) else 1.0

    events: list[StreamEvent] = []
    summaries_by_layer: dict[int, LayerStreamSummary] = {}

    t_comp = 0.0
    t_dma_d2h_free = 0.0
    d2h_finish_times: list[float] = []
    prefetch_depth = max(1, dist.prefetch_depth)

    total_compute_ms = 0.0
    total_exposed_comm_ms = 0.0
    total_dma_ms = 0.0
    total_stall_ms = 0.0
    total_offload_bytes_stage = 0
    total_retained_bytes_stage = 0
    total_no_opt_act_bytes_stage = 0
    max_single_layer_offload_bytes = 0

    # --- FORWARD PASS (Layer 0 -> L-1) ---
    for idx, ly in enumerate(trace.layers):
        off_b, ret_b = _select_offload_bytes_for_layer(ly, dist)
        total_offload_bytes_stage += off_b
        total_retained_bytes_stage += ret_b
        total_no_opt_act_bytes_stage += ly.total_saved_activation_bytes
        max_single_layer_offload_bytes = max(max_single_layer_offload_bytes, off_b)

        # Backpressure check: if staging ring buffer of size `prefetch_depth` is full, wait for oldest D2H
        fwd_stall = 0.0
        if dist.resolved_offload_enabled and off_b > 0 and idx >= prefetch_depth:
            oldest_done = d2h_finish_times[idx - prefetch_depth]
            if oldest_done > t_comp:
                fwd_stall = oldest_done - t_comp
                t_comp = oldest_done
                total_stall_ms += fwd_stall

        fwd_comp_ms = ly.forward_compute_ms * quant_mult
        fwd_exp_comm_ms = sum(
            c.duration_ms * (1.0 - c.overlap_fraction if c.overlappable else 1.0)
            for c in ly.forward_comms
        )
        fwd_total_comm_ms = ly.forward_comm_ms

        start_c = t_comp
        t_comp += fwd_comp_ms + fwd_exp_comm_ms
        total_compute_ms += fwd_comp_ms
        total_exposed_comm_ms += fwd_exp_comm_ms

        events.append(
            StreamEvent("compute", ly.layer_idx, "forward", f"L{ly.layer_idx}_Fwd_Compute", start_c, start_c + fwd_comp_ms)
        )
        if fwd_total_comm_ms > 0:
            events.append(
                StreamEvent(
                    "comm", ly.layer_idx, "forward", f"L{ly.layer_idx}_Fwd_Comm",
                    start_c, start_c + fwd_total_comm_ms,
                    bytes_transferred=int(sum(c.algo_bytes for c in ly.forward_comms)),
                )
            )

        # Enqueue Async D2H Offload of layer's saved activations
        if dist.resolved_offload_enabled and off_b > 0:
            d2h_dur = ((off_b / 1e9) / max(avail_d2h_gpu, 0.1)) * 1000.0 + dma_jitter_ms
            d2h_start = max(t_comp, t_dma_d2h_free)
            d2h_end = d2h_start + d2h_dur
            t_dma_d2h_free = d2h_end
            d2h_finish_times.append(d2h_end)
            total_dma_ms += d2h_dur
            events.append(
                StreamEvent("dma_d2h", ly.layer_idx, "forward", f"L{ly.layer_idx}_D2H_Offload", d2h_start, d2h_end, off_b)
            )
            eff_win_s = max(((fwd_comp_ms + fwd_exp_comm_ms) * dist.overlap_efficiency) / 1000.0, 1e-6)
            req_d2h_bw = (off_b / 1e9) / eff_win_s
        else:
            d2h_dur = 0.0
            d2h_finish_times.append(t_comp)
            req_d2h_bw = 0.0

        summaries_by_layer[ly.layer_idx] = LayerStreamSummary(
            layer_idx=ly.layer_idx,
            layer_type=ly.layer_type,
            num_compute_ops=len(ly.forward_ops) + len(ly.backward_ops),
            num_comm_ops=len(ly.forward_comms) + len(ly.backward_comms),
            num_saved_tensors=len(ly.saved_activations),
            saved_act_mb=ly.total_saved_activation_bytes / MB,
            offload_act_mb=off_b / MB,
            fwd_compute_ms=fwd_comp_ms,
            fwd_exposed_comm_ms=fwd_exp_comm_ms,
            bwd_compute_ms=0.0,
            bwd_exposed_comm_ms=0.0,
            req_d2h_bw_gb_s=req_d2h_bw,
            req_h2d_bw_gb_s=0.0,
            fwd_dma_ms=d2h_dur,
            bwd_dma_ms=0.0,
            fwd_stall_ms=fwd_stall,
            bwd_stall_ms=0.0,
        )

    # Flush tail D2H before backward starts (if last layer's D2H was offloaded; keep last layer in HBM)
    # --- BACKWARD PASS (Layer L-1 -> 0) ---
    t_dma_h2d_free = t_comp
    bwd_layers = list(reversed(trace.layers))
    h2d_ready_times: dict[int, float] = {}

    # Pre-schedule H2D prefetches ahead of backward consumption
    for pos, ly in enumerate(bwd_layers):
        off_b, _ = _select_offload_bytes_for_layer(ly, dist)
        if dist.resolved_offload_enabled and off_b > 0:
            h2d_dur = ((off_b / 1e9) / max(avail_h2d_gpu, 0.1)) * 1000.0 + dma_jitter_ms
            # Earliest prefetch start: cannot read before D2H finished for this layer
            earliest_src = max(t_dma_h2d_free, d2h_finish_times[ly.layer_idx])
            # For pos == 0 (top layer), stays resident in HBM staging -> zero prefetch needed
            if pos == 0:
                h2d_ready_times[ly.layer_idx] = t_comp
                summaries_by_layer[ly.layer_idx].bwd_dma_ms = 0.0
            else:
                h2d_start = earliest_src
                h2d_end = h2d_start + h2d_dur
                t_dma_h2d_free = h2d_end
                h2d_ready_times[ly.layer_idx] = h2d_end
                total_dma_ms += h2d_dur
                summaries_by_layer[ly.layer_idx].bwd_dma_ms = h2d_dur
                events.append(
                    StreamEvent("dma_h2d", ly.layer_idx, "backward", f"L{ly.layer_idx}_H2D_Prefetch", h2d_start, h2d_end, off_b)
                )
        else:
            h2d_ready_times[ly.layer_idx] = t_comp

        # Wait if H2D prefetch hasn't arrived by the time Compute Stream needs layer `ly`
        bwd_stall = 0.0
        ready_t = h2d_ready_times[ly.layer_idx]
        if ready_t > t_comp:
            bwd_stall = ready_t - t_comp
            t_comp = ready_t
            total_stall_ms += bwd_stall

        bwd_comp_ms = ly.backward_compute_ms * recomp_bwd_mult * quant_mult
        bwd_exp_comm_ms = sum(
            c.duration_ms * (1.0 - c.overlap_fraction if c.overlappable else 1.0)
            for c in ly.backward_comms
        )
        bwd_total_comm_ms = ly.backward_comm_ms

        start_b = t_comp
        t_comp += bwd_comp_ms + bwd_exp_comm_ms
        total_compute_ms += bwd_comp_ms
        total_exposed_comm_ms += bwd_exp_comm_ms

        events.append(
            StreamEvent("compute", ly.layer_idx, "backward", f"L{ly.layer_idx}_Bwd_Compute", start_b, start_b + bwd_comp_ms)
        )
        if bwd_total_comm_ms > 0:
            events.append(
                StreamEvent(
                    "comm", ly.layer_idx, "backward", f"L{ly.layer_idx}_Bwd_Comm",
                    start_b, start_b + bwd_total_comm_ms,
                    bytes_transferred=int(sum(c.algo_bytes for c in ly.backward_comms)),
                )
            )

        sm = summaries_by_layer[ly.layer_idx]
        sm.bwd_compute_ms = bwd_comp_ms
        sm.bwd_exposed_comm_ms = bwd_exp_comm_ms
        sm.bwd_stall_ms = bwd_stall
        if dist.resolved_offload_enabled and off_b > 0:
            bwd_win_s = max(((bwd_comp_ms + bwd_exp_comm_ms) * dist.overlap_efficiency) / 1000.0, 1e-6)
            sm.req_h2d_bw_gb_s = (off_b / 1e9) / bwd_win_s

    ordered_summaries = [summaries_by_layer[ly.layer_idx] for ly in trace.layers]

    # Capacity aggregations (accounting for PP in-flight microbatches)
    inflight = trace.in_flight_microbatches_peak
    base_hbm_gb = (trace.param_bytes_on_rank + trace.grad_bytes_on_rank + trace.optimizer_bytes_on_rank) / GIB + 3.0
    hbm_act_no_opt_gb = (total_no_opt_act_bytes_stage * inflight) / GIB
    staging_gb = (min(prefetch_depth, len(trace.layers)) * max_single_layer_offload_bytes) / GIB if dist.resolved_offload_enabled else 0.0
    hbm_act_with_off_gb = (total_retained_bytes_stage * inflight) / GIB + staging_gb

    ddr_act_net_gpu_gb = (total_offload_bytes_stage * inflight) / GIB if dist.resolved_offload_enabled else 0.0
    req_ddr_gpu_gb = ddr_act_net_gpu_gb * dist.pinned_frag_factor
    req_ddr_node_gb = req_ddr_gpu_gb * hw.gpus_per_node + dist.host_os_reserve_gb
    rec_node_ddr = snap_node_ddr_gb(req_ddr_node_gb)

    d2h_vals = [s.req_d2h_bw_gb_s for s in ordered_summaries if s.req_d2h_bw_gb_s > 0]
    h2d_vals = [s.req_h2d_bw_gb_s for s in ordered_summaries if s.req_h2d_bw_gb_s > 0]
    avg_d2h = sum(d2h_vals) / len(d2h_vals) if d2h_vals else 0.0
    peak_d2h = max(d2h_vals) if d2h_vals else 0.0
    avg_h2d = sum(h2d_vals) / len(h2d_vals) if h2d_vals else 0.0
    peak_h2d = max(h2d_vals) if h2d_vals else 0.0

    mb_base_ms = total_compute_ms + total_exposed_comm_ms
    mb_wall_ms = t_comp
    overlap_pct = (
        max(0.0, min(100.0, (1.0 - total_stall_ms / max(total_dma_ms, 1e-6)) * 100.0))
        if total_dma_ms > 0
        else 100.0
    )
    slowdown_pct = (total_stall_ms / max(mb_base_ms, 1e-6)) * 100.0

    return TraceOffloadReport(
        model_name=trace.model_name,
        framework=trace.framework,
        trace_backend=trace.trace_backend,
        activation_strategy=dist.activation_strategy,
        world_size=trace.world_size,
        effective_layers_on_rank=trace.effective_layers_on_rank,
        total_traced_compute_ops=trace.total_compute_ops,
        total_traced_comm_ops=trace.total_comm_ops,
        total_traced_saved_tensors=trace.total_saved_activations,
        hbm_peak_no_offload_gb=base_hbm_gb + hbm_act_no_opt_gb,
        hbm_peak_with_offload_gb=base_hbm_gb + hbm_act_with_off_gb,
        hbm_saved_gb=max(0.0, hbm_act_no_opt_gb - hbm_act_with_off_gb),
        ddr_act_net_per_gpu_gb=ddr_act_net_gpu_gb,
        req_ddr_cap_per_gpu_gb=req_ddr_gpu_gb,
        req_ddr_cap_per_node_gb=req_ddr_node_gb,
        recommended_node_ddr_gb=rec_node_ddr,
        avg_d2h_bw_per_gpu_gb_s=avg_d2h,
        peak_d2h_bw_per_gpu_gb_s=peak_d2h,
        avg_h2d_bw_per_gpu_gb_s=avg_h2d,
        peak_h2d_bw_per_gpu_gb_s=peak_h2d,
        req_node_ddr_write_bw_gb_s=peak_d2h * hw.gpus_per_node,
        avail_d2h_bw_per_gpu_gb_s=avail_d2h_gpu,
        avail_h2d_bw_per_gpu_gb_s=avail_h2d_gpu,
        total_compute_ms=total_compute_ms,
        total_exposed_comm_ms=total_exposed_comm_ms,
        total_dma_transfer_ms=total_dma_ms,
        total_exposed_dma_stall_ms=total_stall_ms,
        microbatch_base_ms=mb_base_ms,
        microbatch_wall_ms=mb_wall_ms,
        overlap_ratio_pct=overlap_pct,
        slowdown_pct=slowdown_pct,
        layer_summaries=ordered_summaries,
        events=events,
    )

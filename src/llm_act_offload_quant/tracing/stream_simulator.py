"""3-Stream (Compute || Comm || DMA Offload/Prefetch) timeline simulator & Perfetto exporter.

Faithfully mirrors PyTorch TorchTitan's production `ActivationStore`
(`torchtitan/distributed/activation_store.py`, `ACTIVATION_STORE.md`, `activation_quantization.py`):
  - Storage-level deduplication (`storage_id`) and `1 MiB` minimum offload threshold (`offload_min_bytes`)
  - Region-based `torch_remat` policies (`default_w13_recomp` recomputing `*routed_experts.w13*`)
  - Exact `Float8Blockwise128Quantizer` byte accounting (`1.03125 B/elem` for BF16/FP16 only;
    never quantizes `CHECKPOINT_INPUT`, FP32, or integer tensors)
  - 1-Block lookahead free point (`copy_done_event`) & backward reload trigger (`reload_event`),
    plus optional last-block-on-GPU override (`keep_last_block_on_gpu`)
  - `_PinnedBufferPool` power-of-two host allocation rounding (`pinned_pool_pow2_rounding`)
  - PP bidirectional host-link contention (`ACTIVATION_STORE.md:286`) & FSDP2 `CPUOffloadPolicy`
    backward copy-in serialization
  - True `(launch_op_id -> wait_op_id)` DAG-driven compute-comm overlap (fallback to `overlap_fraction`)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..core.constants import GIB, MB
from ..core.schemas import DistributedConfig, HardwareConfig
from ..evaluation.ddr_media import snap_node_ddr_gb
from .trace_ir import (
    CommOpRecord,
    ComputeOpRecord,
    ExecutionTrace,
    LayerTrace,
    SavedActivationRecord,
)

LayerAction = Literal[
    "keep_hbm",
    "offload_ddr",
    "recomp_w13_offload",
    "recomp_selective",
    "recomp_full",
]

_FP8_BLOCKWISE128_BYTES_PER_ELEM = 1.0 + (4.0 / 128.0)  # 1.03125 B/elem


def next_power_of_two(n: int) -> int:
    """Round a positive integer byte count up to the next power of two (`_PinnedBufferPool`)."""
    if n <= 0:
        return 0
    return 1 << (n - 1).bit_length()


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
    """Trace-derived per-layer timing, activation size, compute density, bandwidth, and stall breakdown."""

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
    pinned_pool_mb: float = 0.0
    kept_on_gpu_override: bool = False
    fwd_flops_g: float = 0.0
    compute_density_gflops_per_mb: float = 0.0
    recompute_cost_ms: float = 0.0
    assigned_action: str = "offload_ddr"


@dataclass
class WorkloadAccessProfile:
    """Memory access granularity, DMA burstiness, slab bucketing, and locality profile."""

    # Micro per-tensor DMA transfer granularity (MB)
    offloaded_tensor_count: int = 0
    tensor_size_min_mb: float = 0.0
    tensor_size_p50_mb: float = 0.0
    tensor_size_p90_mb: float = 0.0
    tensor_size_max_mb: float = 0.0
    tensor_size_mean_mb: float = 0.0
    # Small-tensor filtering (<1 MiB threshold) vs non-offloadable HBM metadata (LSE / router logits)
    filtered_small_tensor_count: int = 0
    filtered_small_tensor_mb: float = 0.0
    hbm_pinned_meta_count: int = 0
    hbm_pinned_meta_mb: float = 0.0
    # Macro per-layer (_OffloadGroup) transfer granularity (MB)
    layer_group_min_mb: float = 0.0
    layer_group_mean_mb: float = 0.0
    layer_group_max_mb: float = 0.0
    layer_heterogeneity_ratio: float = 1.0
    # DMA IOPS, Burstiness & R/W Turnaround
    layer_dma_ops_per_sec_per_gpu: float = 0.0
    tensor_dma_ops_per_sec_per_gpu: float = 0.0
    tensor_dma_ops_per_sec_per_node: float = 0.0
    burst_to_avg_write_ratio: float = 0.0
    rw_turnaround_hz_per_gpu: float = 0.0
    # Streaming locality, PCIe TLP/DMA efficiency & DRAM Row-Buffer hit rate
    contiguous_streaming_pct: float = 100.0
    pcie_dma_efficiency_pct: float = 0.0
    estimated_dram_row_hit_pct: float = 0.0
    recommended_page_alignment: str = "2MB HugePages + 64B Cacheline Alignment"
    # Payload size distribution buckets & heterogeneous layer breakdown
    size_bucket_counts: dict[str, int] = field(default_factory=dict)
    size_bucket_bytes_pct: dict[str, float] = field(default_factory=dict)
    layer_type_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)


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
    # Granular I/O & Dual Roofline diagnostics
    avg_write_gb_s_per_gpu: float = 0.0
    avg_read_gb_s_per_gpu: float = 0.0
    avg_write_size_per_tensor_mb: float = 0.0
    pinned_pool_overhead_ratio: float = 1.0
    compute_bound_ops_pct: float = 0.0
    comm_latency_bound_ops_pct: float = 0.0
    dag_driven_comm_overlap: bool = False
    access_profile: WorkloadAccessProfile | None = None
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
                    "ts": round(ev.start_ms * 1000.0, 2),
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


def _dedup_saved_activations(acts: list[SavedActivationRecord]) -> list[SavedActivationRecord]:
    """Deduplicate views referencing the same `storage_id` within a layer (matching `ActivationStore`)."""
    seen: set[int] = set()
    unique: list[SavedActivationRecord] = []
    for a in acts:
        if a.storage_id != 0:
            if a.storage_id in seen:
                continue
            seen.add(a.storage_id)
        unique.append(a)
    return unique


def _quantized_transfer_bytes(
    act: SavedActivationRecord,
    dist: DistributedConfig,
    *,
    use_tt_store: bool,
) -> int:
    """Compute exact DMA bytes for one saved activation under BF16 / Float8Blockwise128 / FP4."""
    raw_dtype_b = dist.resolved_offload_dtype_bytes
    if raw_dtype_b >= 2.0:
        return act.nbytes

    # Under TorchTitan ActivationStore / Float8Blockwise128Quantizer:
    #   - CHECKPOINT_INPUT (block input [T, hc_mult, D]) is NEVER quantized
    #   - Non-BF16/FP16 tensors (FP32 Compressor/Sinkhorn/LSE, int32 topk_indices) keep original dtype
    #   - Quantized BF16/FP16 tensors pay 1.03125 B/elem (e4m3fn + fp32 scale per 128 elements)
    if use_tt_store or dist.fp8_blockwise_scale_overhead or not dist.quantize_block_input:
        if not act.quantizable or act.remat_kind == "CHECKPOINT_INPUT":
            return act.nbytes
        if act.dtype not in ("bf16", "fp16", "bfloat16", "float16"):
            return act.nbytes
        numel = act.nbytes // max(1, act.dtype_bytes)
        if raw_dtype_b <= 0.6:
            # FP4 / MXFP4 with 1 scale byte per 32 elements -> ~0.53125 B/elem
            return int(round(numel * (0.5 + 1.0 / 32.0)))
        return int(round(numel * _FP8_BLOCKWISE128_BYTES_PER_ELEM))

    # Generic uniform compression ratio
    return int(round(act.nbytes * (raw_dtype_b / float(max(1, act.dtype_bytes)))))


def _resolve_default_layer_action(dist: DistributedConfig, *, is_last_block: bool) -> LayerAction:
    """Map uniform `DistributedConfig` settings to a canonical per-layer `LayerAction`."""
    gran = dist.resolved_granularity
    offload_on = dist.resolved_offload_enabled and not (is_last_block and dist.keep_last_block_on_gpu)
    if dist.remat_policy == "default_w13_recomp":
        return "recomp_w13_offload" if offload_on else "keep_hbm"
    if dist.remat_policy == "full" or gran == "checkpoint_boundary":
        return "recomp_full"
    if gran == "selective_attn_recompute":
        return "offload_ddr" if offload_on else "recomp_selective"
    if gran == "none" and dist.remat_policy == "legacy":
        return "keep_hbm"
    return "offload_ddr" if offload_on else "keep_hbm"


def _select_offload_details_for_layer(
    layer: LayerTrace,
    dist: DistributedConfig,
    *,
    is_last_block: bool = False,
    action_override: LayerAction | None = None,
) -> tuple[int, int, int, list[int], int, int, int, int]:
    """Return `(offload_dma_bytes, hbm_retained_bytes, pinned_pool_bytes, offloaded_sizes, small_cnt, small_bytes, meta_cnt, meta_bytes)`."""
    gran = dist.resolved_granularity
    use_tt_store = dist.torchtitan_activation_store_mode or dist.remat_policy != "legacy"
    min_bytes = dist.offload_min_bytes if use_tt_store else 0
    unique_acts = _dedup_saved_activations(layer.saved_activations)

    if action_override is not None:
        if action_override == "keep_hbm":
            return 0, sum(a.nbytes for a in unique_acts), 0, [], 0, 0, 0, 0
        if action_override == "recomp_full":
            ckpts = [a for a in unique_acts if a.remat_kind == "CHECKPOINT_INPUT"]
            kept = ckpts if ckpts else (unique_acts[:1] if unique_acts else [])
            return 0, sum(a.nbytes for a in kept), 0, [], 0, 0, 0, 0
        if action_override == "recomp_selective":
            kept = [a for a in unique_acts if not a.recomputable_in_selective_ac]
            return 0, sum(a.nbytes for a in kept), 0, [], 0, 0, 0, 0
        if action_override == "recomp_w13_offload":
            kept = [
                a for a in unique_acts
                if "routed_experts.w13" not in a.remat_region and "moe_gate_up" not in a.tensor_name
            ]
            offload_on = True
        else:  # "offload_ddr"
            kept = unique_acts
            offload_on = True
    else:
        offload_on = dist.resolved_offload_enabled and not (is_last_block and dist.keep_last_block_on_gpu)
        if gran == "none" and dist.remat_policy == "legacy":
            return 0, sum(a.nbytes for a in unique_acts), 0, [], 0, 0, 0, 0

        if dist.remat_policy == "default_w13_recomp":
            kept = [
                a for a in unique_acts
                if "routed_experts.w13" not in a.remat_region and "moe_gate_up" not in a.tensor_name
            ]
        elif dist.remat_policy == "full" or gran == "checkpoint_boundary":
            ckpts = [a for a in unique_acts if a.remat_kind == "CHECKPOINT_INPUT"]
            kept = ckpts if ckpts else (unique_acts[:1] if unique_acts else [])
        elif gran == "selective_attn_recompute":
            kept = [a for a in unique_acts if not a.recomputable_in_selective_ac]
        else:
            kept = unique_acts

    if not offload_on:
        return 0, sum(a.nbytes for a in kept), 0, [], 0, 0, 0, 0

    off_dma = 0
    hbm_ret = 0
    pinned_pool = 0
    off_sizes: list[int] = []
    small_cnt = 0
    small_bytes = 0
    meta_cnt = 0
    meta_bytes = 0

    for a in kept:
        if not a.offloadable:
            hbm_ret += a.nbytes
            meta_cnt += 1
            meta_bytes += a.nbytes
            continue
        if a.nbytes < min_bytes:
            hbm_ret += a.nbytes
            small_cnt += 1
            small_bytes += a.nbytes
            continue
        q_bytes = _quantized_transfer_bytes(a, dist, use_tt_store=use_tt_store)
        off_dma += q_bytes
        pinned_pool += next_power_of_two(q_bytes) if dist.pinned_pool_pow2_rounding else q_bytes
        off_sizes.append(q_bytes)

    return off_dma, hbm_ret, pinned_pool, off_sizes, small_cnt, small_bytes, meta_cnt, meta_bytes


def _select_offload_bytes_for_layer(
    layer: LayerTrace,
    dist: DistributedConfig,
    *,
    is_last_block: bool = False,
    action_override: LayerAction | None = None,
) -> tuple[int, int, int, int]:
    """Return `(offload_dma_bytes, hbm_retained_bytes, pinned_pool_bytes, offloaded_tensor_count)`."""
    off_dma, hbm_ret, pinned_pool, off_sizes, _, _, _, _ = _select_offload_details_for_layer(
        layer, dist, is_last_block=is_last_block, action_override=action_override
    )
    return off_dma, hbm_ret, pinned_pool, len(off_sizes)


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * q))))
    return sorted_vals[idx]


def _build_workload_access_profile(
    offloaded_tensor_bytes: list[int],
    filtered_small_cnt: int,
    filtered_small_bytes: int,
    hbm_meta_cnt: int,
    hbm_meta_bytes: int,
    ordered_summaries: list[LayerStreamSummary],
    *,
    hw: HardwareConfig,
    dist: DistributedConfig,
    pp_size: int,
    wall_s: float,
    avail_d2h_gpu: float,
    peak_d2h: float,
    avg_write_gpu: float,
) -> WorkloadAccessProfile:
    """Derive memory access granularity, DMA burstiness, slab buckets, and locality profile."""
    sizes_mb = sorted(b / MB for b in offloaded_tensor_bytes)
    n_tensors = len(sizes_mb)
    total_off_bytes = sum(offloaded_tensor_bytes)

    t_min = sizes_mb[0] if sizes_mb else 0.0
    t_p50 = _percentile(sizes_mb, 0.50)
    t_p90 = _percentile(sizes_mb, 0.90)
    t_max = sizes_mb[-1] if sizes_mb else 0.0
    t_mean = (sum(sizes_mb) / float(n_tensors)) if n_tensors > 0 else 0.0

    off_layers = [s for s in ordered_summaries if s.offload_act_mb > 0]
    ly_sizes = [s.offload_act_mb for s in off_layers]
    ly_min = min(ly_sizes) if ly_sizes else 0.0
    ly_max = max(ly_sizes) if ly_sizes else 0.0
    ly_mean = (sum(ly_sizes) / float(len(ly_sizes))) if ly_sizes else 0.0
    het_ratio = (ly_max / ly_min) if ly_min > 1e-6 else 1.0

    # DMA OPS/s (both D2H write + H2D read directions per microbatch wall time)
    layer_ops_gpu = (2.0 * len(off_layers)) / max(wall_s, 1e-6) if off_layers else 0.0
    tensor_ops_gpu = (2.0 * n_tensors) / max(wall_s, 1e-6) if n_tensors > 0 else 0.0
    tensor_ops_node = tensor_ops_gpu * hw.gpus_per_node
    burst_ratio = (peak_d2h / max(avg_write_gpu, 1e-6)) if (peak_d2h > 0 and avg_write_gpu > 0) else 0.0

    # R/W turnaround frequency: PP=1 switches twice per microbatch (Fwd Write <-> Bwd Read);
    # PP > 1 (1F1B) interleaves forward writes and backward reads across layers -> higher tWTR rate
    if n_tensors == 0:
        rw_hz = 0.0
    elif pp_size > 1:
        rw_hz = float(len(off_layers)) / max(wall_s, 1e-6)
    else:
        rw_hz = 2.0 / max(wall_s, 1e-6)

    # Size bucket histogram
    bucket_defs = [
        ("<4MB", 0.0, 4.0),
        ("4-16MB", 4.0, 16.0),
        ("16-64MB", 16.0, 64.0),
        ("64-256MB", 64.0, 256.0),
        ("256MB-1GB", 256.0, 1024.0),
        (">=1GB", 1024.0, float("inf")),
    ]
    bucket_counts = {label: 0 for label, _, _ in bucket_defs}
    bucket_bytes = {label: 0.0 for label, _, _ in bucket_defs}
    for sz_b in offloaded_tensor_bytes:
        sz_mb = sz_b / MB
        for label, lo, hi in bucket_defs:
            if lo <= sz_mb < hi:
                bucket_counts[label] += 1
                bucket_bytes[label] += float(sz_b)
                break
    bucket_pct = {
        label: round((bucket_bytes[label] / float(total_off_bytes)) * 100.0, 2) if total_off_bytes > 0 else 0.0
        for label, _, _ in bucket_defs
    }

    # Contiguous streaming % (>= 1 MiB contiguous storages)
    large_bytes = sum(b for b in offloaded_tensor_bytes if b >= (1 << 20))
    contig_pct = (large_bytes / float(total_off_bytes)) * 100.0 if total_off_bytes > 0 else 100.0

    # PCIe TLP & DMA descriptor efficiency:
    # 512B MPS payload / (512B + 24B TLP+DLLP header) ~= 95.5% ceiling, weighted by descriptor amortization
    # where S_desc = avail_bw * 10us DMA launch latency (~0.54 MB on PCIe5 54 GB/s)
    tlp_ceiling = 0.955 if not hw.ddr_is_cxl else 0.90
    s_desc_bytes = max(65536.0, avail_d2h_gpu * 1e9 * 10e-6)
    if total_off_bytes > 0:
        eff_num = sum(b * (b / (b + s_desc_bytes)) for b in offloaded_tensor_bytes)
        pcie_eff_pct = (eff_num / float(total_off_bytes)) * tlp_ceiling * 100.0
    else:
        pcie_eff_pct = 0.0

    # DRAM Row-Buffer Hit Rate: sequential streaming of multi-MB slabs hits ~95% on 8KB DRAM pages;
    # penalized by small chunks (<4MB) and frequent R/W turnarounds (PP > 1 or FSDP CPU offload)
    if n_tensors > 0:
        small_byte_frac = bucket_pct["<4MB"] / 100.0
        twtr_penalty = 5.5 if (pp_size > 1 or dist.fsdp_cpu_offload) else 1.0
        cxl_penalty = 6.0 if hw.ddr_is_cxl else 0.0
        row_hit_pct = max(55.0, min(97.0, 96.0 - 18.0 * small_byte_frac - twtr_penalty - cxl_penalty))
    else:
        row_hit_pct = 0.0

    page_rec = (
        "1GB HugePages (pinned pool >=256MB slabs) + PCIe MPS=512B / MRRS=4KB"
        if t_p90 >= 256.0
        else "2MB HugePages (64B cacheline aligned) + PCIe MPS=512B / MRRS=4KB"
    )

    # Per-layer-type heterogeneity breakdown (e.g., SWA vs CSA vs HCA in DeepSeek-V4)
    by_type: dict[str, list[LayerStreamSummary]] = {}
    for s in ordered_summaries:
        by_type.setdefault(s.layer_type, []).append(s)
    layer_type_breakdown: dict[str, dict[str, float]] = {}
    for ltype, items in by_type.items():
        active_items = [x for x in items if x.offload_act_mb > 0]
        layer_type_breakdown[ltype] = {
            "layer_count": float(len(items)),
            "offloaded_layers": float(len(active_items)),
            "mean_saved_mb": round(sum(x.saved_act_mb for x in items) / float(len(items)), 2),
            "mean_offload_mb": round(
                sum(x.offload_act_mb for x in active_items) / float(len(active_items)), 2
            ) if active_items else 0.0,
            "peak_d2h_gb_s": round(max((x.req_d2h_bw_gb_s for x in active_items), default=0.0), 2),
        }

    return WorkloadAccessProfile(
        offloaded_tensor_count=n_tensors,
        tensor_size_min_mb=t_min,
        tensor_size_p50_mb=t_p50,
        tensor_size_p90_mb=t_p90,
        tensor_size_max_mb=t_max,
        tensor_size_mean_mb=t_mean,
        filtered_small_tensor_count=filtered_small_cnt,
        filtered_small_tensor_mb=filtered_small_bytes / MB,
        hbm_pinned_meta_count=hbm_meta_cnt,
        hbm_pinned_meta_mb=hbm_meta_bytes / MB,
        layer_group_min_mb=ly_min,
        layer_group_mean_mb=ly_mean,
        layer_group_max_mb=ly_max,
        layer_heterogeneity_ratio=het_ratio,
        layer_dma_ops_per_sec_per_gpu=layer_ops_gpu,
        tensor_dma_ops_per_sec_per_gpu=tensor_ops_gpu,
        tensor_dma_ops_per_sec_per_node=tensor_ops_node,
        burst_to_avg_write_ratio=burst_ratio,
        rw_turnaround_hz_per_gpu=rw_hz,
        contiguous_streaming_pct=contig_pct,
        pcie_dma_efficiency_pct=pcie_eff_pct,
        estimated_dram_row_hit_pct=row_hit_pct,
        recommended_page_alignment=page_rec,
        size_bucket_counts=bucket_counts,
        size_bucket_bytes_pct=bucket_pct,
        layer_type_breakdown=layer_type_breakdown,
    )


def _compute_exposed_comm_ms(
    comms: list[CommOpRecord],
    ops: list[ComputeOpRecord],
) -> tuple[float, bool]:
    """Compute exposed communication time using `(launch_op_id -> wait_op_id)` DAGs when available."""
    if not comms:
        return 0.0, False

    op_times = {op.op_id: op.duration_ms for op in ops}
    ordered_ops = sorted(ops, key=lambda o: o.op_id)
    exposed_total = 0.0
    used_dag = False

    for c in comms:
        if not c.overlappable:
            exposed_total += c.duration_ms
            continue
        if c.launch_op_id > 0 and c.wait_op_id > c.launch_op_id and ordered_ops:
            used_dag = True
            # Concurrent compute time between async launch and `wait_tensor` synchronization
            overlap_window_ms = sum(
                op_times.get(op.op_id, 0.0)
                for op in ordered_ops
                if c.launch_op_id <= op.op_id <= c.wait_op_id
            )
            exposed_total += max(0.0, c.duration_ms - overlap_window_ms)
        else:
            exposed_total += c.duration_ms * (1.0 - c.overlap_fraction)

    return exposed_total, used_dag


def _recomp_bwd_multiplier(action: LayerAction, dist: DistributedConfig, *, has_override: bool) -> float:
    if has_override:
        if action == "recomp_full":
            return 1.50
        if action == "recomp_selective":
            return 1.16
        if action == "recomp_w13_offload":
            return 1.14
        return 1.0
    if dist.remat_policy == "default_w13_recomp":
        return 1.14
    if dist.remat_policy == "full" or dist.resolved_granularity == "checkpoint_boundary":
        return 1.50
    if dist.resolved_granularity == "selective_attn_recompute":
        return 1.16
    return 1.0


def simulate_trace_offload(
    trace: ExecutionTrace,
    hw: HardwareConfig,
    dist: DistributedConfig,
    *,
    layer_policies: dict[int, LayerAction] | None = None,
) -> TraceOffloadReport:
    """Run exact 3-stream (Compute || Comm || DMA) timeline simulation over `ExecutionTrace`.

    When `layer_policies` is provided (`{layer_idx: LayerAction}`), each layer executes its own
    keep-HBM, DDR-offload, hybrid w13-recomp+offload, selective-AC, or full-recompute policy,
    enabling cross-layer DMA drain windows during interleaved recompute/offload schedules.
    """
    avail_ddr_write_gpu = hw.ddr_eff_write_bw_per_node_gb_s / float(hw.gpus_per_node)
    avail_ddr_read_gpu = hw.ddr_eff_read_bw_per_node_gb_s / float(hw.gpus_per_node)
    avail_ddr_mixed_gpu = hw.ddr_eff_mixed_bw_per_node_gb_s / float(hw.gpus_per_node)

    # Under PP > 1 (or FSDP CPU param offload), D2H & H2D run concurrently across microbatches ->
    # share host link & DDR mixed RW budget (matching TorchTitan ACTIVATION_STORE.md:286!)
    has_duplex_contention = (trace.pp_size > 1) or dist.fsdp_cpu_offload
    ic_eff = hw.pcie_bw_gb_s_unidir * (hw.pcie_duplex_eff if has_duplex_contention else 1.0)
    ddr_d2h_eff = avail_ddr_mixed_gpu if has_duplex_contention else avail_ddr_write_gpu
    ddr_h2d_eff = avail_ddr_mixed_gpu if has_duplex_contention else avail_ddr_read_gpu

    avail_d2h_gpu = min(ic_eff, ddr_d2h_eff)
    avail_h2d_gpu = min(ic_eff, ddr_h2d_eff)
    dma_jitter_ms = (hw.ddr_p99_jitter_us / 1000.0) + (0.04 if hw.ddr_is_cxl else 0.015)

    # FSDP2 CPUOffloadPolicy serializes backward parameter copy-in ahead of activation reload
    fsdp_param_copyin_ms = 0.0
    if dist.fsdp_cpu_offload and trace.effective_layers_on_rank > 0 and trace.param_bytes_on_rank > 0:
        layer_shard_gb = (trace.param_bytes_on_rank / float(trace.effective_layers_on_rank)) / 1e9
        fsdp_param_copyin_ms = (layer_shard_gb / max(avail_h2d_gpu, 0.5)) * 1000.0

    events: list[StreamEvent] = []
    summaries_by_layer: dict[int, LayerStreamSummary] = {}

    t_comp = 0.0
    t_dma_d2h_free = 0.0
    d2h_finish_by_layer: dict[int, float] = {}
    active_d2h_queue: list[float] = []
    prefetch_depth = max(1, dist.prefetch_depth)

    total_compute_ms = 0.0
    total_exposed_comm_ms = 0.0
    total_dma_ms = 0.0
    total_stall_ms = 0.0
    total_offload_bytes_stage = 0
    total_pinned_pool_bytes_stage = 0
    total_retained_bytes_stage = 0
    total_no_opt_act_bytes_stage = 0
    total_offloaded_tensors_stage = 0
    all_offloaded_tensor_bytes: list[int] = []
    total_filtered_small_cnt = 0
    total_filtered_small_bytes = 0
    total_hbm_meta_cnt = 0
    total_hbm_meta_bytes = 0
    max_single_layer_offload_bytes = 0
    offloaded_layer_count = 0
    any_dag_comm = False

    n_layers = len(trace.layers)
    has_override = layer_policies is not None
    quant_overhead = 1.025 if dist.resolved_offload_dtype_bytes < 2.0 else 1.0

    # --- FORWARD PASS (Layer 0 -> L-1) ---
    for idx, ly in enumerate(trace.layers):
        is_last = idx == n_layers - 1
        override_act: LayerAction | None = layer_policies.get(ly.layer_idx) if layer_policies is not None else None
        effective_act: LayerAction = (
            override_act if override_act is not None else _resolve_default_layer_action(dist, is_last_block=is_last)
        )
        off_b, ret_b, pool_b, off_sizes, filt_cnt, filt_b, meta_cnt, meta_b = _select_offload_details_for_layer(
            ly, dist, is_last_block=is_last, action_override=override_act
        )
        total_offload_bytes_stage += off_b
        total_pinned_pool_bytes_stage += pool_b
        total_retained_bytes_stage += ret_b
        total_no_opt_act_bytes_stage += ly.unique_saved_activation_bytes
        total_offloaded_tensors_stage += len(off_sizes)
        all_offloaded_tensor_bytes.extend(off_sizes)
        total_filtered_small_cnt += filt_cnt
        total_filtered_small_bytes += filt_b
        total_hbm_meta_cnt += meta_cnt
        total_hbm_meta_bytes += meta_b
        if off_b > 0:
            max_single_layer_offload_bytes = max(max_single_layer_offload_bytes, off_b)
            offloaded_layer_count += 1

        # Backpressure / ActivationStore free point (staging buffer slots = prefetch_depth)
        fwd_stall = 0.0
        if off_b > 0 and len(active_d2h_queue) >= prefetch_depth:
            oldest_done = active_d2h_queue.pop(0)
            if oldest_done > t_comp:
                fwd_stall = oldest_done - t_comp
                t_comp = oldest_done
                total_stall_ms += fwd_stall

        layer_quant_mult = quant_overhead if off_b > 0 else 1.0
        fwd_comp_ms = ly.forward_compute_ms * layer_quant_mult
        fwd_exp_comm_ms, used_dag_f = _compute_exposed_comm_ms(ly.forward_comms, ly.forward_ops)
        any_dag_comm = any_dag_comm or used_dag_f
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
        if off_b > 0:
            d2h_dur = ((off_b / 1e9) / max(avail_d2h_gpu, 0.1)) * 1000.0 + dma_jitter_ms
            d2h_start = max(t_comp, t_dma_d2h_free)
            d2h_end = d2h_start + d2h_dur
            t_dma_d2h_free = d2h_end
            d2h_finish_by_layer[ly.layer_idx] = d2h_end
            active_d2h_queue.append(d2h_end)
            total_dma_ms += d2h_dur
            events.append(
                StreamEvent("dma_d2h", ly.layer_idx, "forward", f"L{ly.layer_idx}_D2H_Offload", d2h_start, d2h_end, off_b)
            )
            eff_win_s = max(((fwd_comp_ms + fwd_exp_comm_ms) * dist.overlap_efficiency) / 1000.0, 1e-6)
            req_d2h_bw = (off_b / 1e9) / eff_win_s
        else:
            d2h_dur = 0.0
            d2h_finish_by_layer[ly.layer_idx] = t_comp
            req_d2h_bw = 0.0

        fwd_flops_g = sum(op.flops for op in ly.forward_ops) / 1e9
        denom_mb = (off_b / MB) if off_b > 0 else max(ly.unique_saved_activation_bytes / MB, 1e-6)
        comp_density = fwd_flops_g / max(denom_mb, 1e-6)

        summaries_by_layer[ly.layer_idx] = LayerStreamSummary(
            layer_idx=ly.layer_idx,
            layer_type=ly.layer_type,
            num_compute_ops=len(ly.forward_ops) + len(ly.backward_ops),
            num_comm_ops=len(ly.forward_comms) + len(ly.backward_comms),
            num_saved_tensors=len(ly.saved_activations),
            saved_act_mb=ly.unique_saved_activation_bytes / MB,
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
            pinned_pool_mb=pool_b / MB,
            kept_on_gpu_override=(override_act is None and is_last and dist.keep_last_block_on_gpu),
            fwd_flops_g=fwd_flops_g,
            compute_density_gflops_per_mb=comp_density,
            recompute_cost_ms=0.50 * ly.backward_compute_ms,
            assigned_action=effective_act,
        )

    # --- BACKWARD PASS (Layer L-1 -> 0) ---
    t_fwd_end = t_comp
    t_dma_h2d_free = t_fwd_end
    bwd_layers = list(reversed(trace.layers))
    h2d_ready_times: dict[int, float] = {}
    bwd_slot_free_queue: list[float] = []

    for pos, ly in enumerate(bwd_layers):
        is_last = pos == 0
        override_act = layer_policies.get(ly.layer_idx) if layer_policies is not None else None
        effective_act = (
            override_act if override_act is not None else _resolve_default_layer_action(dist, is_last_block=is_last)
        )
        off_b, _, _, _ = _select_offload_bytes_for_layer(
            ly, dist, is_last_block=is_last, action_override=override_act
        )
        used_h2d_slot = False
        if off_b > 0:
            h2d_dur = ((off_b / 1e9) / max(avail_h2d_gpu, 0.1)) * 1000.0 + dma_jitter_ms + fsdp_param_copyin_ms
            if pos == 0:
                h2d_ready_times[ly.layer_idx] = t_comp
                summaries_by_layer[ly.layer_idx].bwd_dma_ms = 0.0
            else:
                slot_ready = (
                    bwd_slot_free_queue.pop(0) if len(bwd_slot_free_queue) >= prefetch_depth else t_fwd_end
                )
                h2d_start = max(t_dma_h2d_free, d2h_finish_by_layer[ly.layer_idx], slot_ready)
                h2d_end = h2d_start + h2d_dur
                t_dma_h2d_free = h2d_end
                h2d_ready_times[ly.layer_idx] = h2d_end
                total_dma_ms += h2d_dur
                summaries_by_layer[ly.layer_idx].bwd_dma_ms = h2d_dur
                used_h2d_slot = True
                events.append(
                    StreamEvent("dma_h2d", ly.layer_idx, "backward", f"L{ly.layer_idx}_H2D_Prefetch", h2d_start, h2d_end, off_b)
                )
        else:
            h2d_ready_times[ly.layer_idx] = t_comp

        bwd_stall = 0.0
        ready_t = h2d_ready_times[ly.layer_idx]
        if ready_t > t_comp:
            bwd_stall = ready_t - t_comp
            t_comp = ready_t
            total_stall_ms += bwd_stall

        recomp_bwd_mult_l = _recomp_bwd_multiplier(effective_act, dist, has_override=has_override)
        layer_quant_mult = quant_overhead if off_b > 0 else 1.0
        bwd_comp_ms = ly.backward_compute_ms * recomp_bwd_mult_l * layer_quant_mult
        bwd_exp_comm_ms, used_dag_b = _compute_exposed_comm_ms(ly.backward_comms, ly.backward_ops)
        any_dag_comm = any_dag_comm or used_dag_b
        bwd_total_comm_ms = ly.backward_comm_ms

        start_b = t_comp
        t_comp += bwd_comp_ms + bwd_exp_comm_ms
        total_compute_ms += bwd_comp_ms
        total_exposed_comm_ms += bwd_exp_comm_ms
        if used_h2d_slot:
            bwd_slot_free_queue.append(t_comp)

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
        if off_b > 0:
            bwd_win_s = max(((bwd_comp_ms + bwd_exp_comm_ms) * dist.overlap_efficiency) / 1000.0, 1e-6)
            sm.req_h2d_bw_gb_s = (off_b / 1e9) / bwd_win_s

    ordered_summaries = [summaries_by_layer[ly.layer_idx] for ly in trace.layers]

    # Capacity aggregations (accounting for PP in-flight microbatches & _PinnedBufferPool)
    inflight = trace.in_flight_microbatches_peak
    base_hbm_gb = (trace.param_bytes_on_rank + trace.grad_bytes_on_rank + trace.optimizer_bytes_on_rank) / GIB + 3.0
    hbm_act_no_opt_gb = (total_no_opt_act_bytes_stage * inflight) / GIB
    staging_gb = (
        (min(prefetch_depth, offloaded_layer_count) * max_single_layer_offload_bytes) / GIB
        if total_offload_bytes_stage > 0
        else 0.0
    )
    hbm_act_with_off_gb = (total_retained_bytes_stage * inflight) / GIB + staging_gb

    ddr_act_net_gpu_gb = (total_offload_bytes_stage * inflight) / GIB if total_offload_bytes_stage > 0 else 0.0
    if dist.pinned_pool_pow2_rounding and total_offload_bytes_stage > 0:
        pool_ratio = total_pinned_pool_bytes_stage / float(total_offload_bytes_stage)
        req_ddr_gpu_gb = ((total_pinned_pool_bytes_stage * inflight) / GIB) * 1.05
    else:
        pool_ratio = 1.0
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
    wall_s = max(mb_wall_ms / 1000.0, 1e-6)
    avg_write_gpu = (total_offload_bytes_stage / 1e9) / wall_s if total_offload_bytes_stage > 0 else 0.0
    avg_read_gpu = avg_write_gpu
    avg_tensor_mb = (
        (total_offload_bytes_stage / MB) / float(total_offloaded_tensors_stage)
        if total_offloaded_tensors_stage > 0
        else 0.0
    )

    access_profile = _build_workload_access_profile(
        all_offloaded_tensor_bytes,
        total_filtered_small_cnt,
        total_filtered_small_bytes,
        total_hbm_meta_cnt,
        total_hbm_meta_bytes,
        ordered_summaries,
        hw=hw,
        dist=dist,
        pp_size=trace.pp_size,
        wall_s=wall_s,
        avail_d2h_gpu=avail_d2h_gpu,
        peak_d2h=peak_d2h,
        avg_write_gpu=avg_write_gpu,
    )

    # Dual Roofline regime breakdown
    all_ops = [op for ly in trace.layers for op in (*ly.forward_ops, *ly.backward_ops)]
    all_comms = [c for ly in trace.layers for c in (*ly.forward_comms, *ly.backward_comms)]
    comp_bound_pct = (
        100.0 * sum(1 for o in all_ops if o.roofline_regime == "compute_bound") / float(len(all_ops))
        if all_ops
        else 0.0
    )
    comm_lat_pct = (
        100.0 * sum(1 for c in all_comms if c.roofline_regime == "latency_bound") / float(len(all_comms))
        if all_comms
        else 0.0
    )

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
        avg_write_gb_s_per_gpu=avg_write_gpu,
        avg_read_gb_s_per_gpu=avg_read_gpu,
        avg_write_size_per_tensor_mb=avg_tensor_mb,
        pinned_pool_overhead_ratio=pool_ratio,
        compute_bound_ops_pct=comp_bound_pct,
        comm_latency_bound_ops_pct=comm_lat_pct,
        dag_driven_comm_overlap=any_dag_comm,
        access_profile=access_profile,
        layer_summaries=ordered_summaries,
        events=events,
    )

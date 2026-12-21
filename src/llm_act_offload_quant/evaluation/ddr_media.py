"""7-Dimension DDR media characteristic requirements evaluator and 6-tier suitability matrix."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

from ..core.constants import GB, STANDARD_NODE_DDR_TIERS_GB
from ..core.schemas import (
    ArchitectureAnalysisResult,
    DDRRequirementsReport,
    DistributedConfig,
    HardwareConfig,
    ModelConfig,
)
from ..distributed.registry import analyze_architecture


def snap_node_ddr_gb(required_gb: float) -> int:
    """Round node DDR requirement up to the nearest standard enterprise server DIMM tier."""
    for tier in STANDARD_NODE_DDR_TIERS_GB:
        if required_gb <= tier:
            return tier
    return int(math.ceil(required_gb / 4096.0) * 4096)


def evaluate_ddr_requirements(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    arch: ArchitectureAnalysisResult | None = None,
) -> DDRRequirementsReport:
    """Quantify all 7 dimensions of DDR media requirements and performance impact."""
    if arch is None:
        arch = analyze_architecture(model, hw, dist)

    # 1. Capacity Requirements
    if arch.offload_enabled or arch.ddr_co_offload_per_gpu_gb > 0.0:
        req_cap_per_gpu_gb = (
            arch.ddr_act_net_per_gpu_gb * dist.pinned_frag_factor
            + arch.ddr_co_offload_per_gpu_gb * 1.15
        )
    else:
        req_cap_per_gpu_gb = 0.0

    req_cap_per_node_gb = req_cap_per_gpu_gb * hw.gpus_per_node + dist.host_os_reserve_gb
    rec_node_ddr_gb = snap_node_ddr_gb(req_cap_per_node_gb)
    cap_util_pct = (req_cap_per_node_gb / hw.ddr_capacity_per_node_gb) * 100.0
    ddr_cap_sufficient = req_cap_per_node_gb <= hw.ddr_capacity_per_node_gb

    hbm_fits_no_opt = arch.hbm_total_no_opt_gb <= hw.gpu_hbm_gb
    hbm_fits_current = arch.hbm_total_current_gb <= hw.gpu_hbm_gb

    # 2. Bandwidth Requirements (Zero-Stall Overlap)
    fwd_eff_window_s = max((arch.layer_fwd_window_ms * dist.overlap_efficiency) / 1000.0, 1e-6)
    bwd_eff_window_s = max((arch.layer_bwd_window_ms * dist.overlap_efficiency) / 1000.0, 1e-6)
    layer_offload_gb = (arch.act_offload_per_layer_mb / 1000.0) if arch.offload_enabled else 0.0

    act_d2h_bw_gpu = layer_offload_gb / fwd_eff_window_s if arch.offload_enabled else 0.0
    act_h2d_bw_gpu = layer_offload_gb / bwd_eff_window_s if arch.offload_enabled else 0.0

    req_d2h_gpu = act_d2h_bw_gpu + arch.co_offload_fwd_d2h_gb_s
    req_h2d_gpu = act_h2d_bw_gpu + arch.co_offload_bwd_h2d_gb_s

    if arch.pp_size > 1 and arch.offload_enabled:
        req_mixed_gpu = max(
            req_d2h_gpu + arch.co_offload_fwd_h2d_gb_s,
            req_h2d_gpu + arch.co_offload_bwd_d2h_gb_s,
            0.70 * (act_d2h_bw_gpu + act_h2d_bw_gpu),
        )
    else:
        req_mixed_gpu = max(
            req_d2h_gpu + arch.co_offload_fwd_h2d_gb_s,
            req_h2d_gpu + arch.co_offload_bwd_d2h_gb_s,
        )

    req_node_write = req_d2h_gpu * hw.gpus_per_node
    req_node_read = req_h2d_gpu * hw.gpus_per_node
    req_node_mixed = req_mixed_gpu * hw.gpus_per_node

    req_node_peak_ddr = max(
        req_node_write / max(hw.ddr_write_eff, 0.1),
        req_node_read / max(hw.ddr_read_eff, 0.1),
        req_node_mixed / max(hw.ddr_mixed_rw_eff, 0.1),
    )
    rw_asym = (req_d2h_gpu / req_h2d_gpu) if req_h2d_gpu > 1e-6 else 0.0

    # 3. Available Bandwidth & Stall / MFU Impact
    avail_ic_unidir = hw.pcie_bw_gb_s_unidir
    avail_ddr_write_gpu = hw.ddr_eff_write_bw_per_node_gb_s / float(hw.gpus_per_node)
    avail_ddr_read_gpu = hw.ddr_eff_read_bw_per_node_gb_s / float(hw.gpus_per_node)
    avail_ddr_mixed_gpu = hw.ddr_eff_mixed_bw_per_node_gb_s / float(hw.gpus_per_node)

    has_fwd_duplex = arch.co_offload_fwd_h2d_gb_s > 0.0
    has_bwd_duplex = arch.co_offload_bwd_d2h_gb_s > 0.0
    ic_fwd_eff = avail_ic_unidir * (hw.pcie_duplex_eff if has_fwd_duplex else 1.0)
    ic_bwd_eff = avail_ic_unidir * (hw.pcie_duplex_eff if has_bwd_duplex else 1.0)

    ddr_fwd_share = avail_ddr_mixed_gpu if has_fwd_duplex else avail_ddr_write_gpu
    ddr_bwd_share = avail_ddr_mixed_gpu if has_bwd_duplex else avail_ddr_read_gpu

    eff_d2h_gpu = min(ic_fwd_eff, ddr_fwd_share)
    eff_h2d_gpu = min(ic_bwd_eff, ddr_bwd_share)

    eff_act_d2h = max(0.5, eff_d2h_gpu - arch.co_offload_fwd_d2h_gb_s)
    eff_act_h2d = max(0.5, eff_h2d_gpu - arch.co_offload_bwd_h2d_gb_s)

    if arch.offload_enabled and layer_offload_gb > 0.0:
        dma_overhead_ms = (hw.ddr_p99_jitter_us / 1000.0) + (0.04 if hw.ddr_is_cxl else 0.015)
        fwd_dma_ms = (layer_offload_gb / eff_act_d2h) * 1000.0 + dma_overhead_ms
        bwd_dma_ms = (layer_offload_gb / eff_act_h2d) * 1000.0 + dma_overhead_ms

        fwd_stall_layer_ms = max(0.0, fwd_dma_ms - arch.layer_fwd_window_ms * dist.overlap_efficiency)
        bwd_stall_layer_ms = max(0.0, bwd_dma_ms - arch.layer_bwd_window_ms * dist.overlap_efficiency)

        total_dma_ms = (fwd_dma_ms + bwd_dma_ms) * arch.offloaded_layers_per_rank * arch.grad_accum_steps
        exposed_act_stall_ms = (
            (fwd_stall_layer_ms + bwd_stall_layer_ms) * arch.offloaded_layers_per_rank * arch.grad_accum_steps
        )
        overlap_achieved_pct = max(
            0.0, min(100.0, (1.0 - exposed_act_stall_ms / max(total_dma_ms, 1e-6)) * 100.0)
        )
    else:
        fwd_stall_layer_ms = 0.0
        bwd_stall_layer_ms = 0.0
        exposed_act_stall_ms = 0.0
        overlap_achieved_pct = 100.0

    if arch.cpu_adam_step_ddr_bytes_per_gpu > 0.0:
        cpu_adam_node_bytes = arch.cpu_adam_step_ddr_bytes_per_gpu * hw.gpus_per_node
        cpu_adam_ms = (cpu_adam_node_bytes / (hw.ddr_eff_mixed_bw_per_node_gb_s * GB)) * 1000.0
    else:
        cpu_adam_ms = 0.0

    total_offload_stall_ms = exposed_act_stall_ms + cpu_adam_ms
    final_step_time_ms = arch.base_step_time_ms + total_offload_stall_ms
    slowdown_pct = (total_offload_stall_ms / max(arch.base_step_time_ms, 1e-6)) * 100.0

    tokens_per_step = model.global_batch_size * model.seq_len
    tokens_per_sec = tokens_per_step / (final_step_time_ms / 1000.0)
    eff_gpu_peak_tflops = hw.peak_tflops_for_precision(dist.compute_dtype)
    peak_cluster_flops_s = eff_gpu_peak_tflops * 1e12 * hw.total_gpus
    total_useful_flops = arch.effective_model_flops_per_step * hw.total_gpus
    mfu_pct = (total_useful_flops / ((final_step_time_ms / 1000.0) * peak_cluster_flops_s)) * 100.0

    if not hbm_fits_current:
        bottleneck = "HBM_OOM"
    elif not ddr_cap_sufficient:
        bottleneck = "DDR_CAPACITY_BOUND"
    elif arch.offload_enabled and (fwd_stall_layer_ms > 0.01 or bwd_stall_layer_ms > 0.01):
        bottleneck = "PCIE_INTERCONNECT_BOUND" if ic_fwd_eff < ddr_fwd_share else "DDR_WRITE_BW_BOUND"
    elif cpu_adam_ms > arch.base_step_time_ms * 0.05:
        bottleneck = "CPU_ADAM_DDR_BW_BOUND"
    else:
        bottleneck = "COMPUTE_BOUND_OK"

    # 4. Access Granularity, Latency & NUMA Topology
    dma_chunk_mb = arch.act_offload_per_layer_mb if arch.offload_enabled else 0.0
    step_s = max(final_step_time_ms / 1000.0, 1e-6)
    if arch.offload_enabled and final_step_time_ms > 0:
        writes_per_step_gpu = arch.offloaded_layers_per_rank * arch.grad_accum_steps
        reads_per_step_gpu = arch.offloaded_layers_per_rank * arch.grad_accum_steps
        writes_per_sec_gpu = writes_per_step_gpu / step_s
        reads_per_sec_gpu = reads_per_step_gpu / step_s
        transfers_per_step_node = (writes_per_step_gpu + reads_per_step_gpu) * hw.gpus_per_node
        dma_ops_per_sec = transfers_per_step_node / step_s
    else:
        writes_per_sec_gpu = 0.0
        reads_per_sec_gpu = 0.0
        dma_ops_per_sec = 0.0

    # Typical saved offloadable tensors per Transformer layer:
    # Dense: ~9 tensors (norms/residuals, Q, K, V, O, MLP gate/up/swiglu); MoE: ~11-12 tensors
    tensors_per_layer = (
        1.0
        if dist.resolved_granularity == "checkpoint_boundary"
        else (12.0 if model.is_moe else 9.0)
    )
    write_size_layer_mb = dma_chunk_mb
    read_size_layer_mb = dma_chunk_mb
    avg_write_tensor_mb = (write_size_layer_mb / tensors_per_layer) if write_size_layer_mb > 0 else 0.0

    min_prefetch_depth = 3 if (hw.ddr_is_cxl or slowdown_pct > 5.0) else (2 if arch.offload_enabled else 0)
    max_tail_ms = max(0.05, arch.layer_fwd_window_ms * 0.015)

    numa_channels_per_gpu = hw.ddr_channels_per_socket / max(hw.gpus_per_socket, 1.0)
    numa_balanced = (hw.gpus_per_node % max(1, hw.numa_sockets_per_node) == 0) and (numa_channels_per_gpu >= 2.0)

    # 5. Endurance, Sustained Average Write/Read Rates, Thermal & RAS Reliability
    if arch.offload_enabled and final_step_time_ms > 0:
        gpu_write_gb_step = (
            layer_offload_gb * arch.offloaded_layers_per_rank * arch.grad_accum_steps
            + (arch.cpu_adam_step_ddr_bytes_per_gpu * 0.5 / GB)
        )
        gpu_read_gb_step = (
            layer_offload_gb * arch.offloaded_layers_per_rank * arch.grad_accum_steps
            + (arch.cpu_adam_step_ddr_bytes_per_gpu * 0.5 / GB)
        )
        avg_write_gpu = gpu_write_gb_step / step_s
        avg_read_gpu = gpu_read_gb_step / step_s
        node_write_bw_sustained = avg_write_gpu * hw.gpus_per_node
        avg_read_node = avg_read_gpu * hw.gpus_per_node
        node_tbw_day = (node_write_bw_sustained * 86400.0) / 1000.0
        dimm_tbw_day = node_tbw_day / max(1, hw.ddr_dimms_per_node)
    else:
        avg_write_gpu = 0.0
        avg_read_gpu = 0.0
        node_write_bw_sustained = 0.0
        avg_read_node = 0.0
        node_tbw_day = 0.0
        dimm_tbw_day = 0.0

    write_bw_util_pct = (req_d2h_gpu / max(eff_d2h_gpu, 1e-6)) * 100.0 if arch.offload_enabled else 0.0
    read_bw_util_pct = (req_h2d_gpu / max(eff_h2d_gpu, 1e-6)) * 100.0 if arch.offload_enabled else 0.0

    cluster_total_ddr_tb = (max(hw.ddr_capacity_per_node_gb, rec_node_ddr_gb) * hw.num_nodes) / 1024.0
    if cluster_total_ddr_tb >= 500.0:
        ras_tier = "Chipkill/SDDC + On-Die ECC + Patrol Scrubbing + Hard/Soft PPR + Poison Containment"
    elif cluster_total_ddr_tb >= 64.0:
        ras_tier = "SDDC/x4 Chipkill + On-Die ECC + Patrol Scrubbing + Soft PPR"
    else:
        ras_tier = "SECDED + On-Die ECC + Demand Scrubbing"

    write_duty = node_write_bw_sustained / max(hw.ddr_eff_write_bw_per_node_gb_s, 1.0)
    if write_duty >= 0.65:
        thermal_risk = "HIGH (>65% sustained DDR write duty; risk of >85C 2x-Refresh bandwidth throttling)"
    elif write_duty >= 0.35:
        thermal_risk = "MEDIUM (35-65% sustained write duty; ensure front-to-back DIMM airflow)"
    else:
        thermal_risk = "LOW (<35% sustained write duty)"

    # 6. Hardware Sizing Recommendations
    ch_eff_write_6400 = (6400.0 * 8.0 / 1000.0) * hw.ddr_write_eff
    min_ch_per_socket = max(
        4,
        math.ceil((req_node_write / max(1, hw.numa_sockets_per_node)) / max(ch_eff_write_6400, 1.0)),
    )

    if req_d2h_gpu <= 24.0:
        min_pcie = "PCIe Gen4 x16 (>=25 GB/s eff)"
    elif req_d2h_gpu <= 52.0:
        min_pcie = "PCIe Gen5 x16 (>=52 GB/s eff)"
    elif req_d2h_gpu <= 105.0:
        min_pcie = "PCIe Gen6 x16 (>=105 GB/s eff) or FP8 Offload over PCIe5"
    else:
        min_pcie = "NVLink-C2C (>=400 GB/s) or Hybrid Selective-AC + FP8/FP4 Offload"

    recs: list[str] = []
    if bottleneck == "HBM_OOM":
        recs.append(
            f"HBM OOM ({arch.hbm_total_current_gb:.1f} GB > {hw.gpu_hbm_gb:.0f} GB): "
            f"enable DDR activation offloading, FP8/FP4 offload, or increase TP/PP/CP."
        )
    if bottleneck == "DDR_CAPACITY_BOUND":
        recs.append(
            f"Host DDR insufficient ({req_cap_per_node_gb:.0f} GB needed > {hw.ddr_capacity_per_node_gb:.0f} GB): "
            f"expand node DDR to >= {rec_node_ddr_gb} GB or use FP8/FP4/Selective-AC offload."
        )
    if bottleneck == "PCIE_INTERCONNECT_BOUND":
        recs.append(
            f"PCIe/Interconnect bottleneck ({req_d2h_gpu:.1f} GB/s req > {ic_fwd_eff:.1f} GB/s avail): "
            f"enable FP8/FP4 activation compression or upgrade to {min_pcie}."
        )
    if bottleneck == "DDR_WRITE_BW_BOUND":
        recs.append(
            f"DDR Write BW bottleneck (node req {req_node_write:.0f} GB/s > avail {hw.ddr_eff_write_bw_per_node_gb_s:.0f} GB/s): "
            f"upgrade to >= {min_ch_per_socket}ch DDR5-6400/socket or MRDIMM-8800 / NVLink-C2C."
        )
    if bottleneck == "COMPUTE_BOUND_OK" and arch.offload_enabled:
        recs.append(
            f"Zero-stall overlap achieved ({overlap_achieved_pct:.1f}% hidden): "
            f"{hw.ddr_type} + {hw.interconnect_type} fully hides activation offload."
        )
    if not numa_balanced:
        recs.append("Ensure strict NUMA-local GPU-to-Socket pinning and >=2 DDR channels per GPU.")

    return DDRRequirementsReport(
        arch=arch,
        req_ddr_cap_per_gpu_gb=req_cap_per_gpu_gb,
        req_ddr_cap_per_node_gb=req_cap_per_node_gb,
        recommended_node_ddr_gb=rec_node_ddr_gb,
        ddr_cap_utilization_pct=cap_util_pct,
        ddr_cap_sufficient=ddr_cap_sufficient,
        hbm_fits_no_opt=hbm_fits_no_opt,
        hbm_fits_current=hbm_fits_current,
        req_d2h_bw_per_gpu_gb_s=req_d2h_gpu,
        req_h2d_bw_per_gpu_gb_s=req_h2d_gpu,
        req_mixed_bw_per_gpu_gb_s=req_mixed_gpu,
        req_node_ddr_write_bw_gb_s=req_node_write,
        req_node_ddr_read_bw_gb_s=req_node_read,
        req_node_ddr_mixed_bw_gb_s=req_node_mixed,
        req_node_ddr_peak_bw_gb_s=req_node_peak_ddr,
        rw_asymmetry_ratio=rw_asym,
        avail_interconnect_unidir_per_gpu_gb_s=avail_ic_unidir,
        avail_ddr_write_per_gpu_gb_s=avail_ddr_write_gpu,
        avail_ddr_read_per_gpu_gb_s=avail_ddr_read_gpu,
        avail_ddr_mixed_per_gpu_gb_s=avail_ddr_mixed_gpu,
        effective_d2h_bw_per_gpu_gb_s=eff_d2h_gpu,
        effective_h2d_bw_per_gpu_gb_s=eff_h2d_gpu,
        primary_bottleneck=bottleneck,
        fwd_stall_per_layer_ms=fwd_stall_layer_ms,
        bwd_stall_per_layer_ms=bwd_stall_layer_ms,
        cpu_adam_step_time_ms=cpu_adam_ms,
        total_offload_stall_per_step_ms=total_offload_stall_ms,
        final_step_time_ms=final_step_time_ms,
        overlap_efficiency_achieved_pct=overlap_achieved_pct,
        step_slowdown_vs_base_pct=slowdown_pct,
        tokens_per_sec=tokens_per_sec,
        mfu_pct=mfu_pct,
        dma_chunk_size_mb=dma_chunk_mb,
        dma_ops_per_sec_per_node=dma_ops_per_sec,
        min_prefetch_depth_layers=min_prefetch_depth,
        max_tolerable_tail_latency_ms=max_tail_ms,
        numa_channels_per_gpu=numa_channels_per_gpu,
        numa_balanced=numa_balanced,
        node_write_bw_sustained_gb_s=node_write_bw_sustained,
        node_tbw_per_day=node_tbw_day,
        dimm_tbw_per_day=dimm_tbw_day,
        cluster_total_ddr_tb=cluster_total_ddr_tb,
        recommended_ras_tier=ras_tier,
        thermal_throttling_risk=thermal_risk,
        min_ddr_channels_per_socket_ddr5_6400=min_ch_per_socket,
        min_pcie_gen_recommendation=min_pcie,
        compute_dtype=dist.compute_dtype,
        activation_dtype=dist.resolved_activation_dtype_name,
        effective_gpu_peak_tflops=eff_gpu_peak_tflops,
        avg_write_gb_s_per_gpu=avg_write_gpu,
        avg_read_gb_s_per_gpu=avg_read_gpu,
        avg_read_gb_s_per_node=avg_read_node,
        write_size_per_layer_mb=write_size_layer_mb,
        read_size_per_layer_mb=read_size_layer_mb,
        avg_write_size_per_tensor_mb=avg_write_tensor_mb,
        writes_per_sec_per_gpu=writes_per_sec_gpu,
        reads_per_sec_per_gpu=reads_per_sec_gpu,
        write_bw_utilization_pct=write_bw_util_pct,
        read_bw_utilization_pct=read_bw_util_pct,
        recommendations=recs,
    )


@dataclass
class MediaTierEvaluation:
    """Suitability evaluation of a candidate DDR/Interconnect media tier for a fixed workload."""

    tier_name: str
    ddr_type: str
    interconnect_type: str
    node_ddr_gb: float
    node_eff_write_bw_gb_s: float
    bottleneck: str
    overlap_pct: float
    slowdown_pct: float
    mfu_pct: float
    pass_zero_stall: bool


def evaluate_media_matrix(
    model: ModelConfig,
    base_hw: HardwareConfig,
    dist: DistributedConfig,
) -> list[MediaTierEvaluation]:
    """Evaluate 6 representative DDR + Interconnect media tiers keeping GPU/cluster fixed."""
    tiers = [
        ("DDR5-4800 8ch + PCIe4", "DDR5-4800 RDIMM (8ch/sock)", "PCIe Gen4 x16", 8, 4800.0, 1024.0, 26.0, 0.65, 0.78, 95.0, False),
        ("DDR5-5600 12ch + PCIe5", "DDR5-5600 RDIMM (12ch/sock)", "PCIe Gen5 x16", 12, 5600.0, 2048.0, 52.0, 0.65, 0.78, 90.0, False),
        ("DDR5-6400 12ch + PCIe5", "DDR5-6400 RDIMM (12ch/sock)", "PCIe Gen5 x16", 12, 6400.0, 3072.0, 54.0, 0.66, 0.79, 88.0, False),
        ("MRDIMM-8800 12ch + PCIe6", "MRDIMM-8800 (12ch/sock)", "PCIe Gen6 x16", 12, 8800.0, 4096.0, 105.0, 0.68, 0.80, 92.0, False),
        ("CXL 3.0 DDR5 Pool + PCIe5", "CXL 3.0 Type-3 DDR5 Pool", "PCIe Gen5 / CXL 3.0", 16, 5600.0, 8192.0, 52.0, 0.52, 0.68, 280.0, True),
        ("NVLink-C2C LPDDR5X (Grace)", "LPDDR5X Unified (NVLink-C2C)", "NVLink-C2C", 16, 8533.0, 3840.0, 420.0, 0.78, 0.85, 110.0, False),
    ]
    results: list[MediaTierEvaluation] = []
    for name, ddr_t, ic_t, ch, mt, cap, pcie_bw, w_eff, r_eff, lat, is_cxl in tiers:
        hw_tier = copy.copy(base_hw)
        hw_tier.name = name
        hw_tier.ddr_type = ddr_t
        hw_tier.interconnect_type = ic_t
        hw_tier.ddr_channels_per_socket = ch
        hw_tier.ddr_mt_s = mt
        hw_tier.ddr_capacity_per_node_gb = cap
        hw_tier.pcie_bw_gb_s_unidir = pcie_bw
        hw_tier.ddr_write_eff = w_eff
        hw_tier.ddr_read_eff = r_eff
        hw_tier.ddr_mixed_rw_eff = w_eff * 0.90
        hw_tier.ddr_base_latency_ns = lat
        hw_tier.ddr_is_cxl = is_cxl

        rep = evaluate_ddr_requirements(model, hw_tier, dist)
        results.append(
            MediaTierEvaluation(
                tier_name=name,
                ddr_type=ddr_t,
                interconnect_type=ic_t,
                node_ddr_gb=cap,
                node_eff_write_bw_gb_s=hw_tier.ddr_eff_write_bw_per_node_gb_s,
                bottleneck=rep.primary_bottleneck,
                overlap_pct=rep.overlap_efficiency_achieved_pct,
                slowdown_pct=rep.step_slowdown_vs_base_pct,
                mfu_pct=rep.mfu_pct,
                pass_zero_stall=(rep.primary_bottleneck == "COMPUTE_BOUND_OK"),
            )
        )
    return results

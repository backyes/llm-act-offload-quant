"""Dual Roofline (Compute + Communication) operator timing calibrator.

Populates `duration_ms`, `arithmetic_intensity`, `roofline_regime`, and `shape_util_factor`
on every `ComputeOpRecord`, and delegates `CommOpRecord` timing to `CommRooflineModel`:
  1. Compute Roofline (works on any 0-GPU single machine):
     - Precision-aware peak TFLOPS (`bf16` / `fp8` / `fp4` / `fp32` fallback for Compressor & Sinkhorn)
     - GEMM `(M, N, K)` tile-saturation utilization curve (captures small-M MoE GroupedGEMM decay)
     - `T_op = max(FLOPs / (P_eff * eta_cat * eta_shape), HBM_Bytes / B_HBM_eff) + kernel_launch_ms`
  2. Communication Roofline (`CommRooflineModel`):
     - `T_comm = alpha_eff(topo, G) + V_algo / beta_eff(topo, S)`
  3. Optional Single-GPU CUDA-Event Empirical Calibration (when a single CUDA GPU is present):
     microbenchmarks unique GEMM shapes on 1 local GPU and overrides Roofline timings.
"""

from __future__ import annotations

from ..core.schemas import ComputePrecision, HardwareConfig
from .comm_roofline import CommRooflineModel
from .trace_ir import CommOpRecord, ComputeOpRecord, ExecutionTrace


def gemm_shape_utilization(
    input_shapes: list[tuple[int, ...]],
    *,
    m_half: float = 64.0,
    n_half: float = 64.0,
    k_half: float = 64.0,
) -> float:
    """Estimate Tensor Core tile/wave saturation factor in [0.15, 1.0] from GEMM `(M, K) x (K, N)` shapes."""
    mats = [s for s in input_shapes if len(s) in (2, 3)]
    if len(mats) < 2:
        return 1.0
    s0, s1 = mats[0], mats[1]
    if len(s0) == 2 and len(s1) == 2:
        m, k, n = float(s0[0]), float(s0[1]), float(s1[1])
    elif len(s0) == 3 and len(s1) == 3:
        # Batched or grouped GEMM: per-group M/N/K governs tile utilization
        m, k, n = float(s0[1]), float(s0[2]), float(s1[2])
    else:
        return 1.0
    if m <= 0 or n <= 0 or k <= 0:
        return 0.15
    util = (m / (m + m_half)) * (n / (n + n_half)) * (k / (k + k_half))
    return max(0.15, min(1.0, util))


class RooflineOpCostModel:
    """Hardware-calibrated Dual Roofline (Compute + Communication) timing model."""

    def __init__(
        self,
        hw: HardwareConfig,
        *,
        compute_dtype: ComputePrecision = "bf16",
        hbm_bw_eff: float = 0.72,
        kernel_launch_ms: float = 0.008,
        comm_latency_intra_ms: float = 0.015,
        comm_latency_inter_ms: float = 0.045,
        compute_util_scale: float = 1.0,
        comm_model: CommRooflineModel | None = None,
        override_op_times_ms: dict[str, float] | None = None,
    ) -> None:
        self.hw = hw
        self.compute_dtype: ComputePrecision = compute_dtype
        self.hbm_bw_eff = hbm_bw_eff
        self.kernel_launch_ms = kernel_launch_ms
        self.comm_latency_intra_ms = comm_latency_intra_ms
        self.comm_latency_inter_ms = comm_latency_inter_ms
        self.compute_util_scale = compute_util_scale
        self.comm_model = comm_model or CommRooflineModel(
            hw,
            intra_alpha_ms=comm_latency_intra_ms,
            inter_alpha_ms=comm_latency_inter_ms,
        )
        # Optional map of "op_name|shape_key" -> empirically measured ms from single-GPU CUDA Events
        self.override_op_times_ms = override_op_times_ms or {}

    def effective_tflops_for_op(self, op: ComputeOpRecord) -> float:
        """Return effective hardware TFLOPS for `op` based on precision & operator category."""
        cat_eff_scale = {
            "gemm": 1.05,
            "attention": 0.90,
            "moe_route": 0.65,
            "norm": 0.25,
            "elementwise": 0.25,
        }.get(op.op_category, 0.80)

        op_dt = op.compute_dtype.lower()
        if op_dt == "fp32":
            # FP32 Compressor / HcPre Sinkhorn / Indexer teacher runs on FP32 vector/TF32 pipe
            base_tflops = self.hw.gpu_bf16_tflops * 0.25
            eff_ratio = min(0.85, self.hw.gpu_compute_eff * cat_eff_scale * self.compute_util_scale)
            return max(base_tflops * eff_ratio, 1.0)

        target_dt: ComputePrecision = (
            op_dt if op_dt in ("bf16", "fp8", "fp4") else self.compute_dtype  # type: ignore[assignment]
        )
        # Honor global compute_dtype when op is generic bf16 GEMM/Attention (e.g., FP8/FP4 training)
        if op_dt == "bf16" and self.compute_dtype in ("fp8", "fp4") and op.op_category in ("gemm", "attention"):
            target_dt = self.compute_dtype

        peak_tflops = self.hw.peak_tflops_for_precision(target_dt)
        prec_kernel_scale = {"bf16": 1.0, "fp8": 0.90, "fp4": 0.80}[target_dt]
        eff_ratio = min(0.88, self.hw.gpu_compute_eff * prec_kernel_scale * cat_eff_scale * self.compute_util_scale)
        return max(peak_tflops * eff_ratio, 1.0)

    def ridge_point_flops_per_byte(self, dtype: str | None = None) -> float:
        """Compute hardware Roofline ridge point I* = P_eff / B_HBM_eff (FLOPs/Byte)."""
        dt = (dtype or self.compute_dtype).lower()
        if dt == "fp32":
            p_tflops = self.hw.gpu_bf16_tflops * 0.25 * self.hw.gpu_compute_eff
        else:
            p_dt: ComputePrecision = dt if dt in ("bf16", "fp8", "fp4") else "bf16"  # type: ignore[assignment]
            p_tflops = self.hw.achieved_tflops_for_precision(p_dt)
        hbm_tb_s = max(self.hw.gpu_hbm_bw_tb_s * self.hbm_bw_eff, 0.01)
        return p_tflops / hbm_tb_s

    def estimate_compute_op_ms(self, op: ComputeOpRecord) -> tuple[float, str]:
        """Return (duration_ms, timing_source) and populate roofline diagnostics on `op`."""
        shape_key = f"{op.op_name}|{op.input_shapes}"
        ai = (op.flops / op.hbm_bytes) if op.hbm_bytes > 0 else 0.0
        op.arithmetic_intensity = ai

        shape_util = gemm_shape_utilization(op.input_shapes) if op.op_category == "gemm" else 1.0
        op.shape_util_factor = shape_util

        if shape_key in self.override_op_times_ms:
            op.roofline_regime = "measured"
            return self.override_op_times_ms[shape_key], "cuda_event_measured"

        eff_tflops = self.effective_tflops_for_op(op) * shape_util
        compute_ms = (op.flops / max(eff_tflops * 1e12, 1.0)) * 1000.0 if op.flops > 0 else 0.0

        eff_hbm_bw_bytes_s = self.hw.gpu_hbm_bw_tb_s * 1e12 * self.hbm_bw_eff
        memory_ms = (op.hbm_bytes / max(eff_hbm_bw_bytes_s, 1.0)) * 1000.0 if op.hbm_bytes > 0 else 0.0

        op.roofline_regime = "compute_bound" if compute_ms >= memory_ms else "memory_bound"
        return max(compute_ms, memory_ms) + self.kernel_launch_ms, "roofline"

    def estimate_comm_op_ms(self, comm: CommOpRecord) -> float:
        """Return Communication Roofline duration_ms and annotate `comm` in-place."""
        pt = self.comm_model.annotate_comm(comm)
        return pt.duration_ms

    def calibrate_trace(self, trace: ExecutionTrace) -> ExecutionTrace:
        """Annotate all compute and communication ops in `trace` with Dual Roofline durations."""
        trace.compute_dtype = self.compute_dtype
        for layer in trace.layers:
            for op in layer.forward_ops:
                dur, src = self.estimate_compute_op_ms(op)
                op.duration_ms = dur
                op.timing_source = src
            for op in layer.backward_ops:
                dur, src = self.estimate_compute_op_ms(op)
                op.duration_ms = dur
                op.timing_source = src
            for c in layer.forward_comms:
                self.estimate_comm_op_ms(c)
            for c in layer.backward_comms:
                self.estimate_comm_op_ms(c)
        return trace


def calibrate_unique_gemms_on_local_gpu(
    trace: ExecutionTrace,
    warmup_iters: int = 3,
    measure_iters: int = 10,
) -> dict[str, float]:
    """Optional single-GPU CUDA-Event microbenchmarker for traced GEMM shapes.

    Requires PyTorch with an active CUDA GPU. Returns `{shape_key: avg_ms}` dictionary
    ready to pass into `RooflineOpCostModel(override_op_times_ms=...)`.
    """
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Single-GPU CUDA-Event calibration requires PyTorch (`pip install torch`). "
            "Use `RooflineOpCostModel` directly for 0-GPU single-machine timing."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("No local CUDA GPU detected; use RooflineOpCostModel for CPU-only single-machine runs.")

    measured: dict[str, float] = {}
    seen_shapes: dict[tuple[int, int, int], float] = {}

    for layer in trace.layers:
        for op in (*layer.forward_ops, *layer.backward_ops):
            if op.op_category != "gemm" or len(op.input_shapes) < 2:
                continue
            a_shape, b_shape = op.input_shapes[0], op.input_shapes[1]
            if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[1] != b_shape[0]:
                continue
            m, k, n = a_shape[0], a_shape[1], b_shape[1]
            if (m, k, n) not in seen_shapes:
                a = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
                b = torch.empty((k, n), dtype=torch.bfloat16, device="cuda")
                for _ in range(warmup_iters):
                    _ = torch.mm(a, b)
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(measure_iters):
                    _ = torch.mm(a, b)
                end.record()
                torch.cuda.synchronize()
                seen_shapes[(m, k, n)] = start.elapsed_time(end) / float(measure_iters)
                del a, b
            measured[f"{op.op_name}|{op.input_shapes}"] = seen_shapes[(m, k, n)]
    return measured

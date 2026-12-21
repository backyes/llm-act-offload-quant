"""Operator compute and collective communication duration calibrator.

Populates `duration_ms` on every `ComputeOpRecord` and `CommOpRecord` inside an `ExecutionTrace`:
  1. Analytical GPU Roofline Model (works on any 0-GPU single machine):
     T_op = max(FLOPs / (TFLOPS * eff), HBM_Bytes / (HBM_BW * eff)) + kernel_launch_ms
  2. Optional Single-GPU CUDA-Event Empirical Calibration (when a single CUDA GPU is present):
     microbenchmarks unique GEMM/Norm shapes on 1 local GPU and overrides Roofline timings.
"""

from __future__ import annotations

from ..core.constants import GB
from ..core.schemas import HardwareConfig
from .trace_ir import CommOpRecord, ComputeOpRecord, ExecutionTrace


class RooflineOpCostModel:
    """Hardware-calibrated Roofline timing model for traced compute and communication ops."""

    def __init__(
        self,
        hw: HardwareConfig,
        *,
        hbm_bw_eff: float = 0.72,
        kernel_launch_ms: float = 0.008,
        comm_latency_intra_ms: float = 0.015,
        comm_latency_inter_ms: float = 0.045,
        override_op_times_ms: dict[str, float] | None = None,
    ) -> None:
        self.hw = hw
        self.hbm_bw_eff = hbm_bw_eff
        self.kernel_launch_ms = kernel_launch_ms
        self.comm_latency_intra_ms = comm_latency_intra_ms
        self.comm_latency_inter_ms = comm_latency_inter_ms
        # Optional map of "op_name|shape_key" -> empirically measured ms from single-GPU CUDA Events
        self.override_op_times_ms = override_op_times_ms or {}

    def estimate_compute_op_ms(self, op: ComputeOpRecord) -> tuple[float, str]:
        """Return (duration_ms, timing_source) for a single ComputeOpRecord."""
        shape_key = f"{op.op_name}|{op.input_shapes}"
        if shape_key in self.override_op_times_ms:
            return self.override_op_times_ms[shape_key], "cuda_event_measured"

        # Category-aware compute efficiency (GEMMs & FlashAttn hit higher Tensor Core util than elementwise)
        cat_eff_scale = {
            "gemm": 1.05,
            "attention": 0.90,
            "moe_route": 0.65,
            "norm": 0.25,
            "elementwise": 0.25,
        }.get(op.op_category, 0.80)

        eff_tflops = self.hw.gpu_bf16_tflops * min(0.85, self.hw.gpu_compute_eff * cat_eff_scale)
        compute_ms = (op.flops / max(eff_tflops * 1e12, 1.0)) * 1000.0 if op.flops > 0 else 0.0

        eff_hbm_bw_bytes_s = self.hw.gpu_hbm_bw_tb_s * 1e12 * self.hbm_bw_eff
        memory_ms = (op.hbm_bytes / max(eff_hbm_bw_bytes_s, 1.0)) * 1000.0 if op.hbm_bytes > 0 else 0.0

        return max(compute_ms, memory_ms) + self.kernel_launch_ms, "roofline"

    def estimate_comm_op_ms(self, comm: CommOpRecord) -> float:
        """Return duration_ms for a single CommOpRecord based on mesh group topology."""
        if comm.group_size <= 1 or comm.algo_bytes <= 0:
            return 0.0

        intra_node = comm.group_size <= self.hw.gpus_per_node
        if intra_node:
            bw_gb_s = self.hw.intra_node_bw_gb_s * 0.78
            alpha_ms = self.comm_latency_intra_ms
        else:
            bw_gb_s = self.hw.inter_node_bw_gb_s * 0.82
            alpha_ms = self.comm_latency_inter_ms

        transfer_ms = (comm.algo_bytes / max(bw_gb_s * GB, 1.0)) * 1000.0
        return alpha_ms + transfer_ms

    def calibrate_trace(self, trace: ExecutionTrace) -> ExecutionTrace:
        """Annotate all compute and communication ops in `trace` with calibrated durations (in-place)."""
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
                c.duration_ms = self.estimate_comm_op_ms(c)
            for c in layer.backward_comms:
                c.duration_ms = self.estimate_comm_op_ms(c)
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

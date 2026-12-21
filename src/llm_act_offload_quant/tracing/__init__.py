"""Single-machine distributed dry-run tracing & 3-stream offload quantification subpackage.

Supports:
  - Real single-machine PyTorch/TorchTitan FakeProcessGroup + Meta/FakeTensorMode tracing
    (`trace_torchtitan_module_dryrun`)
  - Zero-dependency single-machine symbolic dry-run tracing (`trace_symbolic_dryrun`)
  - Roofline & optional single-GPU CUDA-Event operator duration calibration (`RooflineOpCostModel`)
  - 3-stream (Compute || Comm || DMA Offload/Prefetch) timeline simulation & Perfetto export
    (`simulate_trace_offload`)
"""

from .op_cost_model import RooflineOpCostModel, calibrate_unique_gemms_on_local_gpu
from .stream_simulator import (
    LayerStreamSummary,
    StreamEvent,
    TraceOffloadReport,
    simulate_trace_offload,
)
from .symbolic_tracer import trace_symbolic_dryrun
from .torchtitan_runtime import (
    fake_distributed_world,
    is_torch_runtime_available,
    trace_torchtitan_module_dryrun,
)
from .trace_ir import (
    CommOpRecord,
    ComputeOpRecord,
    ExecutionTrace,
    LayerTrace,
    SavedActivationRecord,
    TensorMeta,
)

__all__ = [
    "CommOpRecord",
    "ComputeOpRecord",
    "ExecutionTrace",
    "LayerStreamSummary",
    "LayerTrace",
    "RooflineOpCostModel",
    "SavedActivationRecord",
    "StreamEvent",
    "TensorMeta",
    "TraceOffloadReport",
    "calibrate_unique_gemms_on_local_gpu",
    "fake_distributed_world",
    "is_torch_runtime_available",
    "simulate_trace_offload",
    "trace_symbolic_dryrun",
    "trace_torchtitan_module_dryrun",
]

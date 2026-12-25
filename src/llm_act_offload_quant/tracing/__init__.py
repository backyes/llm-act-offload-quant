"""Single-machine distributed dry-run tracing, Dual Roofline timing, and 3-stream simulation."""

from .comm_roofline import CommRooflineModel, CommRooflinePoint
from .op_cost_model import (
    RooflineOpCostModel,
    calibrate_unique_gemms_on_local_gpu,
    gemm_shape_utilization,
)
from .stream_simulator import (
    LayerAction,
    LayerStreamSummary,
    StreamEvent,
    TraceOffloadReport,
    WorkloadAccessProfile,
    next_power_of_two,
    simulate_trace_offload,
)
from .symbolic_tracer import trace_symbolic_dryrun
from .torchtitan_driver import (
    DriverBackend,
    install_skewed_moe_router_patch,
    is_torchtitan_dsv4_available,
    resolve_dsv4_flavor_and_preset,
    run_torchtitan_dsv4_trace,
    trace_torchtitan_fx_graph,
)
from .torchtitan_runtime import (
    fake_distributed_world,
    is_torch_runtime_available,
    trace_torchtitan_module_dryrun,
)
from .trace_ir import (
    CommOpRecord,
    CommPrimitive,
    ComputeOpRecord,
    ExecutionTrace,
    LayerTrace,
    PhaseType,
    SavedActivationRecord,
    TensorMeta,
)

__all__ = [
    "CommOpRecord",
    "CommPrimitive",
    "CommRooflineModel",
    "CommRooflinePoint",
    "ComputeOpRecord",
    "DriverBackend",
    "ExecutionTrace",
    "LayerAction",
    "LayerStreamSummary",
    "LayerTrace",
    "PhaseType",
    "RooflineOpCostModel",
    "SavedActivationRecord",
    "StreamEvent",
    "TensorMeta",
    "TraceOffloadReport",
    "WorkloadAccessProfile",
    "calibrate_unique_gemms_on_local_gpu",
    "fake_distributed_world",
    "gemm_shape_utilization",
    "install_skewed_moe_router_patch",
    "is_torch_runtime_available",
    "is_torchtitan_dsv4_available",
    "next_power_of_two",
    "resolve_dsv4_flavor_and_preset",
    "run_torchtitan_dsv4_trace",
    "simulate_trace_offload",
    "trace_symbolic_dryrun",
    "trace_torchtitan_fx_graph",
    "trace_torchtitan_module_dryrun",
]

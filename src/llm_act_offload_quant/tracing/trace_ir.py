"""Unified Execution Trace Intermediate Representation (IR).

Shared by BOTH:
  1. Real single-machine PyTorch/TorchTitan FakePG + Meta/FakeTensorMode runtime tracer
  2. Zero-dependency single-machine symbolic TorchTitan/HF dry-run tracer

Captures exact distributed metadata per layer:
  - Tensor shapes, dtypes, and DTensor placements
  - Compute stream operators (FLOPs, HBM read/write bytes, op duration)
  - Communication stream collectives (collective primitive, mesh dim, message bytes, duration)
  - Autograd saved activation tensors (exact tensors packed for backward -> offloaded to DDR)
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

PhaseType = Literal["forward", "backward"]
CommPrimitive = Literal[
    "all_gather",
    "reduce_scatter",
    "all_reduce",
    "all_to_all",
    "p2p_send_recv",
]


@dataclass
class TensorMeta:
    """Exact distributed tensor metadata (local shard shape, dtype, placement)."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "bf16"
    dtype_bytes: int = 2
    mesh_placement: str = "Replicate"  # e.g., "Shard(0)", "Shard(1)", "Replicate"

    @property
    def numel(self) -> int:
        n = 1
        for dim in self.shape:
            n *= dim
        return n

    @property
    def nbytes(self) -> int:
        return self.numel * self.dtype_bytes


@dataclass
class ComputeOpRecord:
    """Single operator executed on the GPU Compute Stream."""

    op_id: int
    layer_idx: int
    phase: PhaseType
    op_name: str                       # e.g., "aten.mm::qkv_proj", "flash_attn_fwd", "grouped_gemm::moe_up"
    op_category: str                   # "gemm" | "attention" | "norm" | "elementwise" | "moe_route"
    input_shapes: list[tuple[int, ...]]
    output_shapes: list[tuple[int, ...]]
    flops: float
    hbm_bytes: float                   # Total HBM read + write bytes for roofline model
    duration_ms: float = 0.0           # Populated by OpCostModel (Roofline or CUDA-Event calibrated)
    timing_source: str = "uncalibrated"


@dataclass
class CommOpRecord:
    """Single collective or P2P operation executed on the Communication Stream."""

    comm_id: int
    layer_idx: int
    phase: PhaseType
    primitive: CommPrimitive
    mesh_dim: str                      # "dp_shard" | "tp" | "cp" | "ep" | "pp"
    group_size: int
    tensor_shape: tuple[int, ...]
    dtype_bytes: int
    payload_bytes: float               # Local tensor bytes before collective scaling
    algo_bytes: float                  # Effective wire bytes per rank
    overlappable: bool = True          # Whether this collective can overlap with compute stream
    overlap_fraction: float = 0.70     # Max fraction hideable behind concurrent compute
    duration_ms: float = 0.0           # Populated by OpCostModel


@dataclass
class SavedActivationRecord:
    """Exact tensor saved by Autograd (`saved_tensors_hooks`) during forward for backward."""

    act_id: int
    layer_idx: int
    tensor_name: str                   # e.g., "pre_attn_norm_in", "qkv_q", "swiglu_gate_out"
    producer_op: str
    shape: tuple[int, ...]
    dtype: str
    dtype_bytes: int
    nbytes: int
    offloadable: bool = True           # False for tiny scalar/RNG metadata kept in HBM
    recomputable_in_selective_ac: bool = False  # True for attention/elementwise ops recomputed in SAC


@dataclass
class LayerTrace:
    """Complete traced compute, communication, and activation metadata for 1 effective layer."""

    layer_idx: int
    physical_layer_idx: int            # Differs from layer_idx for Loop Transformer (GLM-5.4)
    layer_type: str                    # "dense" | "moe" | "kda_moe" | "mla_moe"
    forward_ops: list[ComputeOpRecord] = field(default_factory=list)
    backward_ops: list[ComputeOpRecord] = field(default_factory=list)
    forward_comms: list[CommOpRecord] = field(default_factory=list)
    backward_comms: list[CommOpRecord] = field(default_factory=list)
    saved_activations: list[SavedActivationRecord] = field(default_factory=list)

    @property
    def total_saved_activation_bytes(self) -> int:
        return sum(a.nbytes for a in self.saved_activations)

    @property
    def offloadable_activation_bytes(self) -> int:
        return sum(a.nbytes for a in self.saved_activations if a.offloadable)

    @property
    def forward_compute_ms(self) -> float:
        return sum(op.duration_ms for op in self.forward_ops)

    @property
    def backward_compute_ms(self) -> float:
        return sum(op.duration_ms for op in self.backward_ops)

    @property
    def forward_comm_ms(self) -> float:
        return sum(c.duration_ms for c in self.forward_comms)

    @property
    def backward_comm_ms(self) -> float:
        return sum(c.duration_ms for c in self.backward_comms)


@dataclass
class ExecutionTrace:
    """Complete single-rank distributed execution trace captured on a single machine."""

    model_name: str
    framework: str                     # "torchtitan" | "fsdp" | "megatron" | "deepspeed"
    trace_backend: str                 # "torchtitan_fakepg_meta" | "symbolic_dryrun"
    world_size: int
    dp_shard: int
    dp_replicate: int
    tp_size: int
    pp_size: int
    cp_size: int
    ep_size: int
    seq_len: int
    micro_batch_size: int
    global_batch_size: int
    physical_layers_on_rank: int
    effective_layers_on_rank: int
    in_flight_microbatches_peak: float
    grad_accum_steps: int
    param_bytes_on_rank: int
    grad_bytes_on_rank: int
    optimizer_bytes_on_rank: int
    layers: list[LayerTrace] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_compute_ops(self) -> int:
        return sum(len(ly.forward_ops) + len(ly.backward_ops) for ly in self.layers)

    @property
    def total_comm_ops(self) -> int:
        return sum(len(ly.forward_comms) + len(ly.backward_comms) for ly in self.layers)

    @property
    def total_saved_activations(self) -> int:
        return sum(len(ly.saved_activations) for ly in self.layers)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExecutionTrace:
        layers: list[LayerTrace] = []
        for ly in data.get("layers", []):
            layers.append(
                LayerTrace(
                    layer_idx=ly["layer_idx"],
                    physical_layer_idx=ly["physical_layer_idx"],
                    layer_type=ly["layer_type"],
                    forward_ops=[
                        ComputeOpRecord(
                            **{
                                **op,
                                "input_shapes": [tuple(s) for s in op["input_shapes"]],
                                "output_shapes": [tuple(s) for s in op["output_shapes"]],
                            }
                        )
                        for op in ly.get("forward_ops", [])
                    ],
                    backward_ops=[
                        ComputeOpRecord(
                            **{
                                **op,
                                "input_shapes": [tuple(s) for s in op["input_shapes"]],
                                "output_shapes": [tuple(s) for s in op["output_shapes"]],
                            }
                        )
                        for op in ly.get("backward_ops", [])
                    ],
                    forward_comms=[
                        CommOpRecord(**{**c, "tensor_shape": tuple(c["tensor_shape"])})
                        for c in ly.get("forward_comms", [])
                    ],
                    backward_comms=[
                        CommOpRecord(**{**c, "tensor_shape": tuple(c["tensor_shape"])})
                        for c in ly.get("backward_comms", [])
                    ],
                    saved_activations=[
                        SavedActivationRecord(**{**a, "shape": tuple(a["shape"])})
                        for a in ly.get("saved_activations", [])
                    ],
                )
            )
        kwargs = {k: v for k, v in data.items() if k != "layers"}
        return cls(**kwargs, layers=layers)

    @classmethod
    def load_json(cls, path: str | Path) -> ExecutionTrace:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

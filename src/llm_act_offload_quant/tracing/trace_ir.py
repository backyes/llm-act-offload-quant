"""Unified Execution Trace Intermediate Representation (IR).

Shared by ALL three tracing backends:
  1. Real single-machine PyTorch/TorchTitan FakePG + FakeTensorMode eager runtime tracer
  2. Real TorchTitan GraphTrainer (`make_fx` joint fwd+bwd graph + `ao::offload` FX pass) parser
  3. Zero-dependency single-machine symbolic TorchTitan DeepSeek-V4 / HF dry-run tracer

Captures exact distributed metadata per layer:
  - Tensor shapes, dtypes, and SPMD/DTensor placements
  - Compute stream operators (FLOPs, HBM read/write bytes, dtype, arithmetic intensity, roofline regime)
  - Communication stream collectives (launch/wait async DAG IDs, mesh dim, topology, alpha-beta roofline)
  - Autograd / `torch_remat` saved activation tensors (storage_id dedup, remat_kind, region, lifetime)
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
    op_name: str                       # e.g., "aten.mm::wq_b", "gather_attn::csa", "grouped_mm::w13"
    op_category: str                   # "gemm" | "attention" | "norm" | "elementwise" | "moe_route"
    input_shapes: list[tuple[int, ...]]
    output_shapes: list[tuple[int, ...]]
    flops: float
    hbm_bytes: float                   # Total HBM read + write bytes for compute roofline
    duration_ms: float = 0.0           # Populated by RooflineOpCostModel or CUDA-Event calibration
    timing_source: str = "uncalibrated"
    compute_dtype: str = "bf16"        # "bf16" | "fp8" | "fp4" | "fp32"
    arithmetic_intensity: float = 0.0  # FLOPs / HBM_Bytes
    roofline_regime: str = "unclassified"  # "compute_bound" | "memory_bound"
    shape_util_factor: float = 1.0     # GEMM (M, N, K) tile-saturation utilization factor
    remat_region: str = ""             # torch_remat region FQN (e.g. "feed_forward.routed_experts.w13.grouped_mm")


@dataclass
class CommOpRecord:
    """Single collective or P2P operation executed on the Communication Stream."""

    comm_id: int
    layer_idx: int
    phase: PhaseType
    primitive: CommPrimitive
    mesh_dim: str                      # "dp_shard" | "edp_shard" | "tp" | "cp" | "ep" | "pp"
    group_size: int
    tensor_shape: tuple[int, ...]
    dtype_bytes: int
    payload_bytes: float               # Local tensor bytes before collective scaling
    algo_bytes: float                  # Effective wire bytes per rank
    overlappable: bool = True          # Whether this collective can overlap with compute stream
    overlap_fraction: float = 0.70     # Fallback overlap fraction when launch/wait DAG IDs are absent
    duration_ms: float = 0.0           # Populated by CommRooflineModel
    launch_op_id: int = 0              # Compute op_id immediately preceding async collective launch
    wait_op_id: int = 0                # Compute op_id where `_c10d_functional.wait_tensor` blocks
    mesh_topology: str = "auto"        # "intra_node" | "inter_node" | "hierarchical"
    roofline_regime: str = "unclassified"  # "latency_bound" | "bw_bound"
    effective_bw_gb_s: float = 0.0     # Achieved roofline BW after small-msg saturation ramp
    alpha_ms: float = 0.0              # Collective launch/sync latency component (ms)


@dataclass
class SavedActivationRecord:
    """Exact tensor saved by Autograd / `torch_remat` during forward for backward."""

    act_id: int
    layer_idx: int
    tensor_name: str                   # e.g., "block_input_hc", "q_proj_out", "compressor_kv_fp32"
    producer_op: str
    shape: tuple[int, ...]
    dtype: str
    dtype_bytes: int
    nbytes: int
    offloadable: bool = True           # False for tiny (<1 MiB) scalar/RNG/LSE metadata kept in HBM
    recomputable_in_selective_ac: bool = False  # True for ops recomputed in Selective AC / w13 remat
    storage_id: int = 0                # Underlying untyped_storage pointer/key for view deduplication
    remat_kind: str = "BACKWARD"       # "CHECKPOINT_INPUT" | "SAVE_OUTPUT" | "BACKWARD"
    remat_region: str = ""             # torch_remat save-region name (e.g. "attention.wo_a.linear")
    pack_op_id: int = 0                # Forward compute op_id where tensor is packed
    unpack_op_id: int = 0              # Backward compute op_id where tensor is unpacked
    quantizable: bool = True           # False for CHECKPOINT_INPUT, fp32, int32/int64 (Float8Blockwise128)


@dataclass
class LayerTrace:
    """Complete traced compute, communication, and activation metadata for 1 effective layer."""

    layer_idx: int
    physical_layer_idx: int            # Differs from layer_idx for Loop Transformer (GLM-5.4)
    layer_type: str                    # "dense" | "moe" | "kda_moe" | "swa_moe" | "csa_moe" | "hca_moe"
    forward_ops: list[ComputeOpRecord] = field(default_factory=list)
    backward_ops: list[ComputeOpRecord] = field(default_factory=list)
    forward_comms: list[CommOpRecord] = field(default_factory=list)
    backward_comms: list[CommOpRecord] = field(default_factory=list)
    saved_activations: list[SavedActivationRecord] = field(default_factory=list)
    compress_ratio: int = 1            # DeepSeek-V4 layer KV compression ratio (<=1 SWA, 4 CSA, 128 HCA)
    is_hash_routed: bool = False       # True for DeepSeek-V4 hash-routed MoE layers (0..n_hash_layers-1)

    @property
    def total_saved_activation_bytes(self) -> int:
        return sum(a.nbytes for a in self.saved_activations)

    @property
    def unique_saved_activation_bytes(self) -> int:
        """Total saved activation bytes after deduplicating shared `storage_id` tensor views."""
        seen: set[int] = set()
        total = 0
        for a in self.saved_activations:
            if a.storage_id != 0:
                if a.storage_id in seen:
                    continue
                seen.add(a.storage_id)
            total += a.nbytes
        return total

    @property
    def offloadable_activation_bytes(self) -> int:
        seen: set[int] = set()
        total = 0
        for a in self.saved_activations:
            if not a.offloadable:
                continue
            if a.storage_id != 0:
                if a.storage_id in seen:
                    continue
                seen.add(a.storage_id)
            total += a.nbytes
        return total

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
    trace_backend: str                 # "torchtitan_fakepg_meta" | "torchtitan_fx_graph" | "symbolic_dryrun"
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
    edp_shard: int = 1
    compute_dtype: str = "bf16"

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
                    compress_ratio=ly.get("compress_ratio", 1),
                    is_hash_routed=ly.get("is_hash_routed", False),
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

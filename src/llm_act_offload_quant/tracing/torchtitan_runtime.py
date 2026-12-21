"""Live single-machine PyTorch / TorchTitan FakeProcessGroup + Meta/FakeTensorMode tracer.

Enables running ANY real PyTorch `nn.Module` or TorchTitan parallelized model (FSDP2 + TP/SP + CP + PP)
on a SINGLE machine (0 GPUs / CPU-only OR 1 GPU) using:
  1. `torch.distributed.init_process_group("fake", store=FakeStore(), rank=0, world_size=N)`
  2. `torch.distributed.device_mesh.init_device_mesh(...)`
  3. `torch._subclasses.fake_tensor.FakeTensorMode` + `torch.device("meta")` (zero physical RAM/HBM!)
  4. `TorchDispatchMode` (intercepts exact compute ops, collective comms, and tensor shapes)
  5. `torch.autograd.graph.saved_tensors_hooks` (intercepts exact saved activations for DDR offload)

When PyTorch is not installed, `is_torch_runtime_available()` returns False cleanly so the
rest of the package remains zero-dependency.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator

from ..core.schemas import DistributedConfig, HardwareConfig
from ..distributed.base import compute_pp_inflight_and_bubble
from .op_cost_model import RooflineOpCostModel
from .trace_ir import (
    CommOpRecord,
    ComputeOpRecord,
    ExecutionTrace,
    LayerTrace,
    SavedActivationRecord,
)


def is_torch_runtime_available() -> bool:
    """Return True if PyTorch (>=2.3 with FakeStore / TorchDispatchMode) is installed."""
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _dtype_bytes_from_torch(dtype: Any) -> tuple[str, int]:
    s = str(dtype).replace("torch.", "")
    size_map = {
        "float32": 4,
        "float": 4,
        "bfloat16": 2,
        "float16": 2,
        "half": 2,
        "float8_e4m3fn": 1,
        "float8_e5m2": 1,
        "int64": 8,
        "int32": 4,
        "int8": 1,
        "uint8": 1,
        "bool": 1,
    }
    return s, size_map.get(s, 2)


def _estimate_aten_flops_and_bytes(op_name: str, args: tuple[Any, ...], out: Any) -> tuple[str, float, float]:
    """Infer (op_category, flops, hbm_bytes) from a dispatched PyTorch aten op and FakeTensors."""
    in_shapes: list[tuple[int, ...]] = []
    hbm_bytes = 0.0
    for a in args:
        if hasattr(a, "shape") and hasattr(a, "dtype"):
            in_shapes.append(tuple(int(d) for d in a.shape))
            _, db = _dtype_bytes_from_torch(a.dtype)
            numel = 1
            for d in a.shape:
                numel *= int(d)
            hbm_bytes += float(numel * db)

    outs = out if isinstance(out, (tuple, list)) else (out,)
    for o in outs:
        if hasattr(o, "shape") and hasattr(o, "dtype"):
            _, db = _dtype_bytes_from_torch(o.dtype)
            numel = 1
            for d in o.shape:
                numel *= int(d)
            hbm_bytes += float(numel * db)

    low = op_name.lower()
    if any(k in low for k in ("aten.mm", "aten.addmm", "aten.bmm", "aten._scaled_mm", "grouped_mm")):
        # Extract (M,K) x (K,N) or (B,M,K) x (B,K,N)
        mats = [s for s in in_shapes if len(s) in (2, 3)]
        if len(mats) >= 2:
            s0, s1 = mats[-2], mats[-1]
            if len(s0) == 2 and len(s1) == 2:
                return "gemm", float(2 * s0[0] * s0[1] * s1[1]), hbm_bytes
            if len(s0) == 3 and len(s1) == 3:
                return "gemm", float(2 * s0[0] * s0[1] * s0[2] * s1[2]), hbm_bytes
        return "gemm", 0.0, hbm_bytes

    if "scaled_dot_product" in low or "flash_attention" in low:
        if in_shapes and len(in_shapes[0]) == 4:
            b, h_n, s, d = in_shapes[0]
            return "attention", float(2.0 * b * h_n * s * s * d), hbm_bytes
        return "attention", 0.0, hbm_bytes

    if "norm" in low:
        return "norm", hbm_bytes * 2.0, hbm_bytes

    return "elementwise", hbm_bytes, hbm_bytes


@contextmanager
def fake_distributed_world(world_size: int, rank: int = 0) -> Iterator[None]:
    """Initialize a single-machine PyTorch `fake` ProcessGroup of arbitrary `world_size`."""
    import torch.distributed as c10d  # type: ignore[import-not-found]
    from torch.testing._internal.distributed.fake_pg import FakeStore  # type: ignore[import-not-found]

    already_init = c10d.is_initialized()
    if not already_init:
        store = FakeStore()
        c10d.init_process_group(backend="fake", rank=rank, world_size=world_size, store=store)
    try:
        yield
    finally:
        if not already_init and c10d.is_initialized():
            c10d.destroy_process_group()


def trace_torchtitan_module_dryrun(
    model_factory: Callable[[Any], Any],
    sample_input_factory: Callable[[], Any],
    hw: HardwareConfig,
    dist_cfg: DistributedConfig,
    *,
    model_name: str = "TorchTitanModule",
    seq_len: int = 4096,
    micro_batch_size: int = 1,
    global_batch_size: int = 1024,
    num_layers_hint: int = 1,
    calibrate_timing: bool = True,
) -> ExecutionTrace:
    """Run a LIVE single-machine TorchTitan/PyTorch dry-run on `FakeTensorMode` + `FakeProcessGroup`.

    Args:
        model_factory: Callable taking a PyTorch `DeviceMesh` (or None) and returning an `nn.Module`
            instantiated under `FakeTensorMode` (e.g., TorchTitan Transformer with FSDP2/TP applied).
        sample_input_factory: Callable returning fake input tensor(s) matching local microbatch shape.
        hw: Target hardware specification for Roofline operator timing.
        dist_cfg: Distributed parallelism config defining the virtual `DeviceMesh` dimensions.
        model_name: Human-readable model identifier.
        seq_len: Sequence length for metadata annotation.
        micro_batch_size: Microbatch size per rank.
        global_batch_size: Global batch size across cluster.
        num_layers_hint: Number of Transformer layers executed inside `model_factory` (for per-layer attribution).
        calibrate_timing: Whether to populate Roofline `duration_ms` on all traced ops.

    Returns:
        An `ExecutionTrace` with real PyTorch-captured tensor shapes, compute stream ops,
        c10d collective comms, and exact Autograd `saved_tensors_hooks` activations!
    """
    if not is_torch_runtime_available():
        raise RuntimeError(
            "PyTorch is not installed in this environment. Install PyTorch (`pip install torch`) "
            "for live FakePG+Meta TorchTitan tracing, or use `trace_symbolic_dryrun()` for zero-dependency tracing."
        )

    import torch  # type: ignore[import-not-found]
    from torch._subclasses.fake_tensor import FakeTensorMode  # type: ignore[import-not-found]
    from torch.distributed.device_mesh import init_device_mesh  # type: ignore[import-not-found]
    from torch.utils._python_dispatch import TorchDispatchMode  # type: ignore[import-not-found]

    dp = dist_cfg.resolve_dp(hw.total_gpus)
    dp_shard = (
        min(dp, dist_cfg.fsdp_hybrid_group_size)
        if dist_cfg.fsdp_sharding_strategy == "HYBRID_SHARD"
        else dp
    )
    dp_rep = max(1, dp // dp_shard)
    grad_accum = max(1, global_batch_size // max(1, micro_batch_size * dp))
    inflight, _, _ = compute_pp_inflight_and_bubble(
        dist_cfg.pp_size, grad_accum, dist_cfg.pp_schedule, dist_cfg.virtual_pipeline_stages
    )

    state = {
        "phase": "forward",
        "current_layer": 0,
        "op_id": 0,
        "comm_id": 0,
        "act_id": 0,
    }
    layers = [
        LayerTrace(layer_idx=i, physical_layer_idx=i, layer_type="traced_module")
        for i in range(max(1, num_layers_hint))
    ]

    class _DispatchRecorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            op_name = str(func)
            ly = layers[min(state["current_layer"], len(layers) - 1)]

            if "_c10d_functional" in op_name or "c10d" in op_name:
                low = op_name.lower()
                if "all_gather" in low:
                    prim = "all_gather"
                elif "reduce_scatter" in low:
                    prim = "reduce_scatter"
                elif "all_to_all" in low:
                    prim = "all_to_all"
                elif "all_reduce" in low:
                    prim = "all_reduce"
                else:
                    prim = "p2p_send_recv"

                t0 = args[0] if args and hasattr(args[0], "shape") else None
                tshape = tuple(int(d) for d in t0.shape) if t0 is not None else ()
                _, db = _dtype_bytes_from_torch(t0.dtype) if t0 is not None else ("bf16", 2)
                numel = 1
                for d in tshape:
                    numel *= d
                payload = float(numel * db)
                gsize = int(args[1]) if len(args) > 1 and isinstance(args[1], int) else max(2, dp_shard)
                algo = payload * (2.0 if prim == "all_reduce" else 1.0) * ((gsize - 1) / float(max(1, gsize)))

                state["comm_id"] += 1
                rec = CommOpRecord(
                    comm_id=state["comm_id"],
                    layer_idx=ly.layer_idx,
                    phase=state["phase"],  # type: ignore[arg-type]
                    primitive=prim,  # type: ignore[arg-type]
                    mesh_dim="dp_shard" if prim in ("all_gather", "reduce_scatter") else "tp",
                    group_size=gsize,
                    tensor_shape=tshape,
                    dtype_bytes=db,
                    payload_bytes=payload,
                    algo_bytes=algo,
                )
                (ly.forward_comms if state["phase"] == "forward" else ly.backward_comms).append(rec)
            else:
                cat, flops, hbm_b = _estimate_aten_flops_and_bytes(op_name, args, out)
                in_shapes = [tuple(int(d) for d in a.shape) for a in args if hasattr(a, "shape")]
                outs = out if isinstance(out, (tuple, list)) else (out,)
                out_shapes = [tuple(int(d) for d in o.shape) for o in outs if hasattr(o, "shape")]
                state["op_id"] += 1
                rec = ComputeOpRecord(
                    op_id=state["op_id"],
                    layer_idx=ly.layer_idx,
                    phase=state["phase"],  # type: ignore[arg-type]
                    op_name=op_name,
                    op_category=cat,
                    input_shapes=in_shapes,
                    output_shapes=out_shapes,
                    flops=flops,
                    hbm_bytes=hbm_b,
                )
                (ly.forward_ops if state["phase"] == "forward" else ly.backward_ops).append(rec)
            return out

    def _pack_hook(tensor: Any) -> Any:
        if hasattr(tensor, "shape") and hasattr(tensor, "dtype"):
            ly = layers[min(state["current_layer"], len(layers) - 1)]
            d_str, db = _dtype_bytes_from_torch(tensor.dtype)
            shape = tuple(int(d) for d in tensor.shape)
            numel = 1
            for d in shape:
                numel *= d
            nbytes = numel * db
            state["act_id"] += 1
            ly.saved_activations.append(
                SavedActivationRecord(
                    act_id=state["act_id"],
                    layer_idx=ly.layer_idx,
                    tensor_name=f"saved_tensor_{state['act_id']}",
                    producer_op="autograd_pack",
                    shape=shape,
                    dtype=d_str,
                    dtype_bytes=db,
                    nbytes=nbytes,
                    offloadable=(nbytes >= 4096),
                )
            )
        return tensor

    def _unpack_hook(tensor: Any) -> Any:
        return tensor

    with fake_distributed_world(hw.total_gpus, rank=0):
        mesh_dims = []
        mesh_names = []
        for dim_val, dim_name in (
            (dist_cfg.pp_size, "pp"),
            (dp_rep, "dp_replicate"),
            (dp_shard, "dp_shard"),
            (dist_cfg.cp_size, "cp"),
            (dist_cfg.tp_size, "tp"),
        ):
            if dim_val > 1:
                mesh_dims.append(dim_val)
                mesh_names.append(dim_name)
        if not mesh_dims:
            mesh_dims, mesh_names = [1], ["dp_shard"]

        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        mesh = init_device_mesh(device_type, tuple(mesh_dims), mesh_dim_names=tuple(mesh_names))

        with FakeTensorMode():
            module = model_factory(mesh)
            sample_in = sample_input_factory()

            # Register lightweight layer-index hooks if model exposes `.layers` (TorchTitan / HF convention)
            handles = []
            sub_layers = getattr(module, "layers", None)
            if sub_layers is not None and hasattr(sub_layers, "__len__"):
                for idx, blk in enumerate(sub_layers):
                    if idx < len(layers):
                        handles.append(
                            blk.register_forward_pre_hook(
                                lambda _m, _inp, i=idx: state.__setitem__("current_layer", i)
                            )
                        )
                        handles.append(
                            blk.register_full_backward_pre_hook(
                                lambda _m, _grad, i=idx: state.__setitem__("current_layer", i)
                            )
                        )

            try:
                with torch.autograd.graph.saved_tensors_hooks(_pack_hook, _unpack_hook):
                    with _DispatchRecorder():
                        state["phase"] = "forward"
                        out = module(sample_in)
                        loss = out.sum() if hasattr(out, "sum") else sum(x.sum() for x in out if hasattr(x, "sum"))
                        state["phase"] = "backward"
                        loss.backward()
            finally:
                for hdl in handles:
                    hdl.remove()

            param_bytes = sum(
                p.numel() * _dtype_bytes_from_torch(p.dtype)[1]
                for p in module.parameters()
            )

    trace = ExecutionTrace(
        model_name=model_name,
        framework="torchtitan",
        trace_backend="torchtitan_fakepg_meta",
        world_size=hw.total_gpus,
        dp_shard=dp_shard,
        dp_replicate=dp_rep,
        tp_size=dist_cfg.tp_size,
        pp_size=dist_cfg.pp_size,
        cp_size=dist_cfg.cp_size,
        ep_size=dist_cfg.ep_size,
        seq_len=seq_len,
        micro_batch_size=micro_batch_size,
        global_batch_size=global_batch_size,
        physical_layers_on_rank=len(layers),
        effective_layers_on_rank=len(layers),
        in_flight_microbatches_peak=inflight,
        grad_accum_steps=grad_accum,
        param_bytes_on_rank=int(param_bytes),
        grad_bytes_on_rank=int(param_bytes),
        optimizer_bytes_on_rank=int(param_bytes * 6),
        layers=layers,
    )
    if calibrate_timing:
        RooflineOpCostModel(hw).calibrate_trace(trace)
    return trace

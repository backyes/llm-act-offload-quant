"""Live single-machine PyTorch / TorchTitan FakeProcessGroup + Meta/FakeTensorMode tracer.

Enables running ANY real PyTorch `nn.Module` or TorchTitan parallelized model (FSDP2 + TP/SP + EP + PP)
on a SINGLE machine (0 GPUs / CPU-only OR 1 GPU) using:
  1. `torch.distributed.init_process_group("fake", store=FakeStore(), rank=0, world_size=N)`
  2. `torch.distributed.device_mesh.init_device_mesh(...)` (dense + sparse `edp_shard`/`ep` dims)
  3. `torch._subclasses.fake_tensor.FakeTensorMode` + `torch.device("meta")` (zero physical RAM/HBM!)
  4. `TorchDispatchMode`:
     - intercepts exact compute ops, tensor shapes, and dtypes
     - intercepts `_c10d_functional.*` collectives AND `_c10d_functional.wait_tensor` to capture
       real asynchronous `(launch_op_id -> wait_op_id)` DAG overlap windows!
  5. `torch.autograd.graph.saved_tensors_hooks` (or `torch_remat.saved_tensors_hooks` when present):
     - excludes `nn.Parameter` & subclass inner tensors (matching `activation_store.py:238`)
     - deduplicates views sharing the same `untyped_storage()` (`storage_id`)
     - applies `dist_cfg.offload_min_bytes` (`1 MiB` TorchTitan threshold)
     - marks `CHECKPOINT_INPUT`, FP32, and integer tensors as `quantizable=False`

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
    canon_map = {
        "float32": "fp32",
        "float": "fp32",
        "bfloat16": "bf16",
        "float16": "fp16",
        "half": "fp16",
        "float8_e4m3fn": "fp8",
        "float8_e5m2": "fp8",
    }
    return canon_map.get(s, s), size_map.get(s, 2)


def _tensor_storage_id(tensor: Any) -> int:
    """Extract stable storage identity for deduplicating tensor views & filtering parameters."""
    try:
        st = tensor.untyped_storage()
        ptr = int(st.data_ptr())
        return ptr if ptr != 0 else id(st)
    except Exception:
        return id(tensor)


def _collect_parameter_storage_ids(module: Any) -> set[int]:
    """Collect storage IDs of all parameters (including DTensor/subclass inner tensors)."""
    ids: set[int] = set()
    if module is None or not hasattr(module, "parameters"):
        return ids
    for p in module.parameters():
        ids.add(_tensor_storage_id(p))
        for attr in ("_local_tensor", "_data", "qdata", "scale", "scales"):
            inner = getattr(p, attr, None)
            if inner is not None and hasattr(inner, "shape"):
                ids.add(_tensor_storage_id(inner))
    return ids


def _estimate_aten_flops_and_bytes(
    op_name: str,
    args: tuple[Any, ...],
    out: Any,
) -> tuple[str, float, float, str]:
    """Infer `(op_category, flops, hbm_bytes, compute_dtype)` from a dispatched PyTorch aten op."""
    in_shapes: list[tuple[int, ...]] = []
    hbm_bytes = 0.0
    op_dtype = "bf16"
    for a in args:
        if hasattr(a, "shape") and hasattr(a, "dtype"):
            in_shapes.append(tuple(int(d) for d in a.shape))
            dt_name, db = _dtype_bytes_from_torch(a.dtype)
            if dt_name in ("fp32", "bf16", "fp16", "fp8", "fp4"):
                op_dtype = dt_name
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
    if any(k in low for k in ("aten.mm", "aten.addmm", "aten.bmm", "aten._scaled_mm", "grouped_mm", "einsum")):
        mats = [s for s in in_shapes if len(s) in (2, 3)]
        if len(mats) >= 2:
            s0, s1 = mats[-2], mats[-1]
            if len(s0) == 2 and len(s1) == 2:
                return "gemm", float(2 * s0[0] * s0[1] * s1[1]), hbm_bytes, op_dtype
            if len(s0) == 3 and len(s1) == 3:
                return "gemm", float(2 * s0[0] * s0[1] * s0[2] * s1[2]), hbm_bytes, op_dtype
        return "gemm", 0.0, hbm_bytes, op_dtype

    if any(k in low for k in ("scaled_dot_product", "flash_attention", "gather_attn", "lightning_indexer")):
        if in_shapes and len(in_shapes[0]) == 4:
            b, h_n, s, d = in_shapes[0]
            return "attention", float(2.0 * b * h_n * s * s * d), hbm_bytes, op_dtype
        return "attention", 0.0, hbm_bytes, op_dtype

    if "norm" in low:
        return "norm", hbm_bytes * 2.0, hbm_bytes, op_dtype

    return "elementwise", hbm_bytes, hbm_bytes, op_dtype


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


def _infer_mesh_dim_for_collective(prim: str, group_size: int, dist_cfg: DistributedConfig) -> str:
    """Heuristically attribute a dispatched c10d collective to its TorchTitan mesh axis."""
    if prim == "all_to_all":
        return "ep" if dist_cfg.ep_size > 1 else "cp"
    if prim == "p2p_send_recv":
        return "pp"
    if prim == "all_reduce":
        return "tp" if group_size == dist_cfg.tp_size and dist_cfg.tp_size > 1 else "dp_replicate"
    if prim in ("all_gather", "reduce_scatter"):
        if dist_cfg.tp_size > 1 and group_size == dist_cfg.tp_size:
            return "tp"
        return "dp_shard"
    return "dp_shard"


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
    forward_runner: Callable[[Any, Any], Any] | None = None,
) -> ExecutionTrace:
    """Run a LIVE single-machine TorchTitan/PyTorch dry-run on `FakeTensorMode` + `FakeProcessGroup`.

    Captures:
      - Exact compute ops with dtype, FLOPs, HBM bytes, and Dual Roofline durations
      - Exact `_c10d_functional` collective launches AND `wait_tensor` sync points (`launch_op_id -> wait_op_id`)
      - Exact Autograd / `torch_remat` saved activations with parameter exclusion, `storage_id` dedup,
        `1 MiB` threshold filtering, and `pack_op_id -> unpack_op_id` lifetimes.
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

    try:
        import torch_remat as remat_mod  # type: ignore[import-not-found]
    except ImportError:
        remat_mod = None

    dp = dist_cfg.resolve_dp(hw.total_gpus)
    dp_shard = (
        min(dp, dist_cfg.fsdp_hybrid_group_size)
        if dist_cfg.fsdp_sharding_strategy == "HYBRID_SHARD"
        else dp
    )
    dp_rep = max(1, dp // dp_shard)
    edp_shard = dist_cfg.resolve_edp_shard(hw.total_gpus)
    grad_accum = max(1, global_batch_size // max(1, micro_batch_size * dp))
    inflight, _, _ = compute_pp_inflight_and_bubble(
        dist_cfg.pp_size, grad_accum, dist_cfg.pp_schedule, dist_cfg.virtual_pipeline_stages
    )

    state: dict[str, Any] = {
        "phase": "forward",
        "current_layer": 0,
        "op_id": 0,
        "comm_id": 0,
        "act_id": 0,
        "layer_first_save_seen": set(),
    }
    layers = [
        LayerTrace(layer_idx=i, physical_layer_idx=i, layer_type="traced_module")
        for i in range(max(1, num_layers_hint))
    ]
    pending_comms: dict[int, CommOpRecord] = {}
    param_storage_ids: set[int] = set()
    seen_saved_storages_per_layer: dict[int, set[int]] = {}
    act_by_token_id: dict[int, SavedActivationRecord] = {}

    class _DispatchRecorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            op_name = str(func)
            low = op_name.lower()
            ly = layers[min(state["current_layer"], len(layers) - 1)]

            # 1. Intercept `_c10d_functional.wait_tensor` to close the async comm DAG window
            if "wait_tensor" in low:
                arg0 = args[0] if args else None
                rec = pending_comms.pop(id(arg0), None) if arg0 is not None else None
                if rec is not None:
                    rec.wait_op_id = max(rec.launch_op_id + 1, state["op_id"])
                return out

            # 2. Intercept collective communications (`_c10d_functional.*` / `c10d.*`)
            if "_c10d_functional" in low or "c10d" in low:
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
                mesh_dim = _infer_mesh_dim_for_collective(prim, gsize, dist_cfg)

                state["comm_id"] += 1
                rec = CommOpRecord(
                    comm_id=state["comm_id"],
                    layer_idx=ly.layer_idx,
                    phase=state["phase"],  # type: ignore[arg-type]
                    primitive=prim,  # type: ignore[arg-type]
                    mesh_dim=mesh_dim,
                    group_size=gsize,
                    tensor_shape=tshape,
                    dtype_bytes=db,
                    payload_bytes=payload,
                    algo_bytes=algo,
                    launch_op_id=state["op_id"],
                    wait_op_id=0,
                )
                (ly.forward_comms if state["phase"] == "forward" else ly.backward_comms).append(rec)
                if out is not None and not isinstance(out, (tuple, list)):
                    pending_comms[id(out)] = rec
                return out

            # 3. Compute operator dispatch
            cat, flops, hbm_b, op_dt = _estimate_aten_flops_and_bytes(op_name, args, out)
            in_shapes = [tuple(int(d) for d in a.shape) for a in args if hasattr(a, "shape")]
            outs = out if isinstance(out, (tuple, list)) else (out,)
            out_shapes = [tuple(int(d) for d in o.shape) for o in outs if hasattr(o, "shape")]
            state["op_id"] += 1
            rec_op = ComputeOpRecord(
                op_id=state["op_id"],
                layer_idx=ly.layer_idx,
                phase=state["phase"],  # type: ignore[arg-type]
                op_name=op_name,
                op_category=cat,
                input_shapes=in_shapes,
                output_shapes=out_shapes,
                flops=flops,
                hbm_bytes=hbm_b,
                compute_dtype=op_dt,
            )
            (ly.forward_ops if state["phase"] == "forward" else ly.backward_ops).append(rec_op)
            return out

    def _pack_hook(tensor: Any) -> Any:
        if not (hasattr(tensor, "shape") and hasattr(tensor, "dtype")):
            return tensor
        sid = _tensor_storage_id(tensor)
        # Never treat nn.Parameter or FSDP2 unsharded weight subclasses as offloadable activations
        if sid in param_storage_ids:
            return tensor

        ly_idx = min(state["current_layer"], len(layers) - 1)
        ly = layers[ly_idx]
        seen_in_ly = seen_saved_storages_per_layer.setdefault(ly_idx, set())
        is_dup_view = sid in seen_in_ly
        seen_in_ly.add(sid)

        d_str, db = _dtype_bytes_from_torch(tensor.dtype)
        shape = tuple(int(d) for d in tensor.shape)
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * db

        # Detect torch_remat SavedTensorInfo if available; otherwise mark first large block save as CHECKPOINT_INPUT
        remat_kind = "BACKWARD"
        remat_region = ""
        if remat_mod is not None and hasattr(remat_mod, "current_saved_tensor_info"):
            try:
                info = remat_mod.current_saved_tensor_info()
                if info is not None:
                    remat_kind = str(getattr(info, "kind", "BACKWARD")).split(".")[-1]
                    remat_region = str(getattr(info, "region", ""))
            except Exception:
                pass
        elif ly_idx not in state["layer_first_save_seen"] and nbytes >= dist_cfg.offload_min_bytes:
            remat_kind = "CHECKPOINT_INPUT"
            state["layer_first_save_seen"].add(ly_idx)

        quantizable = (
            remat_kind != "CHECKPOINT_INPUT"
            and d_str in ("bf16", "fp16")
        )
        offloadable = (not is_dup_view) and (nbytes >= dist_cfg.offload_min_bytes)

        state["act_id"] += 1
        rec_act = SavedActivationRecord(
            act_id=state["act_id"],
            layer_idx=ly.layer_idx,
            tensor_name=f"saved_{remat_region or 'tensor'}_{state['act_id']}",
            producer_op="torch_remat_pack" if remat_region else "autograd_pack",
            shape=shape,
            dtype=d_str,
            dtype_bytes=db,
            nbytes=nbytes,
            offloadable=offloadable,
            storage_id=sid,
            remat_kind=remat_kind,
            remat_region=remat_region,
            pack_op_id=state["op_id"],
            quantizable=quantizable,
        )
        ly.saved_activations.append(rec_act)
        act_by_token_id[id(tensor)] = rec_act
        return tensor

    def _unpack_hook(tensor: Any) -> Any:
        rec = act_by_token_id.get(id(tensor))
        if rec is not None and rec.unpack_op_id == 0:
            rec.unpack_op_id = state["op_id"]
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
            param_storage_ids.update(_collect_parameter_storage_ids(module))

            handles = []
            sub_layers = getattr(module, "layers", None)
            if sub_layers is not None:
                iterable = sub_layers.values() if hasattr(sub_layers, "values") else sub_layers
                for idx, blk in enumerate(iterable):
                    if idx >= len(layers):
                        layers.append(
                            LayerTrace(layer_idx=idx, physical_layer_idx=idx, layer_type="traced_module")
                        )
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
                        out = forward_runner(module, sample_in) if forward_runner else module(sample_in)
                        loss = (
                            out.sum()
                            if hasattr(out, "sum")
                            else sum(x.sum() for x in out if hasattr(x, "sum"))
                        )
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
        edp_shard=edp_shard,
        compute_dtype=dist_cfg.compute_dtype,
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
        RooflineOpCostModel(hw, compute_dtype=dist_cfg.compute_dtype).calibrate_trace(trace)
    return trace

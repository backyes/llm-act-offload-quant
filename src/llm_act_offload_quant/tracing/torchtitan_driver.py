"""Dedicated TorchTitan DeepSeek-V4 model-branch driver (Eager FakePG + GraphTrainer FX + Symbolic Fallback).

Directly targets `pytorch/torchtitan` (`main`: `torchtitan/models/deepseek_v4/` and
`SherlockNoMad/gt_deepseek_v4` GraphTrainer PR #5833):
  - Mode A (`live_eager`): Calls `torchtitan.models.deepseek_v4.build_model_config(flavor, parallelism=...)`
    under `FakeProcessGroup` + `FakeTensorMode` + `TorchDispatchMode` + `saved_tensors_hooks`.
    Automatically works around upstream `DeepSeekV4Model.pipeline()` fake-PG limitation (`model.py:130`)
    by slicing per-stage layers and injecting exact `[T, hc_mult, D]` PP P2P communications.
  - Mode B (`fx_graph`): Parses a traced `make_fx` joint forward+backward `GraphModule` from
    TorchTitan's `GraphTrainer` (`torchtitan/experiments/graph_trainer/cpu_offload.py`, `ao::offload/reload`)
    into our unified `ExecutionTrace` IR.
  - Mode C (`symbolic`): Zero-dependency high-fidelity fallback using `trace_symbolic_dryrun` aligned
    1:1 with TorchTitan `deepseek_v4` SWA/CSA/HCA layers, grouped `wo_a`/`wo_b`, FP32 Compressor/Indexer,
    and Hash-Routed MoE.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Literal

from ..adapters.torchtitan import validate_torchtitan_dsv4_constraints
from ..catalog.models import clone_preset_model
from ..core.schemas import DistributedConfig, HardwareConfig, ModelConfig
from ..distributed.base import compute_pp_inflight_and_bubble
from .op_cost_model import RooflineOpCostModel
from .symbolic_tracer import trace_symbolic_dryrun
from .torchtitan_runtime import (
    _dtype_bytes_from_torch,
    is_torch_runtime_available,
    trace_torchtitan_module_dryrun,
)
from .trace_ir import (
    CommOpRecord,
    ComputeOpRecord,
    ExecutionTrace,
    LayerTrace,
    SavedActivationRecord,
)

DriverBackend = Literal["auto", "live", "symbolic"]

_FLAVOR_ALIAS_MAP: dict[str, tuple[str, str]] = {
    # input key -> (upstream torchtitan flavor name, local catalog preset key)
    "debugmodel": ("debugmodel", "deepseek_v4_debug"),
    "deepseek_v4_debug": ("debugmodel", "deepseek_v4_debug"),
    "deepseek_v4_flash": ("deepseek_v4_flash", "deepseek_v4_flash"),
    "deepseek_v4_pro": ("deepseek_v4_pro", "deepseek_v4_pro"),
    "deepseek_v4": ("deepseek_v4_flash", "deepseek_v4"),
}


def is_torchtitan_dsv4_available() -> bool:
    """Return True if both PyTorch and `torchtitan.models.deepseek_v4` are importable."""
    if not is_torch_runtime_available():
        return False
    try:
        from torchtitan.models.deepseek_v4 import build_model_config  # noqa: F401  # type: ignore[import-not-found]
        return True
    except ImportError:
        return False


def resolve_dsv4_flavor_and_preset(flavor_or_model: str | ModelConfig) -> tuple[str, ModelConfig]:
    """Resolve an upstream TorchTitan flavor name and matching `ModelConfig`."""
    if isinstance(flavor_or_model, ModelConfig):
        low = flavor_or_model.name.lower()
        if "debug" in low:
            flavor = "debugmodel"
        elif "flash" in low:
            flavor = "deepseek_v4_flash"
        else:
            flavor = "deepseek_v4_pro"
        return flavor, copy.deepcopy(flavor_or_model)

    key = flavor_or_model.strip().lower()
    if key not in _FLAVOR_ALIAS_MAP:
        raise ValueError(
            f"Unknown DeepSeek-V4 flavor '{flavor_or_model}'. "
            f"Supported: {sorted(_FLAVOR_ALIAS_MAP.keys())}"
        )
    tt_flavor, preset_key = _FLAVOR_ALIAS_MAP[key]
    return tt_flavor, clone_preset_model(preset_key)


def install_skewed_moe_router_patch(
    module: Any,
    *,
    skew_factor: float = 1.0,
) -> list[Any]:
    """Attach a deterministic `FakeTensorMode`-safe load-skew metadata hook on MoE routers.

    When `skew_factor > 1.0`, records the effective capacity amplification on router modules
    so traced EP `all_to_all` and `grouped_mm` analyses reflect realistic MoE token imbalance
    without breaking `FakeTensorMode` (which cannot read data-dependent random indices).
    """
    handles: list[Any] = []
    if module is None or not hasattr(module, "named_modules"):
        return handles

    for _name, sub in module.named_modules():
        cls_name = type(sub).__name__.lower()
        if "router" in cls_name and hasattr(sub, "register_forward_hook"):
            sub._quant_skew_factor = float(skew_factor)

            def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                return out

            handles.append(sub.register_forward_hook(_hook))
    return handles


def _parse_layer_idx_from_fqn(fqn: str) -> int:
    m = re.search(r"(?:^|\.)(?:layers|mtp_layers)\.(\d+)(?:\.|$)", fqn)
    return int(m.group(1)) if m else 0


def trace_torchtitan_fx_graph(
    gm: Any,
    hw: HardwareConfig,
    dist_cfg: DistributedConfig,
    *,
    model_name: str = "DeepSeek-V4 (GraphTrainer FX)",
    seq_len: int = 4096,
    micro_batch_size: int = 1,
    global_batch_size: int = 1024,
    num_layers_hint: int = 4,
    calibrate_timing: bool = True,
) -> ExecutionTrace:
    """Parse a TorchTitan GraphTrainer `make_fx` joint fwd+bwd `GraphModule` into `ExecutionTrace`.

    Compatible with `torchtitan/experiments/graph_trainer/cpu_offload.py` (`SherlockNoMad/gt_deepseek_v4`):
      - Reads `node.meta["custom"]["module_fqn"]` for per-layer attribution
      - Reads `node.meta["autograd_backward"]` for forward vs. backward phase separation
      - Extracts `ao::offload` / `ao::reload` / `ao::wait_tensor` saved activation records
      - Extracts `_c10d_functional.*` + `wait_tensor` async comm DAG edges `(launch_op_id -> wait_op_id)`
    """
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

    layers_map: dict[int, LayerTrace] = {
        i: LayerTrace(layer_idx=i, physical_layer_idx=i, layer_type="fx_graph_layer")
        for i in range(max(1, num_layers_hint))
    }

    op_id = 0
    comm_id = 0
    act_id = 0
    pending_comm_by_node: dict[str, CommOpRecord] = {}
    offloaded_act_by_node: dict[str, SavedActivationRecord] = {}

    graph = getattr(gm, "graph", gm)
    nodes = list(getattr(graph, "nodes", []))

    for node in nodes:
        if getattr(node, "op", "") != "call_function":
            continue
        target_str = str(getattr(node, "target", ""))
        low = target_str.lower()
        meta = getattr(node, "meta", {}) or {}
        custom_meta = meta.get("custom", {}) if isinstance(meta.get("custom"), dict) else {}
        fqn = str(custom_meta.get("module_fqn", ""))
        is_bwd = bool(meta.get("autograd_backward", False))
        phase = "backward" if is_bwd else "forward"
        ly_idx = _parse_layer_idx_from_fqn(fqn)
        if ly_idx not in layers_map:
            layers_map[ly_idx] = LayerTrace(
                layer_idx=ly_idx, physical_layer_idx=ly_idx, layer_type="fx_graph_layer"
            )
        ly = layers_map[ly_idx]
        val = meta.get("val", None)
        args = tuple(getattr(node, "args", ()) or ())

        # 1. GraphTrainer `ao::offload` / `ao::reload` activation offload ops
        if "ao.offload" in low or "ao::offload" in low:
            t_val = val
            if t_val is None and args:
                a0_meta = getattr(args[0], "meta", {}) or {}
                t_val = a0_meta.get("val")
            shape = tuple(int(d) for d in getattr(t_val, "shape", ())) if t_val is not None else ()
            dt_str, db = _dtype_bytes_from_torch(getattr(t_val, "dtype", "bfloat16")) if t_val is not None else ("bf16", 2)
            numel = 1
            for d in shape:
                numel *= d
            nbytes = numel * db
            act_id += 1
            rec_act = SavedActivationRecord(
                act_id=act_id,
                layer_idx=ly_idx,
                tensor_name=f"fx_{getattr(node, 'name', act_id)}",
                producer_op=fqn or "ao::offload",
                shape=shape,
                dtype=dt_str,
                dtype_bytes=db,
                nbytes=nbytes,
                offloadable=(nbytes >= dist_cfg.offload_min_bytes),
                remat_kind="SAVE_OUTPUT",
                remat_region=fqn,
                pack_op_id=op_id,
                quantizable=(dt_str in ("bf16", "fp16")),
            )
            ly.saved_activations.append(rec_act)
            offloaded_act_by_node[str(getattr(node, "name", ""))] = rec_act
            continue

        if "ao.reload" in low or "ao::reload" in low:
            if args:
                src_name = str(getattr(args[0], "name", ""))
                act_rec = offloaded_act_by_node.get(src_name)
                if act_rec is not None:
                    act_rec.unpack_op_id = op_id
            continue

        # 2. Async collective wait_tensor (closes launch -> wait DAG)
        if "wait_tensor" in low and "ao." not in low and "ao::" not in low:
            if args:
                src_name = str(getattr(args[0], "name", ""))
                c_rec = pending_comm_by_node.pop(src_name, None)
                if c_rec is not None:
                    c_rec.wait_op_id = max(c_rec.launch_op_id + 1, op_id)
            continue

        # 3. Collective communication ops (`_c10d_functional.*`)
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
            t_val = val
            if t_val is None and args:
                t_val = (getattr(args[0], "meta", {}) or {}).get("val")
            shape = tuple(int(d) for d in getattr(t_val, "shape", ())) if t_val is not None else ()
            _, db = _dtype_bytes_from_torch(getattr(t_val, "dtype", "bfloat16")) if t_val is not None else ("bf16", 2)
            numel = 1
            for d in shape:
                numel *= d
            payload = float(numel * db)
            gsize = next((int(a) for a in args[1:] if isinstance(a, int) and a > 1), max(2, dp_shard))
            algo = payload * (2.0 if prim == "all_reduce" else 1.0) * ((gsize - 1) / float(max(1, gsize)))
            mesh_dim = "ep" if prim == "all_to_all" else ("tp" if gsize == dist_cfg.tp_size and dist_cfg.tp_size > 1 else "dp_shard")
            comm_id += 1
            c_rec = CommOpRecord(
                comm_id=comm_id,
                layer_idx=ly_idx,
                phase=phase,  # type: ignore[arg-type]
                primitive=prim,  # type: ignore[arg-type]
                mesh_dim=mesh_dim,
                group_size=gsize,
                tensor_shape=shape,
                dtype_bytes=db,
                payload_bytes=payload,
                algo_bytes=algo,
                launch_op_id=op_id,
                wait_op_id=0,
            )
            (ly.forward_comms if phase == "forward" else ly.backward_comms).append(c_rec)
            pending_comm_by_node[str(getattr(node, "name", ""))] = c_rec
            continue

        # 4. Compute ops
        in_shapes: list[tuple[int, ...]] = []
        hbm_b = 0.0
        op_dt = "bf16"
        for a in args:
            a_val = (getattr(a, "meta", {}) or {}).get("val") if hasattr(a, "meta") else None
            if a_val is not None and hasattr(a_val, "shape"):
                shp = tuple(int(d) for d in a_val.shape)
                in_shapes.append(shp)
                dt_n, db = _dtype_bytes_from_torch(getattr(a_val, "dtype", "bfloat16"))
                if dt_n in ("fp32", "bf16", "fp16", "fp8", "fp4"):
                    op_dt = dt_n
                n = 1
                for d in shp:
                    n *= d
                hbm_b += float(n * db)
        out_shapes: list[tuple[int, ...]] = []
        if val is not None and hasattr(val, "shape"):
            shp = tuple(int(d) for d in val.shape)
            out_shapes.append(shp)
            _, db = _dtype_bytes_from_torch(getattr(val, "dtype", "bfloat16"))
            n = 1
            for d in shp:
                n *= d
            hbm_b += float(n * db)

        flops = hbm_b
        cat = "elementwise"
        if any(k in low for k in ("mm", "bmm", "einsum", "linear", "grouped_mm")):
            cat = "gemm"
            mats = [s for s in in_shapes if len(s) in (2, 3)]
            if len(mats) >= 2:
                s0, s1 = mats[0], mats[1]
                if len(s0) == 2 and len(s1) == 2:
                    flops = float(2 * s0[0] * s0[1] * s1[1])
                elif len(s0) == 3 and len(s1) == 3:
                    flops = float(2 * s0[0] * s0[1] * s0[2] * s1[2])
        elif any(k in low for k in ("attention", "gather_attn", "indexer")):
            cat = "attention"
            flops = max(hbm_b * 16.0, 1.0)
        elif "norm" in low:
            cat = "norm"
            flops = hbm_b * 2.0

        op_id += 1
        rec_op = ComputeOpRecord(
            op_id=op_id,
            layer_idx=ly_idx,
            phase=phase,  # type: ignore[arg-type]
            op_name=f"{target_str}::{fqn}" if fqn else target_str,
            op_category=cat,
            input_shapes=in_shapes,
            output_shapes=out_shapes,
            flops=flops,
            hbm_bytes=hbm_b,
            compute_dtype=op_dt,
            remat_region=fqn,
        )
        (ly.forward_ops if phase == "forward" else ly.backward_ops).append(rec_op)

    ordered_layers = [layers_map[idx] for idx in sorted(layers_map)]
    trace = ExecutionTrace(
        model_name=model_name,
        framework="torchtitan",
        trace_backend="torchtitan_fx_graph",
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
        physical_layers_on_rank=len(ordered_layers),
        effective_layers_on_rank=len(ordered_layers),
        in_flight_microbatches_peak=inflight,
        grad_accum_steps=grad_accum,
        param_bytes_on_rank=0,
        grad_bytes_on_rank=0,
        optimizer_bytes_on_rank=0,
        layers=ordered_layers,
        metadata={"graph_trainer_fx": True},
    )
    if calibrate_timing:
        RooflineOpCostModel(hw, compute_dtype=dist_cfg.compute_dtype).calibrate_trace(trace)
    return trace


def _inject_pp_mhc_p2p_comms(
    trace: ExecutionTrace,
    model: ModelConfig,
    dist_cfg: DistributedConfig,
) -> None:
    """Inject exact `[T, hc_mult, D]` PP P2P communications onto boundary layers when `pp > 1`."""
    if dist_cfg.pp_size <= 1 or not trace.layers:
        return
    sp_div = dist_cfg.tp_size if (dist_cfg.sequence_parallel or dist_cfg.tp_size == 1) else 1
    s_local = max(1, model.seq_len // dist_cfg.effective_cp_size)
    s_sp = max(1, s_local // sp_div)
    shape = (model.micro_batch_size * s_sp, model.hc_mult, model.hidden_size)
    payload = float(shape[0] * shape[1] * shape[2] * model.dtype_bytes)
    next_id = trace.total_comm_ops + 1
    last_ly = trace.layers[-1]
    last_ly.forward_comms.append(
        CommOpRecord(
            comm_id=next_id,
            layer_idx=last_ly.layer_idx,
            phase="forward",
            primitive="p2p_send_recv",
            mesh_dim="pp",
            group_size=dist_cfg.pp_size,
            tensor_shape=shape,
            dtype_bytes=model.dtype_bytes,
            payload_bytes=payload,
            algo_bytes=payload,
            overlappable=False,
            overlap_fraction=0.0,
            mesh_topology="inter_node",
        )
    )
    first_ly = trace.layers[0]
    first_ly.backward_comms.append(
        CommOpRecord(
            comm_id=next_id + 1,
            layer_idx=first_ly.layer_idx,
            phase="backward",
            primitive="p2p_send_recv",
            mesh_dim="pp",
            group_size=dist_cfg.pp_size,
            tensor_shape=shape,
            dtype_bytes=model.dtype_bytes,
            payload_bytes=payload,
            algo_bytes=payload,
            overlappable=False,
            overlap_fraction=0.0,
            mesh_topology="inter_node",
        )
    )


def run_torchtitan_dsv4_trace(
    flavor_or_model: str | ModelConfig,
    hw: HardwareConfig,
    dist_cfg: DistributedConfig,
    *,
    seq_len: int | None = None,
    micro_batch_size: int | None = None,
    global_batch_size: int | None = None,
    n_mtp_layers: int | None = None,
    skew_factor: float = 1.0,
    backend: DriverBackend = "auto",
    strict_upstream: bool = False,
    calibrate_timing: bool = True,
) -> tuple[ExecutionTrace, list[str]]:
    """Run a single-machine DeepSeek-V4 trace targeting TorchTitan's `deepseek_v4` model branch.

    Args:
        flavor_or_model: `"deepseek_v4_pro"`, `"deepseek_v4_flash"`, `"deepseek_v4_debug"` /
            `"debugmodel"`, or a `ModelConfig`.
        hw: Target hardware cluster specification.
        dist_cfg: Distributed topology & `ActivationStore`/`torch_remat` strategy.
        skew_factor: MoE expert routing skew multiplier (`>= 1.0`), mapped to capacity factor
            in symbolic fallback and injected as router hook in live FakePG tracing.
        backend: `"auto"` (live TorchTitan when installed, else exact symbolic DSV4),
            `"live"` (require `torch` + `torchtitan.models.deepseek_v4`), or `"symbolic"`.
        strict_upstream: If True, raise on upstream TorchTitan caveats (e.g. `cp > 1`).

    Returns:
        `(trace, diagnostics)` where `diagnostics` lists TorchTitan constraint notes & backend info.
    """
    tt_flavor, model = resolve_dsv4_flavor_and_preset(flavor_or_model)
    if seq_len is not None:
        model.seq_len = seq_len
    if micro_batch_size is not None:
        model.micro_batch_size = micro_batch_size
    if global_batch_size is not None:
        model.global_batch_size = global_batch_size
    if n_mtp_layers is not None:
        model.n_mtp_layers = n_mtp_layers
    if skew_factor != 1.0:
        model.moe_capacity_factor = max(1.0, float(skew_factor))

    diagnostics = validate_torchtitan_dsv4_constraints(
        model, dist_cfg, hw.total_gpus, strict_upstream=strict_upstream
    )

    use_live = backend == "live" or (backend == "auto" and is_torchtitan_dsv4_available())
    if use_live:
        if not is_torchtitan_dsv4_available():
            raise RuntimeError(
                "backend='live' requires `torch` and `torchtitan` (`torchtitan.models.deepseek_v4`) "
                "installed in the active Python environment. Use backend='auto' or 'symbolic' for "
                "zero-dependency single-machine tracing."
            )
        import torch  # type: ignore[import-not-found]
        from torchtitan.config.parallelism import ParallelismConfig  # type: ignore[import-not-found]
        from torchtitan.models.deepseek_v4 import build_model_config  # type: ignore[import-not-found]

        dp = dist_cfg.resolve_dp(hw.total_gpus)
        dp_shard = (
            min(dp, dist_cfg.fsdp_hybrid_group_size)
            if dist_cfg.fsdp_sharding_strategy == "HYBRID_SHARD"
            else dp
        )
        dp_rep = max(1, dp // dp_shard)
        stage_layers = max(1, round(model.num_layers / float(dist_cfg.pp_size)))

        par_cfg = ParallelismConfig(
            data_parallel_replicate_degree=dp_rep,
            data_parallel_shard_degree=dp_shard,
            tensor_parallel_degree=dist_cfg.tp_size,
            enable_sequence_parallel=dist_cfg.sequence_parallel,
            # Slice per-stage layers locally when pp > 1 so DeepSeekV4Model.pipeline() does not
            # reject backend='fake' (torchtitan/models/deepseek_v4/model.py:130)
            pipeline_parallel_degree=1,
            context_parallel_degree=1,
            expert_parallel_degree=dist_cfg.ep_size,
        )
        tt_model_cfg = build_model_config(
            tt_flavor,
            parallelism=par_cfg,
            seq_len=model.seq_len,
            n_mtp_layers=model.n_mtp_layers,
        )
        if dist_cfg.pp_size > 1:
            tt_model_cfg.layers = tt_model_cfg.layers[:stage_layers]
            tt_model_cfg.n_layers = len(tt_model_cfg.layers)
            tt_model_cfg.compress_ratios = tuple(tt_model_cfg.compress_ratios)[:stage_layers]

        router_hooks: list[Any] = []

        def _factory(_mesh: Any) -> Any:
            mod = tt_model_cfg.build()
            if skew_factor != 1.0:
                router_hooks.extend(install_skewed_moe_router_patch(mod, skew_factor=skew_factor))
            return mod

        def _sample_inputs() -> dict[str, Any]:
            t_len = model.micro_batch_size * model.seq_len
            tokens = torch.zeros(t_len, dtype=torch.long)
            positions = torch.arange(t_len, dtype=torch.long)
            attn_meta = {}
            for ly_cfg in tt_model_cfg.layers:
                ia_cfg = ly_cfg.attention.inner_attention
                ia_cls = getattr(ia_cfg, "_owner", type(ia_cfg))
                if ia_cls not in attn_meta:
                    attn_meta[ia_cls] = ia_cfg.build_attention_metadata(
                        positions, max_context_length=model.seq_len
                    )
            return {
                "tokens": tokens,
                "positions": positions,
                "attention_metadata": attn_meta,
            }

        def _runner(mod: Any, sample: dict[str, Any]) -> Any:
            return mod(
                sample["tokens"],
                positions=sample["positions"],
                attention_metadata=sample["attention_metadata"],
            )

        try:
            trace = trace_torchtitan_module_dryrun(
                _factory,
                _sample_inputs,
                hw,
                dist_cfg,
                model_name=f"TorchTitan::{tt_flavor}",
                seq_len=model.seq_len,
                micro_batch_size=model.micro_batch_size,
                global_batch_size=model.global_batch_size,
                num_layers_hint=stage_layers,
                calibrate_timing=False,
                forward_runner=_runner,
            )
        finally:
            for h in router_hooks:
                h.remove()

        _inject_pp_mhc_p2p_comms(trace, model, dist_cfg)
        if calibrate_timing:
            RooflineOpCostModel(hw, compute_dtype=dist_cfg.compute_dtype).calibrate_trace(trace)
        trace.metadata.update(
            {
                "torchtitan_flavor": tt_flavor,
                "skew_factor": skew_factor,
                "diagnostics": diagnostics,
            }
        )
        return trace, diagnostics

    # Symbolic high-fidelity TorchTitan DeepSeek-V4 fallback (0-PyTorch single machine)
    diagnostics.append(
        f"Executed zero-dependency TorchTitan DeepSeek-V4 symbolic dry-run for flavor='{tt_flavor}' "
        f"(install torch + torchtitan for live FakePG+Meta dispatch)."
    )
    trace = trace_symbolic_dryrun(model, hw, dist_cfg, calibrate_timing=calibrate_timing)
    trace.metadata.update(
        {
            "torchtitan_flavor": tt_flavor,
            "skew_factor": skew_factor,
            "diagnostics": diagnostics,
        }
    )
    return trace, diagnostics

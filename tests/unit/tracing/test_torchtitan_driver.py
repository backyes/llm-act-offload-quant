"""Unit tests for `tracing.torchtitan_driver` (DeepSeek-V4 driver, FX parser, router patch)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from llm_act_offload_quant.core import DistributedConfig, HardwareConfig
from llm_act_offload_quant.tracing import (
    install_skewed_moe_router_patch,
    is_torchtitan_dsv4_available,
    resolve_dsv4_flavor_and_preset,
    run_torchtitan_dsv4_trace,
    simulate_trace_offload,
    trace_torchtitan_fx_graph,
)


def test_resolve_dsv4_flavor_aliases() -> None:
    fl_dbg, m_dbg = resolve_dsv4_flavor_and_preset("debugmodel")
    assert fl_dbg == "debugmodel"
    assert m_dbg.num_layers == 4
    assert m_dbg.compress_ratios == (0, 0, 4, 128)
    assert m_dbg.n_hash_layers == 2

    fl_pro, m_pro = resolve_dsv4_flavor_and_preset("deepseek_v4_pro")
    assert fl_pro == "deepseek_v4_pro"
    assert m_pro.num_layers == 61
    assert m_pro.o_lora_n_groups == 16

    with pytest.raises(ValueError, match="Unknown DeepSeek-V4 flavor"):
        resolve_dsv4_flavor_and_preset("unknown_flavor")


def test_run_torchtitan_dsv4_trace_debug_and_pro_symbolic(h200_cluster: HardwareConfig) -> None:
    dist = DistributedConfig(
        framework="fsdp",
        tp_size=2,
        pp_size=1,
        cp_size=1,
        ep_size=2,
        compute_dtype="fp8",
        activation_strategy="ddr_offload_fp8",
        remat_policy="default_w13_recomp",
        keep_last_block_on_gpu=True,
        pinned_pool_pow2_rounding=True,
        torchtitan_activation_store_mode=True,
    )
    trace, diags = run_torchtitan_dsv4_trace(
        "debugmodel", h200_cluster, dist, skew_factor=1.25, backend="symbolic"
    )
    assert trace.effective_layers_on_rank == 4
    assert [ly.layer_type for ly in trace.layers] == ["swa_moe", "swa_moe", "csa_moe", "hca_moe"]
    assert [ly.is_hash_routed for ly in trace.layers] == [True, True, False, False]
    assert trace.compute_dtype == "fp8"
    assert trace.edp_shard == (trace.dp_shard * trace.cp_size * trace.tp_size) // trace.ep_size
    assert any("symbolic" in d.lower() for d in diags)

    # CSA layer (idx 2) must carry FP32 compressor, indexer, and SparseIndexerLoss TP all_reduce
    csa_ly = trace.layers[2]
    assert any("compressor" in op.op_name and op.compute_dtype == "fp32" for op in csa_ly.forward_ops)
    assert any("indexer" in op.op_name for op in csa_ly.forward_ops)
    assert any(c.primitive == "all_reduce" and c.mesh_dim == "tp" for c in csa_ly.forward_comms)

    sim = simulate_trace_offload(trace, h200_cluster, dist)
    assert sim.dag_driven_comm_overlap is True
    assert sim.layer_summaries[-1].kept_on_gpu_override is True
    assert sim.layer_summaries[-1].offload_act_mb == 0.0


def test_live_backend_guard_when_torchtitan_absent(h200_cluster: HardwareConfig) -> None:
    dist = DistributedConfig(framework="fsdp", tp_size=2, pp_size=1, cp_size=1, ep_size=2)
    if not is_torchtitan_dsv4_available():
        with pytest.raises(RuntimeError, match="requires `torch` and `torchtitan`"):
            run_torchtitan_dsv4_trace("debugmodel", h200_cluster, dist, backend="live")


def test_graph_trainer_fx_parser_extracts_ops_comms_and_ao_offload(h200_cluster: HardwareConfig) -> None:
    """Verify GraphTrainer `make_fx` parser on a synthetic FX GraphModule matching gt_deepseek_v4."""

    @dataclass
    class _FakeVal:
        shape: tuple[int, ...]
        dtype: str = "torch.bfloat16"

    @dataclass
    class _FakeNode:
        op: str
        name: str
        target: str
        args: tuple[Any, ...] = ()
        meta: dict[str, Any] = field(default_factory=dict)

    n_in = _FakeNode("placeholder", "x", "x", meta={"val": _FakeVal((4096, 256))})
    n_w = _FakeNode("placeholder", "w", "w", meta={"val": _FakeVal((256, 512))})
    n_ag = _FakeNode(
        "call_function", "ag_0", "_c10d_functional.all_gather_into_tensor",
        args=(n_w, 4),
        meta={"val": _FakeVal((1024, 512)), "custom": {"module_fqn": "layers.0.attention.wq_b"}},
    )
    n_mm = _FakeNode(
        "call_function", "mm_0", "aten.mm.default",
        args=(n_in, n_w),
        meta={"val": _FakeVal((4096, 512)), "custom": {"module_fqn": "layers.0.attention.wq_b"}},
    )
    n_wait = _FakeNode(
        "call_function", "wait_0", "_c10d_functional.wait_tensor",
        args=(n_ag,),
        meta={"val": _FakeVal((1024, 512)), "custom": {"module_fqn": "layers.0.attention.wq_b"}},
    )
    n_off = _FakeNode(
        "call_function", "off_0", "ao.offload",
        args=(n_mm,),
        meta={"val": _FakeVal((4096, 512)), "custom": {"module_fqn": "layers.0.attention.wq_b"}},
    )
    n_rel = _FakeNode(
        "call_function", "rel_0", "ao.reload",
        args=(n_off,),
        meta={"val": _FakeVal((4096, 512)), "autograd_backward": True, "custom": {"module_fqn": "layers.0.attention.wq_b"}},
    )
    n_bwd_mm = _FakeNode(
        "call_function", "mm_bwd_0", "aten.mm.default",
        args=(n_rel, n_w),
        meta={"val": _FakeVal((4096, 256)), "autograd_backward": True, "custom": {"module_fqn": "layers.0.attention.wq_b"}},
    )

    class _FakeGraph:
        nodes = [n_in, n_w, n_ag, n_mm, n_wait, n_off, n_rel, n_bwd_mm]

    class _FakeGM:
        graph = _FakeGraph()

    dist = DistributedConfig(framework="fsdp", tp_size=4, pp_size=1, cp_size=1, ep_size=4, offload_min_bytes=1 << 20)
    trace = trace_torchtitan_fx_graph(_FakeGM(), h200_cluster, dist, num_layers_hint=1)

    assert trace.trace_backend == "torchtitan_fx_graph"
    ly0 = trace.layers[0]
    assert len(ly0.forward_ops) == 1
    assert len(ly0.backward_ops) == 1
    assert len(ly0.forward_comms) == 1
    assert ly0.forward_comms[0].wait_op_id > ly0.forward_comms[0].launch_op_id
    assert len(ly0.saved_activations) == 1
    assert ly0.saved_activations[0].nbytes == 4096 * 512 * 2
    assert ly0.saved_activations[0].offloadable is True


def test_install_skewed_moe_router_patch_attaches_to_router_modules() -> None:
    class _DummyRouter:
        def __init__(self) -> None:
            self.hooks: list[Any] = []

        def register_forward_hook(self, fn: Any) -> Any:
            self.hooks.append(fn)
            return fn

    class _DummyModel:
        def __init__(self) -> None:
            self.router = _DummyRouter()

        def named_modules(self):
            return [("layers.0.feed_forward.router", self.router)]

    m = _DummyModel()
    handles = install_skewed_moe_router_patch(m, skew_factor=1.35)
    assert len(handles) == 1
    assert m.router._quant_skew_factor == 1.35

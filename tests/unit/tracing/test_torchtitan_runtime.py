"""Unit tests for `tracing.torchtitan_runtime`."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.core import DistributedConfig, HardwareConfig
from llm_act_offload_quant.tracing import (
    is_torch_runtime_available,
    trace_torchtitan_module_dryrun,
)


def test_torch_runtime_guard_behaves_cleanly(h200_cluster: HardwareConfig) -> None:
    available = is_torch_runtime_available()
    assert isinstance(available, bool)
    if not available:
        dist = DistributedConfig(framework="fsdp", tp_size=2, pp_size=1)
        with pytest.raises(RuntimeError, match="PyTorch is not installed"):
            trace_torchtitan_module_dryrun(
                lambda _mesh: None,
                lambda: None,
                h200_cluster,
                dist,
            )

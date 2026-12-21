"""Unit tests for `distributed.registry`."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.core import DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.distributed import (
    ANALYZER_REGISTRY,
    FSDPAnalyzer,
    analyze_architecture,
    get_analyzer,
    register_analyzer,
)


def test_registry_contains_builtin_frameworks() -> None:
    assert {"fsdp", "megatron", "deepspeed"}.issubset(ANALYZER_REGISTRY.keys())
    assert get_analyzer("fsdp").framework_name == "fsdp"


def test_dispatcher_rejects_unknown_framework(glm_53: ModelConfig, h200_cluster: HardwareConfig) -> None:
    d = DistributedConfig(framework="megatron")
    d.framework = "unknown"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="Unknown distributed framework"):
        analyze_architecture(glm_53, h200_cluster, d)


def test_register_custom_analyzer_plugin() -> None:
    register_analyzer("torchtitan_alias", FSDPAnalyzer())
    try:
        assert get_analyzer("torchtitan_alias").framework_name == "fsdp"
    finally:
        ANALYZER_REGISTRY.pop("torchtitan_alias", None)

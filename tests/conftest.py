"""Shared pytest fixtures for llm_act_offload_quant test suite."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.models import CostConfig, DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.presets import (
    clone_preset_hw,
    clone_preset_model,
    get_default_cost_config,
)


@pytest.fixture
def h200_cluster() -> HardwareConfig:
    return clone_preset_hw("h200_pcie5_ddr5_6400", num_nodes=32)


@pytest.fixture
def deepseek_v4_pro() -> ModelConfig:
    return clone_preset_model("deepseek_v4_pro", seq_len=32768)


@pytest.fixture
def glm_53() -> ModelConfig:
    return clone_preset_model("glm_53", seq_len=32768)


@pytest.fixture
def glm_54() -> ModelConfig:
    return clone_preset_model("glm_54", seq_len=32768)


@pytest.fixture
def kimi_k3() -> ModelConfig:
    return clone_preset_model("kimi_k3", seq_len=32768)


@pytest.fixture
def megatron_dist() -> DistributedConfig:
    return DistributedConfig(
        framework="megatron",
        tp_size=4,
        pp_size=4,
        cp_size=2,
        ep_size=16,
        sequence_parallel=True,
        activation_strategy="ddr_offload_bf16",
        pp_schedule="1f1b",
    )


@pytest.fixture
def default_cost() -> CostConfig:
    return get_default_cost_config("h200_pcie5_ddr5_6400")

"""Unit tests for `catalog` (models, hardware, topologies)."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.catalog import (
    build_recommended_distributed_config,
    clone_preset_hw,
    clone_preset_model,
    get_default_cost_config,
    get_hardware_presets,
    get_model_presets,
)


def test_all_target_frontier_models_present_in_catalog() -> None:
    presets = get_model_presets()
    required = {"kimi_k3", "deepseek_v4_pro", "deepseek_v4", "deepseek_v4_flash", "glm_53", "glm_54"}
    assert required.issubset(presets.keys())


def test_recommended_topologies_resolve_cleanly_on_256_gpus() -> None:
    hw = clone_preset_hw("h200_pcie5_ddr5_6400", num_nodes=32)
    for mkey in get_model_presets():
        for fw in ("fsdp", "megatron", "deepspeed"):
            dist = build_recommended_distributed_config(mkey, fw, hw.total_gpus)
            assert dist.resolve_dp(hw.total_gpus) >= 1


def test_unknown_catalog_keys_raise_key_error() -> None:
    with pytest.raises(KeyError):
        clone_preset_model("nonexistent_model")
    with pytest.raises(KeyError):
        clone_preset_hw("nonexistent_hw")
    assert len(get_hardware_presets()) >= 5
    assert get_default_cost_config("b200_pcie6_mrdimm8800").gpu_hour_usd > 0

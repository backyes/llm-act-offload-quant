"""Unit tests for `adapters.torchtitan`."""

from __future__ import annotations

from pathlib import Path

from llm_act_offload_quant.adapters import (
    distributed_config_from_torchtitan_dict,
    distributed_config_from_torchtitan_toml,
    distributed_config_to_torchtitan_toml,
)
from llm_act_offload_quant.core import HardwareConfig, ModelConfig
from llm_act_offload_quant.distributed import analyze_architecture


def test_torchtitan_dict_to_distributed_config_and_analysis(
    glm_54: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    titan_cfg = {
        "parallelism": {
            "data_parallel_shard_degree": 8,
            "data_parallel_replicate_degree": 4,
            "tensor_parallel_degree": 4,
            "pipeline_parallel_degree": 2,
            "context_parallel_degree": 1,
            "expert_parallel_degree": 16,
            "pipeline_parallel_schedule": "Interleaved1F1B",
        },
        "activation_checkpoint": {"mode": "none", "enable_offloading": True},
        "float8": {"enable_fp8_activation_offload": True},
    }
    dist = distributed_config_from_torchtitan_dict(titan_cfg, total_gpus=h200_cluster.total_gpus)
    assert dist.framework == "fsdp"
    assert dist.fsdp_sharding_strategy == "HYBRID_SHARD"
    assert dist.fsdp_hybrid_group_size == 8
    assert dist.activation_strategy == "ddr_offload_fp8"
    assert dist.pp_schedule == "interleaved_1f1b"

    res = analyze_architecture(glm_54, h200_cluster, dist)
    assert res.offload_enabled is True
    assert res.effective_layers_per_rank == 53.0

    toml_str = distributed_config_to_torchtitan_toml(dist, glm_54)
    assert "[activation_checkpoint]" in toml_str
    assert "enable_offloading = true" in toml_str
    assert "enable_fp8_activation_offload = true" in toml_str


def test_repo_torchtitan_toml_assets_load_cleanly(repo_root: Path, h200_cluster: HardwareConfig) -> None:
    toml_files = sorted((repo_root / "configs" / "torchtitan").glob("*.toml"))
    assert len(toml_files) >= 2
    for f in toml_files:
        dist = distributed_config_from_torchtitan_toml(f, total_gpus=h200_cluster.total_gpus)
        assert dist.framework == "fsdp"
        assert dist.resolve_dp(h200_cluster.total_gpus) >= 1

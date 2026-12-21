"""Unit tests for Module 6b: hf_torchtitan_adapter.py (HuggingFace & TorchTitan compatibility)."""

from __future__ import annotations

import json
from pathlib import Path

from llm_act_offload_quant.architectures import analyze_architecture
from llm_act_offload_quant.hf_torchtitan_adapter import (
    distributed_config_from_torchtitan_dict,
    distributed_config_to_torchtitan_toml,
    model_config_from_hf_dict,
    model_config_from_hf_json,
    model_config_to_hf_dict,
)
from llm_act_offload_quant.models import HardwareConfig, ModelConfig


def test_hf_config_roundtrip_for_frontier_models(
    kimi_k3: ModelConfig,
    deepseek_v4_pro: ModelConfig,
    glm_54: ModelConfig,
    tmp_path: Path,
) -> None:
    for m in (kimi_k3, deepseek_v4_pro, glm_54):
        hf_dict = model_config_to_hf_dict(m)
        cfg_file = tmp_path / f"{hf_dict['model_type']}_config.json"
        cfg_file.write_text(json.dumps(hf_dict), encoding="utf-8")

        reloaded = model_config_from_hf_json(cfg_file, seq_len=m.seq_len)
        assert reloaded.num_layers == m.num_layers
        assert reloaded.hidden_size == m.hidden_size
        assert reloaded.num_experts == m.num_experts
        assert reloaded.moe_top_k == m.moe_top_k
        assert reloaded.hc_mult == m.hc_mult
        assert reloaded.effective_num_layers == m.effective_num_layers
        assert reloaded.attention_type == m.attention_type


def test_hf_nested_text_config_kimi_k3() -> None:
    nested_hf = {
        "model_type": "kimi_k3",
        "text_config": {
            "model_type": "kimi_k3_text",
            "vocab_size": 163840,
            "hidden_size": 7168,
            "intermediate_size": 33792,
            "moe_intermediate_size": 3072,
            "num_hidden_layers": 93,
            "num_attention_heads": 96,
            "num_experts": 896,
            "num_experts_per_token": 16,
            "num_shared_experts": 2,
            "first_k_dense_replace": 1,
            "routed_expert_hidden_size": 3584,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "attn_res_block_size": 12,
            "use_kda": True,
            "num_linear_attn_layers": 69,
        },
        "vision_config": {"hidden_size": 1152},
    }
    m = model_config_from_hf_dict(nested_hf, name="Kimi-K3-HF")
    assert m.attention_type == "hybrid_kda_mla"
    assert m.routed_expert_hidden_size == 3584
    assert m.attn_res_block_size == 12
    assert m.num_experts == 896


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
        "activation_checkpoint": {
            "mode": "none",
            "enable_offloading": True,
        },
        "float8": {
            "enable_fp8_activation_offload": True,
        },
    }
    dist = distributed_config_from_torchtitan_dict(titan_cfg, total_gpus=h200_cluster.total_gpus)
    assert dist.framework == "fsdp"
    assert dist.fsdp_sharding_strategy == "HYBRID_SHARD"
    assert dist.fsdp_hybrid_group_size == 8
    assert dist.activation_strategy == "ddr_offload_fp8"
    assert dist.pp_schedule == "interleaved_1f1b"

    # End-to-end analytical run directly from TorchTitan config
    res = analyze_architecture(glm_54, h200_cluster, dist)
    assert res.offload_enabled is True
    assert res.effective_layers_per_rank == 53.0  # 106 / 2

    # Roundtrip TOML snippet rendering
    toml_str = distributed_config_to_torchtitan_toml(dist, glm_54)
    assert "[activation_checkpoint]" in toml_str
    assert "enable_offloading = true" in toml_str
    assert "enable_fp8_activation_offload = true" in toml_str

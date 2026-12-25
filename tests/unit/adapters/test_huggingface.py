"""Unit tests for `adapters.huggingface`."""

from __future__ import annotations

import json
from pathlib import Path

from llm_act_offload_quant.adapters import (
    model_config_from_hf_dict,
    model_config_from_hf_json,
    model_config_to_hf_dict,
)
from llm_act_offload_quant.core import ModelConfig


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


def test_repo_hf_config_assets_load_cleanly(repo_root: Path) -> None:
    hf_dir = repo_root / "configs" / "huggingface"
    files = sorted(hf_dir.glob("*.json"))
    assert len(files) == 7
    for f in files:
        m = model_config_from_hf_json(f)
        assert m.num_layers > 0 and m.hidden_size > 0
        if "deepseek_v4_pro" in f.name:
            assert m.o_lora_n_groups == 16
            assert len(m.compress_ratios) == 61
            assert m.n_hash_layers == 3
        if "deepseek_v4_debug" in f.name:
            assert m.num_layers == 4
            assert m.compress_ratios == (0, 0, 4, 128)

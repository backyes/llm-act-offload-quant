"""HuggingFace PretrainedConfig (`config.json`) bidirectional adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..core.schemas import AttentionType, ModelConfig


def _infer_attention_type(cfg: dict[str, Any]) -> tuple[AttentionType, float]:
    """Infer attention_type and linear_attn_ratio from a HuggingFace config dict."""
    model_type = str(cfg.get("model_type", "")).lower()
    if "kimi_k3" in model_type or cfg.get("use_kda", False) or "linear_attn_layers" in cfg:
        num_layers = int(cfg.get("num_hidden_layers", 93))
        lin_layers = int(cfg.get("num_linear_attn_layers", round(num_layers * 69 / 93)))
        return "hybrid_kda_mla", lin_layers / float(max(1, num_layers))
    if "deepseek_v4" in model_type or (cfg.get("o_lora_rank") and cfg.get("num_key_value_heads") == 1):
        return "csa_hca_mqa", 0.0
    if "glm_moe_dsa" in model_type or cfg.get("index_share", False) or cfg.get("use_dsa", False):
        return "mla_dsa", 0.0
    if cfg.get("kv_lora_rank") or cfg.get("q_lora_rank"):
        return "mla", 0.0
    return "gqa", 0.0


def model_config_from_hf_dict(
    cfg: dict[str, Any],
    *,
    name: str | None = None,
    seq_len: int = 32768,
    micro_batch_size: int = 1,
    global_batch_size: int = 1024,
) -> ModelConfig:
    """Convert a HuggingFace `config.json` dictionary into a validated `ModelConfig`."""
    text_cfg = cfg.get("text_config", cfg)
    num_layers = int(text_cfg["num_hidden_layers"])
    hidden_size = int(text_cfg["hidden_size"])
    num_heads = int(text_cfg["num_attention_heads"])
    num_kv_heads = int(text_cfg.get("num_key_value_heads") or num_heads)
    vocab_size = int(text_cfg.get("vocab_size", 128256))

    num_experts = int(
        text_cfg.get("n_routed_experts")
        or text_cfg.get("num_experts")
        or text_cfg.get("num_local_experts")
        or 1
    )
    top_k = int(
        text_cfg.get("num_experts_per_tok")
        or text_cfg.get("num_experts_per_token")
        or 1
    )
    shared_experts = int(
        text_cfg.get("n_shared_experts")
        or text_cfg.get("num_shared_experts")
        or 0
    )
    is_moe = num_experts > 1

    dense_ffn = int(text_cfg.get("intermediate_size", hidden_size * 4))
    moe_ffn = int(text_cfg.get("moe_intermediate_size") or dense_ffn)

    first_k_dense = int(text_cfg.get("first_k_dense_replace", 0))
    moe_layer_freq = max(0.0, (num_layers - first_k_dense) / float(num_layers)) if is_moe else 0.0
    attn_type, linear_ratio = _infer_attention_type(text_cfg)
    model_name = name or str(cfg.get("_name_or_path") or text_cfg.get("model_type") or "hf_model")

    compress_ratios_raw = text_cfg.get("compress_ratios") or ()
    compress_ratios = tuple(int(r) for r in compress_ratios_raw)

    return ModelConfig(
        name=model_name,
        num_layers=num_layers,
        hidden_size=hidden_size,
        ffn_hidden_size=moe_ffn if is_moe else dense_ffn,
        dense_ffn_hidden_size=dense_ffn,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        vocab_size=vocab_size,
        seq_len=seq_len,
        micro_batch_size=micro_batch_size,
        global_batch_size=global_batch_size,
        tie_word_embeddings=bool(text_cfg.get("tie_word_embeddings", False)),
        attention_type=attn_type,
        head_dim_override=text_cfg.get("head_dim"),
        q_lora_rank=int(text_cfg.get("q_lora_rank") or 0),
        kv_lora_rank=int(text_cfg.get("kv_lora_rank") or 0),
        o_lora_rank=int(text_cfg.get("o_lora_rank") or 0),
        o_lora_n_groups=int(text_cfg.get("o_lora_n_groups") or text_cfg.get("n_groups") or 1),
        linear_attn_ratio=linear_ratio,
        compress_ratios=compress_ratios,
        window_size=int(text_cfg.get("window_size") or 128),
        index_n_heads=int(text_cfg.get("index_n_heads") or 0),
        index_head_dim=int(text_cfg.get("index_head_dim") or 0),
        index_topk=int(text_cfg.get("index_topk") or 0),
        is_moe=is_moe,
        num_experts=num_experts,
        moe_top_k=top_k,
        moe_layer_freq=moe_layer_freq,
        moe_shared_experts=shared_experts,
        routed_expert_hidden_size=text_cfg.get("routed_expert_hidden_size"),
        n_hash_layers=int(text_cfg.get("n_hash_layers") or 0),
        hc_mult=int(text_cfg.get("hc_mult", 1)),
        attn_res_block_size=int(text_cfg.get("attn_res_block_size", 0)),
        loop_layers=int(text_cfg.get("loop_layers", 0)),
        loop_iterations=int(text_cfg.get("loop_iterations", 1)),
        n_mtp_layers=int(text_cfg.get("n_mtp_layers") or 0),
    )


def model_config_from_hf_json(
    json_path: str | Path,
    *,
    name: str | None = None,
    seq_len: int = 32768,
    micro_batch_size: int = 1,
    global_batch_size: int = 1024,
) -> ModelConfig:
    """Load a HuggingFace `config.json` file from disk into a `ModelConfig`."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return model_config_from_hf_dict(
        data,
        name=name,
        seq_len=seq_len,
        micro_batch_size=micro_batch_size,
        global_batch_size=global_batch_size,
    )


def model_config_to_hf_dict(model: ModelConfig) -> dict[str, Any]:
    """Export a `ModelConfig` to a HuggingFace-compatible `config.json` dictionary."""
    model_type_map = {
        "csa_hca_mqa": "deepseek_v4",
        "hybrid_kda_mla": "kimi_k3",
        "mla_dsa": "glm_moe_dsa",
        "mla": "deepseek_v3",
        "gqa": "llama",
    }
    first_k_dense = int(round(model.num_layers * (1.0 - model.moe_layer_freq))) if model.is_moe else 0
    cfg: dict[str, Any] = {
        "_name_or_path": model.name,
        "model_type": model_type_map.get(model.attention_type, "llama"),
        "vocab_size": model.vocab_size,
        "hidden_size": model.hidden_size,
        "num_hidden_layers": model.num_layers,
        "num_attention_heads": model.num_attention_heads,
        "num_key_value_heads": model.num_kv_heads,
        "intermediate_size": model.dense_ffn_hidden_size or model.ffn_hidden_size,
        "tie_word_embeddings": model.tie_word_embeddings,
        "hc_mult": model.hc_mult,
        "loop_layers": model.loop_layers,
        "loop_iterations": model.loop_iterations,
    }
    if model.head_dim_override is not None:
        cfg["head_dim"] = model.head_dim_override
    if model.q_lora_rank:
        cfg["q_lora_rank"] = model.q_lora_rank
    if model.kv_lora_rank:
        cfg["kv_lora_rank"] = model.kv_lora_rank
    if model.o_lora_rank:
        cfg["o_lora_rank"] = model.o_lora_rank
        cfg["o_lora_n_groups"] = model.o_lora_n_groups
    if model.compress_ratios:
        cfg["compress_ratios"] = list(model.compress_ratios)
        cfg["window_size"] = model.window_size
    if model.index_n_heads:
        cfg["index_n_heads"] = model.index_n_heads
        cfg["index_head_dim"] = model.index_head_dim
        cfg["index_topk"] = model.index_topk
    if model.n_hash_layers:
        cfg["n_hash_layers"] = model.n_hash_layers
    if model.n_mtp_layers:
        cfg["n_mtp_layers"] = model.n_mtp_layers
    if model.attn_res_block_size:
        cfg["attn_res_block_size"] = model.attn_res_block_size
    if model.linear_attn_ratio > 0:
        cfg["use_kda"] = True
        cfg["num_linear_attn_layers"] = int(round(model.num_layers * model.linear_attn_ratio))
    if model.is_moe:
        cfg.update(
            {
                "n_routed_experts": model.num_experts,
                "num_experts_per_tok": model.moe_top_k,
                "n_shared_experts": model.moe_shared_experts,
                "moe_intermediate_size": model.ffn_hidden_size,
                "first_k_dense_replace": first_k_dense,
            }
        )
        if model.routed_expert_hidden_size:
            cfg["routed_expert_hidden_size"] = model.routed_expert_hidden_size
    return cfg

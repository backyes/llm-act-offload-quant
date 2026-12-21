"""Interoperability adapters for HuggingFace config.json and PyTorch TorchTitan training configs.

Enables zero-dependency analytical modeling directly from:
  1. HuggingFace PretrainedConfig JSON / dict (`DeepseekV4Config`, `KimiK3Config`,
     `GlmMoeDsaConfig`, `LlamaConfig`, `Qwen2MoeConfig`, etc.)
  2. TorchTitan TOML / dict training manifests (`[parallelism]`, `[activation_checkpoint]`,
     `[training]`, `[float8]`), mapping FSDP2/HSDP2 + TP/SP + CP + PP + EP cleanly into
     `DistributedConfig`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import (
    ActivationStrategy,
    AttentionType,
    DistributedConfig,
    FSDPShardingType,
    ModelConfig,
)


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
    """Convert a HuggingFace `config.json` dictionary into a validated `ModelConfig`.

    Supports both flat configs and multimodal configs with a nested `text_config` block
    (e.g., `KimiK3Config` with `text_config` + `vision_config`).
    """
    text_cfg = cfg.get("text_config", cfg)
    num_layers = int(text_cfg["num_hidden_layers"])
    hidden_size = int(text_cfg["hidden_size"])
    num_heads = int(text_cfg["num_attention_heads"])
    num_kv_heads = int(text_cfg.get("num_key_value_heads") or num_heads)
    vocab_size = int(text_cfg.get("vocab_size", 128256))

    # MoE fields across HF model families (DeepSeek, Kimi, GLM, Mixtral, Qwen)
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
    if is_moe:
        moe_layer_freq = max(0.0, (num_layers - first_k_dense) / float(num_layers))
    else:
        moe_layer_freq = 0.0

    attn_type, linear_ratio = _infer_attention_type(text_cfg)

    model_name = name or str(cfg.get("_name_or_path") or text_cfg.get("model_type") or "hf_model")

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
        linear_attn_ratio=linear_ratio,
        is_moe=is_moe,
        num_experts=num_experts,
        moe_top_k=top_k,
        moe_layer_freq=moe_layer_freq,
        moe_shared_experts=shared_experts,
        routed_expert_hidden_size=text_cfg.get("routed_expert_hidden_size"),
        hc_mult=int(text_cfg.get("hc_mult", 1)),
        attn_res_block_size=int(text_cfg.get("attn_res_block_size", 0)),
        loop_layers=int(text_cfg.get("loop_layers", 0)),
        loop_iterations=int(text_cfg.get("loop_iterations", 1)),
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


def distributed_config_from_torchtitan_dict(
    titan_cfg: dict[str, Any],
    *,
    total_gpus: int | None = None,
) -> DistributedConfig:
    """Convert a PyTorch TorchTitan training config dict (parsed from TOML) to `DistributedConfig`.

    TorchTitan uses composable PyTorch-native parallelism:
      - FSDP2 (`data_parallel_shard_degree`) + HSDP2 (`data_parallel_replicate_degree`)
      - TP (`tensor_parallel_degree`) + SP (`disable_loss_parallel` / default SP on)
      - CP (`context_parallel_degree`), PP (`pipeline_parallel_degree`), EP (`expert_parallel_degree`)
      - `[activation_checkpoint]`: `mode` ("none" | "selective" | "full") + `enable_offloading` (bool)
      - `[float8]`: optional FP8 activation offloading (`enable_fp8_activation_offload`)
    """
    par = titan_cfg.get("parallelism", {})
    ac = titan_cfg.get("activation_checkpoint", {})
    fp8 = titan_cfg.get("float8", {})

    tp = int(par.get("tensor_parallel_degree", 1))
    pp = int(par.get("pipeline_parallel_degree", 1))
    cp = int(par.get("context_parallel_degree", 1))
    ep = int(par.get("expert_parallel_degree", 1))
    dp_shard = int(par.get("data_parallel_shard_degree", -1))
    dp_rep = int(par.get("data_parallel_replicate_degree", 1))
    pp_sched_raw = str(par.get("pipeline_parallel_schedule", "1F1B")).lower()

    # Map TorchTitan PP schedule names
    sched_map = {
        "1f1b": "1f1b",
        "interleaved1f1b": "interleaved_1f1b",
        "interleaved_1f1b": "interleaved_1f1b",
        "gpipe": "gpipe",
        "zbv": "zerobubble_h2",
        "zerobubble": "zerobubble_h2",
    }
    pp_schedule = sched_map.get(pp_sched_raw.replace("-", "_"), "1f1b")
    virtual_stages = int(par.get("pipeline_parallel_layers_per_stage_chunks", 2 if pp_schedule == "interleaved_1f1b" else 1))

    # Map FSDP2 vs HSDP2 sharding strategy
    if dp_rep > 1 and dp_shard > 1:
        fsdp_strategy: FSDPShardingType = "HYBRID_SHARD"
        hybrid_grp = dp_shard
    else:
        fsdp_strategy = "FULL_SHARD"
        hybrid_grp = dp_shard if dp_shard > 1 else 8

    # Map TorchTitan activation_checkpoint + offload flags -> unified ActivationStrategy
    ac_mode = str(ac.get("mode", "none")).lower()
    offload_on = bool(ac.get("enable_offloading", False))
    fp8_offload = bool(fp8.get("enable_fp8_activation_offload", False))

    if offload_on:
        if ac_mode == "selective":
            act_strat: ActivationStrategy = "hybrid_sac_offload"
        elif fp8_offload:
            act_strat = "ddr_offload_fp8"
        else:
            act_strat = "ddr_offload_bf16"
    else:
        if ac_mode == "full":
            act_strat = "full_ac"
        elif ac_mode == "selective":
            act_strat = "selective_ac"
        else:
            act_strat = "no_opt"

    dp_explicit = None
    if dp_shard > 0 and total_gpus is None:
        dp_explicit = dp_shard * dp_rep

    return DistributedConfig(
        framework="fsdp",  # TorchTitan builds on PyTorch FSDP2 composable mesh
        tp_size=tp,
        pp_size=pp,
        cp_size=cp,
        ep_size=ep,
        dp_size=dp_explicit,
        sequence_parallel=bool(par.get("enable_sequence_parallel", True)),
        activation_strategy=act_strat,
        offload_ratio=float(ac.get("offload_ratio", 1.0)),
        fsdp_sharding_strategy=fsdp_strategy,
        fsdp_hybrid_group_size=hybrid_grp,
        fsdp_cpu_offload=bool(par.get("enable_cpu_offload", False)),
        pp_schedule=pp_schedule,  # type: ignore[arg-type]
        virtual_pipeline_stages=virtual_stages,
    )


def distributed_config_to_torchtitan_toml(dist: DistributedConfig, model: ModelConfig) -> str:
    """Render a TorchTitan-compatible TOML snippet from `DistributedConfig` + `ModelConfig`."""
    ac_mode_map = {
        "no_opt": ("none", "false"),
        "full_ac": ("full", "false"),
        "selective_ac": ("selective", "false"),
        "ddr_offload_bf16": ("none", "true"),
        "ddr_offload_fp8": ("none", "true"),
        "hybrid_sac_offload": ("selective", "true"),
    }
    ac_mode, offload_flag = ac_mode_map[dist.activation_strategy]
    dp_shard = dist.fsdp_hybrid_group_size if dist.fsdp_sharding_strategy == "HYBRID_SHARD" else -1
    fp8_flag = "true" if dist.activation_strategy == "ddr_offload_fp8" else "false"
    return (
        f"[model]\n"
        f'name = "{model.name}"\n\n'
        f"[training]\n"
        f"seq_len = {model.seq_len}\n"
        f"batch_size = {model.micro_batch_size}\n\n"
        f"[parallelism]\n"
        f"data_parallel_shard_degree = {dp_shard}\n"
        f"tensor_parallel_degree = {dist.tp_size}\n"
        f"pipeline_parallel_degree = {dist.pp_size}\n"
        f"context_parallel_degree = {dist.cp_size}\n"
        f"expert_parallel_degree = {dist.ep_size}\n"
        f'pipeline_parallel_schedule = "{dist.pp_schedule}"\n'
        f"enable_sequence_parallel = {str(dist.sequence_parallel).lower()}\n\n"
        f"[activation_checkpoint]\n"
        f'mode = "{ac_mode}"\n'
        f"enable_offloading = {offload_flag}\n"
        f"offload_ratio = {dist.offload_ratio}\n\n"
        f"[float8]\n"
        f"enable_fp8_activation_offload = {fp8_flag}\n"
    )

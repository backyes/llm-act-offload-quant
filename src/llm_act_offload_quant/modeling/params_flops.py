"""Analytical parameter count and per-layer FLOPs equations.

Covers Dense, MoE, LatentMoE (Kimi-K3), MLA/DSA (GLM-5.3/5.4), CSA/HCA MQA (DeepSeek-V4),
Hybrid KDA + Gated MLA, and weight-shared Loop Transformer (GLM-5.4).
"""

from __future__ import annotations

from ..core.schemas import DistributedConfig, ModelConfig


def compute_attention_params_per_layer(model: ModelConfig) -> float:
    """Compute attention + norm + mHC projection parameters for a single physical layer."""
    h = model.hidden_size
    h_kv = model.kv_hidden_size
    n_q = model.num_attention_heads
    d_head = model.head_dim

    if model.attention_type == "csa_hca_mqa":
        q_lora = model.q_lora_rank or (h // 4)
        o_lora = model.o_lora_rank or (h // 6)
        q_params = h * q_lora + q_lora * (n_q * d_head)
        kv_params = 2.0 * h * h_kv + h * 128
        o_params = (n_q * d_head) * o_lora + o_lora * h
        mhc_params = (model.hc_mult ** 2 + 2 * model.hc_mult) * h
        return float(q_params + kv_params + o_params + mhc_params + 2 * h)

    if model.attention_type in ("mla", "mla_dsa"):
        q_lora = model.q_lora_rank or 1536
        kv_lora = model.kv_lora_rank or 512
        q_params = h * q_lora + q_lora * (n_q * d_head)
        kv_params = h * (kv_lora + 64) + kv_lora * (n_q * d_head * 2)
        o_params = (n_q * d_head) * h
        return float(q_params + kv_params + o_params + 2 * h)

    if model.attention_type == "hybrid_kda_mla":
        f_lin = model.linear_attn_ratio
        kda_dim = n_q * d_head
        kda_params = 4.0 * h * kda_dim + h * n_q + kda_dim * h + 4 * kda_dim
        q_lora = model.q_lora_rank or 1536
        kv_lora = model.kv_lora_rank or 512
        mla_params = (
            h * q_lora
            + q_lora * (n_q * (d_head + 64))
            + h * (kv_lora + 64)
            + kv_lora * (n_q * d_head * 2)
            + 2.0 * (n_q * d_head) * h
        )
        return float(f_lin * kda_params + (1.0 - f_lin) * mla_params + 2 * h)

    return float(2.0 * h * (n_q * d_head) + 2.0 * h * h_kv + 2 * h)


def compute_model_params(model: ModelConfig) -> tuple[float, float, float, float]:
    """Return (total_params, active_params_per_token, dense_layer_params, moe_layer_params).

    For Loop Transformers (e.g., GLM-5.4):
      - `total_params` reflects physical unique weights stored in HBM (78 layers).
      - `active_params_per_token` reflects effective active parameter-computations per token
        across the looped forward pass (106 effective layers).
    """
    h = model.hidden_size
    d_ff_expert = model.ffn_hidden_size
    d_ff_dense = model.dense_ffn_hidden_size or d_ff_expert
    mlp_mats = 3 if model.use_swiglu else 2

    attn_params = compute_attention_params_per_layer(model)
    dense_ffn_params = float(mlp_mats * h * d_ff_dense)
    dense_layer_params = attn_params + dense_ffn_params

    if model.is_moe and model.num_experts > 1:
        router_params = float(h * model.num_experts)
        h_routed = model.routed_expert_hidden_size or h
        latent_proj_params = (2.0 * h * h_routed) if model.routed_expert_hidden_size else 0.0
        single_routed_expert = float(mlp_mats * h_routed * d_ff_expert)
        single_shared_expert = float(mlp_mats * h * d_ff_expert)

        moe_layer_params = (
            attn_params
            + router_params
            + latent_proj_params
            + model.num_experts * single_routed_expert
            + model.moe_shared_experts * single_shared_expert
        )
        active_moe_layer_params = (
            attn_params
            + router_params
            + latent_proj_params
            + model.moe_top_k * single_routed_expert
            + model.moe_shared_experts * single_shared_expert
        )
        num_moe_layers = int(round(model.num_layers * model.moe_layer_freq))
        num_dense_layers = model.num_layers - num_moe_layers
    else:
        moe_layer_params = dense_layer_params
        active_moe_layer_params = dense_layer_params
        num_moe_layers = 0
        num_dense_layers = model.num_layers

    embed_params = float(model.vocab_size * h * (1 if model.tie_word_embeddings else 2) + h)

    total_params = (
        num_dense_layers * dense_layer_params
        + num_moe_layers * moe_layer_params
        + embed_params
    )
    base_active_layers = (
        num_dense_layers * dense_layer_params
        + num_moe_layers * active_moe_layer_params
    )
    avg_active_layer = base_active_layers / float(model.num_layers)
    extra_loop_active = (model.effective_num_layers - model.num_layers) * avg_active_layer
    active_params = base_active_layers + extra_loop_active + embed_params

    return float(total_params), float(active_params), float(dense_layer_params), float(moe_layer_params)


def compute_layer_flops_per_rank(
    model: ModelConfig,
    dist: DistributedConfig,
) -> tuple[float, float]:
    """Compute per-effective-layer (forward_flops, backward_flops) on ONE rank for 1 microbatch."""
    b = model.micro_batch_size
    s = model.seq_len
    h = model.hidden_size
    d_ff = model.ffn_hidden_size
    d_ff_dense = model.dense_ffn_hidden_size or d_ff
    n_q = model.num_attention_heads
    d_head = model.head_dim
    mlp_mats = 3 if model.use_swiglu else 2

    attn_proj_params = compute_attention_params_per_layer(model)

    if model.is_moe and model.num_experts > 1:
        f_moe = model.moe_layer_freq
        h_routed = model.routed_expert_hidden_size or h
        latent_proj = (2.0 * h * h_routed) if model.routed_expert_hidden_size else 0.0
        dense_ffn = mlp_mats * h * d_ff_dense
        moe_ffn_active = (
            latent_proj
            + model.moe_top_k * model.moe_capacity_factor * mlp_mats * h_routed * d_ff
            + model.moe_shared_experts * mlp_mats * h * d_ff
        )
        avg_ffn_active = (1.0 - f_moe) * dense_ffn + f_moe * moe_ffn_active
    else:
        avg_ffn_active = mlp_mats * h * d_ff_dense

    active_layer_params = attn_proj_params + avg_ffn_active
    tokens = b * s
    gemm_fwd_flops = 2.0 * tokens * active_layer_params

    q_dim = n_q * d_head
    if model.attention_type in ("csa_hca_mqa", "mla_dsa"):
        eff_span = min(s, model.sparse_attn_window_tokens * 2)
        attn_fwd_flops = 2.0 * b * s * eff_span * q_dim
    elif model.attention_type == "hybrid_kda_mla":
        f_lin = model.linear_attn_ratio
        kda_flops = 4.0 * b * s * n_q * (d_head ** 2)
        mla_flops = 2.0 * b * (s ** 2) * q_dim
        attn_fwd_flops = f_lin * kda_flops + (1.0 - f_lin) * mla_flops
    else:
        attn_fwd_flops = 2.0 * b * (s ** 2) * q_dim

    total_fwd = gemm_fwd_flops + attn_fwd_flops
    total_bwd = 2.0 * gemm_fwd_flops + 2.5 * attn_fwd_flops

    denom = float(dist.tp_size * dist.effective_cp_size)
    return total_fwd / denom, total_bwd / denom

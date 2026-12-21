"""Per-layer activation byte decomposition and strategy projection engine.

Accurately captures:
  - mHC (hc_mult=4 in DeepSeek-V4) residual stream amplification
  - AttnRes (block_size=12 in Kimi-K3) cross-depth residual retention
  - LatentMoE routed latent activation tensors & MoE top-k FFN scaling
  - All 6 activation memory strategies (no_opt, full_ac, selective_ac, ddr_offload_bf16/fp8, hybrid)
"""

from __future__ import annotations

from ..core.schemas import DistributedConfig, LayerActivationBreakdown, ModelConfig


def compute_layer_activations(
    model: ModelConfig,
    dist: DistributedConfig,
) -> LayerActivationBreakdown:
    """Compute per-effective-layer saved activation bytes on one rank for one microbatch."""
    b = model.micro_batch_size
    s_local = model.seq_len / float(dist.effective_cp_size)
    h = model.hidden_size
    h_kv = model.kv_hidden_size
    d_ff = model.ffn_hidden_size
    d_ff_dense = model.dense_ffn_hidden_size or d_ff
    n_q = model.num_attention_heads
    d_head = model.head_dim
    dt = model.dtype_bytes
    tp = dist.tp_size
    sp_div = tp if (dist.sequence_parallel or tp == 1) else 1

    # 1. Norm & Residual streams (amplified by mHC hc_mult in DeepSeek-V4)
    norm_residual_factor = 2.0 * model.hc_mult + 2.0
    norm_residual_bytes = norm_residual_factor * b * s_local * h * dt / sp_div

    # Cross-depth Attention Residuals (Kimi-K3 AttnRes)
    attn_res_bytes = (
        1.5 * b * s_local * h * dt / sp_div if model.attn_res_block_size > 0 else 0.0
    )

    # 2. Attention saved activations
    if not model.use_flash_attention:
        qkv_o_bytes = (2.0 * n_q * d_head + 2.0 * h_kv) * b * s_local * dt / tp
        attn_matrix_bytes = b * (n_q / tp) * s_local * model.seq_len * (2 * dt + 1)
        attention_bytes = qkv_o_bytes + attn_matrix_bytes
    elif model.attention_type == "csa_hca_mqa":
        q_lora = model.q_lora_rank or (h // 4)
        o_lora = model.o_lora_rank or (h // 6)
        q_o_bytes = (2.0 * n_q * d_head / tp + (q_lora + o_lora) / sp_div) * b * s_local * dt
        kv_bytes = 2.0 * h_kv * b * s_local * dt
        lse_bytes = 1.0 * b * s_local * n_q * 4.0 / tp
        attention_bytes = q_o_bytes + kv_bytes + lse_bytes
    elif model.attention_type in ("mla", "mla_dsa"):
        q_lora = model.q_lora_rank or 1536
        kv_lora = model.kv_lora_rank or 512
        latent_bytes = (q_lora + kv_lora + 64) * b * s_local * dt / sp_div
        qo_bytes = 2.0 * (n_q * d_head) * b * s_local * dt / tp
        lse_bytes = 1.0 * b * s_local * n_q * 4.0 / tp
        attention_bytes = latent_bytes + qo_bytes + lse_bytes
    elif model.attention_type == "hybrid_kda_mla":
        f_lin = model.linear_attn_ratio
        kda_bytes = 4.5 * (n_q * d_head) * b * s_local * dt / tp
        q_lora = model.q_lora_rank or 1536
        kv_lora = model.kv_lora_rank or 512
        mla_bytes = (
            (q_lora + kv_lora + 64) * b * s_local * dt / sp_div
            + 3.0 * (n_q * d_head) * b * s_local * dt / tp
            + b * s_local * n_q * 4.0 / tp
        )
        attention_bytes = f_lin * kda_bytes + (1.0 - f_lin) * mla_bytes
    else:
        q_o_bytes = 2.0 * (n_q * d_head) * b * s_local * dt / tp
        kv_bytes = 2.0 * h_kv * b * s_local * dt / tp
        lse_bytes = 1.0 * b * s_local * n_q * 4.0 / tp
        attention_bytes = q_o_bytes + kv_bytes + lse_bytes

    # 3. MLP & MoE saved activations
    mlp_act_tensors = 3.0 if model.use_swiglu else 2.0
    dense_mlp_bytes = mlp_act_tensors * b * s_local * d_ff_dense * dt / tp

    if model.is_moe and model.num_experts > 1:
        f_moe = model.moe_layer_freq
        single_expert_mlp_bytes = mlp_act_tensors * b * s_local * d_ff * dt / tp
        moe_mult = model.moe_top_k * model.moe_capacity_factor + model.moe_shared_experts
        moe_mlp_bytes = single_expert_mlp_bytes * moe_mult

        h_routed = model.routed_expert_hidden_size or h
        latent_act = (2.0 * b * s_local * h_routed * dt / sp_div) if model.routed_expert_hidden_size else 0.0
        moe_dispatch_bytes = (
            b * s_local * model.moe_top_k * model.moe_capacity_factor * h_routed * dt / tp
            + latent_act
            + b * s_local * model.num_experts * 4.0 / sp_div
        )
        mlp_bytes = (1.0 - f_moe) * dense_mlp_bytes + f_moe * moe_mlp_bytes
        moe_routing_bytes = f_moe * moe_dispatch_bytes
    else:
        mlp_bytes = dense_mlp_bytes
        moe_routing_bytes = 0.0

    total_layer_bytes = (
        norm_residual_bytes + attn_res_bytes + attention_bytes + mlp_bytes + moe_routing_bytes
    )

    # 4. Strategy projection & optional FP8 activation compression
    granularity = dist.resolved_granularity
    offload_enabled = dist.resolved_offload_enabled
    compress_ratio = dist.resolved_offload_dtype_bytes / float(dt)

    if granularity in ("none", "full_layer"):
        saved_after_recomp = total_layer_bytes
        recompute_bwd_ratio = 0.0
    elif granularity == "selective_attn_recompute":
        saved_after_recomp = (
            norm_residual_bytes
            + attn_res_bytes
            + 0.30 * attention_bytes
            + 0.45 * mlp_bytes
            + 0.50 * moe_routing_bytes
        )
        recompute_bwd_ratio = 0.16
    elif granularity == "checkpoint_boundary":
        saved_after_recomp = float(model.hc_mult) * b * s_local * h * dt / sp_div
        recompute_bwd_ratio = 0.50
    else:
        raise ValueError(f"Unsupported granularity: {granularity}")

    if offload_enabled:
        raw_offload = saved_after_recomp * (0.98 if granularity != "checkpoint_boundary" else 1.0)
        hbm_retained = saved_after_recomp - raw_offload
        offloadable_bytes = raw_offload * compress_ratio
        if dist.resolved_offload_dtype_bytes <= 0.6:
            quant_overhead = 0.045  # FP4 / MXFP4 block-scaled quant/dequant overhead
        elif dist.resolved_offload_dtype_bytes < float(dt):
            quant_overhead = 0.025  # FP8 per-tensor/group quant/dequant overhead
        else:
            quant_overhead = 0.0
    else:
        offloadable_bytes = 0.0
        hbm_retained = saved_after_recomp
        quant_overhead = 0.0

    return LayerActivationBreakdown(
        attention_bytes=attention_bytes,
        mlp_bytes=mlp_bytes,
        norm_residual_bytes=norm_residual_bytes,
        moe_routing_bytes=moe_routing_bytes,
        attn_res_bytes=attn_res_bytes,
        total_layer_bytes=total_layer_bytes,
        saved_after_recomp_bytes=saved_after_recomp,
        offloadable_bytes=offloadable_bytes,
        hbm_retained_per_offloaded_layer_bytes=hbm_retained,
        recompute_bwd_flops_ratio=recompute_bwd_ratio,
        quant_overhead_ratio=quant_overhead,
    )

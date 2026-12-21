"""Transformer/MoE/Loop-Transformer parameter, activation memory, FLOPs, and timing physics engine.

Supports:
  - Standard GQA + FlashAttention, MLA, MLA+DSA (GLM-5.3/5.4), CSA/HCA MQA (DeepSeek-V4),
    and Hybrid KDA (linear) + Gated MLA (Kimi-K3).
  - Fine-grained MoE, Shared Experts, and LatentMoE (Kimi-K3 routed latent projection).
  - Manifold-Constrained Hyper-Connections (DeepSeek-V4 mHC, hc_mult=4).
  - Cross-depth Attention Residuals (Kimi-K3 AttnRes, block_size=12).
  - Weight-shared Loop Transformer (GLM-5.4, 78 physical layers -> 106 effective execution layers).
  - Activation strategies: no_opt, full_ac, selective_ac, ddr_offload_bf16, ddr_offload_fp8,
    and hybrid_sac_offload.
"""

from __future__ import annotations

from .models import (
    DistributedConfig,
    HardwareConfig,
    LayerActivationBreakdown,
    ModelConfig,
)

GIB = 1024 ** 3
MB = 1000 ** 2
GB = 1000 ** 3


def _compute_attention_params_per_layer(model: ModelConfig) -> float:
    """Compute attention + norm + mHC projection parameters for a single physical layer."""
    h = model.hidden_size
    h_kv = model.kv_hidden_size
    n_q = model.num_attention_heads
    d_head = model.head_dim

    if model.attention_type == "csa_hca_mqa":
        # DeepSeek-V4: Low-rank Q (h -> q_lora -> n_q*d_head), shared-KV MQA (kv_heads=1, d_head=512),
        # grouped low-rank output projection (n_q*d_head -> o_lora -> h), plus Lightning Indexer & mHC mixing
        q_lora = model.q_lora_rank or (h // 4)
        o_lora = model.o_lora_rank or (h // 6)
        q_params = h * q_lora + q_lora * (n_q * d_head)
        kv_params = 2.0 * h * h_kv + h * 128  # K, V + indexer projection
        o_params = (n_q * d_head) * o_lora + o_lora * h
        mhc_params = (model.hc_mult ** 2 + 2 * model.hc_mult) * h
        return float(q_params + kv_params + o_params + mhc_params + 2 * h)

    if model.attention_type in ("mla", "mla_dsa"):
        # Multi-Head Latent Attention (GLM-5.3 / GLM-5.4 / DeepSeek-V3 style)
        q_lora = model.q_lora_rank or 1536
        kv_lora = model.kv_lora_rank or 512
        q_params = h * q_lora + q_lora * (n_q * d_head)
        kv_params = h * (kv_lora + 64) + kv_lora * (n_q * d_head * 2)
        o_params = (n_q * d_head) * h
        return float(q_params + kv_params + o_params + 2 * h)

    if model.attention_type == "hybrid_kda_mla":
        # Kimi-K3: linear_attn_ratio (69/93) KDA layers + (24/93) Gated MLA layers
        f_lin = model.linear_attn_ratio
        # KDA layer: Q, K, V, Gate, Beta, Output projections + short conv
        kda_dim = n_q * d_head
        kda_params = 4.0 * h * kda_dim + h * n_q + kda_dim * h + 4 * kda_dim
        # Gated MLA layer
        q_lora = model.q_lora_rank or 1536
        kv_lora = model.kv_lora_rank or 512
        mla_params = (
            h * q_lora
            + q_lora * (n_q * (d_head + 64))
            + h * (kv_lora + 64)
            + kv_lora * (n_q * d_head * 2)
            + 2.0 * (n_q * d_head) * h  # output + output gate
        )
        return float(f_lin * kda_params + (1.0 - f_lin) * mla_params + 2 * h)

    # Standard GQA
    return float(2.0 * h * (n_q * d_head) + 2.0 * h * h_kv + 2 * h)


def compute_model_params(model: ModelConfig) -> tuple[float, float, float, float]:
    """Return (total_params, active_params_per_token, dense_layer_params, moe_layer_params).

    Note for Loop Transformers (e.g., GLM-5.4):
      - `total_params` reflects physical unique weights stored in HBM (78 layers).
      - `active_params_per_token` reflects effective active parameter-computations per token
        across the looped forward pass (106 effective layers), matching compute FLOPs!
    """
    h = model.hidden_size
    d_ff_expert = model.ffn_hidden_size
    d_ff_dense = model.dense_ffn_hidden_size or d_ff_expert
    mlp_mats = 3 if model.use_swiglu else 2

    attn_params = _compute_attention_params_per_layer(model)
    dense_ffn_params = float(mlp_mats * h * d_ff_dense)
    dense_layer_params = attn_params + dense_ffn_params

    if model.is_moe and model.num_experts > 1:
        router_params = float(h * model.num_experts)
        # LatentMoE (Kimi-K3): routed experts operate in h_lat (3584) with up/down latent projections;
        # shared experts operate at full hidden_size h (7168).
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
    # Effective active params per token includes loop iterations on the looped layers
    base_active_layers = (
        num_dense_layers * dense_layer_params
        + num_moe_layers * active_moe_layer_params
    )
    avg_active_layer = base_active_layers / float(model.num_layers)
    extra_loop_active = (model.effective_num_layers - model.num_layers) * avg_active_layer
    active_params = base_active_layers + extra_loop_active + embed_params

    return float(total_params), float(active_params), float(dense_layer_params), float(moe_layer_params)


def compute_layer_activations(
    model: ModelConfig,
    dist: DistributedConfig,
) -> LayerActivationBreakdown:
    """Compute per-effective-layer saved activation bytes on one rank for one microbatch.

    Explicitly captures 2026 frontier architecture effects:
      - mHC (`hc_mult=4` in DeepSeek-V4): multiplies residual/norm stream activations by `hc_mult`.
      - AttnRes (`attn_res_block_size=12` in Kimi-K3): retains cross-depth checkpointed residual summaries.
      - LatentMoE (`routed_expert_hidden_size` in Kimi-K3): routed token activations live in latent dim.
      - Hybrid KDA + Gated MLA / CSA+HCA / MLA+DSA: accurate attention saved tensor sizes.
      - All 6 activation strategies (no_opt, full_ac, selective_ac, ddr_offload_bf16/fp8, hybrid).
    """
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

    # 1. Norm & Residual streams (amplified by mHC hc_mult in DeepSeek-V4!)
    # Standard Transformer: 4 * b * s * h (Pre-Attn Norm in/out + Pre-MLP Norm in/out)
    # With mHC (hc_mult=4): residual stream carries hc_mult parallel hidden tensors across block
    # (2 * hc_mult residual states + 2 post-norm inputs) * b * s_local * h * dt / sp_div
    norm_residual_factor = 2.0 * model.hc_mult + 2.0
    norm_residual_bytes = norm_residual_factor * b * s_local * h * dt / sp_div

    # Cross-depth Attention Residuals (Kimi-K3 AttnRes) extra saved depth-block representations
    if model.attn_res_block_size > 0:
        # Block-wise attention over depth retains ~1.5 extra hidden states per layer on average
        attn_res_bytes = 1.5 * b * s_local * h * dt / sp_div
    else:
        attn_res_bytes = 0.0

    # 2. Attention saved activations
    if not model.use_flash_attention:
        qkv_o_bytes = (2.0 * n_q * d_head + 2.0 * h_kv) * b * s_local * dt / tp
        attn_matrix_bytes = b * (n_q / tp) * s_local * model.seq_len * (2 * dt + 1)
        attention_bytes = qkv_o_bytes + attn_matrix_bytes
    elif model.attention_type == "csa_hca_mqa":
        # DeepSeek-V4: Q_lora latent (q_lora), Q (n_q*d_head), shared K, V (1*512), O_lora, O, LSE
        q_lora = model.q_lora_rank or (h // 4)
        o_lora = model.o_lora_rank or (h // 6)
        q_o_bytes = (2.0 * n_q * d_head / tp + (q_lora + o_lora) / sp_div) * b * s_local * dt
        kv_bytes = 2.0 * h_kv * b * s_local * dt  # shared MQA KV (small, replicated)
        lse_bytes = 1.0 * b * s_local * n_q * 4.0 / tp
        attention_bytes = q_o_bytes + kv_bytes + lse_bytes
    elif model.attention_type in ("mla", "mla_dsa"):
        # MLA saves compressed c_q, c_kv + decompressed Q, O (or recomputed K,V) + LSE + sparse indexer states
        q_lora = model.q_lora_rank or 1536
        kv_lora = model.kv_lora_rank or 512
        latent_bytes = (q_lora + kv_lora + 64) * b * s_local * dt / sp_div
        qo_bytes = 2.0 * (n_q * d_head) * b * s_local * dt / tp
        lse_bytes = 1.0 * b * s_local * n_q * 4.0 / tp
        attention_bytes = latent_bytes + qo_bytes + lse_bytes
    elif model.attention_type == "hybrid_kda_mla":
        # Kimi-K3: 69 KDA linear-attention layers + 24 Gated MLA layers
        f_lin = model.linear_attn_ratio
        # KDA chunked delta-rule saves Q, K, V, gate, beta, output (~4.5 * n_q * d_head) + chunk states
        kda_bytes = 4.5 * (n_q * d_head) * b * s_local * dt / tp
        # Gated MLA saves latents + Q, O, output-gate + LSE
        q_lora = model.q_lora_rank or 1536
        kv_lora = model.kv_lora_rank or 512
        mla_bytes = (
            (q_lora + kv_lora + 64) * b * s_local * dt / sp_div
            + 3.0 * (n_q * d_head) * b * s_local * dt / tp
            + b * s_local * n_q * 4.0 / tp
        )
        attention_bytes = f_lin * kda_bytes + (1.0 - f_lin) * mla_bytes
    else:
        # Standard FlashAttention-2/3 GQA
        q_o_bytes = 2.0 * (n_q * d_head) * b * s_local * dt / tp
        kv_bytes = 2.0 * h_kv * b * s_local * dt / tp
        lse_bytes = 1.0 * b * s_local * n_q * 4.0 / tp
        attention_bytes = q_o_bytes + kv_bytes + lse_bytes

    # 3. MLP & MoE saved activations
    mlp_act_tensors = 3.0 if model.use_swiglu else 2.0  # SwiGLU: gate, up, silu(gate)*up
    dense_mlp_bytes = mlp_act_tensors * b * s_local * d_ff_dense * dt / tp

    if model.is_moe and model.num_experts > 1:
        f_moe = model.moe_layer_freq
        # Routed + Shared expert FFN intermediates
        single_expert_mlp_bytes = mlp_act_tensors * b * s_local * d_ff * dt / tp
        moe_mult = model.moe_top_k * model.moe_capacity_factor + model.moe_shared_experts
        moe_mlp_bytes = single_expert_mlp_bytes * moe_mult

        # Dispatched token inputs (in latent dim for LatentMoE) + router logits (FP32)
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

    # 4. Apply activation strategy (recomputation + offloading + optional FP8 compression)
    granularity = dist.resolved_granularity
    offload_enabled = dist.resolved_offload_enabled
    compress_ratio = dist.resolved_offload_dtype_bytes / float(dt)

    if granularity == "none":
        # no_opt: keep everything in HBM, zero recompute, zero offload
        saved_after_recomp = total_layer_bytes
        recompute_bwd_ratio = 0.0
    elif granularity == "full_layer":
        # Full-layer offload (BF16 or FP8): zero recompute FLOPs
        saved_after_recomp = total_layer_bytes
        recompute_bwd_ratio = 0.0
    elif granularity == "selective_attn_recompute":
        # Selective AC: recompute FlashAttention / KDA / SwiGLU nonlinearities;
        # keep/offload layer norms, linear inputs, and 50% of MLP/MoE intermediates
        saved_after_recomp = (
            norm_residual_bytes
            + attn_res_bytes
            + 0.30 * attention_bytes
            + 0.45 * mlp_bytes
            + 0.50 * moe_routing_bytes
        )
        recompute_bwd_ratio = 0.16
    elif granularity == "checkpoint_boundary":
        # Full AC: store only layer input boundary (hc_mult * b * s_local * h)
        saved_after_recomp = float(model.hc_mult) * b * s_local * h * dt / sp_div
        recompute_bwd_ratio = 0.50  # Backward executes 1 extra forward (2F -> 3F = +50% bwd FLOPs)
    else:
        raise ValueError(f"Unsupported granularity: {granularity}")

    if offload_enabled:
        # Keep ~2% tiny metadata/RNG/LSE scalars in HBM; offload 98% to DDR (with optional FP8 compression)
        raw_offload = saved_after_recomp * (0.98 if granularity != "checkpoint_boundary" else 1.0)
        hbm_retained = saved_after_recomp - raw_offload
        offloadable_bytes = raw_offload * compress_ratio
        quant_overhead = 0.025 if dist.resolved_offload_dtype_bytes < float(dt) else 0.0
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


def compute_layer_flops_per_rank(
    model: ModelConfig,
    dist: DistributedConfig,
) -> tuple[float, float]:
    """Compute per-effective-layer (forward_flops, backward_flops) on ONE rank for 1 microbatch.

    Accounts for:
      - Active linear GEMMs (including LatentMoE routed dim, shared experts, MLA/CSA projections)
      - Attention FLOPs: quadratic O(s^2) for dense attention, O(s * w) for sparse DSA/CSA/HCA,
        and O(s * d_head) for Kimi Delta Attention (KDA) linear attention!
    """
    b = model.micro_batch_size
    s = model.seq_len
    h = model.hidden_size
    d_ff = model.ffn_hidden_size
    d_ff_dense = model.dense_ffn_hidden_size or d_ff
    n_q = model.num_attention_heads
    d_head = model.head_dim
    mlp_mats = 3 if model.use_swiglu else 2

    attn_proj_params = _compute_attention_params_per_layer(model)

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

    # Core attention FLOPs (causal factor 0.5 applied to quadratic terms)
    q_dim = n_q * d_head
    if model.attention_type == "csa_hca_mqa":
        # Sparse CSA/HCA attends to compressed + top-k window tokens instead of full s
        eff_span = min(s, model.sparse_attn_window_tokens * 2)
        attn_fwd_flops = 2.0 * b * s * eff_span * q_dim
    elif model.attention_type == "mla_dsa":
        # DSA + IndexShare attends to top-k sparse tokens (e.g. 2048-4096)
        eff_span = min(s, model.sparse_attn_window_tokens * 2)
        attn_fwd_flops = 2.0 * b * s * eff_span * q_dim
    elif model.attention_type == "hybrid_kda_mla":
        # 69/93 KDA linear attention O(s * d_head^2 * n_q) + 24/93 full Gated MLA O(s^2)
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


def estimate_layer_comm_time_ms(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> tuple[float, float]:
    """Estimate non-overlapped intra-layer collective communication time (fwd_ms, bwd_ms)."""
    b = model.micro_batch_size
    effective_cp = dist.effective_cp_size
    s_local = model.seq_len / float(effective_cp)
    h = model.hidden_size
    h_kv = model.kv_hidden_size
    dt = model.dtype_bytes
    tp = dist.tp_size

    def link_bw(group_size: int) -> float:
        if group_size <= hw.gpus_per_node:
            return hw.intra_node_bw_gb_s * 0.80
        return hw.inter_node_bw_gb_s * 0.85

    fwd_comm_ms = 0.0
    bwd_comm_ms = 0.0

    # 1. TP / SP communication (2 collectives per layer)
    if tp > 1:
        tensor_bytes = b * s_local * h * dt
        tp_vol_bytes = 4.0 * ((tp - 1) / float(tp)) * tensor_bytes
        tp_time_ms = (tp_vol_bytes / (link_bw(tp) * GB)) * 1000.0
        fwd_comm_ms += tp_time_ms * 0.35
        bwd_comm_ms += tp_time_ms * 0.35

    # 2. CP / Ulysses SP communication
    if effective_cp > 1:
        if dist.framework == "deepspeed" and dist.ulysses_sp_size > 1:
            q_dim = model.num_attention_heads * model.head_dim
            vol = (2.0 * q_dim + 2.0 * h_kv) * b * s_local * dt * ((effective_cp - 1) / float(effective_cp)) / tp
            cp_time_ms = (vol / (link_bw(effective_cp) * GB)) * 1000.0
            fwd_comm_ms += cp_time_ms * 0.65
            bwd_comm_ms += cp_time_ms * 0.65
        else:
            # Ring Attention KV transfer (MLA/CSA transfers compressed KV, much smaller!)
            kv_comm_dim = model.kv_lora_rank if model.kv_lora_rank > 0 else h_kv
            vol = 2.0 * b * s_local * kv_comm_dim * dt * (effective_cp - 1) / tp
            cp_time_ms = (vol / (link_bw(effective_cp) * GB)) * 1000.0
            fwd_comm_ms += cp_time_ms * 0.15
            bwd_comm_ms += cp_time_ms * 0.20

    # 3. EP (MoE All-to-All dispatch & combine)
    if model.is_moe and dist.ep_size > 1:
        ep = dist.ep_size
        h_routed = model.routed_expert_hidden_size or h
        ep_vol = (
            2.0
            * b
            * s_local
            * model.moe_top_k
            * h_routed
            * dt
            * ((ep - 1) / float(ep))
            * model.moe_layer_freq
        )
        ep_time_ms = (ep_vol / (link_bw(ep) * GB)) * 1000.0
        fwd_comm_ms += ep_time_ms * 0.45  # DualPipe / token-overlap hides ~55%
        bwd_comm_ms += ep_time_ms * 0.45

    return fwd_comm_ms, bwd_comm_ms


def compute_layer_times_ms(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    act: LayerActivationBreakdown,
) -> tuple[float, float, float, float]:
    """Return (fwd_compute_ms, fwd_comm_ms, bwd_compute_ms, bwd_comm_ms) for 1 effective layer."""
    fwd_flops, bwd_flops = compute_layer_flops_per_rank(model, dist)

    # Apply recomputation overhead to backward FLOPs and FP8 quant/dequant overhead to both passes
    fwd_flops_eff = fwd_flops * (1.0 + act.quant_overhead_ratio)
    bwd_flops_eff = bwd_flops * (1.0 + act.recompute_bwd_flops_ratio + act.quant_overhead_ratio)

    achieved_flops_s = hw.gpu_bf16_tflops * 1e12 * hw.gpu_compute_eff
    fwd_compute_ms = (fwd_flops_eff / achieved_flops_s) * 1000.0
    bwd_compute_ms = (bwd_flops_eff / achieved_flops_s) * 1000.0

    fwd_comm_ms, bwd_comm_ms = estimate_layer_comm_time_ms(model, hw, dist)
    return fwd_compute_ms, fwd_comm_ms, bwd_compute_ms, bwd_comm_ms

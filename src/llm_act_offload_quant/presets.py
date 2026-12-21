"""Prebuilt 2026 frontier LLM presets, GPU/DDR hardware platforms, and TCO baselines.

Includes exact architectural profiles for the target frontier models:
  - Kimi-K3 (2.8T total / 104B active, 93L: 69 KDA + 24 Gated MLA, 896E top-16 LatentMoE, AttnRes)
  - DeepSeek-V4 Pro (1.6T total / 49B active, 61L, CSA+HCA MQA, 384E top-6, mHC=4)
  - DeepSeek-V4 (Mid/V4.1, ~552B total / ~18B active, 48L, CSA+HCA MQA, 384E top-6, mHC=4)
  - DeepSeek-V4 Flash (284B total / 13B active, 43L, CSA+HCA MQA, 256E top-6, mHC=4)
  - GLM-5.3 (753B total / 40B active, 78L: 3 Dense + 75 MoE, MLA+DSA+IndexShare, 256E top-8)
  - GLM-5.4 (~753B physical / ~54B effective active, 78 physical -> 106 effective Loop Transformer)
  - Llama-3-70B (Dense baseline for reference comparison)
"""

from __future__ import annotations

import copy

from .models import (
    CostConfig,
    DistributedConfig,
    FrameworkType,
    HardwareConfig,
    ModelConfig,
)


def get_model_presets() -> dict[str, ModelConfig]:
    """Return dictionary of calibrated frontier and baseline LLM presets."""
    return {
        "kimi_k3": ModelConfig(
            name="Kimi-K3 (2.8T/104B LatentMoE+KDA)",
            num_layers=93,
            hidden_size=7168,
            ffn_hidden_size=3072,          # moe_intermediate_size=3072
            dense_ffn_hidden_size=33792,   # first_k_dense_replace=1
            num_attention_heads=96,
            num_kv_heads=96,
            head_dim_override=128,
            vocab_size=163840,
            seq_len=32768,
            micro_batch_size=1,
            global_batch_size=1024,
            attention_type="hybrid_kda_mla",
            q_lora_rank=1536,
            kv_lora_rank=512,
            linear_attn_ratio=69.0 / 93.0,  # 69 KDA linear + 24 Gated MLA
            is_moe=True,
            num_experts=896,
            moe_top_k=16,
            moe_layer_freq=92.0 / 93.0,
            moe_shared_experts=2,
            routed_expert_hidden_size=3584,  # Stable LatentMoE latent dim
            hc_mult=1,
            attn_res_block_size=12,          # Cross-depth Attention Residuals
            notes="Moonshot AI 2.8T/104B: 69 KDA + 24 Gated MLA, 896E top-16 LatentMoE, AttnRes(12).",
        ),
        "deepseek_v4_pro": ModelConfig(
            name="DeepSeek-V4-Pro (1.6T/49B mHC-MoE)",
            num_layers=61,
            hidden_size=7168,
            ffn_hidden_size=3072,
            dense_ffn_hidden_size=18432,
            num_attention_heads=128,
            num_kv_heads=1,                 # Shared-KV MQA
            head_dim_override=512,
            vocab_size=129280,
            seq_len=32768,
            micro_batch_size=1,
            global_batch_size=1024,
            attention_type="csa_hca_mqa",
            q_lora_rank=1536,
            o_lora_rank=1024,
            sparse_attn_window_tokens=2048,
            is_moe=True,
            num_experts=384,
            moe_top_k=6,
            moe_layer_freq=58.0 / 61.0,
            moe_shared_experts=1,
            hc_mult=4,                      # Manifold-Constrained Hyper-Connections (4 residual streams)
            notes="DeepSeek-V4 Pro 1.6T/49B: CSA+HCA shared-KV MQA, 384E top-6, mHC=4.",
        ),
        "deepseek_v4": ModelConfig(
            name="DeepSeek-V4 (552B/18B mHC-MoE)",
            num_layers=48,
            hidden_size=5120,
            ffn_hidden_size=1792,
            dense_ffn_hidden_size=12288,
            num_attention_heads=96,
            num_kv_heads=1,
            head_dim_override=512,
            vocab_size=129280,
            seq_len=32768,
            micro_batch_size=1,
            global_batch_size=1024,
            attention_type="csa_hca_mqa",
            q_lora_rank=1280,
            o_lora_rank=768,
            sparse_attn_window_tokens=2048,
            is_moe=True,
            num_experts=384,
            moe_top_k=6,
            moe_layer_freq=46.0 / 48.0,
            moe_shared_experts=1,
            hc_mult=4,
            notes="DeepSeek-V4 / V4.1 mid-tier ~552B MoE: CSA+HCA MQA, 384E top-6, mHC=4.",
        ),
        "deepseek_v4_flash": ModelConfig(
            name="DeepSeek-V4-Flash (284B/13B mHC-MoE)",
            num_layers=43,
            hidden_size=4096,
            ffn_hidden_size=2048,
            dense_ffn_hidden_size=10240,
            num_attention_heads=64,
            num_kv_heads=1,
            head_dim_override=512,
            vocab_size=129280,
            seq_len=32768,
            micro_batch_size=1,
            global_batch_size=1024,
            attention_type="csa_hca_mqa",
            q_lora_rank=1024,
            o_lora_rank=512,
            sparse_attn_window_tokens=2048,
            is_moe=True,
            num_experts=256,
            moe_top_k=6,
            moe_layer_freq=41.0 / 43.0,
            moe_shared_experts=1,
            hc_mult=4,
            notes="DeepSeek-V4 Flash 284B/13B: 43L, h=4096, 256E top-6, CSA+HCA MQA, mHC=4.",
        ),
        "glm_53": ModelConfig(
            name="GLM-5.3 (753B/40B MoE+DSA)",
            num_layers=78,
            hidden_size=6144,
            ffn_hidden_size=2048,
            dense_ffn_hidden_size=12288,
            num_attention_heads=64,
            num_kv_heads=64,
            head_dim_override=128,
            vocab_size=154880,
            seq_len=32768,
            micro_batch_size=1,
            global_batch_size=1024,
            attention_type="mla_dsa",
            q_lora_rank=1536,
            kv_lora_rank=512,
            sparse_attn_window_tokens=2048,
            is_moe=True,
            num_experts=256,
            moe_top_k=8,
            moe_layer_freq=75.0 / 78.0,     # First 3 dense + 75 MoE
            moe_shared_experts=1,
            hc_mult=1,
            notes="Z.ai GLM-5.3 753B/40B: 78L (3 Dense+75 MoE), MLA+DSA+IndexShare, 256E top-8.",
        ),
        "glm_54": ModelConfig(
            name="GLM-5.4 (753B Loop-106L MoE+DSA)",
            num_layers=78,
            hidden_size=6144,
            ffn_hidden_size=2048,
            dense_ffn_hidden_size=12288,
            num_attention_heads=64,
            num_kv_heads=64,
            head_dim_override=128,
            vocab_size=154880,
            seq_len=32768,
            micro_batch_size=1,
            global_batch_size=1024,
            attention_type="mla_dsa",
            q_lora_rank=1536,
            kv_lora_rank=512,
            sparse_attn_window_tokens=2048,
            is_moe=True,
            num_experts=256,
            moe_top_k=8,
            moe_layer_freq=75.0 / 78.0,
            moe_shared_experts=1,
            hc_mult=1,
            loop_layers=28,                 # Middle 28 layers (27-54) looped twice -> 106 effective layers
            loop_iterations=2,
            notes="Z.ai GLM-5.4 Loop Transformer: 78 physical layers (~753B), 28-layer block x2 -> 106 effective layers.",
        ),
        "llama3_70b": ModelConfig(
            name="Llama-3-70B (Dense Baseline)",
            num_layers=80,
            hidden_size=8192,
            ffn_hidden_size=28672,
            num_attention_heads=64,
            num_kv_heads=8,
            vocab_size=128256,
            seq_len=16384,
            micro_batch_size=1,
            global_batch_size=512,
            attention_type="gqa",
            is_moe=False,
            notes="Dense GQA baseline for comparing dense vs MoE activation-offload dynamics.",
        ),
    }


def get_hardware_presets() -> dict[str, HardwareConfig]:
    """Return dictionary of representative GPU + Host DDR / C2C / CXL cluster presets."""
    return {
        "h200_pcie5_ddr5_6400": HardwareConfig(
            name="8xH200-141G + PCIe5 + 12ch DDR5-6400",
            gpu_name="NVIDIA H200 SXM 141GB",
            gpu_hbm_gb=141.0,
            gpu_bf16_tflops=989.0,
            gpu_compute_eff=0.48,
            gpu_hbm_bw_tb_s=4.8,
            gpus_per_node=8,
            num_nodes=32,                   # 256 GPUs default cluster
            interconnect_type="PCIe Gen5 x16",
            pcie_bw_gb_s_unidir=54.0,
            pcie_duplex_eff=0.85,
            intra_node_bw_gb_s=450.0,
            inter_node_bw_gb_s=50.0,
            numa_sockets_per_node=2,
            ddr_type="DDR5-6400 RDIMM (12ch/sock)",
            ddr_channels_per_socket=12,
            ddr_mt_s=6400.0,
            ddr_capacity_per_node_gb=2048.0,
            ddr_read_eff=0.79,
            ddr_write_eff=0.66,
            ddr_mixed_rw_eff=0.60,
            ddr_base_latency_ns=88.0,
            ddr_dimms_per_node=24,
            ddr_price_per_gb_usd=9.5,
            interconnect_upgrade_per_node_usd=0.0,
            dimm_active_extra_power_w=11.0,
        ),
        "b200_pcie6_mrdimm8800": HardwareConfig(
            name="8xB200-192G + PCIe6 + 12ch MRDIMM-8800",
            gpu_name="NVIDIA B200 SXM 192GB",
            gpu_hbm_gb=192.0,
            gpu_bf16_tflops=2250.0,
            gpu_compute_eff=0.46,
            gpu_hbm_bw_tb_s=8.0,
            gpus_per_node=8,
            num_nodes=32,
            interconnect_type="PCIe Gen6 x16",
            pcie_bw_gb_s_unidir=105.0,
            pcie_duplex_eff=0.86,
            intra_node_bw_gb_s=900.0,
            inter_node_bw_gb_s=100.0,
            numa_sockets_per_node=2,
            ddr_type="MRDIMM-8800 (12ch/sock)",
            ddr_channels_per_socket=12,
            ddr_mt_s=8800.0,
            ddr_capacity_per_node_gb=3072.0,
            ddr_read_eff=0.80,
            ddr_write_eff=0.68,
            ddr_mixed_rw_eff=0.62,
            ddr_base_latency_ns=92.0,
            ddr_dimms_per_node=24,
            ddr_price_per_gb_usd=13.5,
            interconnect_upgrade_per_node_usd=4500.0,
            dimm_active_extra_power_w=14.0,
        ),
        "gb200_nvl_c2c_lpddr5x": HardwareConfig(
            name="8xGB200-192G + NVLink-C2C + LPDDR5X",
            gpu_name="NVIDIA GB200 Grace-Blackwell 192GB",
            gpu_hbm_gb=192.0,
            gpu_bf16_tflops=2500.0,
            gpu_compute_eff=0.47,
            gpu_hbm_bw_tb_s=8.0,
            gpus_per_node=8,
            num_nodes=32,
            interconnect_type="NVLink-C2C (900 GB/s bidir)",
            pcie_bw_gb_s_unidir=420.0,
            pcie_duplex_eff=0.92,
            intra_node_bw_gb_s=900.0,
            inter_node_bw_gb_s=100.0,
            numa_sockets_per_node=4,
            ddr_type="Grace LPDDR5X-8533 Unified",
            ddr_channels_per_socket=8,
            ddr_mt_s=8533.0,
            ddr_capacity_per_node_gb=3840.0,
            ddr_read_eff=0.85,
            ddr_write_eff=0.78,
            ddr_mixed_rw_eff=0.72,
            ddr_base_latency_ns=110.0,
            ddr_dimms_per_node=32,
            ddr_price_per_gb_usd=16.0,
            interconnect_upgrade_per_node_usd=8000.0,
            dimm_active_extra_power_w=6.5,
        ),
        "h100_pcie5_ddr5_5600": HardwareConfig(
            name="8xH100-80G + PCIe5 + 12ch DDR5-5600",
            gpu_name="NVIDIA H100 SXM 80GB",
            gpu_hbm_gb=80.0,
            gpu_bf16_tflops=989.0,
            gpu_compute_eff=0.48,
            gpu_hbm_bw_tb_s=3.35,
            gpus_per_node=8,
            num_nodes=32,
            interconnect_type="PCIe Gen5 x16",
            pcie_bw_gb_s_unidir=52.0,
            pcie_duplex_eff=0.85,
            intra_node_bw_gb_s=450.0,
            inter_node_bw_gb_s=50.0,
            numa_sockets_per_node=2,
            ddr_type="DDR5-5600 RDIMM (12ch/sock)",
            ddr_channels_per_socket=12,
            ddr_mt_s=5600.0,
            ddr_capacity_per_node_gb=2048.0,
            ddr_read_eff=0.78,
            ddr_write_eff=0.65,
            ddr_mixed_rw_eff=0.60,
            ddr_base_latency_ns=92.0,
            ddr_dimms_per_node=24,
            ddr_price_per_gb_usd=8.5,
            interconnect_upgrade_per_node_usd=0.0,
            dimm_active_extra_power_w=10.5,
        ),
        "cxl3_ddr5_pool_node": HardwareConfig(
            name="8xH200-141G + PCIe5 + CXL 3.0 DDR5 Pool",
            gpu_name="NVIDIA H200 SXM 141GB",
            gpu_hbm_gb=141.0,
            gpu_bf16_tflops=989.0,
            gpu_compute_eff=0.48,
            gpu_hbm_bw_tb_s=4.8,
            gpus_per_node=8,
            num_nodes=32,
            interconnect_type="PCIe Gen5 x16 + CXL 3.0 Expander",
            pcie_bw_gb_s_unidir=52.0,
            pcie_duplex_eff=0.80,
            intra_node_bw_gb_s=450.0,
            inter_node_bw_gb_s=50.0,
            numa_sockets_per_node=2,
            ddr_type="CXL 3.0 Type-3 DDR5-5600 Pool",
            ddr_channels_per_socket=16,
            ddr_mt_s=5600.0,
            ddr_capacity_per_node_gb=8192.0,
            ddr_read_eff=0.68,
            ddr_write_eff=0.52,
            ddr_mixed_rw_eff=0.48,
            ddr_base_latency_ns=280.0,
            ddr_p99_jitter_us=60.0,
            ddr_is_cxl=True,
            ddr_dimms_per_node=32,
            ddr_price_per_gb_usd=7.5,
            interconnect_upgrade_per_node_usd=6000.0,
            dimm_active_extra_power_w=12.5,
        ),
    }


def get_default_cost_config(hw_key: str = "h200_pcie5_ddr5_6400") -> CostConfig:
    """Return realistic TCO cost parameters matched to the hardware platform."""
    gpu_hr_map = {
        "h100_pcie5_ddr5_5600": 2.60,
        "h200_pcie5_ddr5_6400": 3.40,
        "cxl3_ddr5_pool_node": 3.40,
        "b200_pcie6_mrdimm8800": 4.80,
        "gb200_nvl_c2c_lpddr5x": 5.40,
    }
    return CostConfig(
        gpu_hour_usd=gpu_hr_map.get(hw_key, 3.40),
        baseline_node_ddr_gb=1024.0,
        training_tokens_t=15.0,
    )


def build_recommended_distributed_config(
    model_key: str,
    framework: FrameworkType,
    total_gpus: int,
) -> DistributedConfig:
    """Construct a realistic, HBM-viable distributed topology for a target frontier model & framework."""
    # Tailor TP/PP/CP/EP to model scale so weights+optimizer fit HBM and activation tradeoffs shine cleanly
    if model_key == "kimi_k3":
        if framework == "megatron":
            return DistributedConfig(
                framework="megatron", tp_size=4, pp_size=8, cp_size=2, ep_size=32,
                sequence_parallel=True, pp_schedule="1f1b", distributed_optimizer=True,
            )
        if framework == "fsdp":
            return DistributedConfig(
                framework="fsdp", tp_size=4, pp_size=1, cp_size=2, ep_size=32,
                sequence_parallel=True, fsdp_sharding_strategy="FULL_SHARD",
            )
        return DistributedConfig(
            framework="deepspeed", tp_size=4, pp_size=1, cp_size=1, ulysses_sp_size=2,
            ep_size=32, zero_stage=3,
        )

    if model_key == "deepseek_v4_pro":
        if framework == "megatron":
            return DistributedConfig(
                framework="megatron", tp_size=4, pp_size=4, cp_size=2, ep_size=32,
                sequence_parallel=True, pp_schedule="1f1b", distributed_optimizer=True,
            )
        if framework == "fsdp":
            return DistributedConfig(
                framework="fsdp", tp_size=4, pp_size=1, cp_size=2, ep_size=32,
                sequence_parallel=True, fsdp_sharding_strategy="FULL_SHARD",
            )
        return DistributedConfig(
            framework="deepspeed", tp_size=4, pp_size=1, cp_size=1, ulysses_sp_size=2,
            ep_size=32, zero_stage=3,
        )

    if model_key in ("glm_53", "glm_54"):
        if framework == "megatron":
            return DistributedConfig(
                framework="megatron", tp_size=4, pp_size=4, cp_size=2, ep_size=16,
                sequence_parallel=True, pp_schedule="1f1b", distributed_optimizer=True,
            )
        if framework == "fsdp":
            return DistributedConfig(
                framework="fsdp", tp_size=2, pp_size=1, cp_size=2, ep_size=16,
                sequence_parallel=True, fsdp_sharding_strategy="FULL_SHARD",
            )
        return DistributedConfig(
            framework="deepspeed", tp_size=2, pp_size=1, cp_size=1, ulysses_sp_size=2,
            ep_size=16, zero_stage=3,
        )

    if model_key in ("deepseek_v4", "deepseek_v4_flash"):
        tp_m = 2 if model_key == "deepseek_v4_flash" else 4
        pp_m = 2 if model_key == "deepseek_v4_flash" else 4
        ep_m = 8 if model_key == "deepseek_v4_flash" else 16
        if framework == "megatron":
            return DistributedConfig(
                framework="megatron", tp_size=tp_m, pp_size=pp_m, cp_size=2, ep_size=ep_m,
                sequence_parallel=True, pp_schedule="1f1b", distributed_optimizer=True,
            )
        if framework == "fsdp":
            return DistributedConfig(
                framework="fsdp", tp_size=2, pp_size=1, cp_size=2, ep_size=ep_m,
                sequence_parallel=True, fsdp_sharding_strategy="FULL_SHARD",
            )
        return DistributedConfig(
            framework="deepspeed", tp_size=2, pp_size=1, cp_size=1, ulysses_sp_size=2,
            ep_size=ep_m, zero_stage=3,
        )

    # Default / Dense Llama-3-70B
    if framework == "megatron":
        return DistributedConfig(
            framework="megatron", tp_size=4, pp_size=4, cp_size=1, ep_size=1,
            sequence_parallel=True, pp_schedule="1f1b", distributed_optimizer=True,
        )
    if framework == "fsdp":
        return DistributedConfig(
            framework="fsdp", tp_size=1, pp_size=1, cp_size=1, ep_size=1,
            fsdp_sharding_strategy="FULL_SHARD",
        )
    return DistributedConfig(
        framework="deepspeed", tp_size=1, pp_size=1, cp_size=1, ep_size=1, zero_stage=3,
    )


def clone_preset_model(key: str, **overrides: object) -> ModelConfig:
    """Return a deep-copied ModelConfig preset with optional field overrides."""
    presets = get_model_presets()
    if key not in presets:
        raise KeyError(f"Unknown model preset '{key}'. Available: {list(presets)}")
    m = copy.deepcopy(presets[key])
    for k, v in overrides.items():
        if v is not None:
            setattr(m, k, v)
    return m


def clone_preset_hw(key: str, **overrides: object) -> HardwareConfig:
    """Return a deep-copied HardwareConfig preset with optional field overrides."""
    presets = get_hardware_presets()
    if key not in presets:
        raise KeyError(f"Unknown hardware preset '{key}'. Available: {list(presets)}")
    h = copy.deepcopy(presets[key])
    for k, v in overrides.items():
        if v is not None:
            setattr(h, k, v)
    return h

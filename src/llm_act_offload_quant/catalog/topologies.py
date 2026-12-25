"""Recommended distributed training topologies and TCO pricing baselines."""

from __future__ import annotations

from ..core.schemas import CostConfig, DistributedConfig, FrameworkType


def get_default_cost_config(hw_key: str = "h200_pcie5_ddr5_6400") -> CostConfig:
    """Return realistic TCO cost parameters matched to the hardware platform."""
    gpu_hr_map = {
        "h100_pcie5_ddr5_5600": 2.60,
        "h200_pcie5_ddr5_6400": 3.40,
        "cxl3_ddr5_pool_node": 3.40,
        "custom_4000t_pcie6_mrdimm": 4.40,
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
    """Construct a realistic, HBM-viable distributed topology for a target model & framework."""
    _ = total_gpus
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

    if model_key == "deepseek_v4_debug":
        tp_d = 2 if total_gpus >= 4 else 1
        ep_d = 2 if total_gpus >= 4 else 1
        if framework == "megatron":
            return DistributedConfig(
                framework="megatron", tp_size=tp_d, pp_size=1, cp_size=1, ep_size=ep_d,
                sequence_parallel=True, pp_schedule="1f1b", distributed_optimizer=True,
            )
        if framework == "fsdp":
            return DistributedConfig(
                framework="fsdp", tp_size=tp_d, pp_size=1, cp_size=1, ep_size=ep_d,
                sequence_parallel=True, fsdp_sharding_strategy="FULL_SHARD",
                torchtitan_activation_store_mode=True,
            )
        return DistributedConfig(
            framework="deepspeed", tp_size=tp_d, pp_size=1, cp_size=1, ep_size=ep_d, zero_stage=3,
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
                framework="fsdp", tp_size=2, pp_size=1, cp_size=1, ep_size=ep_m,
                sequence_parallel=True, fsdp_sharding_strategy="FULL_SHARD",
            )
        return DistributedConfig(
            framework="deepspeed", tp_size=2, pp_size=1, cp_size=1, ulysses_sp_size=2,
            ep_size=ep_m, zero_stage=3,
        )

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

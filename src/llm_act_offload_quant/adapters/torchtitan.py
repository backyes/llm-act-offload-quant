"""PyTorch TorchTitan (legacy TOML + 2026 Configurable/ActivationRemat) bidirectional adapter.

Supports both:
  1. Legacy TorchTitan `.toml` manifests (`[parallelism]`, `[activation_checkpoint]`, `[float8]`).
  2. Modern 2026 TorchTitan `ParallelismConfig` + `ActivationRematConfig` +
     `Float8Blockwise128Quantizer` + `DeepSeekV4Model` (`torchtitan/models/deepseek_v4/`).
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from ..core.schemas import (
    ActivationStrategy,
    DistributedConfig,
    FSDPShardingType,
    ModelConfig,
    RematPolicyType,
)


def distributed_config_from_torchtitan_dict(
    titan_cfg: dict[str, Any],
    *,
    total_gpus: int | None = None,
) -> DistributedConfig:
    """Convert a PyTorch TorchTitan training config dict (legacy or 2026 schema) to `DistributedConfig`."""
    par = titan_cfg.get("parallelism", {})
    ac = titan_cfg.get("activation_checkpoint", {})
    remat = titan_cfg.get("activation_remat", {})
    fp8 = titan_cfg.get("float8", {})
    storage_sharding = par.get("storage_sharding", {}) if isinstance(par.get("storage_sharding"), dict) else {}

    tp = int(par.get("tensor_parallel_degree", 1))
    pp = int(par.get("pipeline_parallel_degree", 1))
    cp = int(par.get("context_parallel_degree", 1))
    ep = int(par.get("expert_parallel_degree", 1))
    dp_shard = int(par.get("data_parallel_shard_degree", -1))
    dp_rep = int(par.get("data_parallel_replicate_degree", 1))
    pp_sched_raw = str(par.get("pipeline_parallel_schedule", "1F1B")).lower()

    sched_map = {
        "1f1b": "1f1b",
        "interleaved1f1b": "interleaved_1f1b",
        "interleaved_1f1b": "interleaved_1f1b",
        "gpipe": "gpipe",
        "zbv": "zerobubble_h2",
        "zerobubble": "zerobubble_h2",
    }
    pp_schedule = sched_map.get(pp_sched_raw.replace("-", "_"), "1f1b")
    virtual_stages = int(
        par.get("pipeline_parallel_layers_per_stage_chunks", 2 if pp_schedule == "interleaved_1f1b" else 1)
    )

    if dp_rep > 1 and dp_shard > 1:
        fsdp_strategy: FSDPShardingType = "HYBRID_SHARD"
        hybrid_grp = dp_shard
    else:
        fsdp_strategy = "FULL_SHARD"
        hybrid_grp = dp_shard if dp_shard > 1 else 8

    fsdp_cpu_offload = bool(
        par.get("enable_cpu_offload", False)
        or storage_sharding.get("enable_cpu_offloading", False)
    )

    # Modern 2026 TorchTitan `activation_remat` + `ActivationStore` section takes precedence if present
    if remat:
        policy_raw = str(remat.get("policy", "default_w13_recomp")).lower()
        policy_map: dict[str, RematPolicyType] = {
            "default": "default_w13_recomp",
            "default_w13_recomp": "default_w13_recomp",
            "full": "full",
            "none": "none",
        }
        remat_policy: RematPolicyType = policy_map.get(policy_raw, "default_w13_recomp")
        offload_regions = remat.get("offload_regions", [])
        offload_block_input = bool(remat.get("offload_block_input", False))
        offload_on = offload_block_input or bool(offload_regions)
        quant_raw = str(remat.get("quantization", "none")).lower()
        uses_fp8_quant = "float8" in quant_raw or "fp8" in quant_raw

        if offload_on:
            if remat_policy == "default_w13_recomp" and not uses_fp8_quant:
                act_strat: ActivationStrategy = "hybrid_sac_offload"
            elif uses_fp8_quant:
                act_strat = "ddr_offload_fp8"
            else:
                act_strat = "ddr_offload_bf16"
        else:
            if remat_policy == "full":
                act_strat = "full_ac"
            elif remat_policy == "default_w13_recomp":
                act_strat = "selective_ac"
            else:
                act_strat = "no_opt"

        dp_explicit = (dp_shard * dp_rep) if (dp_shard > 0 and total_gpus is None) else None
        return DistributedConfig(
            framework="fsdp",
            tp_size=tp,
            pp_size=pp,
            cp_size=cp,
            ep_size=ep,
            dp_size=dp_explicit,
            sequence_parallel=bool(par.get("enable_sequence_parallel", True)),
            activation_strategy=act_strat,
            offload_ratio=float(remat.get("offload_ratio", 1.0)),
            fsdp_sharding_strategy=fsdp_strategy,
            fsdp_hybrid_group_size=hybrid_grp,
            fsdp_cpu_offload=fsdp_cpu_offload,
            remat_policy=remat_policy,
            offload_min_bytes=int(remat.get("offload_min_bytes", 1 << 20)),
            keep_last_block_on_gpu=bool(remat.get("keep_last_block_on_gpu", True)),
            quantize_block_input=bool(remat.get("quantize_block_input", False)),
            fp8_blockwise_scale_overhead=uses_fp8_quant,
            pinned_pool_pow2_rounding=bool(remat.get("pinned_pool_pow2_rounding", True)),
            torchtitan_activation_store_mode=True,
            pp_schedule=pp_schedule,  # type: ignore[arg-type]
            virtual_pipeline_stages=virtual_stages,
        )

    # Legacy TorchTitan `[activation_checkpoint]` + `[float8]` mapping
    ac_mode = str(ac.get("mode", "none")).lower()
    offload_on = bool(ac.get("enable_offloading", False))
    fp8_offload = bool(fp8.get("enable_fp8_activation_offload", False))

    if offload_on:
        if ac_mode == "selective":
            act_strat = "hybrid_sac_offload"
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

    dp_explicit = (dp_shard * dp_rep) if (dp_shard > 0 and total_gpus is None) else None

    return DistributedConfig(
        framework="fsdp",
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
        fsdp_cpu_offload=fsdp_cpu_offload,
        pp_schedule=pp_schedule,  # type: ignore[arg-type]
        virtual_pipeline_stages=virtual_stages,
    )


def distributed_config_from_torchtitan_toml(
    toml_path: str | Path,
    *,
    total_gpus: int | None = None,
) -> DistributedConfig:
    """Load a TorchTitan `.toml` manifest file directly into a `DistributedConfig`."""
    data = tomllib.loads(Path(toml_path).read_text(encoding="utf-8"))
    return distributed_config_from_torchtitan_dict(data, total_gpus=total_gpus)


def validate_torchtitan_dsv4_constraints(
    model: ModelConfig,
    dist: DistributedConfig,
    total_gpus: int,
    *,
    strict_upstream: bool = False,
) -> list[str]:
    """Validate parallelism & model constraints against `pytorch/torchtitan/models/deepseek_v4`.

    Checks:
      1. `dp_shard * cp * tp == edp_shard * ep` (`torchtitan/config/parallelism.py:162`).
      2. `n_heads % tp == 0` and `o_lora_n_groups % tp == 0` (`deepseek_v4/model.py:213-224`).
      3. `ep >= tp` for MoE models when `ep > 1` (`torchtitan/config/parallelism.py:160`).
      4. Upstream DeepSeek-V4 runtime caveats (`cp > 1` unsupported; `pp > 1` requires stage slicing on fake PG).

    Returns a list of diagnostic warnings; raises `ValueError` on hard structural violations
    (or on upstream caveats when `strict_upstream=True`).
    """
    warnings: list[str] = []
    # Validate dense/sparse mesh borrowing constraint
    dist.resolve_edp_shard(total_gpus)

    if dist.tp_size > 1:
        if model.num_attention_heads % dist.tp_size != 0:
            raise ValueError(
                f"DeepSeek-V4 constraint: num_attention_heads ({model.num_attention_heads}) "
                f"must be divisible by tp_size ({dist.tp_size})."
            )
        if model.o_lora_n_groups > 1 and model.o_lora_n_groups % dist.tp_size != 0:
            raise ValueError(
                f"DeepSeek-V4 constraint: o_lora_n_groups ({model.o_lora_n_groups}) "
                f"must be divisible by tp_size ({dist.tp_size})."
            )

    if model.is_moe and dist.ep_size > 1 and dist.ep_size < dist.tp_size:
        msg = (
            f"TorchTitan parallelism.py recommends ep_size ({dist.ep_size}) >= tp_size ({dist.tp_size}) "
            f"for MoE models."
        )
        if strict_upstream:
            raise ValueError(msg)
        warnings.append(msg)

    if dist.effective_cp_size > 1 and model.attention_type == "csa_hca_mqa":
        msg = (
            f"Upstream TorchTitan DeepSeekV4Model does not yet support cp_size={dist.effective_cp_size} > 1 "
            "(raises NotImplementedError in deepseek_v4/model.py:225; tracked in RFC #5720)."
        )
        if strict_upstream:
            raise ValueError(msg)
        warnings.append(msg)

    if dist.pp_size > 1 and model.attention_type == "csa_hca_mqa":
        warnings.append(
            f"Upstream DeepSeekV4Model.pipeline() rejects backend='fake' (model.py:130 due to [T, hc_mult, D] "
            f"stage shape); single-machine driver slices stage layers and injects [T, {model.hc_mult}, D] P2P comms."
        )

    if dist.fsdp_cpu_offload and model.n_hash_layers > 0:
        warnings.append(
            "Upstream issue #6845: with FSDP CPU offloading enabled, broadcast tid2eid hash routing table "
            "across dp_shard ranks after init_weights."
        )

    return warnings


def distributed_config_to_torchtitan_toml(dist: DistributedConfig, model: ModelConfig) -> str:
    """Render a TorchTitan-compatible TOML snippet from `DistributedConfig` + `ModelConfig`."""
    ac_mode_map = {
        "no_opt": ("none", "false"),
        "full_ac": ("full", "false"),
        "selective_ac": ("selective", "false"),
        "ddr_offload_bf16": ("none", "true"),
        "ddr_offload_fp8": ("none", "true"),
        "ddr_offload_fp4": ("none", "true"),
        "hybrid_sac_offload": ("selective", "true"),
    }
    ac_mode, offload_flag = ac_mode_map[dist.activation_strategy]
    dp_shard = dist.fsdp_hybrid_group_size if dist.fsdp_sharding_strategy == "HYBRID_SHARD" else -1
    fp8_flag = "true" if dist.activation_strategy == "ddr_offload_fp8" else "false"
    lines = [
        "[model]",
        f'name = "{model.name}"',
        "",
        "[training]",
        f"seq_len = {model.seq_len}",
        f"batch_size = {model.micro_batch_size}",
        "",
        "[parallelism]",
        f"data_parallel_shard_degree = {dp_shard}",
        f"tensor_parallel_degree = {dist.tp_size}",
        f"pipeline_parallel_degree = {dist.pp_size}",
        f"context_parallel_degree = {dist.cp_size}",
        f"expert_parallel_degree = {dist.ep_size}",
        f'pipeline_parallel_schedule = "{dist.pp_schedule}"',
        f"enable_sequence_parallel = {str(dist.sequence_parallel).lower()}",
        f"enable_cpu_offload = {str(dist.fsdp_cpu_offload).lower()}",
        "",
        "[activation_checkpoint]",
        f'mode = "{ac_mode}"',
        f"enable_offloading = {offload_flag}",
        f"offload_ratio = {dist.offload_ratio}",
        "",
        "[float8]",
        f"enable_fp8_activation_offload = {fp8_flag}",
    ]
    if dist.torchtitan_activation_store_mode or dist.remat_policy != "legacy":
        quant_name = (
            "float8_blockwise_128"
            if dist.resolved_activation_dtype_name == "fp8"
            else "none"
        )
        regions = '["*"]' if dist.resolved_offload_enabled else "[]"
        policy = dist.remat_policy if dist.remat_policy != "legacy" else "default_w13_recomp"
        lines.extend(
            [
                "",
                "[activation_remat]",
                f'policy = "{policy}"',
                f"offload_block_input = {str(dist.resolved_offload_enabled).lower()}",
                f"offload_regions = {regions}",
                f'quantization = "{quant_name}"',
                f"offload_min_bytes = {dist.offload_min_bytes}",
                f"keep_last_block_on_gpu = {str(dist.keep_last_block_on_gpu).lower()}",
                f"quantize_block_input = {str(dist.quantize_block_input).lower()}",
                f"pinned_pool_pow2_rounding = {str(dist.pinned_pool_pow2_rounding).lower()}",
            ]
        )
    return "\n".join(lines) + "\n"


def distributed_config_to_torchtitan_python_recipe(
    dist: DistributedConfig,
    model: ModelConfig,
    *,
    flavor: str = "deepseek_v4_pro",
) -> str:
    """Render a 2026 TorchTitan Python `Configurable.Config` snippet targeting `deepseek_v4`."""
    dp_shard = dist.fsdp_hybrid_group_size if dist.fsdp_sharding_strategy == "HYBRID_SHARD" else -1
    last_block = (
        f"mtp_layers.{model.n_mtp_layers - 1}"
        if model.n_mtp_layers > 0
        else f"layers.{model.num_layers - 1}"
    )
    quant_snippet = (
        'Float8Blockwise128Quantizer.Config(regions=["*"])'
        if dist.resolved_activation_dtype_name == "fp8"
        else "None"
    )
    remat_cls = (
        "FullActivationRematConfig"
        if dist.remat_policy == "full" or dist.activation_strategy == "full_ac"
        else "DefaultActivationRematConfig"
    )
    return (
        "from torchtitan.config.parallelism import ParallelismConfig\n"
        "from torchtitan.distributed.activation_quantization import Float8Blockwise128Quantizer\n"
        f"from torchtitan.distributed.activation_remat import BlockRematOverride, {remat_cls}\n"
        "from torchtitan.models.deepseek_v4 import build_model_config\n\n"
        "parallelism = ParallelismConfig(\n"
        f"    data_parallel_shard_degree={dp_shard},\n"
        f"    tensor_parallel_degree={dist.tp_size},\n"
        f"    pipeline_parallel_degree={dist.pp_size},\n"
        f"    context_parallel_degree={dist.cp_size},\n"
        f"    expert_parallel_degree={dist.ep_size},\n"
        f"    enable_sequence_parallel={dist.sequence_parallel},\n"
        f'    pipeline_parallel_schedule="{dist.pp_schedule}",\n'
        ")\n"
        "model_cfg = build_model_config(\n"
        f'    "{flavor}",\n'
        "    parallelism=parallelism,\n"
        f"    seq_len={model.seq_len},\n"
        f"    n_mtp_layers={model.n_mtp_layers},\n"
        ")\n"
        f"activation_remat = {remat_cls}(\n"
        f"    offload_block_input={dist.resolved_offload_enabled},\n"
        f'    offload_regions={["*"] if dist.resolved_offload_enabled else []},\n'
        f"    quantization={quant_snippet},\n"
        "    block_overrides=[\n"
        "        BlockRematOverride(\n"
        f'            blocks=["{last_block}"],\n'
        "            offload_block_input=False,\n"
        "            offload_regions=[],\n"
        "        ),\n"
        "    ],\n"
        ")\n"
    )

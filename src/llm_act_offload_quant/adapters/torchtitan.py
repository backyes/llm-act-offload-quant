"""PyTorch TorchTitan TOML/dict configuration bidirectional adapter."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from ..core.schemas import (
    ActivationStrategy,
    DistributedConfig,
    FSDPShardingType,
    ModelConfig,
)


def distributed_config_from_torchtitan_dict(
    titan_cfg: dict[str, Any],
    *,
    total_gpus: int | None = None,
) -> DistributedConfig:
    """Convert a PyTorch TorchTitan training config dict (parsed from TOML) to `DistributedConfig`."""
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
        fsdp_cpu_offload=bool(par.get("enable_cpu_offload", False)),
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

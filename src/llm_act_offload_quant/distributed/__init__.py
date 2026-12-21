"""Distributed training framework analyzers (FSDP/TorchTitan, Megatron-LM, DeepSpeed)."""

from .base import (
    BaseDistributedAnalyzer,
    compute_grad_accum_steps,
    compute_pp_inflight_and_bubble,
    compute_useful_step_flops,
    sharded_param_count_per_rank,
)
from .deepspeed import DeepSpeedAnalyzer, analyze_deepspeed
from .fsdp import FSDPAnalyzer, analyze_fsdp
from .megatron import MegatronAnalyzer, analyze_megatron
from .registry import (
    ANALYZER_REGISTRY,
    analyze_architecture,
    get_analyzer,
    register_analyzer,
)

__all__ = [
    "ANALYZER_REGISTRY",
    "BaseDistributedAnalyzer",
    "DeepSpeedAnalyzer",
    "FSDPAnalyzer",
    "MegatronAnalyzer",
    "analyze_architecture",
    "analyze_deepspeed",
    "analyze_fsdp",
    "analyze_megatron",
    "compute_grad_accum_steps",
    "compute_pp_inflight_and_bubble",
    "compute_useful_step_flops",
    "get_analyzer",
    "register_analyzer",
    "sharded_param_count_per_rank",
]

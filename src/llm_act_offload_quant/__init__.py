"""LLM Activation Offloading (HBM -> DDR) Quantitative Modeling & TCO Engine.

Public API exports covering analytical math modeling, distributed architecture analysis
(FSDP / TorchTitan, Megatron-LM, DeepSpeed), 7-dimension DDR media evaluation,
Recomputation vs. Offloading TCO/ROI analysis, and HuggingFace/TorchTitan adapters.
"""

from .architectures import (
    analyze_architecture,
    analyze_deepspeed,
    analyze_fsdp,
    analyze_megatron,
)
from .cost_benefit import (
    ALL_STRATEGIES,
    compare_recomp_vs_offload,
    evaluate_strategy_tco,
)
from .ddr_evaluator import (
    MediaTierEvaluation,
    evaluate_ddr_requirements,
    evaluate_media_matrix,
)
from .hf_torchtitan_adapter import (
    distributed_config_from_torchtitan_dict,
    distributed_config_to_torchtitan_toml,
    model_config_from_hf_dict,
    model_config_from_hf_json,
    model_config_to_hf_dict,
)
from .memory_compute import (
    compute_layer_activations,
    compute_layer_flops_per_rank,
    compute_layer_times_ms,
    compute_model_params,
)
from .models import (
    ArchitectureAnalysisResult,
    CostConfig,
    DDRRequirementsReport,
    DistributedConfig,
    HardwareConfig,
    LayerActivationBreakdown,
    ModelConfig,
    StrategyComparisonReport,
    StrategyTCOResult,
)
from .presets import (
    build_recommended_distributed_config,
    clone_preset_hw,
    clone_preset_model,
    get_default_cost_config,
    get_hardware_presets,
    get_model_presets,
)

__version__ = "1.0.0"

__all__ = [
    "ALL_STRATEGIES",
    "ArchitectureAnalysisResult",
    "CostConfig",
    "DDRRequirementsReport",
    "DistributedConfig",
    "HardwareConfig",
    "LayerActivationBreakdown",
    "MediaTierEvaluation",
    "ModelConfig",
    "StrategyComparisonReport",
    "StrategyTCOResult",
    "analyze_architecture",
    "analyze_deepspeed",
    "analyze_fsdp",
    "analyze_megatron",
    "build_recommended_distributed_config",
    "clone_preset_hw",
    "clone_preset_model",
    "compare_recomp_vs_offload",
    "compute_layer_activations",
    "compute_layer_flops_per_rank",
    "compute_layer_times_ms",
    "compute_model_params",
    "distributed_config_from_torchtitan_dict",
    "distributed_config_to_torchtitan_toml",
    "evaluate_ddr_requirements",
    "evaluate_media_matrix",
    "evaluate_strategy_tco",
    "get_default_cost_config",
    "get_hardware_presets",
    "get_model_presets",
    "model_config_from_hf_dict",
    "model_config_from_hf_json",
    "model_config_to_hf_dict",
]

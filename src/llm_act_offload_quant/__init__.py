"""LLM Activation Offloading (HBM -> DDR) Quantitative Modeling & TCO Engine.

Domain-layered public facade:
  - core:         Validated domain schemas & shared constants
  - modeling:     Analytical params/FLOPs/activations/communication equations
  - distributed:  Pluggable FSDP/TorchTitan, Megatron-LM, and DeepSpeed analyzers
  - evaluation:   7-dimension DDR media sizing & Recomputation vs. Offloading TCO/ROI
  - adapters:     HuggingFace `config.json` & PyTorch TorchTitan TOML converters
  - catalog:      2026 Frontier LLMs (Kimi-K3, DeepSeek-V4*, GLM-5.3/5.4) & HW presets
  - cli:          Command-line application & report renderers
"""

from .adapters import (
    distributed_config_from_torchtitan_dict,
    distributed_config_from_torchtitan_toml,
    distributed_config_to_torchtitan_toml,
    model_config_from_hf_dict,
    model_config_from_hf_json,
    model_config_to_hf_dict,
)
from .catalog import (
    build_recommended_distributed_config,
    clone_preset_hw,
    clone_preset_model,
    get_default_cost_config,
    get_hardware_presets,
    get_model_presets,
)
from .core import (
    FRONTIER_MODEL_KEYS,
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
from .distributed import (
    ANALYZER_REGISTRY,
    BaseDistributedAnalyzer,
    DeepSpeedAnalyzer,
    FSDPAnalyzer,
    MegatronAnalyzer,
    analyze_architecture,
    analyze_deepspeed,
    analyze_fsdp,
    analyze_megatron,
    get_analyzer,
    register_analyzer,
)
from .evaluation import (
    ALL_STRATEGIES,
    MediaTierEvaluation,
    compare_recomp_vs_offload,
    evaluate_ddr_requirements,
    evaluate_media_matrix,
    evaluate_strategy_tco,
)
from .modeling import (
    compute_layer_activations,
    compute_layer_flops_per_rank,
    compute_layer_times_ms,
    compute_model_params,
    estimate_layer_comm_time_ms,
)

__version__ = "1.1.0"

__all__ = [
    "ALL_STRATEGIES",
    "ANALYZER_REGISTRY",
    "FRONTIER_MODEL_KEYS",
    "ArchitectureAnalysisResult",
    "BaseDistributedAnalyzer",
    "CostConfig",
    "DDRRequirementsReport",
    "DeepSpeedAnalyzer",
    "DistributedConfig",
    "FSDPAnalyzer",
    "HardwareConfig",
    "LayerActivationBreakdown",
    "MediaTierEvaluation",
    "MegatronAnalyzer",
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
    "distributed_config_from_torchtitan_toml",
    "distributed_config_to_torchtitan_toml",
    "estimate_layer_comm_time_ms",
    "evaluate_ddr_requirements",
    "evaluate_media_matrix",
    "evaluate_strategy_tco",
    "get_analyzer",
    "get_default_cost_config",
    "get_hardware_presets",
    "get_model_presets",
    "model_config_from_hf_dict",
    "model_config_from_hf_json",
    "model_config_to_hf_dict",
    "register_analyzer",
]

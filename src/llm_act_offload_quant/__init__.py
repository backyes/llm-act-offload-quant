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
    PanoramaPoint,
    compare_recomp_vs_offload,
    evaluate_ddr_requirements,
    evaluate_media_matrix,
    evaluate_strategy_tco,
    export_panorama_json,
    generate_panorama_dataset,
)
from .modeling import (
    compute_layer_activations,
    compute_layer_flops_per_rank,
    compute_layer_times_ms,
    compute_model_params,
    estimate_layer_comm_time_ms,
)
from .tracing import (
    CommOpRecord,
    ComputeOpRecord,
    ExecutionTrace,
    LayerStreamSummary,
    LayerTrace,
    RooflineOpCostModel,
    SavedActivationRecord,
    StreamEvent,
    TensorMeta,
    TraceOffloadReport,
    calibrate_unique_gemms_on_local_gpu,
    fake_distributed_world,
    is_torch_runtime_available,
    simulate_trace_offload,
    trace_symbolic_dryrun,
    trace_torchtitan_module_dryrun,
)

__version__ = "1.3.0"

__all__ = [
    "ALL_STRATEGIES",
    "ANALYZER_REGISTRY",
    "FRONTIER_MODEL_KEYS",
    "ArchitectureAnalysisResult",
    "BaseDistributedAnalyzer",
    "CommOpRecord",
    "ComputeOpRecord",
    "CostConfig",
    "DDRRequirementsReport",
    "DeepSpeedAnalyzer",
    "DistributedConfig",
    "ExecutionTrace",
    "FSDPAnalyzer",
    "HardwareConfig",
    "LayerActivationBreakdown",
    "LayerStreamSummary",
    "LayerTrace",
    "MediaTierEvaluation",
    "MegatronAnalyzer",
    "ModelConfig",
    "PanoramaPoint",
    "RooflineOpCostModel",
    "SavedActivationRecord",
    "StrategyComparisonReport",
    "StrategyTCOResult",
    "StreamEvent",
    "TensorMeta",
    "TraceOffloadReport",
    "analyze_architecture",
    "analyze_deepspeed",
    "analyze_fsdp",
    "analyze_megatron",
    "build_recommended_distributed_config",
    "calibrate_unique_gemms_on_local_gpu",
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
    "export_panorama_json",
    "fake_distributed_world",
    "generate_panorama_dataset",
    "get_analyzer",
    "get_default_cost_config",
    "get_hardware_presets",
    "get_model_presets",
    "is_torch_runtime_available",
    "model_config_from_hf_dict",
    "model_config_from_hf_json",
    "model_config_to_hf_dict",
    "register_analyzer",
    "simulate_trace_offload",
    "trace_symbolic_dryrun",
    "trace_torchtitan_module_dryrun",
]

"""Hardware media, trace-driven bridge, adaptive offload/recompute optimizer, and economic TCO/ROI evaluation subpackage."""

from .adaptive_policy import (
    AdaptiveOffloadReport,
    AdaptiveRatioPoint,
    BandwidthMatrixRow,
    LayerBandwidthProfile,
    PolicyEvaluationResult,
    analyze_bandwidth_matrix,
    optimize_adaptive_offload_recompute,
    profile_layer_bandwidth_and_density,
)
from .cost_benefit import (
    ALL_STRATEGIES,
    compare_recomp_vs_offload,
    evaluate_strategy_tco,
)
from .ddr_media import (
    MediaTierEvaluation,
    evaluate_ddr_requirements,
    evaluate_media_matrix,
    snap_node_ddr_gb,
)
from .panorama import (
    DEFAULT_PANORAMA_FRAMEWORKS,
    DEFAULT_PANORAMA_HW_KEYS,
    DEFAULT_PRECISION_RECIPES,
    PanoramaPoint,
    export_panorama_json,
    generate_panorama_dataset,
)
from .trace_bridge import (
    evaluate_trace_ddr_and_tco,
    trace_to_architecture_result,
)

__all__ = [
    "ALL_STRATEGIES",
    "DEFAULT_PANORAMA_FRAMEWORKS",
    "DEFAULT_PANORAMA_HW_KEYS",
    "DEFAULT_PRECISION_RECIPES",
    "AdaptiveOffloadReport",
    "AdaptiveRatioPoint",
    "BandwidthMatrixRow",
    "LayerBandwidthProfile",
    "MediaTierEvaluation",
    "PanoramaPoint",
    "PolicyEvaluationResult",
    "analyze_bandwidth_matrix",
    "compare_recomp_vs_offload",
    "evaluate_ddr_requirements",
    "evaluate_media_matrix",
    "evaluate_strategy_tco",
    "evaluate_trace_ddr_and_tco",
    "export_panorama_json",
    "generate_panorama_dataset",
    "optimize_adaptive_offload_recompute",
    "profile_layer_bandwidth_and_density",
    "snap_node_ddr_gb",
    "trace_to_architecture_result",
]

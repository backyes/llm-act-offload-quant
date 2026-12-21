"""Hardware media and economic TCO/ROI evaluation subpackage."""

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

__all__ = [
    "ALL_STRATEGIES",
    "DEFAULT_PANORAMA_FRAMEWORKS",
    "DEFAULT_PANORAMA_HW_KEYS",
    "DEFAULT_PRECISION_RECIPES",
    "MediaTierEvaluation",
    "PanoramaPoint",
    "compare_recomp_vs_offload",
    "evaluate_ddr_requirements",
    "evaluate_media_matrix",
    "evaluate_strategy_tco",
    "export_panorama_json",
    "generate_panorama_dataset",
    "snap_node_ddr_gb",
]

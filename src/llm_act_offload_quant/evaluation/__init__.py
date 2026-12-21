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

__all__ = [
    "ALL_STRATEGIES",
    "MediaTierEvaluation",
    "compare_recomp_vs_offload",
    "evaluate_ddr_requirements",
    "evaluate_media_matrix",
    "evaluate_strategy_tco",
    "snap_node_ddr_gb",
]

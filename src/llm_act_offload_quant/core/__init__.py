"""Core domain schemas, validation contracts, and shared constants."""

from .constants import FRONTIER_MODEL_KEYS, GB, GIB, MB, STANDARD_NODE_DDR_TIERS_GB
from .schemas import (
    ActivationStrategy,
    ArchitectureAnalysisResult,
    AttentionType,
    CostConfig,
    DDRRequirementsReport,
    DistributedConfig,
    FrameworkType,
    FSDPShardingType,
    HardwareConfig,
    LayerActivationBreakdown,
    ModelConfig,
    OffloadGranularity,
    PPScheduleType,
    StrategyComparisonReport,
    StrategyTCOResult,
)

__all__ = [
    "FRONTIER_MODEL_KEYS",
    "GB",
    "GIB",
    "MB",
    "STANDARD_NODE_DDR_TIERS_GB",
    "ActivationStrategy",
    "ArchitectureAnalysisResult",
    "AttentionType",
    "CostConfig",
    "DDRRequirementsReport",
    "DistributedConfig",
    "FSDPShardingType",
    "FrameworkType",
    "HardwareConfig",
    "LayerActivationBreakdown",
    "ModelConfig",
    "OffloadGranularity",
    "PPScheduleType",
    "StrategyComparisonReport",
    "StrategyTCOResult",
]

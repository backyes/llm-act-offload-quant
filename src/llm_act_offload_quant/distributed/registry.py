"""Pluggable framework analyzer registry and unified dispatch entrypoint."""

from __future__ import annotations

from ..core.schemas import (
    ArchitectureAnalysisResult,
    DistributedConfig,
    HardwareConfig,
    ModelConfig,
)
from .base import BaseDistributedAnalyzer
from .deepspeed import DeepSpeedAnalyzer
from .fsdp import FSDPAnalyzer
from .megatron import MegatronAnalyzer

ANALYZER_REGISTRY: dict[str, BaseDistributedAnalyzer] = {
    "fsdp": FSDPAnalyzer(),
    "megatron": MegatronAnalyzer(),
    "deepspeed": DeepSpeedAnalyzer(),
}


def register_analyzer(name: str, analyzer: BaseDistributedAnalyzer) -> None:
    """Register a custom distributed training framework analyzer plugin."""
    ANALYZER_REGISTRY[name.lower()] = analyzer


def get_analyzer(framework: str) -> BaseDistributedAnalyzer:
    """Lookup registered analyzer by framework name."""
    key = framework.lower()
    if key not in ANALYZER_REGISTRY:
        raise ValueError(
            f"Unknown distributed framework: '{framework}'. Registered: {sorted(ANALYZER_REGISTRY)}"
        )
    return ANALYZER_REGISTRY[key]


def analyze_architecture(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
) -> ArchitectureAnalysisResult:
    """Dispatch analysis to the registered distributed training framework analyzer."""
    return get_analyzer(dist.framework).analyze(model, hw, dist)

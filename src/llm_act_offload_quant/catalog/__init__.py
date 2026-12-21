"""Reference catalogs of frontier LLM architectures, GPU/DDR platforms, and topologies."""

from .hardware import clone_preset_hw, get_hardware_presets
from .models import clone_preset_model, get_model_presets
from .topologies import build_recommended_distributed_config, get_default_cost_config

__all__ = [
    "build_recommended_distributed_config",
    "clone_preset_hw",
    "clone_preset_model",
    "get_default_cost_config",
    "get_hardware_presets",
    "get_model_presets",
]

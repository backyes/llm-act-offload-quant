"""Configuration adapters for HuggingFace `config.json` and PyTorch TorchTitan manifests."""

from .huggingface import (
    model_config_from_hf_dict,
    model_config_from_hf_json,
    model_config_to_hf_dict,
)
from .torchtitan import (
    distributed_config_from_torchtitan_dict,
    distributed_config_from_torchtitan_toml,
    distributed_config_to_torchtitan_python_recipe,
    distributed_config_to_torchtitan_toml,
    validate_torchtitan_dsv4_constraints,
)

__all__ = [
    "distributed_config_from_torchtitan_dict",
    "distributed_config_from_torchtitan_toml",
    "distributed_config_to_torchtitan_python_recipe",
    "distributed_config_to_torchtitan_toml",
    "model_config_from_hf_dict",
    "model_config_from_hf_json",
    "model_config_to_hf_dict",
    "validate_torchtitan_dsv4_constraints",
]

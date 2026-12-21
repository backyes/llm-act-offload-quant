"""Ecosystem interoperability adapters (HuggingFace config.json & PyTorch TorchTitan TOML)."""

from .huggingface import (
    model_config_from_hf_dict,
    model_config_from_hf_json,
    model_config_to_hf_dict,
)
from .torchtitan import (
    distributed_config_from_torchtitan_dict,
    distributed_config_from_torchtitan_toml,
    distributed_config_to_torchtitan_toml,
)

__all__ = [
    "distributed_config_from_torchtitan_dict",
    "distributed_config_from_torchtitan_toml",
    "distributed_config_to_torchtitan_toml",
    "model_config_from_hf_dict",
    "model_config_from_hf_json",
    "model_config_to_hf_dict",
]

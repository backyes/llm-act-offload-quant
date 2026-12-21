"""Shared physical constants and hardware sizing tiers."""

from __future__ import annotations

GIB: int = 1024 ** 3
MB: int = 1000 ** 2
GB: int = 1000 ** 3

# Standard enterprise 8-GPU server host DDR capacity tiers (GB)
STANDARD_NODE_DDR_TIERS_GB: tuple[int, ...] = (
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
)

FRONTIER_MODEL_KEYS: tuple[str, ...] = (
    "kimi_k3",
    "deepseek_v4_pro",
    "deepseek_v4",
    "deepseek_v4_flash",
    "glm_53",
    "glm_54",
)

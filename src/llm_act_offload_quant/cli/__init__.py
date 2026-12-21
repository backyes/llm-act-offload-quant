"""Command-line interface subpackage."""

from .formatting import format_ddr_report, format_strategy_comparison, format_table
from .main import build_parser, main

__all__ = [
    "build_parser",
    "format_ddr_report",
    "format_strategy_comparison",
    "format_table",
    "main",
]

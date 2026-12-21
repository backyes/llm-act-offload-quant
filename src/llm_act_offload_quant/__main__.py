"""Module entry point for `python -m llm_act_offload_quant`."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())

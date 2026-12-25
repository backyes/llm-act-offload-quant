"""Pure analytical mathematical modeling subpackage (params, FLOPs, activations, comm)."""

from .activations import compute_layer_activations
from .communication import compute_layer_times_ms, estimate_layer_comm_time_ms
from .params_flops import (
    compute_attention_params_per_layer,
    compute_dsv4_sparse_attention_fwd_flops,
    compute_layer_flops_per_rank,
    compute_model_params,
)

__all__ = [
    "compute_attention_params_per_layer",
    "compute_dsv4_sparse_attention_fwd_flops",
    "compute_layer_activations",
    "compute_layer_flops_per_rank",
    "compute_layer_times_ms",
    "compute_model_params",
    "estimate_layer_comm_time_ms",
]

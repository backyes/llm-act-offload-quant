"""Unit tests for `modeling.params_flops`."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.core import DistributedConfig, ModelConfig
from llm_act_offload_quant.modeling import (
    compute_layer_flops_per_rank,
    compute_model_params,
)


def test_frontier_model_param_counts_in_expected_ballpark(
    kimi_k3: ModelConfig,
    deepseek_v4_pro: ModelConfig,
    glm_53: ModelConfig,
    glm_54: ModelConfig,
) -> None:
    k_tot, k_act, _, _ = compute_model_params(kimi_k3)
    assert 2.4e12 <= k_tot <= 3.1e12
    assert 75e9 <= k_act <= 130e9

    d_tot, d_act, _, _ = compute_model_params(deepseek_v4_pro)
    assert 1.4e12 <= d_tot <= 1.85e12
    assert 35e9 <= d_act <= 65e9

    g53_tot, g53_act, _, _ = compute_model_params(glm_53)
    g54_tot, g54_act, _, _ = compute_model_params(glm_54)
    assert 680e9 <= g53_tot <= 820e9
    assert pytest.approx(g54_tot, rel=1e-6) == g53_tot
    assert g54_act > g53_act * 1.30


def test_flops_scale_inversely_with_tp_and_cp(glm_53: ModelConfig) -> None:
    f1, b1 = compute_layer_flops_per_rank(glm_53, DistributedConfig(tp_size=2, cp_size=1))
    f2, b2 = compute_layer_flops_per_rank(glm_53, DistributedConfig(tp_size=4, cp_size=2))
    assert pytest.approx(f1 / f2, rel=1e-5) == 4.0
    assert pytest.approx(b1 / b2, rel=1e-5) == 4.0
    assert b1 > f1 * 1.9

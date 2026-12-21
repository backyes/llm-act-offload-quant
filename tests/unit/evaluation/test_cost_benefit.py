"""Unit tests for `evaluation.cost_benefit`."""

from __future__ import annotations

import pytest

from llm_act_offload_quant.core import CostConfig, DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.evaluation import (
    ALL_STRATEGIES,
    compare_recomp_vs_offload,
    evaluate_strategy_tco,
)


def test_compare_recomp_vs_offload_covers_all_6_strategies(
    glm_54: ModelConfig,
    h200_cluster: HardwareConfig,
    megatron_dist: DistributedConfig,
    default_cost: CostConfig,
) -> None:
    comp = compare_recomp_vs_offload(glm_54, h200_cluster, megatron_dist, default_cost)
    assert set(comp.strategies.keys()) == set(ALL_STRATEGIES)
    assert comp.best_tco_strategy in comp.strategies
    assert comp.best_throughput_strategy in comp.strategies

    fac = comp.strategies["full_ac"]
    fp8 = comp.strategies["ddr_offload_fp8"]

    assert fac.total_incremental_offload_cost_usd == 0.0
    assert fac.recompute_compute_cost_usd > 0.0
    assert fp8.mfu_pct > fac.mfu_pct
    assert fp8.training_days < fac.training_days
    assert fp8.recompute_compute_cost_usd == 0.0
    assert pytest.approx(
        fp8.gpu_compute_cost_usd + fp8.total_incremental_offload_cost_usd, rel=1e-6
    ) == fp8.total_training_tco_usd


def test_cost_components_sum_consistently(
    deepseek_v4_pro: ModelConfig,
    h200_cluster: HardwareConfig,
    megatron_dist: DistributedConfig,
    default_cost: CostConfig,
) -> None:
    res = evaluate_strategy_tco(deepseek_v4_pro, h200_cluster, megatron_dist, default_cost)
    incr_sum = (
        res.ddr_capex_amortized_usd
        + res.interconnect_capex_amortized_usd
        + res.ddr_power_opex_usd
        + res.ras_downtime_cost_usd
    )
    assert pytest.approx(res.total_incremental_offload_cost_usd, rel=1e-6) == incr_sum
    assert pytest.approx(
        res.total_training_tco_usd / (default_cost.training_tokens_t * 1e6), rel=1e-6
    ) == res.cost_per_million_tokens_usd

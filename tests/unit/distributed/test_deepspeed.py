"""Unit tests for `distributed.deepspeed`."""

from __future__ import annotations

from llm_act_offload_quant.core import DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.distributed import DeepSpeedAnalyzer, analyze_deepspeed


def test_deepspeed_zero_stages_and_zero_offload_contention(
    deepseek_v4_pro: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    d_z3 = DistributedConfig(
        framework="deepspeed", tp_size=4, pp_size=1, ulysses_sp_size=2, ep_size=32,
        zero_stage=3, zero_offload_optimizer=False, activation_strategy="ddr_offload_bf16",
    )
    d_z3_off = DistributedConfig(
        framework="deepspeed", tp_size=4, pp_size=1, ulysses_sp_size=2, ep_size=32,
        zero_stage=3, zero_offload_optimizer=True, zero_offload_param=True,
        activation_strategy="ddr_offload_bf16",
    )
    r_z3 = analyze_deepspeed(deepseek_v4_pro, h200_cluster, d_z3)
    r_off = DeepSpeedAnalyzer().analyze(deepseek_v4_pro, h200_cluster, d_z3_off)

    assert r_z3.cp_size == 2
    assert r_off.ddr_co_offload_per_gpu_gb > 0.0
    assert r_off.cpu_adam_step_ddr_bytes_per_gpu > 0.0
    assert r_off.hbm_weights_gb < r_z3.hbm_weights_gb

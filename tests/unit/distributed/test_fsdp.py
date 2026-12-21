"""Unit tests for `distributed.fsdp`."""

from __future__ import annotations

from llm_act_offload_quant.core import DistributedConfig, HardwareConfig, ModelConfig
from llm_act_offload_quant.distributed import FSDPAnalyzer, analyze_fsdp


def test_fsdp_full_shard_vs_cpu_offload_contention(
    glm_53: ModelConfig, h200_cluster: HardwareConfig
) -> None:
    d_no_cpu = DistributedConfig(
        framework="fsdp", tp_size=2, pp_size=1, cp_size=2, ep_size=16,
        activation_strategy="ddr_offload_bf16", fsdp_cpu_offload=False,
    )
    d_cpu = DistributedConfig(
        framework="fsdp", tp_size=2, pp_size=1, cp_size=2, ep_size=16,
        activation_strategy="ddr_offload_bf16", fsdp_cpu_offload=True,
    )
    r_no = analyze_fsdp(glm_53, h200_cluster, d_no_cpu)
    r_yes = FSDPAnalyzer().analyze(glm_53, h200_cluster, d_cpu)

    assert r_no.in_flight_microbatches_peak == 1.0
    assert r_yes.ddr_co_offload_per_gpu_gb > 0.0
    assert r_yes.hbm_optimizer_gb == 0.0
    assert r_yes.co_offload_fwd_h2d_gb_s > 0.0
    assert r_yes.cpu_adam_step_ddr_bytes_per_gpu > 0.0

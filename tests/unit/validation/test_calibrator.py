"""Unit tests for `validation.calibrator` (multi-scale x multi-workload CalibrationProfile)."""

from __future__ import annotations

from pathlib import Path

from llm_act_offload_quant.core import HardwareConfig
from llm_act_offload_quant.validation import (
    CalibrationProfile,
    calibrate_across_scales_and_workloads,
)


def test_calibrator_sweeps_scales_and_reduces_mape(
    h200_cluster: HardwareConfig,
    tmp_path: Path,
) -> None:
    profile = calibrate_across_scales_and_workloads(
        "deepseek_v4_debug",
        h200_cluster,
        node_counts=(1, 4, 16),
        seq_lens=(4096, 8192),
        skew_factors=(1.0, 1.25),
        compute_dtypes=("bf16", "fp8"),
        activation_strategy="ddr_offload_fp8",
        driver_backend="symbolic",
    )
    assert profile.num_samples == 3 * 2 * 2 * 2
    assert profile.compute_time_scale > 0
    assert profile.activation_bytes_scale > 0
    assert profile.d2h_bandwidth_scale > 0
    assert profile.post_calibration_mape_pct <= profile.pre_calibration_mape_pct + 1e-6

    out_path = tmp_path / "dsv4_cal_profile.json"
    profile.save_json(out_path)
    loaded = CalibrationProfile.load_json(out_path)
    assert loaded.num_samples == profile.num_samples
    assert len(loaded.samples) == profile.num_samples
    assert loaded.compute_time_scale == profile.compute_time_scale

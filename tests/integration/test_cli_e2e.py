"""End-to-end integration tests for CLI workflows, HF JSON, and TorchTitan TOML manifests."""

from __future__ import annotations

import json
from pathlib import Path

from llm_act_offload_quant.cli import main


def test_cli_analyze_and_json_output(capsys) -> None:
    rc = main(["analyze", "--model", "glm_54", "--framework", "megatron", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["arch"]["model_name"].startswith("GLM-5.4")
    assert out["req_ddr_cap_per_node_gb"] > 0


def test_cli_compare_strategies(capsys) -> None:
    rc = main(["compare-strategies", "--model", "deepseek_v4_pro", "--framework", "megatron"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "full_ac" in text
    assert "ddr_offload_fp8" in text
    assert "Best TCO Strategy" in text


def test_cli_compare_frameworks_matrix_and_sweep(capsys) -> None:
    assert main(["compare-frameworks", "--model", "kimi_k3"]) == 0
    txt_fw = capsys.readouterr().out
    assert "FSDP" in txt_fw and "MEGATRON" in txt_fw and "DEEPSPEED" in txt_fw

    assert main(["matrix", "--model", "deepseek_v4_flash", "--framework", "fsdp"]) == 0
    txt_mx = capsys.readouterr().out
    assert "NVLink-C2C" in txt_mx

    assert main(["sweep", "--model", "glm_53", "--param", "seq_len", "--values", "8192,32768"]) == 0
    txt_sw = capsys.readouterr().out
    assert "8192" in txt_sw and "32768" in txt_sw


def test_cli_benchmark_frontier(capsys) -> None:
    rc = main(["benchmark-frontier", "--framework", "megatron", "--seq-len", "32768"])
    assert rc == 0
    txt = capsys.readouterr().out
    for key in ("kimi_k3", "deepseek_v4_pro", "deepseek_v4", "deepseek_v4_flash", "glm_53", "glm_54"):
        assert key in txt


def test_cli_e2e_with_repo_hf_json_and_torchtitan_toml(capsys, repo_root: Path) -> None:
    hf_cfg = repo_root / "configs" / "huggingface" / "glm_54.json"
    titan_cfg = repo_root / "configs" / "torchtitan" / "glm_54_hsdp_fp8_offload.toml"
    rc = main([
        "analyze",
        "--hf-config", str(hf_cfg),
        "--torchtitan-config", str(titan_cfg),
        "--json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["arch"]["framework"] == "fsdp"
    assert out["arch"]["activation_strategy"] == "ddr_offload_fp8"
    assert out["arch"]["effective_layers_per_rank"] == 106.0


def test_cli_trace_dryrun_and_perfetto_export(capsys, repo_root: Path, tmp_path: Path) -> None:
    hf_cfg = repo_root / "configs" / "huggingface" / "deepseek_v4_pro.json"
    titan_cfg = repo_root / "configs" / "torchtitan" / "deepseek_v4_pro_fsdp2_offload.toml"
    ir_path = tmp_path / "trace_ir.json"
    chrome_path = tmp_path / "perfetto.json"

    rc = main([
        "trace",
        "--hf-config", str(hf_cfg),
        "--torchtitan-config", str(titan_cfg),
        "--show-layer-ops",
        "--export-trace-ir", str(ir_path),
        "--export-chrome-trace", str(chrome_path),
    ])
    assert rc == 0
    txt = capsys.readouterr().out
    assert "Single-Machine Dry-Run Trace Report" in txt
    assert "Access Granularity:" in txt
    assert "Workload I/O Dynamics:" in txt
    assert "Layer 0 Traced Compute Stream" in txt
    assert "Layer 0 Traced Comm Stream" in txt
    assert "Layer 0 Saved Autograd Activations" in txt
    assert ir_path.exists()
    assert chrome_path.exists()


def test_cli_trace_dsv4_and_validate_calibrate(capsys, tmp_path: Path) -> None:
    recipe_path = tmp_path / "dsv4_recipe.py"
    rc = main([
        "trace-dsv4",
        "--flavor", "debugmodel",
        "--num-nodes", "1",
        "--compute-dtype", "fp8",
        "--strategy", "ddr_offload_fp8",
        "--evaluate-tco",
        "--export-python-recipe", str(recipe_path),
    ])
    assert rc == 0
    txt = capsys.readouterr().out
    assert "TorchTitan DeepSeek-V4 Trace (debugmodel" in txt
    assert "Dual Roofline:" in txt
    assert "Access Granularity:" in txt
    assert "Workload I/O Dynamics:" in txt
    assert "Trace-Bridged TCO" in txt
    assert recipe_path.exists()
    assert "build_model_config" in recipe_path.read_text(encoding="utf-8")

    rc_val = main([
        "validate",
        "--model", "deepseek_v4_debug",
        "--framework", "fsdp",
        "--num-nodes", "1",
        "--tp", "2",
        "--ep", "2",
    ])
    assert rc_val == 0
    txt_val = capsys.readouterr().out
    assert "Dynamic Trace vs. Analytical Validation" in txt_val
    assert "Core MAPE" in txt_val

    prof_path = tmp_path / "cal_profile.json"
    rc_cal = main([
        "validate",
        "--model", "deepseek_v4_debug",
        "--framework", "fsdp",
        "--calibrate",
        "--node-counts", "1,4",
        "--seq-lens", "4096",
        "--skew-factors", "1.0,1.25",
        "--export-profile", str(prof_path),
    ])
    assert rc_cal == 0
    txt_cal = capsys.readouterr().out
    assert "Multi-Scale TorchTitan Calibration Profile" in txt_cal
    assert prof_path.exists()


def test_cli_optimize_offload_single_and_matrix(capsys) -> None:
    rc_single = main([
        "optimize-offload",
        "--model", "deepseek_v4_pro",
        "--hw", "h200_pcie5_ddr5_6400",
        "--framework", "megatron",
        "--strategy", "ddr_offload_bf16",
        "--no-keep-hbm",
        "--show-curve",
        "--show-layers",
    ])
    assert rc_single == 0
    txt = capsys.readouterr().out
    assert "Layer-Aware Bandwidth & Adaptive Offload/Recompute Report" in txt
    assert "adaptive_optimal" in txt
    assert "Offload-vs-Recompute Ratio Throughput Trade-Off Curve" in txt
    assert "Per-Layer Profile & Adaptive Assignment" in txt

    rc_mat = main([
        "optimize-offload",
        "--matrix",
        "--models", "deepseek_v4_pro,deepseek_v4_flash",
        "--hws", "h200_pcie5_ddr5_6400,gb200_nvl_c2c_lpddr5x",
        "--frameworks", "fsdp,megatron",
        "--strategy", "ddr_offload_fp8",
        "--no-keep-hbm",
    ])
    assert rc_mat == 0
    txt_mat = capsys.readouterr().out
    assert "Cross-Chip x Cross-Parallelism Bandwidth & Adaptive Offload/Recompute Matrix" in txt_mat
    assert "deepseek_v4_flash" in txt_mat
    assert "GB200" in txt_mat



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

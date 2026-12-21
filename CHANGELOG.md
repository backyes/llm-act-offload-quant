# Changelog

All notable changes to `llm-act-offload-quant` will be documented in this file.

## [1.1.0] - 2026-12-21

### Refactored
- Reorganized `src/llm_act_offload_quant/` into enterprise domain-driven subpackages:
  `core/`, `modeling/`, `distributed/`, `evaluation/`, `adapters/`, `catalog/`, and `cli/`.
- Introduced pluggable `BaseDistributedAnalyzer` strategy interface and `ANALYZER_REGISTRY` in `distributed/`.
- Mirrored the test suite into a strict `tests/unit/<subpackage>/` + `tests/integration/` pyramid.
- Added declarative configuration assets under `configs/huggingface/` and `configs/torchtitan/`.
- Added native TorchTitan `.toml` ingestion (`--torchtitan-config` CLI flag & `distributed_config_from_torchtitan_toml`).
- Added `Makefile`, `.github/workflows/ci.yml`, `LICENSE`, and organized `docs/architecture/` vs. `docs/reports/`.

## [1.0.0] - 2026-12-21

### Added
- Initial release of pure analytical modeling engine for LLM activation offloading (HBM -> DDR) vs. activation recomputation.
- Built-in calibrated profiles for Kimi-K3, DeepSeek-V4 / V4 Pro / V4 Flash, GLM-5.3, and GLM-5.4.
- Support for FSDP/TorchTitan, Megatron-LM, and DeepSpeed distributed training architectures.
- 7-dimension DDR media requirements evaluator and CAPEX/OPEX/TCO/ROI cost-benefit analyzer.

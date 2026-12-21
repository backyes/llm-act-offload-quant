# Changelog

All notable changes to `llm-act-offload-quant` will be documented in this file.

## [1.2.0] - 2026-12-21

### Added
- New `tracing/` subpackage enabling **single-machine TorchTitan / HuggingFace distributed dry-run tracing**
  to extract exact tensor shapes, Compute Stream ops, Communication Stream collectives, Autograd saved activations,
  and operator durations:
  - `tracing/trace_ir.py`: Unified `ExecutionTrace` IR with JSON persistence.
  - `tracing/torchtitan_runtime.py`: Live single-machine PyTorch/TorchTitan `FakeProcessGroup` + `DeviceMesh` + `Meta/FakeTensorMode` + `TorchDispatchMode` + `saved_tensors_hooks` tracer (runs on 0-GPU or 1-GPU single machine).
  - `tracing/symbolic_tracer.py`: Zero-dependency single-machine symbolic dry-run tracer generating isomorphic per-op/per-comm/per-activation traces.
  - `tracing/op_cost_model.py`: GPU Roofline operator/comm duration calibrator + optional single-GPU CUDA-Event empirical calibrator.
  - `tracing/stream_simulator.py`: 3-stream (`Compute || Comm || DMA Offload/Prefetch`) timeline simulator and Perfetto/`chrome://tracing` JSON exporter.
- New CLI `trace` subcommand with `--show-layer-ops`, `--export-trace-ir`, and `--export-chrome-trace`.
- Architecture design doc `docs/architecture/03_torchtitan_dryrun_tracing_design.md` and 9 new unit/integration tests (48 tests total).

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

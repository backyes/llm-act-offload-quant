# Changelog

All notable changes to `llm-act-offload-quant` will be documented in this file.

## [1.3.0] - 2026-12-21

### Added
- **Multi-Precision GPU Compute × Activation Offload Matrix**:
  - Explicit per-precision GPU Tensor Core specs (`gpu_bf16_tflops`, `gpu_fp8_tflops`, `gpu_fp4_tflops`) across H100, H200, B200, GB200, plus a reference `custom_4000t_pcie6_mrdimm` (2000T BF16 / 4000T FP8 / 8000T FP4) accelerator preset.
  - Orthogonal `--compute-dtype {bf16,fp8,fp4}` and `--act-dtype {bf16,fp8,fp4}` / `ddr_offload_fp4` support.
- **Granular Read/Write I/O Telemetry**:
  - Time-averaged sustained write & read data rates (`avg_write_gb_s_per_gpu`, `avg_read_gb_s_per_gpu`, `node_write_bw_sustained_gb_s`, `avg_read_gb_s_per_node`).
  - Per-write & per-read transfer payload sizes (`write_size_per_layer_mb`, `read_size_per_layer_mb`, `avg_write_size_per_tensor_mb`, `writes_per_sec_per_gpu`).
  - Explicit Read vs. Write peak burst bandwidth & utilization separation (`write_bw_utilization_pct`, `read_bw_utilization_pct`).
- **Panoramic Benchmark & InferenceX-Style Interactive Dashboard**:
  - `evaluation/panorama.py` & `act-offload-quant panorama` subcommand generating 1,008 multi-axis Pareto benchmark points (`docs/dashboard/panorama_data.json`).
  - Interactive InferenceX-style dashboard (`docs/dashboard/offload_panorama_dashboard.html`) with live custom GPU spec assumptions, Pareto Frontier curves, Read vs. Write BW bar charts, Compute×Activation precision cross-matrix, and CSV export.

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

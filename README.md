# `llm-act-offload-quant`

**面向大模型训练激活卸载（HBM → DDR）与激活重计算（AC）的数学建模、7 维 DDR 介质特性量化与 TCO/ROI 分析引擎**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![CI: GitHub Actions](https://img.shields.io/badge/CI-GitHub%20Actions-blue.svg)](.github/workflows/ci.yml)
[![Lint: Ruff Clean](https://img.shields.io/badge/lint-ruff%20clean-brightgreen.svg)](#工程规范与开发命令)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## 核心特性

- **纯数学特征建模（无需 GPU 仿真）**：直接依据模型结构数据特征、并行拓扑与硬件物理参数解析计算，毫秒级输出精确量化结果。
- **2026 前沿大模型架构深度支持**：
  - **Kimi-K3**（2.8T/104B，69 KDA 线性注意力 + 24 Gated MLA，896E top-16 LatentMoE，AttnRes 跨深度残差）
  - **DeepSeek-V4 Pro / V4 / V4 Flash**（1.6T/552B/284B，CSA+HCA 稀疏共享 KV 注意力，**`mHC=4` 四路残差超连接**）
  - **GLM-5.3 & GLM-5.4**（753B MoE + MLA/DSA/IndexShare，**GLM-5.4 Loop Transformer：78 物理层 → 106 等效层**）
- **可插拔三大分布式训练架构分析器（Strategy + Registry 模式）**：
  - **Megatron-LM**（TP + SP + PP [1F1B / Interleaved / GPipe / ZeroBubble-H2] + CP + EP + DistOpt）
  - **PyTorch FSDP / TorchTitan**（FSDP2 / HSDP2 `FULL_SHARD` / `SHARD_GRAD_OP` / `HYBRID_SHARD` + Composable 4D + CPUOffload 争用）
  - **DeepSpeed**（ZeRO-1/2/3 + Ulysses SP + `cpu_checkpointing` + ZeRO-Offload / CPU-Adam 带宽争用）
- **激活重计算 vs. 激活卸载系统收益与新增成本 TCO/ROI 引擎**：全面对比 `no_opt`、`full_ac`、`selective_ac`、`ddr_offload_bf16`、`ddr_offload_fp8`、`hybrid_sac_offload`，拆解 GPU 算力净节省、DDR 扩容 CAPEX、功耗散热 OPEX、RAS 停机风险与隐性 DMA Stall 成本。
- **HuggingFace & TorchTitan 原生配置生态**：内置 `configs/huggingface/*.json` 与 `configs/torchtitan/*.toml` 声明式资产，支持 `--hf-config` 与 `--torchtitan-config` 零改动驱动建模。

---

## 大型工程目录结构（Enterprise Domain-Layered Layout）

参照主流大型 ML 系统工程规范，源码按 **领域分层子包** 严格解耦（单向无环依赖：`core` → `modeling` → `distributed` → `evaluation` → `adapters`/`catalog` → `cli`），测试采用 **镜像单元测试 + 集成测试金字塔**：

```text
llm-act-offload-quant/
├── .github/workflows/ci.yml             # GitHub Actions CI（Ruff + Pytest + Benchmark Smoke）
├── Makefile                             # 标准化工程命令（make check / test / lint / bench）
├── pyproject.toml                       # PEP 621 打包、CLI 入口与工具配置
├── LICENSE                              # MIT 许可证
├── CHANGELOG.md                         # 语义化版本变更记录
├── configs/                             # 声明式外部配置资产（HuggingFace & TorchTitan）
│   ├── huggingface/
│   │   ├── kimi_k3.json
│   │   ├── deepseek_v4_pro.json
│   │   ├── deepseek_v4.json
│   │   ├── deepseek_v4_flash.json
│   │   ├── deepseek_v4_debug.json
│   │   ├── glm_53.json
│   │   └── glm_54.json
│   └── torchtitan/
│       ├── glm_54_hsdp_fp8_offload.toml
│       ├── deepseek_v4_pro_fsdp2_offload.toml
│       └── deepseek_v4_pro_activation_store_fp8.toml
├── docs/
│   ├── architecture/
│   │   ├── 01_overall_and_module_design.md          # 总体设计方案与模块设计（先行文档）
│   │   ├── 02_detailed_source_design.md             # 关键源码子包详细设计说明书
│   │   ├── 03_torchtitan_dryrun_tracing_design.md   # 单机 TorchTitan Dry-Run 追踪设计
│   │   └── 04_torchtitan_dsv4_dynamic_roofline.md   # TorchTitan DeepSeek-V4 双 Roofline 与校验标定设计
│   ├── dashboard/
│   │   ├── panorama_data.json                       # 1,008 点全景扫参基准数据
│   │   └── offload_panorama_dashboard.html          # InferenceX 风格交互式全景仪表盘
│   └── reports/
│       └── 03_frontier_models_analysis_report.md    # 六大前沿模型收益/成本/DDR 特性实测报告
├── src/llm_act_offload_quant/
│   ├── __init__.py                      # 顶层统一公共 API Facade (v1.4.0)
│   ├── __main__.py                      # `python -m llm_act_offload_quant` 入口
│   ├── core/                            # 领域数据契约、强校验与物理常量
│   ├── modeling/                        # 纯数学物理建模引擎（含 DeepSeek-V4 异构 SWA/CSA/HCA 与精确 FLOPs）
│   ├── distributed/                     # 可插拔分布式架构分析器（FSDP / Megatron / DeepSpeed）
│   ├── evaluation/                      # 7 维 DDR 介质评估、Trace 直通桥接（trace_bridge）、TCO/ROI 与全景扫参
│   ├── adapters/                        # HuggingFace JSON & TorchTitan 2026 ActivationRemat/Python Recipe 双向适配
│   ├── tracing/                         # 单机 TorchTitan DeepSeek-V4 驱动、双 Roofline 与 ActivationStore 仿真
│   │   ├── trace_ir.py                  # 统一 ExecutionTrace IR（launch->wait DAG / storage_id / remat）
│   │   ├── torchtitan_driver.py         # TorchTitan deepseek_v4 驱动（FakePG+Meta / GraphTrainer FX / 符号回退）
│   │   ├── torchtitan_runtime.py        # 单机 FakePG + FakeTensorMode + wait_tensor + saved_tensors_hooks
│   │   ├── symbolic_tracer.py           # 零依赖 DeepSeek-V4 异构层高精度符号追踪器
│   │   ├── op_cost_model.py             # 计算 Roofline（BF16/FP8/FP4/FP32 Ridge Point + GEMM 形状衰减）
│   │   ├── comm_roofline.py             # 通信 Roofline（alpha-beta 延迟/带宽区 + 小包爬坡 + 2D 层次集合通信）
│   │   └── stream_simulator.py          # ActivationStore 三流仿真（Float8Blockwise128 / 2的幂池 / PP 双向争抢）
│   ├── validation/                      # 动态 Trace vs 解析模型误差校验与多规模标定
│   │   ├── comparator.py                # MAE / MAPE 逐项对账报告
│   │   └── calibrator.py                # 多卡规模 × 负载特征扫参拟合 CalibrationProfile
│   ├── catalog/                         # 前沿模型（含 deepseek_v4_debug）、GPU/DDR 硬件平台与推荐拓扑
│   └── cli/                             # 命令行路由（analyze / trace / trace-dsv4 / validate / panorama 等）
├── tests/                               # 镜像测试金字塔（64 项单元测试 + 端到端集成测试）
│   ├── conftest.py
│   ├── unit/{core,modeling,distributed,evaluation,adapters,tracing,validation,catalog}/
│   └── integration/test_cli_e2e.py
└── scripts/
    └── generate_frontier_benchmarks.py  # 一键复现全量前沿模型对比基准
```

---

## 快速开始

```bash
# 1. 一键校验代码规范 + 全部 64 项单元与集成测试
make check

# 2. 对照 TorchTitan deepseek_v4 分支运行单机动态追踪 + 双 Roofline + ActivationStore + TCO 直通评估
PYTHONPATH=src python3 -m llm_act_offload_quant trace-dsv4 \
  --flavor deepseek_v4_pro --num-nodes 32 --compute-dtype fp8 \
  --strategy ddr_offload_fp8 --remat-policy default_w13_recomp \
  --evaluate-tco --export-chrome-trace /tmp/ds_v4_pro_3stream.json

# 3. 动态 Trace vs 解析器 FSDPAnalyzer MAE/MAPE 校验，或跨多卡规模/负载拟合标定曲线
PYTHONPATH=src python3 -m llm_act_offload_quant validate \
  --model deepseek_v4_pro --framework fsdp --num-nodes 32 --tp 4 --cp 1 --ep 32
PYTHONPATH=src python3 -m llm_act_offload_quant validate \
  --model deepseek_v4_pro --framework fsdp --compute-dtype fp8 \
  --calibrate --node-counts 1,8,32,128 --seq-lens 4096,32768 --skew-factors 1.0,1.25

# 4. 运行六大前沿模型全量收益/成本/框架/DDR 介质矩阵基准
make bench

# 5. 激活重计算 vs 激活卸载 TCO/ROI 全策略对比
PYTHONPATH=src python3 -m llm_act_offload_quant compare-strategies \
  --model deepseek_v4_pro --framework megatron --tokens-t 15
```

---

## 工程规范与开发命令

- `make lint`：运行 `ruff check src tests scripts` 静态检查
- `make test-unit`：运行全部镜像单元测试（`tests/unit/`）
- `make test-integration`：运行端到端 CLI 与配置资产集成测试（`tests/integration/`）
- `make check`：完整执行 Lint + 全量测试（与 `.github/workflows/ci.yml` 保持一致）

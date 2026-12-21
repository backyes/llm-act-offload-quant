# `llm-act-offload-quant`

**面向大模型训练激活卸载（HBM → DDR）与激活重计算（AC）的数学建模、7 维 DDR 介质特性量化与 TCO/ROI 分析引擎**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests: 30 Passed](https://img.shields.io/badge/tests-30%20passed-brightgreen.svg)](#测试与代码规范)
[![Lint: Ruff Clean](https://img.shields.io/badge/lint-ruff%20clean-brightgreen.svg)](#测试与代码规范)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](pyproject.toml)

---

## 核心特性

- **纯数学物理建模（无需 GPU 仿真）**：直接依据模型结构数据特征、并行拓扑与硬件物理参数进行解析推导，毫秒级输出精确量化指标。
- **2026 前沿大模型架构深度支持**：
  - **Kimi-K3**（2.8T/104B，69 KDA 线性注意力 + 24 Gated MLA，896E top-16 LatentMoE，AttnRes 跨深度残差）
  - **DeepSeek-V4 Pro / V4 / V4 Flash**（1.6T/552B/284B，CSA+HCA 稀疏共享 KV 注意力，**`mHC=4` 四路残差超连接**）
  - **GLM-5.3 & GLM-5.4**（753B MoE + MLA/DSA/IndexShare，**GLM-5.4 Loop Transformer：78 物理层 → 106 等效层**）
- **三大主流分布式训练架构全覆盖**：
  - **Megatron-LM**（TP + SP + PP [1F1B / Interleaved / GPipe / ZeroBubble-H2] + CP + EP + DistOpt）
  - **PyTorch FSDP / TorchTitan**（FSDP2 / HSDP2 `FULL_SHARD` / `SHARD_GRAD_OP` / `HYBRID_SHARD` + Composable 4D + CPUOffload 争用）
  - **DeepSpeed**（ZeRO-1/2/3 + Ulysses SP + `cpu_checkpointing` + ZeRO-Offload / CPU-Adam 带宽争用）
- **激活重计算 vs. 激活卸载系统收益与新增成本 TCO/ROI 引擎**：对比 `no_opt`、`full_ac`、`selective_ac`、`ddr_offload_bf16`、`ddr_offload_fp8`、`hybrid_sac_offload`，精确拆解 GPU 算力净节省、DDR 扩容 CAPEX、功耗散热 OPEX、RAS 风险与隐性 DMA Stall 成本。
- **HuggingFace & TorchTitan 生态兼容**：原生支持导入标准 HuggingFace `config.json`（含嵌套 `text_config`）与 PyTorch TorchTitan TOML/dict 训练配置。

---

## 软件架构与文档目录

严格遵循「总体设计 → 模块设计 → 模块编码 → 独立单元测试 → 详细设计说明书 → 量化分析报告」的大型软件工程规范：

```text
llm-act-offload-quant/
├── docs/
│   ├── 01_overall_and_module_design.md       # 总体设计方案与 7 大模块接口设计（先行文档）
│   ├── 02_detailed_source_design.md          # 关键源代码模块行级详细设计说明书
│   └── 03_frontier_models_analysis_report.md # 六大前沿模型收益/新增成本/DDR特性实测分析报告
├── src/llm_act_offload_quant/
│   ├── models.py                             # 领域数据契约与输入强校验
│   ├── memory_compute.py                     # 参数/激活/FLOPs/通信物理建模引擎
│   ├── architectures.py                      # FSDP / Megatron-LM / DeepSpeed 架构分析器
│   ├── ddr_evaluator.py                      # 7 维 DDR 介质特性评估与 6 档介质选型矩阵
│   ├── cost_benefit.py                       # 重计算 vs 卸载系统收益与 CAPEX/OPEX/TCO/ROI 引擎
│   ├── hf_torchtitan_adapter.py              # HuggingFace config.json 与 TorchTitan 配置适配器
│   ├── presets.py                            # Kimi-K3 / DeepSeek-V4* / GLM-5.3/5.4 / 硬件与价格基线
│   └── cli.py                                # 命令行量化分析工具
├── tests/                                    # 每模块配套独立单元测试（共 8 个测试文件，30 项用例）
└── scripts/
    └── generate_frontier_benchmarks.py       # 一键复现全量前沿模型对比基准脚本
```

---

## 快速开始

### 1. 运行六大前沿模型全量对比基准
```bash
python3 scripts/generate_frontier_benchmarks.py
```

### 2. CLI 常用命令
```bash
# 单场景 7 维 DDR 特性需求报告（支持 JSON 导出）
PYTHONPATH=src python3 -m llm_act_offload_quant analyze \
  --model glm_54 --framework megatron --strategy ddr_offload_fp8 --seq-len 32768

# 激活重计算 vs 激活卸载 TCO / ROI 全面对比
PYTHONPATH=src python3 -m llm_act_offload_quant compare-strategies \
  --model deepseek_v4_pro --framework megatron --tokens-t 15

# FSDP (TorchTitan) vs Megatron-LM vs DeepSpeed 横向对比
PYTHONPATH=src python3 -m llm_act_offload_quant compare-frameworks \
  --model kimi_k3 --strategy ddr_offload_fp8

# 6 档 DDR / 互连介质选型适配矩阵
PYTHONPATH=src python3 -m llm_act_offload_quant matrix \
  --model deepseek_v4_pro --framework megatron --strategy ddr_offload_bf16

# 序列长度 / Micro-Batch / 卸载比例敏感性扫描
PYTHONPATH=src python3 -m llm_act_offload_quant sweep \
  --model glm_54 --param seq_len --values 8192,16384,32768,65536,131072

# 直接解析任意 HuggingFace config.json 进行量化建模
PYTHONPATH=src python3 -m llm_act_offload_quant analyze \
  --hf-config /path/to/config.json --framework fsdp --strategy ddr_offload_fp8
```

---

## 测试与代码规范

```bash
# 全量运行每模块独立单元测试
PYTHONPATH=src pytest -v tests

# 代码规范静态检查（Ruff）
ruff check src tests
```

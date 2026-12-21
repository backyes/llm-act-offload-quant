# 关键源代码模块详细设计说明书（Detailed Source Design）

本文档对应重构后的企业级领域分层代码库 `src/llm_act_offload_quant/`，涵盖 **7 大核心子包（`core/`、`modeling/`、`distributed/`、`evaluation/`、`adapters/`、`catalog/`、`cli/`）** 的模块依赖拓扑、数据结构契约、数学算法实现与扩展点设计。

---

## 0. 子包单向依赖架构（Acyclic Layered Dependency Graph）

```mermaid
flowchart LR
    CORE["core/<br/>schemas.py + constants.py"]
    MOD["modeling/<br/>params_flops / activations / communication"]
    DIST["distributed/<br/>base + fsdp/megatron/deepspeed + registry"]
    EVAL["evaluation/<br/>ddr_media.py + cost_benefit.py"]
    ADPT["adapters/<br/>huggingface.py + torchtitan.py"]
    CAT["catalog/<br/>models / hardware / topologies"]
    CLI["cli/<br/>formatting.py + main.py"]

    CORE --> MOD --> DIST --> EVAL --> CLI
    CORE --> ADPT --> CLI
    CORE --> CAT --> CLI
    DIST --> CLI
```

> **设计约束**：严格禁止底层子包反向导入上层子包；顶层 `__init__.py` 作为唯一公共 API Facade，对外屏蔽内部重构细节。

---

## 1. `core/` 子包 — 领域数据契约与常量

- **[constants.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/core/constants.py)**：统一管理字节换算（`GIB`, `GB`, `MB`）、服务器标准 DDR 容量档位表 `STANDARD_NODE_DDR_TIERS_GB` 与目标模型列表 `FRONTIER_MODEL_KEYS`。
- **[schemas.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/core/schemas.py)**：
  - **`ModelConfig`**：原生表达 2026 前沿模型特征字段：`attention_type`（`gqa`/`mla`/`mla_dsa`/`csa_hca_mqa`/`hybrid_kda_mla`）、`hc_mult`（DeepSeek-V4 `mHC=4`）、`attn_res_block_size`（Kimi-K3 `AttnRes=12`）、`loop_layers`/`loop_iterations`（GLM-5.4 Loop Transformer `28×2` → `effective_num_layers=106`）、`routed_expert_hidden_size`（Kimi-K3 LatentMoE `3584`）。
  - **`HardwareConfig`**：精确区分理论峰值带宽与读/写/混合读写持续有效效率（`ddr_read_eff`, `ddr_write_eff`, `ddr_mixed_rw_eff`）。
  - **`DistributedConfig`**：通过 `activation_strategy` 自动解析 `resolved_offload_enabled`、`resolved_granularity` 和 `resolved_offload_dtype_bytes`，并在 `resolve_dp(total_gpus)` 中强校验并行度守恒。
  - **`CostConfig`**：定义 GPU-hr 单价、DDR 扩容单价、DIMM 增量功耗、PUE、电价、3 年有效折旧工时与 PB 级 DDR 集群 RAS 停机风险系数。

---

## 2. `modeling/` 子包 — 纯数学特征物理建模引擎

无需任何真实 GPU 仿真，直接基于模型结构特征进行闭合解析推导：

1. **[params_flops.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/modeling/params_flops.py)**：
   - `compute_model_params(model)`：物理总参数量 $\Psi_{\text{total}}$ 按 `num_layers` 计算；等效激活参数 $\Psi_{\text{active}}$ 对 Loop Transformer 叠加循环层计算量，实现权重显存与算力的严格解耦。
   - `compute_layer_flops_per_rank(model, dist)`：区分稠密 $O(s^2)$、稀疏 CSA/HCA/DSA $O(s \cdot w_{\text{sparse}})$ 与线性 KDA $O(s \cdot d_{\text{head}}^2)$ 注意力 FLOPs，防止超长序列下高估计算掩盖窗口。
2. **[activations.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/modeling/activations.py)**：
   - `compute_layer_activations(model, dist)`：将单层激活拆解为 Norm/Residual（乘以 `2*hc_mult + 2`）、AttnRes、Attention、MLP/MoE（按 $k \cdot CF + N_{\text{shared}}$ 放大）、MoE Routing 五大分项；再按 6 种策略投影出 `saved_after_recomp_bytes`、`offloadable_bytes`、`recompute_bwd_flops_ratio` 与 FP8 量化开销 `quant_overhead_ratio`。
3. **[communication.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/modeling/communication.py)**：
   - `estimate_layer_comm_time_ms` & `compute_layer_times_ms`：分别建模 TP/SP、CP Ring / Ulysses All-to-All、MoE EP All-to-All 的非掩盖暴露通信耗时，自动根据通信组规模切换节点内 NVLink 与跨节点 RDMA 带宽。

---

## 3. `distributed/` 子包 — Strategy + Registry 可插拔架构分析器

- **[base.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/distributed/base.py)**：定义抽象策略接口 `BaseDistributedAnalyzer` 及公共数学组件（`compute_pp_inflight_and_bubble` 精确给出 `1f1b`、`interleaved_1f1b`、`gpipe`、`zerobubble_h2` 的 Stage-0 峰值在途微批等效数；`sharded_param_count_per_rank` 精确区分 Expert 与 Non-Expert 参数切分）。
- **[fsdp.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/distributed/fsdp.py)**：`FSDPAnalyzer` 覆盖 PyTorch FSDP1/FSDP2/HSDP2（TorchTitan），建模非切分预取缓冲、AllGather/ReduceScatter 暴露窗口及 `fsdp_cpu_offload` 与激活卸载的并发总线争用。
- **[megatron.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/distributed/megatron.py)**：`MegatronAnalyzer` 建模 3D/4D/5D 并行 + Distributed Optimizer，显式分离物理权重切分与有效循环层激活切分。
- **[deepspeed.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/distributed/deepspeed.py)**：`DeepSpeedAnalyzer` 建模 ZeRO-1/2/3、Ulysses SP、`ds_cpu_checkpointing` 及 `zero_offload_optimizer`/`param` 触发的 CPU-Adam DDR 混合读写带宽瓶颈。
- **[registry.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/distributed/registry.py)**：提供 `ANALYZER_REGISTRY`、`register_analyzer`、`get_analyzer` 与 `analyze_architecture` 统一分发，支持零入侵扩展新框架插件。

---

## 4. `evaluation/` 子包 — 7 维 DDR 介质评估与 TCO/ROI 引擎

- **[ddr_media.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/evaluation/ddr_media.py)**：
  - `evaluate_ddr_requirements` 实现 6 态瓶颈归因优先级决策树：`HBM_OOM` → `DDR_CAPACITY_BOUND` → `PCIE_INTERCONNECT_BOUND` / `DDR_WRITE_BW_BOUND` → `CPU_ADAM_DDR_BW_BOUND` → `COMPUTE_BOUND_OK`。
  - 量化前向写/反向读非对称比、DMA 块粒度与 OPS/s、最小预取深度、P99 尾延迟容限、NUMA 通道均衡度、日写入量 `TBW/day`、热节流风险等级及集群级 RAS 纠错等级。
  - `evaluate_media_matrix` 固定 GPU 集群横向评测 6 档 DDR+互连介质（DDR5-4800/5600/6400、MRDIMM-8800+PCIe6、CXL 3.0 Pool、NVLink-C2C LPDDR5X）。
- **[cost_benefit.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/evaluation/cost_benefit.py)**：
  - `evaluate_strategy_tco` 采用 `auto_provision_ddr=True` 自动补齐节点 DDR 容量后再核算 CAPEX/OPEX，精确拆解 `gpu_compute_cost_usd`、`ddr_capex_amortized_usd`、`interconnect_capex_amortized_usd`、`ddr_power_opex_usd`、`ras_downtime_cost_usd`、`stall_hidden_cost_usd` 与 `recompute_compute_cost_usd`。
  - `compare_recomp_vs_offload` 一键对比 6 种激活策略并输出最优 TCO 策略、最高吞吐策略与 ROI 盈亏分析。

---

## 5. `adapters/`、`catalog/` 与 `cli/` 子包

- **[adapters/huggingface.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/adapters/huggingface.py)**：兼容扁平及多模态嵌套 `text_config` 的 HuggingFace `config.json` 双向转换器。
- **[adapters/torchtitan.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/adapters/torchtitan.py)**：使用 Python 标准库 `tomllib` 直接解析 TorchTitan `.toml` 清单（`[parallelism]` / `[activation_checkpoint]` / `[float8]`）并支持反向导出 TOML 片段。
- **[catalog/](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/catalog/__init__.py)**：按 `models.py` / `hardware.py` / `topologies.py` 分离管理 2026 前沿模型、硬件节点与拓扑基线。
- **[cli/](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/cli/__init__.py)**：分离 `formatting.py`（表格/报告渲染）与 `main.py`（子命令路由），支持 `--hf-config` 与 `--torchtitan-config` 直接驱动端到端量化分析。

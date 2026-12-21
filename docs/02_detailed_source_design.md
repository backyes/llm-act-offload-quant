# 关键源代码模块详细设计说明书（Detailed Source Design）

本文档对应仓库 `llm-act-offload-quant` 中 6 个关键核心源代码模块的详细设计，涵盖数据结构契约、核心数学公式与源码行级映射、分支状态机、边界条件处理以及 HuggingFace / TorchTitan 生态适配机制。

---

## 1. 模块一：`src/llm_act_offload_quant/models.py` — 领域数据契约与配置校验

### 1.1 设计目标
采用纯标准库 `@dataclass` 构建无副作用、强类型、自带 `__post_init__` 快速失败校验（Fail-Fast Validation）的领域模型，解耦物理参数建模与计算引擎。

### 1.2 核心类与派生属性设计

1. **`ModelConfig`**（[models.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/models.py#L43-L116)）：
   - **架构扩展字段**：
     - `attention_type`: 支持 `"gqa" | "mla" | "mla_dsa" | "csa_hca_mqa" | "hybrid_kda_mla"`，精确刻画 2026 前沿模型的稀疏/线性/低秩注意力。
     - `hc_mult`：Manifold-Constrained Hyper-Connections 并行残差流数量（DeepSeek-V4 为 `4`）。
     - `attn_res_block_size`：跨深度注意力残差块大小（Kimi-K3 为 `12`）。
     - `loop_layers` / `loop_iterations`：Loop Transformer 权重共享循环配置（GLM-5.4 为 `28` 层 × `2` 次）。
     - `routed_expert_hidden_size`：LatentMoE 路由隐空间维度（Kimi-K3 为 `3584`）。
   - **派生属性**：
     - `effective_num_layers`: $L_{\text{eff}} = L_{\text{phys}} + L_{\text{loop}} \cdot (k_{\text{loop}} - 1)$。
     - `loop_activation_multiplier`: $L_{\text{eff}} / L_{\text{phys}}$（GLM-5.4 为 $106/78 \approx 1.359\times$）。

2. **`HardwareConfig`**（[models.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/models.py#L119-L189)）：
   - 精确区分 **理论峰值 DDR 带宽** 与 **读写非对称有效带宽**：
     - $\text{BW}_{\text{peak,sock}} = N_{\text{ch}} \times \text{MT/s} \times 8 / 1000$（GB/s）
     - $\text{BW}_{\text{eff,write}} = \text{BW}_{\text{peak,node}} \times \eta_{\text{write}}$（典型 0.65，CXL 0.52）
     - $\text{BW}_{\text{eff,read}} = \text{BW}_{\text{peak,node}} \times \eta_{\text{read}}$（典型 0.78，CXL 0.68）
     - $\text{BW}_{\text{eff,mixed}} = \text{BW}_{\text{peak,node}} \times \eta_{\text{mixed}}$（反映 $t_{\text{WTR}}/t_{\text{RTW}}$ 总线换向损耗）

3. **`DistributedConfig`**（[models.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/models.py#L192-L280)）：
   - **统一策略路由**：通过 `activation_strategy` 自动解析 `resolved_offload_enabled`、`resolved_granularity` 与 `resolved_offload_dtype_bytes`（支持手动覆写）。
   - **并行度守恒校验**：`resolve_dp(total_gpus)` 强制验证 $DP \times TP \times PP \times CP_{\text{eff}} = N_{\text{GPU}}$，不整除立即抛出 `ValueError`。

---

## 2. 模块二：`src/llm_act_offload_quant/memory_compute.py` — 数学物理引擎

### 2.1 参数量精确计算 (`compute_model_params`)
位于 [memory_compute.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/memory_compute.py#L75-L132)：
- **物理总参数 $\Psi_{\text{total}}$**：按注意力类型（CSA+HCA 低秩 Q/O + MQA、MLA、KDA+MLA 混合、GQA）+ Dense 层与 MoE 层（含 LatentMoE 双向投影 $2 h h_{\text{lat}}$ 与 Shared Experts）+ 词表/LM Head 精确求和。
- **等效激活参数 $\Psi_{\text{active}}$**：对 Loop Transformer（GLM-5.4）额外叠加 $(L_{\text{eff}} - L_{\text{phys}}) \cdot \bar{\Psi}_{\text{active,layer}}$，使物理权重显存（按 $\Psi_{\text{total}}$）与算力消耗（按 $\Psi_{\text{active}}$）严格解耦。

### 2.2 逐层激活字节拆解 (`compute_layer_activations`)
位于 [memory_compute.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/memory_compute.py#L135-L261)，将单层单微批激活拆分为 **5 大正交分量**：
$$V_{\text{layer}} = V_{\text{norm\_res}} + V_{\text{attn\_res}} + V_{\text{attn}} + V_{\text{mlp}} + V_{\text{moe\_route}}$$

1. **Norm 与残差流（含 mHC 放大）**：
   $$V_{\text{norm\_res}} = (2 \cdot \text{hc\_mult} + 2) \cdot \frac{b \cdot s_{\text{local}} \cdot h \cdot d_t}{\text{sp\_div}}$$
   - 其中 $\text{sp\_div} = TP$（开启 SP 时）或 $1$（未开 SP 时）。当 `hc_mult=4`（DeepSeek-V4）时，系数从 $4$ 增至 $10$（$2.5\times$）。
2. **跨深度注意力残差（AttnRes）**：`attn_res_block_size > 0` 时增加 $1.5 \cdot b \cdot s_{\text{local}} \cdot h \cdot d_t / \text{sp\_div}$。
3. **注意力保存张量**：
   - `csa_hca_mqa`：低秩 $c_q, c_o$ + $Q, O$ + 共享单头 $K, V$ + FP32 LSE。
   - `mla / mla_dsa`：压缩潜向量 $c_q, c_{kv}$ + $Q, O$ + LSE。
   - `hybrid_kda_mla`：按 `linear_attn_ratio` 加权平均 KDA 分块 Delta 状态（$4.5 \cdot n_q d_{\text{head}}$）与 Gated MLA 状态。
4. **MLP / LatentMoE 激活**：
   - SwiGLU/SiTU 保存 3 份中间张量（gate, up, gate*up），MoE 按 $k \cdot CF + N_{\text{shared}}$ 放大，并在 `routed_expert_hidden_size` 潜空间计算 Dispatch 输入。
5. **策略映射与压缩**：
   - `full_ac`：仅保留层输入边界 $\text{hc\_mult} \cdot b s_{\text{local}} h d_t / \text{sp\_div}$，附加 `recompute_bwd_flops_ratio = 0.50`。
   - `selective_ac`：保留 Norm + AttnRes + 30% Attn + 45% MLP + 50% Routing，附加 `recompute_bwd_flops_ratio = 0.16`。
   - `ddr_offload_fp8`：压缩比 $0.5\times$，附加量化/反量化计算开销 `quant_overhead_ratio = 0.025`。

### 2.3 层级 FLOPs 与通信时间窗口 (`compute_layer_flops_per_rank` & `compute_layer_times_ms`)
位于 [memory_compute.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/memory_compute.py#L264-L386)：
- 线性 GEMM 前向 $2 b s \Psi_{\text{active,layer}}$，反向 $4 b s \Psi_{\text{active,layer}}$。
- 注意力核心 FLOPs 精确区分：
  - 稀疏注意力（CSA/HCA/DSA）：$O(b \cdot s \cdot w_{\text{sparse}} \cdot q_{\text{dim}})$，避免 32K–1M 序列下错误按 $O(s^2)$ 虚高估计计算窗口。
  - 线性注意力（KDA）：$O(4 b s n_q d_{\text{head}}^2)$。
- 集合通信暴露时间：分别建模 TP/SP（35% 暴露）、CP Ring（15–20% 暴露）/ Ulysses All-to-All（65% 暴露）、MoE EP All-to-All（45% 暴露），自动按通信组是否跨节点（`group_size <= gpus_per_node`）切换 NVLink vs RDMA 带宽。

---

## 3. 模块三：`src/llm_act_offload_quant/architectures.py` — 三大分布式架构适配器

### 3.1 流水线在途微批与气泡引擎 (`_compute_pp_inflight_and_bubble`)
位于 [architectures.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/architectures.py#L31-L72)，精确给出 Stage 0 峰值在途微批等效倍数：

| 流水线调度 | 峰值在途微批等效数（Stage 0） | 流水线气泡比例 | DDR 流量形态 |
| :--- | :---: | :---: | :--- |
| `1f1b` | $\min(M, PP)$ | $\frac{PP-1}{M+PP-1}$ | Warmup 纯写 → Steady 交替读写 → Cooldown 纯读 |
| `interleaved_1f1b` ($v$) | $\frac{\min(Mv, 2(PP-1)+(v-1)PP+1)}{v}$ | $\frac{(PP-1)/v}{M+(PP-1)/v}$ | 气泡缩减 $v\times$，但 DDR 峰值容量扩大 $(1 + \frac{PP-1}{PP \cdot v})\times$ |
| `gpipe` | $M$ | $\frac{PP-1}{M+PP-1}$ | 极高突发 DDR 容量（全 $M$ 微批滞留） |
| `zerobubble_h2` | $\min(M, 2 \cdot PP)$ | $\approx 2\%$ | 气泡近零，DDR 峰值容量为 1F1B 的 **$2\times$** |

### 3.2 三大框架核心建模差异

1. **`analyze_fsdp`**（[architectures.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/architectures.py#L100-L246)，同步兼容 **TorchTitan FSDP2 / HSDP2**）：
   - 按 `FULL_SHARD` / `HYBRID_SHARD` / `SHARD_GRAD_OP` 切分权重/梯度/优化器，保留 `fsdp_prefetch_units`（默认 2 层）非切分预取缓冲。
   - 计入每层 AllGather / ReduceScatter 暴露耗时（25% 暴露）。
   - 开启 `fsdp_cpu_offload=True` 时，量化 sharded params H2D 与 sharded grads D2H 对 PCIe/DDR 的并发争用，以及 CPU-Adam 每参数 28B 读写流量。
2. **`analyze_megatron`**（[architectures.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/architectures.py#L249-L368)）：
   - 权重 BF16（2B）+ FP32 Main Grad（4B）+ Distributed Optimizer 切分优化器状态（12B / DP_opt）。
   - 显式分离 **物理层权重切分**（`num_layers / PP`）与 **有效层激活/计算切分**（`effective_num_layers / PP`），精确支持 GLM-5.4 Loop Transformer。
3. **`analyze_deepspeed`**（[architectures.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/architectures.py#L371-L502)）：
   - 完整支持 ZeRO Stage 1/2/3、Ulysses SP（`ulysses_sp_size` 映射为 All-to-All CP）、`ds_cpu_checkpointing`。
   - 开启 `zero_offload_optimizer` / `zero_offload_param` 时，叠加参数/梯度卸载带宽与 CPU-Adam 同步步骤延迟。

---

## 4. 模块四：`src/llm_act_offload_quant/ddr_evaluator.py` — 7 维 DDR 介质评估与瓶颈状态机

位于 [ddr_evaluator.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/ddr_evaluator.py#L43-L282)：

### 4.1 瓶颈归因优先级决策树
```mermaid
flowchart TD
    S["Input: ArchitectureAnalysisResult + HardwareConfig"] --> C1{"HBM Peak <= GPU HBM?"}
    C1 -- No --> B1["HBM_OOM"]
    C1 -- Yes --> C2{"Req Node DDR <= Node DDR Cap?"}
    C2 -- No --> B2["DDR_CAPACITY_BOUND"]
    C2 -- Yes --> C3{"Fwd/Bwd DMA Stall > 0.01ms?"}
    C3 -- Yes --> C4{"PCIe Eff BW < DDR Write Share/GPU?"}
    C4 -- Yes --> B3["PCIE_INTERCONNECT_BOUND"]
    C4 -- No --> B4["DDR_WRITE_BW_BOUND"]
    C3 -- No --> C5{"CPU-Adam Time > 5% Base Step?"}
    C5 -- Yes --> B5["CPU_ADAM_DDR_BW_BOUND"]
    C5 -- No --> B6["COMPUTE_BOUND_OK (Zero-Stall Overlap)"]
```

### 4.2 关键物理公式实现
- **零气泡掩盖带宽**：$BW_{\text{D2H,req}} = \frac{V_{\text{offload,layer}}}{T_{\text{fwd,window}} \cdot \eta_{\text{overlap}}}$；前向写带宽与反向读带宽的非对称比 $\text{RW\_Asym} = BW_{\text{D2H}} / BW_{\text{H2D}} \approx 1.8\text{–}2.1\times$。
- **DMA 暴露停顿**：$T_{\text{stall,fwd}} = \max(0, \frac{V_{\text{offload,layer}}}{BW_{\text{eff,D2H}}} + L_{\text{DMA\_jitter}} - T_{\text{fwd,window}} \cdot \eta_{\text{overlap}})$。
- **耐久性与热风险**：计算单节点持续写入速率 $\text{TBW/day} = \frac{BW_{\text{sustained,write}} \times 86400}{1000}$，并依据 DDR 写占空比（`<35%` LOW / `35–65%` MEDIUM / `>=65%` HIGH）预警 >85℃ `2x Refresh` 带宽降频风险。
- **集群级 RAS 分级**：按集群总 DDR 容量（`<64 TB` SECDED / `64–500 TB` SDDC Chipkill + Soft PPR / `>=500 TB` Chipkill + Patrol Scrubbing + Hard/Soft PPR + Poison Containment）自动定级。

---

## 5. 模块五：`src/llm_act_offload_quant/cost_benefit.py` — 收益与新增成本量化引擎

位于 [cost_benefit.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/cost_benefit.py#L44-L202)：
- **自动容量配平（`auto_provision_ddr=True`）**：确保在对比 TCO 时，卸载方案按 `recommended_node_ddr_gb` 足额计入扩容 DDR CAPEX 与新增 DIMM 功耗，杜绝“低估硬件投入”的失真对比。
- **完整新增成本拆解**：
  1. `ddr_capex_amortized_usd`：仅对超出 `baseline_node_ddr_gb`（默认 1024 GB/节点）的增量容量按 3 年有效生命周期折旧摊销。
  2. `interconnect_capex_amortized_usd`：PCIe6 / CXL3 / C2C 平台溢价折旧摊销。
  3. `ddr_power_opex_usd`：新增 DIMM 满载功耗 + 存量 DIMM 持续写入动态功耗增额，乘以 PUE 与电价。
  4. `ras_downtime_cost_usd`：按新增集群 PB 级 DDR 容量引入的故障恢复停机风险折算。
  5. `stall_hidden_cost_usd` 与 `recompute_compute_cost_usd`：从 `gpu_compute_cost_usd` 中精确剥离“未掩盖 DMA Stall 浪费的算力钱”与“重计算浪费的算力钱”，直观呈现两者博弈！

---

## 6. 模块六：`src/llm_act_offload_quant/hf_torchtitan_adapter.py` — HF 与 TorchTitan 生态适配

位于 [hf_torchtitan_adapter.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/hf_torchtitan_adapter.py#L27-L234)：
- **HuggingFace 双向兼容**：
  - `model_config_from_hf_dict` / `model_config_from_hf_json` 自动识别扁平配置与多模态嵌套 `text_config`（如 `KimiK3Config`），自动映射 `model_type`、MoE 字段别名（`n_routed_experts`/`num_experts`/`num_local_experts`）、低秩注意力和 mHC/Loop 字段。
  - `model_config_to_hf_dict` 支持零信息损失回导标准 HF `config.json`。
- **TorchTitan 原生配置映射**：
  - `distributed_config_from_torchtitan_dict` 解析 `[parallelism]`（FSDP2 `data_parallel_shard_degree`、HSDP2 `data_parallel_replicate_degree`、TP/CP/PP/EP）、`[activation_checkpoint]`（`mode` + `enable_offloading`）和 `[float8]`，直接驱动数学建模引擎并支持导出标准 TorchTitan TOML 片段（`distributed_config_to_torchtitan_toml`）。

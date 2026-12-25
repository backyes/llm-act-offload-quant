# 前沿大模型激活重计算 vs. HBM→DDR 激活卸载：系统收益、新增成本组成与 DDR 介质负载特性量化分析报告

> **版本对齐**：`v1.5.0`（已对齐 PyTorch TorchTitan 上游 `deepseek_v4` 模型分支、Dual Roofline、ActivationStore 三流时序仿真与跨芯片/跨并行/逐层自适应重算-卸载联合优化器）  
> **分析对象**：Kimi-K3 (2.78T/105B)、DeepSeek-V4 Pro (1.57T/50B)、DeepSeek-V4 (519B/19B)、DeepSeek-V4 Flash (284B/14B)、GLM-5.3 (737B/35B)、GLM-5.4 (737B Loop-106L)  
> **覆盖训练框架**：Megatron-LM (3D/4D/5D)、PyTorch FSDP / TorchTitan (FSDP2+TP+CP+EP + `ActivationStore`)、DeepSpeed (ZeRO-3 + Ulysses SP + ZeRO-Offload)  
> **基准集群**：256×NVIDIA H200-141GB（32 节点 × 8 卡，PCIe Gen5 x16 54 GB/s，双路 12 通道 DDR5-6400 2048 GB/节点；同时横向对比 H100-80G、B200-192G PCIe6+MRDIMM-8800、GB200 NVLink-C2C+LPDDR5X 与 CXL 3.0 Pool），训练预算 **15T Tokens**，序列长度 **32,768**，Global Batch Size = **1024**，GPU 单价 \$3.40/GPU-hr（H200）/ \$4.80/GPU-hr（B200），基线标配 DDR = 1024 GB/节点，扩容 DDR5-6400 单价 \$9.5/GB（3 年折旧）。  
> **复现命令**：`python3 scripts/generate_frontier_benchmarks.py` 或 `act-offload-quant optimize-offload --matrix`

---

## 一、核心结论总览（Executive Summary）

1. **激活卸载并非无条件优于激活重计算，其胜负由「激活-算力比（Activation-to-FLOPs Ratio）」决定**：
   - **重算力/大模型（Kimi-K3、DeepSeek-V4 Pro、DeepSeek-V4、GLM-5.3、GLM-5.4）**：单层前向计算窗口充足，**FP8（或 BF16）激活卸载至 DDR 可实现 100% 异步掩盖**，相对 Full AC 带来 **+1.0–2.8 pp MFU 提升**，15T Tokens 训练总成本净省 **\$1.25M–\$6.11M（7.8%–12.0% TCO 降幅）**，新增 DDR/功耗/RAS 投资回报率高达 **10.9×–581.6×**。
   - **轻量激活 + 高残差流 + 极简稀疏注意力模型（DeepSeek-V4 Flash，仅 13.7B 激活参数，但 `mHC=4` 四路残差流 + 2 层 SWA / 21 层 CSA / 20 层 HCA）**：若采用**全层统一卸载（All-Offload）**，Megatron-LM 下 BF16 需 **277.7 GB/s/GPU**（FP8 仍需 **135.9 GB/s/GPU**），远超 PCIe Gen5（54 GB/s）上限而严重倒挂；但通过**第七章自适应逐层重算/卸载混合策略**，依然可以在 PCIe5/PCIe6 平台上大幅反超纯 Full AC 与纯全卸载！
2. **FP8 激活压缩卸载是 2026 前沿模型在 PCIe Gen5 平台上的“黄金甜点”**：
   - 将卸载精度从 BF16 压缩至 FP8（含 TorchTitan `Float8Blockwise128` 1.03125 B/elem 块级缩放），**DDR 净容量与 D2H 写带宽需求近乎减半（~0.5×）**，仅增加 ~2.5% 量化开销，却能：
     - 将 **DeepSeek-V4 Pro**（对齐 TorchTitan 上游 61L 稀疏注意力 `31 HCA + 30 CSA` 后，单层计算时间缩短，BF16 带宽需求达 **78.7 GB/s/GPU**、`PCIE_INTERCONNECT_BOUND`、\$4.47M Stall）彻底解放为 **100% 无气泡掩盖（39.0 GB/s/GPU）**，节点 DDR 落回 1024 GB 标配内（\$0 扩容 CAPEX），净省 **\$3.15M（-12.0%）**；
     - 将 **Kimi-K3** 的节点 DDR 扩容从 3072 GB 压降至 1536 GB，DDR CAPEX 从 \$1.49M 骤降至 **\$377.2K**，净省 **\$6.11M（-11.4%）**；
     - 将 **GLM-5.4（Loop Transformer）** 因 28 层双循环多出的 +35.9% 激活完全吸收在 1024 GB 标配内存内（641 GB 需求），净省 **\$2.76M（-7.8%）**。
3. **新增成本组成揭示一个反直觉的工程真相**：
   - 当卸载能被计算掩盖时，**DDR 硬件 CAPEX + 功耗 OPEX + RAS 停机风险合计仅占总训练 TCO 的 0.02%–1.5%**；**真正决定卸载成败的最大成本项不是 DDR 采购价，而是带宽不足导致的「DMA Stall 隐性算力成本（StallCost）」**。
4. **访存颗粒大小与负载动态特性决定物理层选型与内存池架构**：
   - **宏/微双层极端宽谱粒度**：单个 Transformer 层组（`_OffloadGroup`）卸载体积达 **0.4–5.2 GB**，内部单张量跨度横跨 **4 个数量级（32 KB RMSNorm `rstd` → 1.45 GB `moe_dispatched_tokens`）**；**79%–98% 的卸载字节集中在 `>= 64 MB` 的超大连续张量中**，属于典型的超大块顺序流式写 + 滞后读负载。
   - **`< 1 MiB` 小张量过滤立竿见影**：TorchTitan `ActivationStore` 的 `_MIN_OFFLOAD_BYTES = 1 MiB` 策略将每步 **84–240 个** `< 1 MiB` 控制张量（总计仅 **3–33 MB**，占 HBM < 0.03%）留在 GPU，可将全节点 PCIe DMA 提交频率削减 **14%–22%**（如 DeepSeek-V4 Pro 从 `2,445 → 1,919 ops/s/node`），将 PCIe TLP/DMA 有效载荷效率稳定维持在 **95.0%–95.3%**。
   - **首次量化揭示「`Float8Blockwise128` × `_PinnedBufferPool` 2 的幂次悬崖（528 MiB → 1024 MiB 陷阱）」**：在 DeepSeek-V4 Pro 上，FP8 Blockwise128 的 `+3.125%` FP32 缩放因子将原本精确为 2 的幂次的张量（如 `attn_q`/`attn_out` 从 1024 MiB 变为 **528 MiB**）刚好推过 `512 MiB` 边界，被 `_PinnedBufferPool` 向上圆整回 **1024 MiB（1.94× 内部碎片）**，导致整体主机内存池放大倍数从 BF16 的 **1.27×** 反升至 FP8 的 **1.53×**（节点 DDR 需求被推高至 3,177 GB → 4096 GB 档）。**通过分离 FP8 payload 与 FP32 scale 分配或采用 `1.25×` 细粒度 Slab 桶，可直接节省 ~28% 主机 Pinned DDR 容量。**
5. **跨芯片 × 跨并行 × 逐层自适应重算/卸载混合策略突破“非此即彼”的带宽墙（第七章新增）**：
   - 将**高计算密度层**（如 DeepSeek-V4 `csa_moe`、Kimi-K3 `MLA`、GLM-5.4 `dense`）优先卸载至 DDR，将**低计算密度层**（如 `swa_moe`、`hca_moe`、`kda_moe`）改为激活重算，并采用 **Bresenham 跨层交错排布**使重算层充当相邻卸载层的 **PCIe/DDR DMA 排空窗口（Drain Window）**，可在带宽受限平台上**同时击败 100% 全卸载与 100% 全重算**：
     - **DeepSeek-V4 Pro BF16 (H200 Megatron PP=4)**：`46.7%` 卸载（7/7 `csa_moe`）+ `53.3%` 重算（8/8 `hca_moe`）实现 **0.0 ms DMA Stall**，MFU 达 **17.59%**（相对全卸载 **+25.7%**，相对全重算 **+8.5%**），且节点 DDR 需求直降 **-48.9%**（`2,358 → 1,205 GB`）；
     - **DeepSeek-V4 Flash FP8 (H200 FSDP)**：彻底打破“PCIe5 不可卸载”定论——纯混合策略（`44%` 卸载 `csa_moe` + `56%` 重算 `swa/hca`）将 MFU 从 `26.26% / 29.38%` 推升至 **33.08%（+26.0% vs 全卸载，+12.6% vs 全重算）**；叠加 HBM 空闲余量协同（`37% Keep-HBM + 44% Offload + 19% Recomp`）后更达 **36.33% MFU（+38.4% / +23.7%）**；
     - **多芯片强适应性**：在 **H100-80GB** 上自动上调卸载比例防 OOM；在 **B200-192GB** 上针对算力/PCIe6 剪刀差与大 HBM 余量最高实现 **+69.7% vs 全卸载 / +24.7% vs 全重算**；在 **GB200 NVLink-C2C** 上平滑收敛至 `73%–100%` 卸载。

---

## 二、六大前沿模型：激活重计算 vs. 激活卸载系统收益全景对比

（Megatron-LM，256×H200-141GB，seq=32K，15T Tokens）

| 模型 | 总参/激活参 | 无优化 HBM | Full AC (MFU / TCO) | Selective AC (MFU / 可行性) | BF16 卸载 (MFU / 瓶颈) | FP8 卸载 (MFU / TCO) | Hybrid (SAC+Off) | 最优 TCO 策略 | 相对 Full AC 净省 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kimi-K3** | 2779B / 105B | 307 GB (OOM) | 18.2% / \$53.62M | 20.0% / OOM | **21.0%** / `COMPUTE_OK` | 20.8% / **\$47.51M** | 20.0% | **`ddr_offload_fp8`** | **-\$6.11M (-11.4%)** |
| **DeepSeek-V4 Pro** | 1573B / 50B | 256 GB (OOM) | 18.1% / \$26.34M | 19.8% / OOM | 17.4% / `PCIE_BOUND` | **20.5%** / **\$23.19M** | 19.8% | **`ddr_offload_fp8`** | **-\$3.15M (-12.0%)** |
| **DeepSeek-V4 (Mid)** | 519B / 19B | 148 GB (OOM) | 15.2% / \$12.32M | 16.5% / OK | 12.4% / `PCIE_BOUND` | **17.0%** / **\$11.07M** | 16.5% | **`ddr_offload_fp8`** | **-\$1.25M (-10.1%)** |
| **DeepSeek-V4 Flash** | 284B / 14B | 226 GB (OOM) | **32.0%** / **\$4.02M** | 38.0% / OOM | 13.5% / `PCIE_BOUND` | 25.5% / \$5.06M | 25.4% | **`full_ac`** | **\$0.00M (卸载倒挂)** |
| **GLM-5.3** | 737B / 35B | 151 GB (OOM) | 11.8% / \$26.06M | 12.5% / OK | **12.9%** / `COMPUTE_OK` | 12.8% / \$24.03M | 12.5% | **`ddr_offload_bf16`** | **-\$2.19M (-8.4%)** |
| **GLM-5.4 (Loop)** | 737B / 47B* | **182 GB** (OOM) | 11.8% / \$35.42M | 12.5% / OK | **12.9%** / `COMPUTE_OK` | 12.8% / **\$32.66M** | 12.5% | **`ddr_offload_fp8`** | **-\$2.76M (-7.8%)** |

> *注 1：DeepSeek-V4 Pro (`1573B/50B`, 61L: 31 HCA + 30 CSA, `o_lora_n_groups=16`, `n_hash_layers=3`) 与 DeepSeek-V4 Flash (`284B/14B`, 43L: 2 SWA + 21 CSA + 20 HCA, `o_lora_n_groups=8`) 已精确对齐 PyTorch TorchTitan 上游 `deepseek_v4` 模型分支参数。稀疏注意力（`window_size=128`, `index_topk=1024`）显著缩短了长序列注意力 FLOPs 窗口，使 BF16 卸载更易触碰 PCIe5 红线，进一步放大了 FP8 激活卸载的相对优势。*  
> *注 2：GLM-5.4 物理权重同 GLM-5.3（78 层），但中间 28 层循环执行 2 次（等效 106 层），激活显存较 GLM-5.3 暴增 **+35.9%**（151 GB → 182 GB），节点 BF16 DDR 需求从 913 GB 升至 1217 GB（跨过 1024 GB 标配门槛），使最优策略从 `ddr_offload_bf16` 切换为 `ddr_offload_fp8`。*

---

## 三、新增成本组成深度拆解（CAPEX + OPEX + RAS + 隐性 Stall）

下表精确拆解激活卸载相对 Full AC 的 **4 项显性/隐性新增成本组成** 与 **GPU 算力毛节省**（Megatron-LM，256×H200，15T Tokens）：

| 模型 : 卸载精度 | 节点 DDR 需求→推荐规格 | 增量 DDR | 单卡 D2H 写带宽 | 计算掩盖率 | ① DDR 扩容 CAPEX(摊销) | ② 功耗散热 OPEX | ③ 集群 RAS 停机折算 | ④ 隐性 DMA Stall 成本 | GPU 算力毛节省 | 综合 ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kimi-K3 : BF16** | 2298 → 3072 GB | +2048 GB | 50.9 GB/s | 100.0% | \$1,491.9K | \$42.9K | \$4.4K | **\$0.0K** | +\$7.03M | **4.6×** |
| **Kimi-K3 : FP8** | 1181 → 1536 GB | +512 GB | 25.2 GB/s | 100.0% | **\$377.2K** | \$19.1K | \$1.1K | **\$0.0K** | +\$6.50M | **16.4×** |
| **DS-V4 Pro : BF16** | 1772 → 2048 GB | +1024 GB | **78.7 GB/s** | 81.0% | \$438.7K | \$15.8K | \$1.3K | **\$4,471.1K** | -\$1.06M | **-2.3×** |
| **DS-V4 Pro : FP8** | 918 → 1024 GB | **+0 GB** | 39.0 GB/s | 100.0% | **\$0.0K** | \$5.4K | \$0.0K | **\$0.0K** | **+\$3.16M** | **581.6×** |
| **DS-V4 : BF16** | 1032 → 1536 GB | +512 GB | **90.6 GB/s** | 68.3% | \$121.6K | \$6.2K | \$0.4K | **\$4,221.9K** | -\$2.87M | **-22.4×** |
| **DS-V4 : FP8** | 548 → 768 GB | **+0 GB** | 45.0 GB/s | 100.0% | **\$0.0K** | \$2.6K | \$0.0K | **\$0.0K** | **+\$1.25M** | **482.8×** |
| **DS-V4 Flash : BF16** | 1369 → 1536 GB | +512 GB | **277.7 GB/s** | **28.3%** | \$76.3K | \$3.9K | \$0.2K | **\$6,441.9K** | **-\$5.51M** | **-68.5×** |
| **DS-V4 Flash : FP8** | 717 → 768 GB | +0 GB | **135.9 GB/s** | **57.8%** | \$0.0K | \$1.2K | \$0.0K | **\$1,896.7K** | **-\$1.03M** | **-871.0×** |
| **GLM-5.3 : BF16** | 913 → 1024 GB | +0 GB | 35.1 GB/s | 100.0% | \$0.0K | \$5.6K | \$0.0K | **\$0.0K** | **+\$2.20M** | **393.2×** |
| **GLM-5.3 : FP8** | 488 → 512 GB | +0 GB | 17.5 GB/s | 100.0% | \$0.0K | \$5.6K | \$0.0K | **\$0.0K** | +\$2.04M | 361.4× |
| **GLM-5.4 : BF16** | 1217 → 1536 GB | +512 GB | 35.1 GB/s | 100.0% | \$259.6K | \$13.2K | \$0.8K | **\$0.0K** | +\$2.99M | 10.9× |
| **GLM-5.4 : FP8** | 641 → 768 GB | **+0 GB** | 17.5 GB/s | 100.0% | **\$0.0K** | \$7.7K | \$0.0K | **\$0.0K** | **+\$2.77M** | **361.4×** |

### 成本结构与下一代算力代际洞察

1. **显性硬件/能耗成本极低，隐性 Stall 成本极具杀伤力**：以 DeepSeek-V4 Pro (BF16) 为例，DDR 扩容 CAPEX + 功耗 + RAS 合计仅 **\$455.8K**，而因 PCIe Gen5（54 GB/s）相对 78.7 GB/s 需求存在带宽缺口，暴露的 DMA Stall 直接吞噬了高达 **\$4,471.1K** 的 GPU 算力，使净收益反转为负（-2.3×）。**系统选型铁律：带宽余量宁可过配 20%，绝不可欠配 10%。**
2. **下一代高算力卡（B200, 2250 TFLOPS + PCIe Gen6 + MRDIMM-8800）加剧带宽-算力剪刀差**：
   - 在 256×B200（PCIe6 105 GB/s，MRDIMM-8800）集群上，前向计算窗口缩短约 2.1×：
     - **Kimi-K3**：BF16 需 `104.8 GB/s/GPU`（刚好压线），FP8 仅需 `52.0 GB/s/GPU`，15T Tokens 净省 **\$3.77M**；
     - **DeepSeek-V4 Pro**：BF16 需求飙升至 **`162.0 GB/s/GPU`**（仍触发 `PCIE_INTERCONNECT_BOUND`，MFU 跌至 15.0%），而 **FP8 卸载（`80.3 GB/s/GPU`）实现 100% 掩盖，MFU 升至 18.7%，净省 \$1.96M**；
     - **DeepSeek-V4 Flash**：BF16/FP8 需求分别高达 `597.5 / 292.6 GB/s/GPU`，即使 PCIe Gen6 也严重倒挂（需选择 `selective_ac` 或切换至 NVLink-C2C）；
     - **GLM-5.4**：B200 的 192 GB HBM 直接容纳无优化模型（182 GB < 192 GB），`no_opt` 反超为最优 TCO（省 \$1.94M），若进一步拉长序列至 64K/128K 则 `ddr_offload_fp8`（35.5 GB/s）接棒。

---

## 四、三大分布式训练架构与 DDR 介质选型矩阵

### 4.1 FSDP (TorchTitan) vs. Megatron-LM vs. DeepSpeed 差异化需求

（FP8 激活卸载，256×H200，seq=32K）

| 模型 | 架构 | 典型并行拓扑 | 峰值在途微批 | 单卡 HBM | 节点 DDR 需求 | 单卡 D2H 写带宽 | 节点聚合写带宽 | 节点日写入量 (TBW/day) | 瓶颈诊断 | MFU |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kimi-K3** | FSDP (TorchTitan) | TP4/PP1/CP2/EP32 | 1 | 27.0 GB | 1181 GB | 24.1 GB/s | 193 GB/s | 5,903 TB/d | `COMPUTE_BOUND_OK` | 20.13% |
| **Kimi-K3** | Megatron-LM | TP4/PP8/CP2/EP32 | 8 | 85.7 GB | 1181 GB | 25.2 GB/s | 202 GB/s | 6,087 TB/d | `COMPUTE_BOUND_OK` | 20.75% |
| **Kimi-K3** | DeepSpeed | TP4/PP1/Uly2/EP32 | 1 | 27.3 GB | 1181 GB | 24.0 GB/s | 192 GB/s | 5,875 TB/d | `COMPUTE_BOUND_OK` | 20.03% |
| **DS-V4 Pro** | FSDP (TorchTitan) | TP4/PP1/CP2/EP32 | 1 | 18.3 GB | 918 GB | 37.0 GB/s | 296 GB/s | 9,063 TB/d | `COMPUTE_BOUND_OK` | 19.66% |
| **DS-V4 Pro** | Megatron-LM | TP4/PP4/CP2/EP32 | 4 | 88.3 GB | 918 GB | 39.0 GB/s | 312 GB/s | 9,457 TB/d | `COMPUTE_BOUND_OK` | 20.52% |
| **DS-V4 Pro** | DeepSpeed | TP4/PP1/Uly2/EP32 | 1 | 18.6 GB | 918 GB | 36.3 GB/s | 290 GB/s | 8,912 TB/d | `COMPUTE_BOUND_OK` | 19.33% |
| **DS-V4 Flash** | FSDP (TorchTitan) | TP2/PP1/CP1/EP8 | 1 | 18.3 GB | 1369 GB | 115.2 GB/s | 921 GB/s | 16,636 TB/d | `PCIE_INTERCONNECT_BOUND` | 25.61% |
| **DS-V4 Flash** | Megatron-LM | TP2/PP2/CP2/EP8 | 2 | 98.1 GB | 717 GB | 135.9 GB/s | 1088 GB/s | 16,564 TB/d | `PCIE_INTERCONNECT_BOUND` | 25.50% |
| **DS-V4 Flash** | DeepSpeed | TP2/PP1/Uly2/EP8 | 1 | 15.3 GB | 717 GB | 95.2 GB/s | 761 GB/s | 15,789 TB/d | `PCIE_INTERCONNECT_BOUND` | 24.31% |
| **GLM-5.4** | FSDP (TorchTitan) | TP2/PP1/CP2/EP16 | 1 | 17.4 GB | 1217 GB | 27.1 GB/s | 216 GB/s | 6,628 TB/d | `COMPUTE_BOUND_OK` | 18.71% |
| **GLM-5.4** | Megatron-LM | TP4/PP4/CP2/EP16 | 4 | 68.1 GB | 641 GB | 17.5 GB/s | 140 GB/s | 4,534 TB/d | `COMPUTE_BOUND_OK` | 12.80% |
| **GLM-5.4** | DeepSpeed | TP2/PP1/Uly2/EP16 | 1 | 17.7 GB | 1217 GB | 26.8 GB/s | 214 GB/s | 6,576 TB/d | `COMPUTE_BOUND_OK` | 18.57% |

### 4.2 DDR 介质阶梯选型矩阵（DeepSeek-V4 Pro & GLM-5.4，BF16 卸载，Megatron-LM）

| 介质方案（8 卡节点） | 节点容量 | 节点有效写带宽 | DeepSeek-V4 Pro (BF16) 瓶颈 / 掩盖 / 降速 / MFU | GLM-5.4 (BF16) 瓶颈 / 掩盖 / 降速 / MFU |
| :--- | :---: | :---: | :---: | :---: |
| **DDR5-4800 8ch + PCIe4** | 1024 GB | 399 GB/s | `DDR_CAPACITY_BOUND` / 39.0% / +129.8% / 9.03% | `DDR_CAPACITY_BOUND` / 81.7% / +18.6% / 10.86% |
| **DDR5-5600 12ch + PCIe5** | 2048 GB | 699 GB/s | `PCIE_INTERCONNECT_BOUND` / 78.0% / +23.4% / 16.81% | `COMPUTE_BOUND_OK` / 100.0% / +0.0% / 12.89% |
| **DDR5-6400 12ch + PCIe5** | 3072 GB | 811 GB/s | `PCIE_INTERCONNECT_BOUND` / 81.0% / +19.5% / 17.36% | `COMPUTE_BOUND_OK` / 100.0% / +0.0% / 12.89% |
| **MRDIMM-8800 12ch + PCIe6** | 4096 GB | 1149 GB/s | **`COMPUTE_BOUND_OK` / 100.0% / +0.0% / 20.74%** | `COMPUTE_BOUND_OK` / 100.0% / +0.0% / 12.89% |
| **CXL 3.0 DDR5 Pool + PCIe5** | 8192 GB | 745 GB/s | `PCIE_INTERCONNECT_BOUND` / 78.0% / +23.5% / 16.80% | `COMPUTE_BOUND_OK` / 100.0% / +0.0% / 12.89% |
| **NVLink-C2C LPDDR5X (Grace)** | 3840 GB | 1704 GB/s | **`COMPUTE_BOUND_OK` / 100.0% / +0.0% / 20.74%** | `COMPUTE_BOUND_OK` / 100.0% / +0.0% / 12.89% |

### 架构级关键规律
1. **Megatron-LM 的 PP 调度放大器效应**：标准 1F1B 下 Stage-0 的 $(L/PP) \times PP = L$ 使净 DDR 容量与 FSDP 持平；但若采用 **Interleaved 1F1B** 或 **ZeroBubble-H2**（在途微批 $2 \cdot PP$），Stage-0 节点 DDR 容量翻倍，必须按 Stage-0 峰值配齐，且 1F1B 稳态引入持续双向读写竞争（详见 5.5 节 $t_{\text{WTR}}$ 量化）。
2. **FSDP / TorchTitan 的显存解耦与 `ActivationStore` 约束**：全分片（FSDP2）将单卡权重/优化器压至 16–27 GB，允许更小 TP（如 GLM-5.4 用 TP2 替代 TP4，MFU 从 12.8% 跃升至 18.7%），但须严格避免同时开启 `CPUOffloadPolicy` 与激活卸载（反向参数拷入与激活重加载在 PCIe/DDR 上强串行化）。
3. **DeepSpeed ZeRO-Offload 争用红线**：激活卸载与 `zero_offload_optimizer`（CPU-Adam）混用时，反向梯度 D2H 与激活 H2D 争抢 PCIe 全双工总线，节点 DDR 须预留 ≥30% 混合读写带宽冗余。

---

## 五、访存颗粒大小与 DDR 负载动态特性深度分析

本节基于 `tracing/symbolic_tracer.py` + `tracing/stream_simulator.py` 的算子级与张量级 Trace 仿真（`WorkloadAccessProfile`），从**宏/微观访存颗粒度、异构层突发性、`< 1 MiB` 小张量过滤与 PCIe TLP 效率、`Float8Blockwise128` × `_PinnedBufferPool` 2 的幂次内存池碎片、DMA 请求率与读写切换（$t_{\text{WTR}}$）及 DRAM Row-Buffer / HugePage 局部性**六个维度，全面刻画激活卸载的底层 DDR I/O 负载画像。

### 5.1 六大前沿模型宏/微访存颗粒度与动态负载全景表

（Trace 驱动仿真，256×H200，seq=32K，FP8 卸载；对比 **Meg-PP**：Megatron-LM 流水并行、无 `< 1 MiB` 过滤 vs. **TT-FSDP**：TorchTitan `ActivationStore` + `_MIN_OFFLOAD_BYTES=1 MiB` + `Float8Blockwise128` + `_PinnedBufferPool` pow2 桶 + DeepSeek-V4 `default_w13_recomp`）

| 模型 : 运行模式 | 宏粒度单层组 Min/Avg/Max | 层异构比 | 微粒度单张量 Min/P50/P90/Max | `<1 MiB` 过滤张量 (体积) | Pow2 内存池放大 | 张量 DMA OPS/s (单卡 / 节点) | 峰值/均值写突发比 | 读写切换频率 (单卡) | PCIe DMA 有效载荷率 | DRAM Row-Hit 估计 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kimi-K3 : Meg-PP** | 770 / 1873 / 1973 MB | 2.56× | 0.004 / 29.4 / 402.7 / 939.5 MB | 0 (0 MB) | 1.00× | 225 / 1,802 | 3.43× | **7.6 Hz** | 95.2% | 90.5% |
| **Kimi-K3 : TT-FSDP** | 822 / 2050 / 2064 MB | 2.51× | 6.5 / 51.9 / 415.2 / 968.9 MB | **184 (3 MB)** | 1.21× | 178 / 1,421 | 3.71× | **0.1 Hz** | 95.2% | **95.0%** |
| **DS-V4 Pro : Meg-PP** | 1917 / 2000 / 2095 MB | 1.09× | 0.004 / 29.4 / 268.4 / 704.6 MB | 0 (0 MB) | 1.00× | 304 / 2,431 | 2.45× | **7.6 Hz** | 95.2% | 90.5% |
| **DS-V4 Pro : TT-FSDP** | 1985 / 2166 / 2360 MB | 1.19× | 2.2 / 69.2 / 276.8 / 726.7 MB | **240 (33 MB)** | **1.53×** | 215 / 1,718 | 2.63× | **0.2 Hz** | 95.2% | **95.0%** |
| **DS-V4 : Meg-PP** | 1333 / 1419 / 1524 MB | 1.14× | 0.004 / 22.0 / 201.3 / 503.3 MB | 0 (0 MB) | 1.00× | 577 / 4,615 | 2.68× | **14.8 Hz** | 95.0% | 90.5% |
| **DS-V4 : TT-FSDP** | 4363 / 4826 / 5181 MB | 1.19× | 1.0 / 138.4 / 830.5 / 1038.1 MB | **94 (6 MB)** | 1.35× | 164 / 1,315 | 3.66× | **0.2 Hz** | 95.3% | **95.0%** |
| **DS-V4 Flash : Meg-PP** | 1720 / 1812 / 1907 MB | 1.11× | 0.004 / 33.6 / 268.4 / 402.7 MB | 0 (0 MB) | 1.00× | 511 / 4,088 | **7.61×** | **13.0 Hz** | 95.1% | 90.5% |
| **DS-V4 Flash : TT-FSDP** | 3394 / 3815 / 4145 MB | 1.22× | 1.0 / 134.2 / 553.6 / 830.5 MB | **84 (6 MB)** | **1.54×** | 230 / 1,839 | **6.61×** | **0.3 Hz** | 95.3% | **95.0%** |
| **GLM-5.3 : Meg-PP** | 392 / 1141 / 1273 MB | **3.25×** | 0.004 / 25.2 / 134.2 / 805.3 MB | 0 (0 MB) | 1.00× | 382 / 3,054 | 3.45× | **13.9 Hz** | 95.1% | 90.5% |
| **GLM-5.3 : TT-FSDP** | 858 / 1805 / 1844 MB | 2.15× | 13.0 / 69.2 / 276.8 / 830.5 MB | **154 (5 MB)** | **1.54×** | 235 / 1,877 | 3.15× | **0.3 Hz** | 95.2% | **95.0%** |
| **GLM-5.4 : Meg-PP** | 392 / 1070 / 1273 MB | **3.25×** | 0.004 / 25.2 / 134.2 / 805.3 MB | 0 (0 MB) | 1.00× | 398 / 3,181 | 3.49× | **14.7 Hz** | 95.0% | 90.5% |
| **GLM-5.4 : TT-FSDP** | 858 / 1787 / 1844 MB | 2.15× | 13.0 / 69.2 / 276.8 / 830.5 MB | **210 (7 MB)** | **1.54×** | 237 / 1,893 | 3.14× | **0.2 Hz** | 95.2% | **95.0%** |

> *关键对比说明*：
> - **宏粒度（Layer `_OffloadGroup`）**：单层聚合卸载块在 **392 MB – 5,181 MB** 之间（随 `CP` 与 `TP` 分片变化）。当 `CP=1`（如 TorchTitan 推荐配置下 DeepSeek-V4 Pro 单卡承载 32K 全序列、TP4）时，单个 HCA/CSA 层组卸载体积达 **3.97–4.72 GB**；即使在 `CP=2, TP=4` 下单层组也在 **1.99–2.36 GB**。
> - **微粒度（Per-Tensor DMA）**：同一层内同时包含巨型张量（`moe_dispatched_tokens` 达 **727–1,453 MB**、`attn_q/attn_out` 达 **277–554 MB**）与微小标量/控制张量（RMSNorm `rstd` 仅 **16–33 KB**、mHC Sinkhorn 权重仅 **256–524 KB**），跨度超过 **4 个数量级**。

---

### 5.2 异构层颗粒度与瞬时写带宽脉冲分化（SWA / CSA / HCA & KDA / MLA & Dense / MoE）

2026 前沿模型普遍采用混合注意力与混合专家层交错排布，**不能仅以“全模型平均单层激活/时间”估算 DDR 带宽，必须按最恶劣层型的瞬时写脉冲（Peak D2H）定型**：

| 模型（TT-FSDP, FP8） | 层类型 | 层数（已卸载） | 单层原始保存激活 | 单层实际卸载量 | 瞬时峰值 D2H 写带宽/GPU | 异构突发物理机制 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **DeepSeek-V4 Pro** (`CP=1`) | `hca_moe` | 31 (31) | 7,751.4 MB | 3,969.1 MB | 40.5 GB/s | `ratio=128` 轻压缩器，无 Indexer |
| **DeepSeek-V4 Pro** (`CP=1`) | **`csa_moe`** | 30 (29*) | **8,766.8 MB** | **4,720.0 MB** | **42.6 GB/s** | 叠加 FP32 Compressor + Indexer (`topk_indices_scores` 不可量化为 FP8) |
| **DeepSeek-V4 Flash** (`CP=1`) | **`swa_moe`** | 2 (2) | 6,885.1 MB | 3,393.7 MB | **171.8 GB/s** | **最高带宽脉冲！**无 Compressor/Indexer 导致计算窗口最短，而 `mHC=4` + MoE 体积依然巨大 |
| **DeepSeek-V4 Flash** (`CP=1`) | `hca_moe` | 20 (20) | 7,036.1 MB | 3,527.9 MB | 154.1 GB/s | 中等稀疏计算窗口，持续击穿 PCIe5 54 GB/s 上限 |
| **DeepSeek-V4 Flash** (`CP=1`) | `csa_moe` | 21 (20*) | 7,916.1 MB | 4,144.6 MB | 138.5 GB/s | 卸载体积最大（+22%），但 Indexer 计算延长了可掩盖窗口 |
| **Kimi-K3** (`CP=2`) | **`kda_moe`** | 69 (69) | 3,928.0 MB | 2,045.5 MB | **52.0 GB/s** | **KDA 线性注意力算力窗口短于 MLA 1.72×**，体积几乎持平但瞬间 D2H 逼近 PCIe5 红线 |
| **Kimi-K3** (`CP=2`) | `moe` (MLA) | 24 (23*) | 3,963.1 MB | 2,063.5 MB | 30.3 GB/s | 二次 MLA 注意力窗口充裕，轻松异步掩盖 |
| **GLM-5.4** (`CP=2`) | **`dense`** | 6 (6) | 1,570.8 MB | 857.6 MB | **55.9 GB/s** | 前 6 层无 EP All-to-All 通信与稀疏路由，计算+通信总窗口更短，瞬时写脉冲高于 MoE 层 |
| **GLM-5.4** (`CP=2`) | `moe` | 100 (99*) | 3,491.8 MB | 1,843.8 MB | 48.2 GB/s | 激活体积为 Dense 层的 **2.15×**，构成节点 DDR 容量主力 |

> *注：带 `*` 表示 TorchTitan `ActivationStore` 的 `keep_last_block_on_gpu=True` 策略将最后一个 Transformer Block 保留在 HBM 中（避免“刚卸载到 DDR 立刻就在反向第一步重载”的无效往返）。*

**工程启示**：
- **突发比（Burst-to-Avg Write Ratio）高达 `2.45× – 7.61×`**：由于前向写入仅占整个微批时间的 ~1/3（反向重读与通信占 ~2/3），叠加异构层脉冲（如 DeepSeek-V4 Flash SWA 层、Kimi-K3 KDA 层、GLM-5.4 Dense 层），**节点 DDR 持续写带宽必须按单卡峰值脉冲（Peak D2H × 8）而非全步均值写入量（Avg Write × 8）配置**，否则会在特定层（如 Kimi-K3 连续 3 个 KDA 层）出现阶段性 DMA 排队反压。

---

### 5.3 `< 1 MiB` 小张量过滤机制与 PCIe TLP / DMA 描述符效率曲线

真实 PyTorch Autograd 图中，每一层均会保存若干微小控制张量（如 `pre_attn_norm_rstd` 16–33 KB、`pre_mlp_norm_rstd` 16–33 KB、`mhc_sinkhorn_weights` 256–524 KB）以及高敏感度 HBM 常驻元数据（`attn_lse_fp32` 2–4 MB、`moe_router_logits` 14.7 MB）。

在 DMA 引擎提交描述符（约 `10 μs` 启动/中断摊销时延 $L_{\text{desc}}$）与 PCIe TLP 封装（MPS=512 B 时协议头开销约 `24 B / 536 B`，理论载荷上限 `95.5%`）约束下，单张量传输效率满足：
$$\eta_{\text{DMA}}(S) = \eta_{\text{TLP}} \cdot \frac{S}{S + \text{BW}_{\text{link}} \cdot L_{\text{desc}}}$$

| 单张量 DMA 块大小 $S$ | 对应典型张量 | PCIe Gen5 x16 (54 GB/s) 有效载荷率 | PCIe Gen6 x16 (105 GB/s) 有效载荷率 | CXL 3.0 Pool (42 GB/s) 有效载荷率 | 工程判定 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **16 KiB** | `pre_attn_norm_rstd` (`seq=4K`) | **2.8%** | **1.5%** | 2.8% | **严禁卸载**（98% 浪费在描述符延迟） |
| **64 KiB** | `pre_mlp_norm_rstd` (`seq=16K`) | **10.3%** | **5.6%** | 10.4% | **严禁卸载** |
| **256 KiB** | `mhc_sinkhorn_weights` (`CP=2`) | **31.2%** | **19.1%** | 30.8% | **严禁卸载**（纳入 `< 1 MiB` 过滤） |
| **1 MiB** | **TorchTitan `_MIN_OFFLOAD_BYTES` 阈值** | **63.0%** | **47.7%** | 60.8% | PCIe5 合格底线；**PCIe6 建议提至 2–4 MiB** |
| **4 MiB** | `compressor_cmp_k` (FP8) | **84.6%** | **76.4%** | 80.3% | 良好（可流畅流式化） |
| **16 MiB** | `attn_swa_kv` (FP8) | **92.5%** | **89.9%** | 87.4% | 优秀（接近物理总线带宽） |
| **64 MiB** | `pre_attn_norm_out` / `indexer_comp_fp32` | **94.7%** | **94.0%** | 89.3% | 饱和区间 |
| **256 MiB – 1 GiB+** | `attn_q/out` / `moe_dispatched_tokens` | **95.3%–95.5%** | **95.1%–95.4%** | 89.8%–90.0% | **物理极限满载（占卸载总字节 79%–98%）** |

**实测对比（DeepSeek-V4 Pro, FSDP, FP8）**：
- **Naive 策略（`min_bytes=0`）**：单卡卸载 `1,218` 个张量，最小块仅 `4 KB`，全节点张量级 DMA 提交率高达 **`2,445 ops/s/node`**；
- **TorchTitan `ActivationStore`（`_MIN_OFFLOAD_BYTES = 1 MiB`）**：自动过滤 **240** 个 `< 1 MiB` 微小张量（合计仅占 **33.42 MB** HBM，不足单卡 HBM 的 0.03%），最小卸载张量跃升至 `2.16 MB`，全节点 DMA 描述符提交率直降 **-21.5%（`2,445 → 1,919 ops/s/node`）**；在 Kimi-K3 上同样过滤 184 个小张量（仅 3.01 MB），DMA 提交率下降 **-14.3%（`1,658 → 1,421 ops/s/node`）**。
- **下一代 PCIe Gen6 / NVLink-C2C 调优建议**：由于链路速率翻倍导致半带宽临界尺寸 $S_{1/2} = \text{BW} \cdot L_{\text{desc}}$ 从 `0.54 MB` 升至 `1.05 MB`（PCIe6）甚至 `4.2 MB`（C2C 420 GB/s），建议将 `offload_min_bytes` 动态缩放至 **`2–4 MiB`（PCIe6）** 或 **`4–8 MiB`（NVLink-C2C）**。

---

### 5.4 `Float8Blockwise128` × `_PinnedBufferPool` 2 的幂次内存池碎片（528 MiB → 1024 MiB 悬崖）

TorchTitan 的 `ActivationStore` 采用 2 的幂次桶（`next_power_of_two`）管理 Host Pinned Memory（`_PinnedBufferPool`）以避免频繁调用 `cudaHostAlloc` 触发操作系统页锁与 TLB 抖动。但在逐张量追踪 DeepSeek-V4 Pro（Layer 2 CSA，`seq=32K, TP=4, CP=1`）时，我们发现一个极易被粗粒度数学模型遗漏的**隐性 DDR 容量放大陷阱**：

| 张量名称（DeepSeek-V4 Pro L2 CSA） | 原始 BF16/FP32 大小 | `Float8Blockwise128` 卸载大小（MiB） | `_PinnedBufferPool` 2 的幂次分配桶 | 单张量碎片放大比 | 现象归因 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `attn_residual_stream` (`CHECKPOINT_INPUT`) | 469.8 MB | 469.8 MB (448.0 MiB) | 512 MiB | 1.14× | 块输入永不量化（防精度漂移） |
| `compressor_kv_score_fp32` / `indexer_topk` | 268.4 MB | 268.4 MB (256.0 MiB) | 256 MiB | **1.00×** | FP32/int32 不量化，精确命中 2 的幂次 |
| **`attn_q` / `attn_out` (各 1 张)** | **1,073.7 MB** | **553.6 MB (528.0 MiB)** | **1,024 MiB** | **1.94×** | **512 MiB FP8 + 16 MiB FP32 Scale = 528 MiB，刚过 512 MiB 悬崖！** |
| **`indexer_q`** | **536.9 MB** | **276.8 MB (264.0 MiB)** | **512 MiB** | **1.94×** | 256 MiB + 8 MiB Scale = 264 MiB 跨越 256 MiB 边界 |
| **`attn_wo_a_grouped_out`** | **268.4 MB** | **138.4 MB (132.0 MiB)** | **256 MiB** | **1.94×** | 128 MiB + 4 MiB Scale = 132 MiB 跨越 128 MiB 边界 |
| **`attn_swa_kv` / `compressor_cmp_k`** | 33.6 / 8.4 MB | 16.5 / 4.1 MiB | 32 / 8 MiB | **1.94×** | 同样因 +3.125% Scale 跨越 16 MiB / 4 MiB 边界 |
| `moe_dispatched_tokens` | 2,818.6 MB | 1,453.3 MB (1386.0 MiB) | 2,048 MiB | 1.48× | 巨型 MoE 分发张量（占全层近 1/3） |
| **Layer 2 CSA 汇总（含 `default_w13_recomp`）** | **7,710.1 MB** | **4,720.0 MB (净卸载)** | **7,155.5 MB (主机池)** | **1.52×** | 全模型 61 层综合放大 **1.53×** |

**对比验证（DeepSeek-V4 Pro, TT-FSDP, CP=1）**：
- **BF16 卸载**：单卡净激活 `425.9 GB`，因大量张量原尺寸恰为 2 的幂次，`_PinnedBufferPool` 放大仅 **`1.27×`**，节点 DDR 需求 `4,594 GB → 6144 GB` 档；
- **FP8 Blockwise128 卸载**：单卡净激活骤降至 `242.1 GB`（**-43.2%**），但受上述 6 个张量的 `1.94×` 边界悬崖拖累，`_PinnedBufferPool` 放大反升至 **`1.53×`**，节点 DDR 需求变为 **`3,177 GB → 4096 GB` 档**（净容量只省了 30.8%，而非 43.2%）。

**三大可落地的系统优化建议**：
1. **Payload 与 Scale 分离池化**：将 `Float8Blockwise128` 的 `e4m3fn` 数据张量（精确 `512/256/128 MiB`）与 `fp32` 缩放张量（精确 `16/8/4 MiB`）作为独立 Buffer 从 `_PinnedBufferPool` 分配，可立刻将 `attn_q`/`attn_out`/`indexer_q`/`attn_wo_a` 的内部碎片从 **1.94× 降至 1.00×**，节点 DDR 从 3,177 GB 压至 **~2,280 GB**（直接节省一整档主机 DDR 扩容成本）；
2. **细粒度 Slab 桶（1.25× 几何步进或 64 MiB 对齐）**：对 `>= 64 MiB` 区块放弃粗粒度 `2×` 圆整，改用 `64 MiB` 倍数池，内部碎片上限可压至 **< 12%**；
3. **张量分桶字节分布（Slab Buckets）与 HugePage 匹配**：
   - DeepSeek-V4 Pro (`TT-FSDP`, `CP=1`) 的卸载字节高度向超大块集中：`4–16 MB` 占 `0.05%`、`16–64 MB` 占 `4.39%`、`64–256 MB` 占 `16.53%`、**`256 MB–1 GB` 占 `45.48%`、`>= 1 GB` 占 `33.55%`**（**79.03% 字节位于 `>= 256 MB` 超大块**）；
   - DeepSeek-V4 Flash (`TT-FSDP`, `CP=1`) 中 **`256 MB–1 GB` 占比高达 `78.92%`**，`< 64 MB` 仅占 `1.46%`。
   - **操作系统页表与 IOMMU 强制建议**：若对 `4 TB` 主机 Pinned Pool 使用默认 `4 KB` 页，页表项（PTE）数量将突破 **10 亿条**（仅页表占用即 ~8 GB），导致严重的 IOMMU IOTLB Miss；**必须全局启用 `2 MB` Transparent/Static HugePages（PTE 缩减 512×），并对 `P90 >= 256 MB` 的大模型（DeepSeek-V4 Pro/Flash、Kimi-K3）优先挂载 `1 GB` HugePages 专池**。

---

### 5.5 读写切换模式（$t_{\text{WTR}}$）、DRAM Row-Buffer 命中率与 NUMA 局部性

对比表 5.1 中 **TT-FSDP (`PP=1`)** 与 **Meg-PP (`PP=2..8`)** 的读写切换频率（`RW_Hz`）与 DRAM 行缓存命中率（`RowHit`），可观察到两类截然不同的 DDR 控制器行为：

1. **相分离顺序流式模式（FSDP / DeepSpeed, `PP=1`）**：
   - **I/O 节奏**：整个前向传播（数百毫秒至数秒）内为 **100% 纯顺序 D2H 写**，反向传播为 **100% 纯顺序 H2D 读**，单卡读写切换频率仅 **`0.1–0.3 Hz`**（每个微批仅切换 2 次）；
   - **DRAM 微架构收益**：DDR5 8 KB Row-Buffer 几乎始终处于连续顺序命中状态（**Row-Buffer Hit Rate ≈ 95.0%**），无写入转读取恢复延迟（$t_{\text{WTR}}$）与总线方向翻转气泡，DDR 通道可持续跑满 **70%–72% 写效率 / 78% 读效率**。
2. **1F1B 稳态双向交错模式（Megatron-LM, `PP > 1`）**：
   - **I/O 节奏**：在 1F1B 稳态阶段，GPU 交替执行 1 个微批的前向（触发 D2H 写）与 1 个微批的反向（触发 H2D 读），叠加异步流水线预取，单卡读写切换频率飙升 **30×–75×** 至 **`7.6–14.8 Hz/GPU`**（8 卡节点聚合切换达 **60–118 Hz**）；
   - **微架构代价**：
     - **DDR5 总线翻转损耗**：高频 $t_{\text{WTR}}$ / $t_{\text{RTW}}$ 切换使 DRAM Row-Buffer Hit Rate 下滑至 **~90.5%**，通道有效带宽从纯读/纯写跌落至混合读写档（~65%–67% 理论峰值）；
     - **主机链路全双工争用**：正如 PyTorch TorchTitan `ACTIVATION_STORE.md` 实测所记录（GB300 实测单向 180 GB/s 在 PP 双向交错下衰减至 ~85 GB/s/GPU），PCIe / NVLink-C2C 双向并发引入约 `12%`（PCIe5）至 `50%`（共享主存链路）的带宽折损；
     - **NUMA 拓扑铁律**：8 卡节点必须按 PCIe Switch / Root Complex 严格执行 **GPU → 本地 CPU Socket NUMA 亲和绑定**（每张 GPU 独占 ≥3 条本地 DDR5 通道），杜绝跨 UPI/xGMI 写入远端 Socket 内存（否则单张掉队卡的尾延迟会通过 AllReduce/All-to-All 同步栅栏放大为千卡集群全局降速）。

---

## 六、Dual Roofline 与多规模动态校准验证（对标 TorchTitan `deepseek_v4`）

为解决纯解析模型在稀疏注意力窗口、小消息通信延迟（$\alpha$-$\beta$ Roofline）及 MoE 路由偏斜场景下的系统性偏差，本项目在 `v1.4.0` 中构建了 **Compute Roofline + Communication Roofline** 双屋顶模型及跨规模（`8 / 64 / 256 / 1024 GPUs` × `seq 4K / 32K` × `MoE skew 1.0 / 1.25` × `BF16 / FP8`）自动校准引擎（`validation/calibrator.py`）：

| 模型 | 校准采样矩阵 | 计算时延校准系数 | 暴露通信校准系数 | 激活净体积校准 | 峰值 D2H 带宽校准 | Host 内存池校准 | 相对 Trace-Driven 真值的 MAPE（校准前 → 校准后） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V4 Pro** | 32 组合 | `1.483×` | `1.018×` | `1.468×` | `0.995×` | `1.673×` | **30.85% → 8.14%** |
| **DeepSeek-V4 Flash** | 32 组合 | `1.716×` | `1.459×` | `1.476×` | `0.916×` | `1.539×` | **33.76% → 9.66%** |

> *结论解读*：未校准的纯解析模型在评估 TorchTitan `ActivationStore` 时，因未计入 `_PinnedBufferPool` 2 的幂次圆整（`1.53×–1.67×`）以及 FP32 Compressor/Sinkhorn/非量化 `CHECKPOINT_INPUT` 残留，对主机 DDR 容量与小矩阵 GEMM 耗时存在约 31%–34% 的低估；通过 `act-offload-quant validate --calibrate` 导入多规模 Trace 校准后，平均绝对百分比误差（MAPE）迅速收敛至 **< 10%**，实现“单机秒级规划 + 真实 TorchTitan/CUDA 精度对齐”的工程闭环。

---

## 七、多芯片 × 多并行 × 逐层带宽分析与自适应重算/卸载联合寻优

在真实大规模集群中，激活卸载带宽需求并非单一静态标量，而是由 **「芯片算力与互连/主存带宽 × 分布式并行拓扑 × 单层异构计算密度 × 逐层卸载/重算混合策略」** 四维强耦合决定。本节基于 `evaluation/adaptive_policy.py`（复现命令：`act-offload-quant optimize-offload --matrix`）系统量化上述四维交互，并提出面向吞吐最优的**自适应重算/卸载联合优化算法**。

### 7.1 为什么“高计算密度层卸载 + 低计算密度层重算 + 跨层交错排空”双重占优

对每一层 $l \in \{0, \dots, L-1\}$，定义其**前向计算密度** $\rho_l$ 与**单位 DDR 带宽的重算收益比（背包价值密度）** $V_l$：
$$\rho_l = \frac{\text{FwdFLOPs}_l}{\text{OffloadBytes}_l}\ (\text{GFLOPs/MB}), \qquad V_l = \frac{C_{\text{recomp},l}}{\text{OffloadBytes}_l} = \frac{0.5 \cdot T_{\text{bwd},l}}{\text{OffloadBytes}_l}\ (\text{ms/GB})$$

将有限的 PCIe/DDR 带宽视作背包容量约束，对比四种逐层执行策略：
1. **全层卸载（`all_offload`）**：所有层全部卸载至 DDR，用于完整观测每层真实 D2H/H2D 需求与 Stall 热点；
2. **全层重算（`all_recomp`）**：所有层执行 Full AC（0 DDR 带宽需求，反向计算增加 `+50%`）；
3. **计算密度静态阈值（`density_threshold`）**：仅卸载孤立可掩盖的高计算密度层（$\text{ReqD2H}_l \le \text{AvailD2H}$），其余低计算密度层重算——但在带宽紧张时（如所有层均略高于 PCIe5 上限）会整体退化为 `0%` 卸载；
4. **自适应吞吐联合寻优（`adaptive_optimal`）**：
   - **高算密优先卸载**：按 $V_l$（等价于 $\rho_l$）从高到低分配卸载配额——高计算密度层重算代价最昂贵而所需写带宽最低，卸载收益最大；低计算密度层重算最便宜而写带宽脉冲最高，重算收益最大；
   - **Bresenham 跨层交错排空（DMA Drain Window）**：在同算密层级内部按执行序均匀交错排布 `offload_ddr` 与 `recomp_full`（并同步评估 MoE `recomp_w13_offload` 混合档）。当第 $l$ 层执行重算（0 DMA 流量）时，PCIe/DDR 引擎在后台持续排空第 $l-1$ 层的在途异步 D2H/H2D 队列，从而在**即使每层单看都超 PCIe 上限的工况下依然实现 ~0 ms DMA Stall**；
   - **HBM 余量协同（`keep_hbm`）**：在安全显存红线（`92% HBM`）内，优先将重算代价/显存比最高或带宽脉冲最恶劣的层常驻 HBM，形成 **`Keep-HBM + DDR-Offload + Recompute` 三态最优分配**。

---

### 7.2 逐层计算密度与全层卸载带宽画像（All-Layer Offload 诊断）

（256×H200 PCIe5，FSDP，`AvailD2H = 54.0 GB/s`，`seq=32K`，纯重算/卸载混合模式 `allow_keep_hbm=False`）

| 模型（精度 / 拓扑） | 异构层类型 | 层数 | 单层前向算力 | 单层卸载量 | 计算密度 $\rho_l$ | 全卸载 D2H 需求 | 卸载价值 $V_l$ | 自适应最优逐层决策 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **DeepSeek-V4 Pro** (BF16 / TP4/CP2) | **`csa_moe`** | 30 | 9,154 GF | 4,375 MB | **2.09 GF/MB** | 76.4 GB/s | **5.76 ms/GB** | **30/30 全部卸载 DDR** |
| **DeepSeek-V4 Pro** (BF16 / TP4/CP2) | `hca_moe` | 31 | 7,148 GF | 3,868 MB | 1.85 GF/MB | 75.8 GB/s | 4.52 ms/GB | **31/31 全部激活重算** |
| **DeepSeek-V4 Flash** (FP8 / TP2/CP1) | **`csa_moe`** | 21 | 13,324 GF | 3,813 MB | **3.49 GF/MB** | 125.8 GB/s | **9.41 ms/GB** | **19/21 卸载 DDR** + 2 重算 |
| **DeepSeek-V4 Flash** (FP8 / TP2/CP1) | `hca_moe` | 20 | 10,356 GF | 3,473 MB | 2.98 GF/MB | 151.7 GB/s | 7.25 ms/GB | **20/20 全部激活重算** |
| **DeepSeek-V4 Flash** (FP8 / TP2/CP1) | `swa_moe` | 2 | 9,772 GF | 3,440 MB | **2.84 GF/MB** | **174.2 GB/s** | **6.26 ms/GB** | **2/2 全部激活重算（消除最恶劣带宽脉冲）** |
| **Kimi-K3** (BF16 / TP4/CP2) | **`moe` (MLA)** | 24 | 11,443 GF | 3,947 MB | **2.90 GF/MB** | 58.3 GB/s | **6.87 ms/GB** | **24/24 全部卸载 DDR** |
| **Kimi-K3** (BF16 / TP4/CP2) | `kda_moe` (KDA) | 69 | 8,177 GF | 3,912 MB | 2.12 GF/MB | 65.0 GB/s | 4.56 ms/GB | **46/69 卸载 + 23/69 交错重算** |
| **GLM-5.4** (BF16 / TP2/CP2) | **`dense`** | 6 | 7,250 GF | 1,569 MB | **4.62 GF/MB** | 104.4 GB/s | **9.89 ms/GB** | **6/6 全部卸载 DDR** |
| **GLM-5.4** (BF16 / TP2/CP2) | `moe` | 100 | 9,131 GF | 3,481 MB | 2.62 GF/MB | 92.0 GB/s | 5.70 ms/GB | **63/100 卸载 + 37/100 交错重算** |

---

### 7.3 卸载/重算比例吞吐寻优曲线（倒 U 型最优拐点）

以 **DeepSeek-V4 Pro（BF16，Megatron-LM `TP4/PP4/CP2/EP32`，H200 PCIe5 `AvailD2H = 45.9 GB/s`）** 为例，扫描卸载比例从 `0%`（纯重算）到 `100%`（纯卸载）的三流精确墙钟时间与 MFU 轨迹：

| 卸载比例 / 重算比例 | 单微批墙钟耗时 (ms) | 暴露 DMA Stall (ms) | MFU (%) | 单卡 HBM (GB) | 节点 DDR 需求 (GB) | 物理状态解读 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.0% / 100.0%** (`all_recomp`) | 2,253.4 ms | 0.0 ms | 16.22% | 48.4 GB | 64 GB | 纯重算基线，反向多付 +50% FLOPs |
| **13.3% / 86.7%** | 2,203.0 ms | 0.0 ms | 16.59% | 54.9 GB | 390 GB | 优先卸载高算密 `csa_moe`，完全零停顿 |
| **26.7% / 73.3%** | 2,152.9 ms | 0.0 ms | 16.97% | 53.2 GB | 716 GB | 吞吐随卸载比例线性攀升 |
| **46.7% / 53.3%** (**全局最优拐点**) | **2,077.3 ms** | **0.0 ms** | **17.59%** | **50.6 GB** | **1,205 GB** | **7/7 `csa_moe` 全卸载 + 8/8 `hca_moe` 全重算，H-C-H-C 完美排空 DMA！较全卸载 +25.7%、较全重算 +8.5%** |
| **53.3% / 46.7%** | 2,132.6 ms | 72.7 ms | 17.14% | 49.8 GB | 1,349 GB | 首层 `hca_moe` 转卸载打破交错节拍，DMA Stall 陡现 |
| **73.3% / 26.7%** | 2,225.8 ms | 218.2 ms | 16.42% | 47.2 GB | 1,781 GB | 连续卸载堆积导致反压气泡扩大 |
| **100.0% / 0.0%** (`all_offload`) | 2,610.3 ms | 672.3 ms | 14.00% | 43.8 GB | 2,358 GB | 全层卸载严重堵死 PCIe5，较最优拐点损失 -20.4% 吞吐且 DDR 翻倍 |

---

### 7.4 跨芯片 × 跨并行全景带宽与自适应比例矩阵

#### (1) 跨芯片 × 跨框架矩阵（5 类芯片平台 × 4 大模型，纯重算/卸载混合 `allow_keep_hbm=False`，seq=32K）

| 模型 (卸载精度) | 芯片平台 | 并行策略 | 可用 D2H (GB/s) | 全卸载峰值 D2H | 全卸载 MFU | 全重算 MFU | 密度阈值 (卸%/MFU) | **自适应最优 (卸/重%)** | **自适应 MFU** | **吞吐增益 (vs 全卸 / vs 全重)** | 自适应节点 DDR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DS-V4 Pro** (BF16) | **H100-80G** | FSDP (`TP4/PP1/CP2`) | 52.0 | 76.7 | 15.94% | 16.69% | 0% / 16.69% | **49% / 51%** | **18.19%** | **+14.2% / +9.0%** | 1,286 GB |
| **DS-V4 Pro** (BF16) | **H200-141G** | Megatron (`TP4/PP4/CP2`) | 45.9 | 76.7 | 14.00% | 16.22% | 0% / 16.22% | **47% / 53%** | **17.59%** | **+25.7% / +8.5%** | 1,205 GB |
| **DS-V4 Pro** (BF16) | **B200-192G** | Megatron (`TP4/PP4/CP2`) | 90.3 | 155.9 | 12.13% | 14.82% | 0% / 14.82% | **47% / 53%** | **16.02%** | **+32.1% / +8.1%** | 1,205 GB |
| **DS-V4 Pro** (BF16) | **GB200-C2C** | Megatron (`TP4/PP4/CP2`) | 196.6 | 160.0 | 16.16% | 14.14% | 100% / 16.16% | **100% / 0%** | **16.16%** | **+0.0% / +14.3%** | 2,358 GB |
| **DS-V4 Pro** (BF16) | **CXL 3.0 Pool** | Megatron (`TP4/PP4/CP2`) | 41.6 | 76.7 | 12.74% | 16.22% | 0% / 16.22% | **47% / 53%** | **17.59%** | **+38.1% / +8.5%** | 1,205 GB |
| **DS-V4 Pro** (FP8) | **H200 / B200 / GB200** | FSDP / Meg / DS | 45.9–213.0 | 37.5–76.9 | 16.0–19.2% | 14.1–16.7% | 100% | **100% / 0%** | **16.0–19.2%** | **+0.0% / +13.1–15.1%** | 1,182–1,203 GB |
| **DS-V4 Flash** (FP8) | **H100-80G** | Megatron (`TP2/PP2/CP2`) | 44.2 | 176.5 | 21.82% | 28.10%* | 0% / OOM* | **64% / 36%** | **26.22%** | **+20.2% vs 全卸 (80G 防 OOM)** | 496 GB |
| **DS-V4 Flash** (FP8) | **H200-141G** | FSDP (`TP2/PP1/CP1`) | 54.0 | 174.2 | 26.26% | 29.38% | 0% / 29.38% | **44% / 56%** | **33.08%** | **+26.0% / +12.6%** | 739 GB |
| **DS-V4 Flash** (FP8) | **H200-141G** | Megatron (`TP2/PP2/CP2`) | 45.9 | 178.5 | 22.52% | 28.13% | 0% / 28.13% | **32% / 68%** | **30.35%** | **+34.8% / +7.9%** | 313 GB |
| **DS-V4 Flash** (FP8) | **H200-141G** | DeepSpeed (`TP2/PP1/Uly2`) | 54.0 | 89.7 | 25.84% | 24.41% | 0% / 24.41% | **49% / 51%** | **27.40%** | **+6.1% / +12.3%** | 437 GB |
| **DS-V4 Flash** (FP8) | **B200-192G** | Megatron (`TP2/PP2/CP2`) | 90.3 | 381.6 | 19.59% | 26.67% | 0% / 26.67% | **32% / 68%** | **28.34%** | **+44.6% / +6.3%** | 313 GB |
| **DS-V4 Flash** (FP8) | **GB200-C2C** | FSDP (`TP2/PP1/CP1`) | 213.0 | 353.0 | 33.03% | 27.53% | 0% / 27.53% | **100% / 0%** | **33.03%** | **+0.0% / +20.0%** | 1,521 GB |
| **DS-V4 Flash** (FP8) | **GB200-C2C** | Megatron (`TP2/PP2/CP2`) | 196.6 | 428.9 | 30.66% | 27.02% | 0% / 27.02% | **73% / 27%** | **31.07%** | **+1.4% / +15.0%** | 613 GB |
| **DS-V4 Flash** (FP8) | **CXL 3.0 Pool** | Megatron (`TP2/PP2/CP2`) | 41.6 | 178.5 | 20.53% | 28.13% | 0% / 28.13% | **32% / 68%** | **29.83%** | **+45.3% / +6.0%** | 313 GB |
| **Kimi-K3** (BF16) | **H200-141G** | Megatron (`TP4/PP8/CP2`) | 45.9 | 99.8 | 15.23% | 16.38% | 0% / 16.38% | **100%w13 / 0%** | **17.92%** | **+17.7% / +9.4%** | 2,753 GB |
| **Kimi-K3** (BF16) | **B200-192G** | Megatron (`TP4/PP8/CP2`) | 90.3 | 215.8 | 13.23% | 14.84% | 0% / 14.84% | **67% / 33%** | **16.06%** | **+21.4% / +8.2%** | 2,237 GB |
| **Kimi-K3** (BF16) | **GB200-C2C** | FSDP / Megatron | 196.6–213.0 | 237–244 | 15.6–16.4% | 14.0–14.6% | 92%–99% | **100% / 0%** | **15.6–16.4%** | **+0.0% / +11.7–12.2%** | 3,413–3,460 GB |
| **GLM-5.4** (BF16) | **H200-141G** | FSDP (`TP2/PP1/CP2`) | 54.0 | 104.4 | 22.10% | 23.53% | 0% / 23.53% | **69% / 31%** | **26.34%** | **+19.2% / +11.9%** | 2,324 GB |
| **GLM-5.4** (BF16) | **B200-192G** | Megatron (`TP4/PP4/CP2`) | 90.3 | 241.3 | 12.51% | 16.00% | 0% / 16.00% | **69% / 31%** | **16.65%** | **+33.1% / +4.1%** | 1,377 GB |
| **GLM-5.4** (BF16) | **GB200-C2C** | FSDP (`TP2/PP1/CP2`) | 213.0 | 213.3 | 24.39% | 20.75% | 94% / 24.24% | **100% / 0%** | **24.39%** | **+0.0% / +17.5%** | 3,394 GB |

> *注：标注 `*` 的 H100-80G DeepSeek-V4 Flash Megatron 场景下，因 `mHC=4` 导致纯 Full AC 需 `76.2 GB > 73.6 GB`（92% HBM 安全红线），自适应优化器自动将卸载比例从 `32%` 上调至 `64%` 以确保严格不 OOM，同时相对全卸载仍提升 `+20.2%`；Kimi-K3 H200 Megatron 场景下 `100%w13` 表示自动选择 TorchTitan 风格 MoE `w13` 区域重算+卸载混合档（仅 +14% 反向算力，避开全部 PCIe Stall）。*

#### (2) 同芯片并行拓扑敏感性（DeepSeek-V4 Pro BF16，256×H200-141GB）

| 并行拓扑 | 可用 D2H (GB/s) | 全卸载峰值 / 均值 D2H | 全卸载 MFU | 全重算 MFU | 自适应比例 (卸/重%) | 自适应 MFU | 增益 (vs 全卸 / vs 全重) | 节点 DDR (全卸 → 自适应) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FSDP CP=1** (`TP4/PP1/CP1/EP32`) | 54.0 | 79.7 / 79.2 GB/s | 16.54% | 17.15% | **49% / 51%** | **18.73%** | **+13.3% / +9.2%** | 4,742 → **2,509 GB** |
| **FSDP CP=2** (`TP4/PP1/CP2/EP32`) | 54.0 | 76.7 / 76.1 GB/s | 16.46% | 16.70% | **49% / 51%** | **18.20%** | **+10.6% / +9.0%** | 2,403 → **1,286 GB** |
| **FSDP TP=8** (`TP8/PP1/CP1/EP32`) | 54.0 | 62.4 / 60.1 GB/s | 12.21% | 11.88% | **49% / 51%** | 12.74% | +4.3% / +7.2% | 3,422 → 1,859 GB |
| **Megatron PP=4** (`TP4/PP4/CP2/EP32`) | **45.9** | 76.7 / 75.7 GB/s | 14.00% | 16.22% | **47% / 53%** | **17.59%** | **+25.7% / +8.5%** | 2,358 → **1,205 GB** |
| **Megatron PP=8** (`TP4/PP8/CP2/EP32`) | **45.9** | 76.7 / 75.3 GB/s | 13.88% | 15.99% | **38% / 62%** | **16.44%** | **+18.4% / +2.8%** | 2,483 → **1,042 GB** |
| **DeepSpeed Uly=2** (`TP4/PP1/CP2/EP32`) | 54.0 | 76.7 / 76.1 GB/s | 16.46% | 16.70% | **49% / 51%** | **18.20%** | **+10.6% / +9.0%** | 2,403 → **1,286 GB** |

---

### 7.5 HBM 剩余空间协同的三态自适应寻优（Keep-HBM + DDR-Offload + Recompute）

在 H200-141GB 和 B200-192GB 等大容量 HBM 芯片上，开启 FSDP 全分片或卸载后往往留有 **60–110 GB 空闲 HBM**。将空闲 HBM 纳入统一寻优（`allow_keep_hbm=True`），优先把本需重算或带宽脉冲最恶劣的层常驻 HBM，吞吐可进一步跃升：

| 典型场景 | 卸载精度 | 全卸载 MFU | 全重算 MFU | 纯双态自适应 (卸/重 → MFU) | **三态自适应 (Keep-HBM / 卸载 / 重算 → MFU)** | **相对基线总增益 (vs 全卸 / vs 全重)** | 单卡 HBM 占用 | 节点 DDR 需求 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DS-V4 Pro** (H200 Megatron) | BF16 | 14.00% | 16.22% | 47% / 53% → 17.59% | **33% HBM / 47% 卸 / 20% 重 → 18.37%** | **+31.2% / +13.2%** | 118.5 / 141 GB | 1,205 GB |
| **DS-V4 Flash** (H200 FSDP) | FP8 | 26.26% | 29.38% | 44% / 56% → 33.08% | **37% HBM / 44% 卸 / 19% 重 → 36.33%** | **+38.4% / +23.7%** | 123.4 / 141 GB | 739 GB |
| **DS-V4 Flash** (B200 Megatron) | FP8 | 19.59% | 26.67% | 32% / 68% → 28.34% | **68% HBM / 27% 卸 / 5% 重 → 33.26%** | **+69.7% / +24.7%** | 170.7 / 192 GB | 277 GB |
| **Kimi-K3** (B200 Megatron) | BF16 | 13.23% | 14.84% | 67% / 33% → 16.06% | **33% HBM / 67% 卸 / 0% 重 → 16.74%** | **+26.5% / +12.8%** | 166.4 / 192 GB | 2,237 GB |
| **GLM-5.4** (H200 FSDP) | BF16 | 22.10% | 23.53% | 65% / 35% → 26.21% | **33% HBM / 64% 卸 / 3% 重 → 27.93%** | **+26.4% / +18.7%** | 129.1 / 141 GB | 2,180 GB |

**核心架构定律汇总**：
1. **芯片决定“带宽-算力比”与 HBM 缓冲深度**：从 H100 → H200 → B200 → GB200，算力提升（`2.3×–2.5×`）快于 PCIe 升级（`1.9×`），迫使 B200 在 BF16/轻量 MoE 上更依赖**高 HBM 余量常驻 + 精准自适应卸载比例**；而 GB200 凭借 NVLink-C2C + Grace LPDDR5X（`213 GB/s/GPU` 有效写）在绝大多数大模型上可放开至 `100%` 卸载（仅在 DeepSeek-V4 Flash Megatron 双向交错下触发 `73%/27%` 混合）。
2. **并行策略决定有效链路带宽与在途放大倍数**：`PP > 1` 触发 1F1B 双向全双工竞争（有效 D2H 下降 ~15%）且缩减单卡 HBM 缓冲余量，使最优卸载比例自动下调（如 DeepSeek-V4 Pro `PP=1: 49% → PP=4: 47% → PP=8: 38%`）；`CP=2` 相对 `CP=1` 在保持相近 MFU 的同时将节点 DDR 需求直接腰斩。
3. **自适应寻优取代“一刀切”策略**：静态阈值策略在所有层都略超链路带宽时会集体退化为全重算（`0%` 卸载），而**算密排序 + Bresenham 跨层 DMA 排空 + HBM 余量三态寻优**可全自动找到吞吐最高点，在带宽吃紧的现实集群中普遍带来 **+18%–70%（相对全卸载）** 与 **+8%–25%（相对全重算）** 的吞吐跃升，并同时节省 **35%–60% 节点 DDR 容量**。

---

## 八、对 DDR 介质的 7 维工程特性需求汇总规范

综合上述 TCO、架构差异、访存颗粒度与负载动态特性，面向 8 卡 GPU 训练节点承接 2026 前沿大模型激活卸载，DDR 介质与主机内存子系统必须满足以下量化特性规格：

| 特性维度 | 量化指标要求（每 8 卡节点） | 工程设计依据与选型底线 |
| :--- | :--- | :--- |
| **1. 容量与通道配置** | **1.5 TB – 4.0 TB / 节点**（Megatron/FP8 基线 1.5 TB；TorchTitan `ActivationStore` CP=1 + Pow2 池需 **3.0–4.0 TB**；BF16 / ZB-H2 推荐 4.0–6.0 TB），双路 ≥**12 通道/Socket** | 计入 `_PinnedBufferPool` `1.21×–1.54×` 2 的幂次碎片（优化 Slab 后可降至 ≤1.15×）与 OS 预留；DeepSeek-V4 Pro TT-FSDP CP=1 需 3,177 GB → 4096 GB 档 |
| **2. 持续写带宽与读写非对称** | 节点持续有效 **写带宽 ≥ 450–950 GB/s**（对应理论峰值 ≥ 700–1450 GB/s），读写带宽需求比 **1.4×–2.1×**，突发/均值写比 **2.5×–7.6×** | 须按异构层最恶劣峰值脉冲（如 Kimi-K3 KDA 52 GB/s、GLM-5.4 Dense 56 GB/s）而非步均写量定型；优先选高写效率原生 **DDR5-6400 / MRDIMM-8800**，慎用写效率 ~52% 的低带宽 CXL 池承接全速写 |
| **3. 访存颗粒度与内存池管理** | 宏层组 **0.4–5.2 GB**，微张量 P50 **50–138 MB**、P90 **277–830 MB**（79%–98% 字节 ≥ 64 MB）；全节点张量 DMA **1,300–4,600 OPS/s**；强制 **Pinned Memory + `< 1 MiB`（PCIe6 建议 `2–4 MiB`）小张量过滤 + `2 MB / 1 GB` HugePages + PCIe MPS=512B/MRRS=4KB** | 消除 `< 1 MiB` 控制张量（如 32 KB `rstd`）导致的 14%–22% 无效 DMA 描述符提交；对 FP8 Blockwise128 分离 payload/scale 分配规避 `528 MiB → 1024 MiB` 悬崖；维持 PCIe DMA 效率 ≥ **95%**、DRAM Row-Hit ≥ **90%–95%** |
| **4. 延迟容忍、读写切换与 NUMA 亲和性** | 平均读延迟可容忍至 **~280 ns**（Depth ≥ 2–3 层掩盖），**P99 尾延迟必须 < 0.05–0.15 ms**；PP=1 为 **0.1–0.3 Hz** 纯顺序流，PP>1 为 **7.6–14.8 Hz** 1F1B 双向混合；强制 **GPU→本地 Socket NUMA 绑定（≥3 DDR 通道/GPU）** | 规避 PP>1 高频 $t_{\text{WTR}}$ 总线翻转叠加跨 UPI/xGMI 远端访存造成的同步栅栏尾延迟放大 |
| **5. 互连匹配** | H200 级：**PCIe Gen5 x16 + FP8 卸载**；B200 级：**PCIe Gen6 x16 + MRDIMM-8800 + FP8 卸载**；高激活-算力比小模型（DeepSeek-V4 Flash）强制 **NVLink-C2C + LPDDR5X** 或回退 Full AC | 参见 4.2 节介质矩阵：DeepSeek-V4 Pro BF16 在 PCIe5 上降速 +19.5%，升级 PCIe6+MRDIMM-8800（或降精 FP8）后实现 **0.0% 停顿** |
| **6. 耐久性（TBW/day）** | 单节点持续写入 **4.5–16.6 PB/day**（单 DIMM **190–690 TBW/day**） | 彻底排除 NAND NVMe SSD（企业盘仅 1–3 DWPD），必须使用无限擦写寿命的 **DRAM / DDR5 / MRDIMM / LPDDR5X** |
| **7. RAS 可靠性与热管理** | 64–512 节点集群总 DDR 达 **0.2–2.0 PB**，强制启用 **x4 Chipkill / SDDC + On-Die ECC + Patrol Scrubbing + Hard/Soft PPR + Poison Containment**；DIMM 温度严格控制在 **< 85℃** | 防范静默数据损坏（SDC）导致训练 Loss Spike/NaN，并防止高温触发 `2× Refresh` 导致有效写带宽骤降 5%–10% |

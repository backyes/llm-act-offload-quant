# 单机运行 TorchTitan 分布式 Dry-Run 追踪与三流卸载量化设计（`tracing/` 子包）

## 1. 设计目标

在不依赖真实百卡/千卡 GPU 集群的前提下，支持在 **单台机器（0 GPU 纯 CPU 笔记本，或 1 张 GPU）** 上直接运行 TorchTitan / HuggingFace 模型的分布式图追踪（Dry-Run），获取以下 **真实分布式元信息**：

1. **张量 Shape 与切分元数据（Tensor Shapes & DTensor Placements）**：每个权重、输入输出与 PyTorch Autograd 实际保存的激活张量（`saved_tensors_hooks`）的精确本地 Shape、Dtype 与字节数。
2. **计算流（Compute Stream）**：逐层逐算子（QKV/MLA/KDA/CSA、FlashAttention、RMSNorm、MoE Router/GroupedGEMM、SwiGLU、mHC 残差混合等）的精确输入/输出 Shape、FLOPs、HBM 访存字节与算子耗时。
3. **通信流（Communication Stream）**：逐层逐集合通信（FSDP2 `AllGather`/`ReduceScatter`、TP/SP `AllGather`/`ReduceScatter`/`AllReduce`、CP `Ring`/`All-to-All`、EP `All-to-All`、PP `P2P Send/Recv`）的通信原语、通信组维度（Mesh Dim）、张量 Shape、通信字节量与耗时。
4. **卸载流与三流并行时序量化（DMA Offload/Prefetch Stream）**：基于精确捕获的「计算流 + 通信流 + 激活张量生命周期」，执行三流并发时间轴调度，输出精准的 **D2H 写带宽、H2D 读带宽、节点 DDR 存储容量、重叠掩盖率、暴露 Stall 耗时**，并支持导出 **Perfetto / `chrome://tracing` 可视化时间轴**。

---

## 2. 核心架构（双引擎同构 IR 设计）

```mermaid
flowchart TB
    subgraph Inputs["输入源（单机运行）"]
        I1["TorchTitan TOML + HF config.json"]
        I2["PyTorch nn.Module / TorchTitan Model<br/>(FakeProcessGroup + Meta/FakeTensorMode)"]
    end

    subgraph Capture["单机分布式元信息捕获层"]
        T1["torchtitan_runtime.py<br/>FakePG(world_size=N) + DeviceMesh<br/>TorchDispatchMode + saved_tensors_hooks<br/>(需 torch，0-GPU/1-GPU 单机可跑)"]
        T2["symbolic_tracer.py<br/>零依赖单机符号 Dry-Run 追踪器<br/>(无 torch 环境同样生成精确逐算子 Trace)"]
    end

    IR["trace_ir.py<br/>统一标准 ExecutionTrace IR<br/>ComputeOpRecord / CommOpRecord / SavedActivationRecord"]

    subgraph Timing["算子耗时标定与三流仿真层"]
        C1["op_cost_model.py<br/>GPU Roofline 耗时模型 + 可选单卡 CUDA Event 实测校准"]
        S1["stream_simulator.py<br/>Compute || Comm || DMA(D2H/H2D) 三流并发调度器<br/>-> 卸载带宽 / DDR 容量 / Stall / Perfetto Trace 导出"]
    end

    EVAL["evaluation/ddr_media.py & cost_benefit.py<br/>7 维 DDR 需求规格 & TCO/ROI 报告"]

    I2 --> T1 --> IR
    I1 --> T2 --> IR
    IR --> C1 --> S1 --> EVAL
```

---

## 3. 单机运行 TorchTitan 而不 OOM / 不需多卡的关键机制

在 [torchtitan_runtime.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/tracing/torchtitan_runtime.py) 中，单机运行超大规模 TorchTitan 分布式模型依赖 PyTorch 原生四大机制：

1. **`FakeStore` + `dist.init_process_group("fake", rank=0, world_size=N)`**：在单机单进程内虚拟化出 `N=256/1024` 卡的分布式世界，所有集合通信零网络阻塞、零等待，直接走元信息传播路径。
2. **`FakeTensorMode` + `torch.device("meta")`**：所有参数和激活张量仅保留 `(shape, stride, dtype, device)` 元数据，**不分配真实物理显存/内存**，在普通单机（<100 MB RAM）即可实例化 2.8T Kimi-K3 / 1.6T DeepSeek-V4 Pro / 753B GLM-5.4 模型！
3. **`TorchDispatchMode` 算子与通信截获器**：在每次 `aten.*` 和 `_c10d_functional.*` 调度时，记录算子名、输入/输出 Shape、Dtype、FLOPs、访存量与通信组 Mesh 维度。
4. **`torch.autograd.graph.saved_tensors_hooks` 激活拦截器**：直接在 PyTorch Autograd 的 `pack_hook` / `unpack_hook` 拦截每个为反向传播保存的激活张量——这正是 TorchTitan `enable_offloading` (`save_on_cpu`) 真正卸载到 DDR 的对象集合，确保激活容量与带宽统计与真实框架 100% 对齐。

---

## 4. 算子耗时标定与三流并发模型

### 4.1 Roofline 算子耗时模型 (`op_cost_model.py`)
对每个 `ComputeOpRecord`：
$$T_{\text{op}} = \max\!\left(\frac{\text{FLOPs}_{\text{op}}}{\text{TFLOPS}_{\text{peak}} \cdot \eta_{\text{compute}}},\ \frac{\text{HBM\_Bytes}_{\text{op}}}{\text{HBM\_BW} \cdot \eta_{\text{hbm}}}\right) + L_{\text{kernel\_launch}}$$
对每个 `CommOpRecord`（按 `mesh_dim` 归属节点内 NVLink 或跨节点 RDMA）：
$$T_{\text{comm}} = \alpha_{\text{lat}} + \frac{\text{Comm\_Bytes}_{\text{algo}}}{\text{Link\_BW}_{\text{eff}}}$$
当单机存在 1 张真实 GPU 时，还支持对代表性算子 Shape 做单卡 `torch.cuda.Event` 实测耗时覆盖（`calibrate_with_cuda_events`），直接用实测算子耗时替换 Roofline 估算。

### 4.2 三流并发时间轴调度 (`stream_simulator.py`)
按层精确模拟 3 条异步硬件流：
- **Compute Stream**：串行执行当前层计算算子（受其前置 `CommOp` 完成事件约束）。
- **Communication Stream**：与 Compute Stream 并发执行可重叠的集合通信（如 FSDP2 下一层 `AllGather` 预取、当前层反向 `ReduceScatter`、TP/EP 部分重叠）。
- **DMA Offload / Prefetch Stream**：
  - 前向：Layer $l$ 所有前向激活生成完毕后，发起 D2H 写入 DDR，与 Layer $l+1$ 的 Compute + Comm 流重叠；若 Layer $l$ 的 D2H 尚未完成且 HBM Staging 槽位（深度 `prefetch_depth`）已满，Compute Stream 触发 **Backpressure Stall**。
  - 反向：在 Layer $l+1$ 反向计算期间，提前 `prefetch_depth - 1` 层发起 Layer $l$ 激活的 H2D 预取；若 Layer $l$ 反向启动时 H2D 尚未完成，Compute Stream 触发 **Prefetch Stall**。

由此直接输出：
- 精确单层/整步 **Compute Time、Exposed Comm Time、Exposed DMA Stall Time、Overlap %**
- 精确 **Peak HBM（含 Staging 缓冲）与 Peak DDR（含 PP 在途微批 × 碎片系数）**
- 精确 **零停顿所需 D2H 写带宽与 H2D 读带宽**
- 一键导出 **Chrome Trace / Perfetto JSON**（3 条泳道：`Compute Stream`、`Comm Stream`、`DMA Offload/Prefetch Stream`）。

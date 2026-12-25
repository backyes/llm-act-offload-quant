# 04. TorchTitan DeepSeek-V4 Dynamic Tracing, Dual Roofline & Validation Calibration Design

> **Version**: v1.4.0 Design Specification
> **Upstream Reference**: `pytorch/torchtitan` (`main`: `torchtitan/models/deepseek_v4/`, `torchtitan/distributed/activation_store.py`, `activation_quantization.py`, `ACTIVATION_REMAT.md`, `config/parallelism.py`; `SherlockNoMad/gt_deepseek_v4` GraphTrainer PR `#5833`; `stack-dsv41/*` PR `#5791`).

---

## 1. Design Goals & System Architecture

To bridge analytical modeling (`FSDPAnalyzer`, `MegatronAnalyzer`, `DeepSpeedAnalyzer`) with real distributed execution dynamics in PyTorch **TorchTitan** (specifically focusing on the **DeepSeek-V4** model family: `debugmodel`, `deepseek_v4_flash`, `deepseek_v4_pro`), v1.4.0 introduces a closed-loop **Dynamic Trace → Dual Roofline → ActivationStore Simulation → Evaluation Bridge → Analytical Validation & Calibration** pipeline.

```mermaid
flowchart TD
    subgraph Input["1. Model & Parallelism Inputs"]
        TT["TorchTitan DeepSeek-V4<br/>(flavors.py / ParallelismConfig /<br/>ActivationRematConfig)"]
        HF["HF config.json / Catalog Presets<br/>(deepseek_v4_pro, flash, debug)"]
    end

    subgraph Driver["2. Single-Machine Execution Tracing (tracing/)"]
        LIVE["torchtitan_driver.py<br/>Mode A: FakePG + FakeTensorMode (Eager)<br/>Mode B: GraphTrainer make_fx FX Pass"]
        SYM["symbolic_tracer.py<br/>Mode C: 0-PyTorch Exact DSV4<br/>(SWA/CSA/HCA, wo_a, Compressor, Indexer, mHC)"]
    end

    subgraph IR["3. Unified ExecutionTrace IR"]
        TIR["ExecutionTrace<br/>- ComputeOpRecord (M,N,K, dtype, flops, hbm_bytes)<br/>- CommOpRecord (launch/wait DAG, mesh, algo_bytes)<br/>- SavedActivationRecord (storage_id, remat_kind, region)"]
    end

    subgraph DualRoofline["4. Dual Roofline Cost Engine"]
        CR["Compute Roofline (op_cost_model.py)<br/>Precision Ridge Point I*(BF16/FP8/FP4/FP32)<br/>+ GEMM (M,N,K) Util Decay"]
        NR["Comm Roofline (comm_roofline.py)<br/>alpha-beta Latency vs BW Regimes<br/>+ Small-Msg Ramp + 2D Hierarchical"]
    end

    subgraph Sim["5. ActivationStore 3-Stream Simulator"]
        SIM["stream_simulator.py<br/>- 1-Block Lookahead Free/Reload<br/>- 1 MiB Min & Storage Dedup<br/>- Float8Blockwise128 (1.03125 B/elem, no block-in)<br/>- Pow2 Pinned Pool + PP Duplex Contention<br/>- Launch->Wait DAG Comm Overlap"]
    end

    subgraph Downstream["6. Evaluation & Validation Loop"]
        BR["evaluation/trace_bridge.py<br/>Trace -> ArchitectureAnalysisResult -> DDR/TCO"]
        VAL["validation/comparator.py<br/>Trace vs FSDPAnalyzer MAE/MAPE"]
        CAL["validation/calibrator.py<br/>Multi-Scale x Workload CalibrationProfile"]
    end

    TT --> LIVE
    HF --> SYM
    TT -.->|Zero-Torch Fallback| SYM
    LIVE --> TIR
    SYM --> TIR
    TIR --> CR
    TIR --> NR
    CR --> SIM
    NR --> SIM
    SIM --> BR
    SIM --> VAL
    VAL --> CAL
    CAL -.->|Calibrate Analytical Factors| BR
```

---

## 2. Exact Alignment with Upstream `pytorch/torchtitan/models/deepseek_v4`

### 2.1 Model Flavors (`flavors.py`)

| Parameter | `deepseek_v4_debug` | `deepseek_v4_flash` | `deepseek_v4_pro` |
| :--- | :---: | :---: | :---: |
| `n_layers` (`dense_layers`) | 4 (`set()`) | 43 (`set()`) | 61 (`set()`) |
| `dim` / `vocab_size` | 256 / 2,048 | 4,096 / 129,280 | 7,168 / 129,280 |
| `n_heads` / `head_dim` / `rope_head_dim` | 16 / 256 / 32 | 64 / 512 / 64 | 128 / 512 / 64 |
| `q_lora_rank` / `o_lora_rank` / `n_groups` | 128 / 128 / 2 | 1,024 / 1,024 / 8 | 1,536 / 1,024 / 16 |
| `wo_b` input dim (`n_groups * o_lora_rank`) | 256 | 8,192 | 16,384 |
| `compress_ratios` schedule | `(0, 0, 4, 128)` | `(1, 1) + (4, 128)*20 + (4,)` | `(128,) + (128, 4)*30` |
| Layer mix (SWA / CSA / HCA) | 2 / 1 / 1 | 2 / 21 / 20 | 0 / 30 / 31 |
| `window_size` / `index_n_heads` / `index_head_dim` / `index_topk` | 16 / 8 / 64 / 16 | 128 / 64 / 128 / 512 | 128 / 64 / 128 / 1,024 |
| `moe_inter_dim` / `num_experts` / `top_k` / `shared` | 256 / 4 / 3 / 1 | 2,048 / 256 / 6 / 1 | 3,072 / 384 / 6 / 1 |
| `n_hash_layers` (`tid2eid` table) | 2 | 3 | 3 |
| `hc_mult` / `sinkhorn_iters` | 4 / 20 | 4 / 20 | 4 / 20 |
| Analytical Total / Active Params | ~0.04B / ~0.03B | **284.2B / 13.7B** | **1,572B / 48.6B** |

### 2.2 Key Architectural Semantics Captured

1. **Three Heterogeneous Attention Variants (`attention.py`, `compressor.py`)**:
   - **SWA (`compress_ratio <= 1`)**: Sliding-window single-head shared KV (`wkv: dim -> head_dim`), `window_size=128`.
   - **HCA (`compress_ratio == 128`)**: Adds `compressor_128` (`wkv`, `wgate`: `dim -> head_dim` under **FP32 autocast**, `coff=1`) compressing KV to `[T // 128, head_dim]`.
   - **CSA (`compress_ratio == 4`)**: Adds `compressor` (`coff=2` overlap, `wkv`/`wgate`: `dim -> 2*head_dim` in **FP32 autocast**) + `Indexer` (`wq_b: q_lora -> 64*128`, Hadamard rotation, `indexer.compressor: dim -> 2*128` in FP32, `weights_proj: dim -> 64`, `lightning_indexer` returning `int32 [T, topk]` + `topk_scores`) + `SparseIndexerLoss` (chunked teacher BMM + **TP `all_reduce("sum")` on `p_TK [T, topk]`**).
   - **Exact `DeepSeekV4Attention.Config.flops()`**: Combines sliding-window causal attention + compressed-KV attention (`min(num_keys//4, index_topk)` for CSA, `num_keys//128` for HCA) + Indexer forward scoring (`2 * index_dim * sum(num_keys//4)`) + distillation loss backward (`4 * index_dim * sum(min(num_keys//4, topk))`).
2. **Grouped Output LoRA (`wo_a` + `wo_b`)**:
   - `wo_a` computes `einsum("tgd,grd->tgr", o, wo_a)` where `g = n_groups / tp`, `d = (n_heads * head_dim) / n_groups`, `r = o_lora_rank`. Parameter count is `o_lora_rank * n_heads * head_dim`, while the saved output activation between `wo_a` and `wo_b` has shape `[T, (n_groups * o_lora_rank) / tp]` — `n_groups`× larger than scalar `o_lora_rank`!
   - `wo_b` is `RowParallelLinear(n_groups * o_lora_rank -> dim)`, issuing TP `reduce_scatter` (SP) or `all_reduce` (no SP).
3. **Hyper-Connections (`mhc.py`)**:
   - Residual stream shape is `[T / sp_div, hc_mult=4, dim]`.
   - `HcPre` runs 20-step Sinkhorn in **FP32**, producing `y [T, dim]`, `post [T, 4] (fp32)`, `comb [T, 4, 4] (fp32)`.
   - `remat.recompute_needs_tensor(x)` precedes both `hc_post` calls (`model.py:91, 113`).
4. **Hash-Routed MoE (`moe.py`)**:
   - Layers `0 .. n_hash_layers-1` select experts via `tid2eid[input_ids_T]` without a router gate GEMM or softmax logits.
5. **SPMD Parallelism & Mesh Constraints (`sharding.py`, `config/parallelism.py`)**:
   - Dense/Sparse rank-borrowing invariant: `dp_shard * cp * tp == edp_shard * ep` (so `edp_shard = (dp_shard * cp * tp) // ep`).
   - TP communication boundaries: one shared `spmd.redistribute(S(0) -> R)` AllGather at Attention input; `wq_a`, `wkv`, `compressor`, `indexer` are TP-replicated (`tp=R`); `wq_b`, `inner_attention(Q)`, `wo_a`, `wo_b` are TP-sharded; `SparseIndexerLoss._teacher` runs an extra TP `all_reduce`.
   - Upstream constraints handled explicitly in `torchtitan_driver.py`:
     - `DeepSeekV4Model.pipeline()` raises `ValueError` on `fake` PG because default fake stage metadata assumes `[T, D]` instead of `[T, hc_mult, D]`. Driver slices `config.layers[stage_start:stage_end]` per stage when PP > 1 under fake PG and injects exact `[T, hc_mult, D]` PP P2P `CommOpRecord`s.
     - `DeepSeekV4Model.__init__()` raises `NotImplementedError` when `cp > 1`; driver validates and reports this cleanly (while allowing analytical/symbolic what-if exploration when requested).

---

## 3. Dual Roofline Cost Model

### 3.1 Compute Roofline (`tracing/op_cost_model.py`)

For each `ComputeOpRecord` with `(flops, hbm_bytes, op_dtype, op_category, input_shapes)`:

1. **Precision-Aware Peak Compute**:
   - Respects `op.compute_dtype` (e.g., FP32 for `Compressor` / `HcPre` Sinkhorn / `SparseIndexerLoss`, falling back to `hw.gpu_bf16_tflops * 0.25` for FP32 Tensor/Vector throughput; otherwise `hw.peak_tflops_for_precision(dist.compute_dtype)` for BF16 / FP8 / FP4).
   - **Hardware Ridge Point**: $I^*(\text{dtype}) = \frac{P_{\text{eff}}(\text{dtype})}{B_{\text{HBM,eff}}}$ (FLOPs/Byte).
   - **Arithmetic Intensity**: $I_{\text{op}} = \frac{\text{FLOPs}}{\text{HBM\_Bytes}}$.
   - Regime classification: `compute_bound` when $I_{\text{op}} \ge I^*$, else `memory_bound`.
2. **GEMM $(M, N, K)$ Shape-Dependent Utilization Curve**:
   - Small-$M$ MoE GroupedGEMMs (when routed tokens per expert $M_{\text{expert}} = \frac{T \cdot k \cdot c}{E}$ is small) or narrow projections suffer wave quantization and tile under-utilization:
     $$\eta_{\text{shape}}(M, N, K) = \frac{M}{M + M_0} \cdot \frac{N}{N + N_0} \cdot \frac{K}{K + K_0}$$
     with calibrated tile-saturation constants ($M_0 = 64$, $N_0 = 64$, $K_0 = 64$, floored at `0.15` for tiny routing/index projections).
3. **Duration Equation**:
   $$T_{\text{op}} = \max\!\left(\frac{\text{FLOPs}}{P_{\text{eff}}(\text{dtype}) \cdot \eta_{\text{cat}} \cdot \eta_{\text{shape}}}, \; \frac{\text{HBM\_Bytes}}{B_{\text{HBM,eff}}}\right) + \tau_{\text{launch}}$$

### 3.2 Communication Roofline (`tracing/comm_roofline.py`)

For each `CommOpRecord` with `(primitive, mesh_dim, group_size, payload_bytes, algo_bytes)`:

1. **Topology Resolution**:
   - `intra_node`: `group_size <= hw.gpus_per_node` and mesh spans single node (TP, intra-node EP, intra-node HSDP shard) → uses `hw.intra_node_bw_gb_s` (NVLink / NVSwitch) and low latency $\alpha_{\text{intra}}$ (~12–18 $\mu$s).
   - `inter_node`: crosses nodes directly (PP P2P, cross-node DP replicate) → uses `hw.inter_node_bw_gb_s` (IB/RoCE NIC) and higher latency $\alpha_{\text{inter}}$ (~40–60 $\mu$s).
   - `hierarchical`: spans both intra-node and inter-node ranks (large FSDP `dp_shard > gpus_per_node`, cross-node EP `all_to_all` / DeepEP) → decomposes into intra-node NVLink phase + inter-node RDMA rail phase (`nodes = ceil(group_size / gpus_per_node)`).
2. **Collective Algorithm Volume & Latency Scaling**:
   - Ring/Tree scaling for `all_reduce`, `all_gather`, `reduce_scatter`; pairwise/hierarchical scaling for `all_to_all` (with DeepEP / HybridEP latency factor); point-to-point for `p2p_send_recv`.
   - Step-count latency overhead: $\alpha_{\text{eff}} = \alpha_{\text{base}} \cdot (1 + c_{\text{topo}} \log_2(G))$.
3. **Small-Message Bandwidth Saturation Ramp (Communication Roofline Knee)**:
   $$\beta_{\text{eff}}(S) = \beta_{\text{peak,topo}} \cdot \eta_{\text{proto}} \cdot \frac{S}{S + S_{1/2}}$$
   where $S_{1/2}$ is the half-bandwidth message size (`2 MiB` intra-node NVLink, `8 MiB` inter-node RDMA).
4. **Regime & Duration**:
   $$T_{\text{comm}} = \alpha_{\text{eff}} + \frac{V_{\text{algo}}}{\beta_{\text{eff}}(S)}$$
   - Regime is `latency_bound` when $\alpha_{\text{eff}} > \frac{V_{\text{algo}}}{\beta_{\text{eff}}(S)}$ (common for small `SparseIndexerLoss` TP `all_reduce`, router `all_to_all` splits, or tiny debug shapes), else `bw_bound`.

---

## 4. TorchTitan `ActivationStore` & `Float8Blockwise128Quantizer` 3-Stream Semantics

In [stream_simulator.py](file:///home/antigravity/llm-act-offload-quant/src/llm_act_offload_quant/tracing/stream_simulator.py), TorchTitan's production offload engine (`torchtitan/distributed/activation_store.py`) is modeled directly:

1. **Storage Deduplication & 1 MiB Filter**:
   - Duplicate `storage_id` views within a block are counted and transferred **once**.
   - Storages `< offload_min_bytes` (`1 MiB` in TorchTitan `ActivationStore`, configurable) remain resident in HBM.
2. **Remat Policy Selection (`torch_remat`)**:
   - `default_w13_recomp` (TorchTitan `DefaultActivationRematConfig`): retains all regions except `*routed_experts.w13.*` (recomputes MoE routed gate+up projection during backward replay, saving massive top-$k$ activation volume while keeping EP `dispatch`/`combine` and `w2`).
   - `full` (`FullActivationRematConfig`): keeps only `CHECKPOINT_INPUT` (`[T, hc_mult, D]`) and non-recomputable metadata.
   - `none`: saves all forward activations (zero recompute).
3. **Exact `Float8Blockwise128Quantizer` Accounting**:
   - BF16/FP16 tensors matching quantized regions are stored as `float8_e4m3fn` + `fp32` scale per 128 elements:
     $$\text{bytes}_{\text{fp8\_blk128}} = N \cdot \left(1 + \frac{4}{128}\right) = 1.03125 \cdot N$$
   - Tensors with `remat_kind == "CHECKPOINT_INPUT"` (block input `[T, hc_mult, D]`), `dtype == "fp32"`, or `dtype.startswith("int")` are **never quantized** (`quantizable=False`), staying at original width!
4. **1-Block Lookahead Scheduling & Last-Block Override**:
   - Forward: Block $i$ D2H transfers overlap Block $i+1$ forward; GPU copy of Block $i$ is freed at the end of Block $i+1$ (`copy_done_event`), capping active GPU staging to 2 groups.
   - Backward: Block $i+1$ gradient triggers Block $i$ H2D reload (`reload_event`), overlapping Block $i+1$ backward.
   - Last block of each PP stage (or `mtp_layers[-1]` if MTP enabled) is kept on GPU when `keep_last_block_on_gpu=True`.
5. **Pinned Buffer Pool & Bidirectional Bandwidth Contention**:
   - When `pinned_pool_pow2_rounding=True`, each offloaded storage reserves `next_power_of_two(nbytes)` in host pinned memory (matching `_PinnedBufferPool` for CUDA Graph compatibility & dynamic EP token counts).
   - Under `pp_size > 1`, concurrent D2H (one microbatch) + H2D (another microbatch) share the host interconnect & DDR mixed-RW budget (`pcie_duplex_eff` + `ddr_eff_mixed_bw_per_node_gb_s`, faithfully reflecting TorchTitan's GB300 measurement: 180 → 85 GB/s/GPU under PP!).
   - Under `fsdp_cpu_offload=True`, backward activation H2D reload waits on FSDP2 `all_gather_copy_in_stream` serialization so parameter AllGather overlaps activation reload cleanly.
6. **True `(launch_op_id -> wait_op_id)` DAG Overlap**:
   - Whenever `CommOpRecord` carries valid `(launch_op_id, wait_op_id)` (from `_c10d_functional.wait_tensor` tracing or structured DAG generation), the simulator computes the exact concurrent compute time between `launch_op_id` and `wait_op_id` to derive exposed communication stall `max(0, comm_dur - concurrent_compute_dur)`, rather than relying on static `overlap_fraction`!

---

## 5. Evaluation Bridge & Validation/Calibration Subpackage

### 5.1 `evaluation/trace_bridge.py`
Converts `(ExecutionTrace, TraceOffloadReport)` directly into `ArchitectureAnalysisResult`, allowing dynamic TorchTitan traces to drive:
- `evaluate_ddr_requirements(model, hw, dist, arch=bridge_arch)` (all 7 DDR dimensions, Read vs. Write BW separation, sustained avg GB/s, per-layer/per-tensor write sizes)
- `evaluate_strategy_tco(model, hw, dist, cost, arch=bridge_arch)` (CAPEX/OPEX/RAS/Stall TCO & ROI)

### 5.2 `validation/` Subpackage
- **`validation/comparator.py`**: Runs both dynamic trace (`ExecutionTrace + TraceOffloadReport`) and analytical `FSDPAnalyzer` on identical `(model, hw, dist)` inputs and computes per-metric relative error, MAE, and MAPE across:
  - Per-layer saved & offloaded activation MB
  - Forward/backward compute ms & exposed comm ms
  - Peak D2H write & H2D read BW (GB/s/GPU)
  - Recommended node DDR capacity (GB) and step slowdown (%)
- **`validation/calibrator.py`**: Sweeps across GPU cluster scales (`num_nodes` / `world_size` ∈ `[8, 64, 256, 1024]`) and workload regimes (`seq_len`, `moe_capacity_factor`, `compute_dtype`, `activation_strategy`) to fit a serializable `CalibrationProfile` (JSON) containing empirical compute utilization factor, communication exposure factor, and activation/pinned-pool scaling ratios.

---

## 6. Verification & Testing Plan

Every new or modified module receives mirrored unit tests in `tests/unit/` plus CLI E2E coverage in `tests/integration/test_cli_e2e.py`:
- `tests/unit/tracing/test_comm_roofline.py`
- `tests/unit/tracing/test_torchtitan_driver.py` (tests live guard, mocked TorchTitan `deepseek_v4` FakePG + `wait_tensor` + `saved_tensors_hooks` + `storage_id` dedup + PP stage slicing + FX GraphTrainer parser + automatic symbolic fallback)
- `tests/unit/evaluation/test_trace_bridge.py`
- `tests/unit/validation/test_comparator.py`
- `tests/unit/validation/test_calibrator.py`
- Updated tests for `catalog`, `modeling`, `adapters/torchtitan`, `tracing/op_cost_model`, `tracing/symbolic_tracer`, `tracing/stream_simulator`, and `integration/test_cli_e2e`.

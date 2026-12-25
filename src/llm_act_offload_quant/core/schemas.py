"""Domain data models, validation contracts, and structured report schemas.

This module defines the immutable/validated configuration dataclasses for:
  1. ModelConfig: Dense, MoE, LatentMoE, mHC, MLA/KDA/DSA/CSA+HCA, and Loop Transformer LLMs.
  2. HardwareConfig: GPU/NPU HBM, Tensor Core FLOPS, PCIe/C2C interconnect, and Host/Tiered DDR specs.
  3. DistributedConfig: FSDP, Megatron-LM, and DeepSpeed parallelism & activation strategies.
  4. CostConfig: CAPEX/OPEX/TCO economic parameters for Recomputation vs. Offloading ROI analysis.
  5. Result dataclasses for memory/compute, distributed architectures, DDR evaluation, and TCO reports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

FrameworkType = Literal["fsdp", "megatron", "deepspeed"]
ComputePrecision = Literal["bf16", "fp8", "fp4"]
ActivationPrecision = Literal["bf16", "fp8", "fp4"]
AttentionType = Literal[
    "gqa",              # Standard Grouped-Query Attention with FlashAttention
    "mla",              # Multi-Head Latent Attention (compressed KV)
    "mla_dsa",          # MLA + DeepSeek Sparse Attention / IndexShare (GLM-5.3 / GLM-5.4)
    "csa_hca_mqa",      # Compressed Sparse + Heavily Compressed Attention w/ shared-KV MQA (DeepSeek-V4)
    "hybrid_kda_mla",   # Hybrid Kimi Delta Attention (linear) + Gated MLA (Kimi-K3)
]
ActivationStrategy = Literal[
    "no_opt",             # Keep all activations in HBM (baseline, often OOM)
    "full_ac",            # Full activation checkpointing (recompute entire layer, no DDR offload)
    "selective_ac",       # Selective recomputation (recompute attention/nonlinearities, no DDR offload)
    "ddr_offload_bf16",   # Full-layer BF16 activation offloading to DDR (zero recompute FLOPs)
    "ddr_offload_fp8",    # Full-layer FP8-compressed activation offloading to DDR
    "ddr_offload_fp4",    # Full-layer FP4/MXFP4-compressed activation offloading to DDR
    "hybrid_sac_offload", # Selective AC + offload remaining linear/MLP activations to DDR
]
OffloadGranularity = Literal[
    "none",
    "full_layer",
    "selective_attn_recompute",
    "checkpoint_boundary",
]
PPScheduleType = Literal["1f1b", "interleaved_1f1b", "gpipe", "zerobubble_h2"]
FSDPShardingType = Literal["FULL_SHARD", "SHARD_GRAD_OP", "HYBRID_SHARD"]
RematPolicyType = Literal["legacy", "default_w13_recomp", "full", "none"]


@dataclass
class ModelConfig:
    """Large Language Model architecture and training batch parameters.

    Supports both classical dense/MoE Transformers and 2026 frontier architectures:
      - DeepSeek-V4 / Pro / Flash / Debug: mHC (hc_mult=4), heterogeneous SWA/CSA/HCA shared-KV MQA,
        grouped wo_a/wo_b LoRA, FP32 Compressor/Indexer, Hash-Routed MoE, and optional MTP.
      - Kimi-K3: Hybrid KDA + Gated MLA, LatentMoE (routed_expert_hidden_size), AttnRes.
      - GLM-5.3 / GLM-5.4: MLA + DSA + IndexShare, Loop Transformer (loop_layers x loop_iterations).
    """

    name: str
    num_layers: int
    hidden_size: int
    ffn_hidden_size: int                  # Expert FFN intermediate size for MoE, or dense FFN size
    num_attention_heads: int
    num_kv_heads: int
    vocab_size: int = 128256
    seq_len: int = 32768
    micro_batch_size: int = 1
    global_batch_size: int = 1024
    dtype_bytes: int = 2                  # 2 bytes for BF16/FP16
    use_swiglu: bool = True               # 3-matrix gated MLP (SwiGLU/SiTU) vs 2-matrix MLP
    use_flash_attention: bool = True
    tie_word_embeddings: bool = False
    # Attention architecture details
    attention_type: AttentionType = "gqa"
    head_dim_override: Optional[int] = None   # Explicit head dim when != hidden_size / num_heads
    q_lora_rank: int = 0                      # Low-rank Q projection dim (MLA / DeepSeek-V4)
    kv_lora_rank: int = 0                     # Low-rank KV latent dim (MLA / Kimi-K3)
    o_lora_rank: int = 0                      # Grouped output low-rank dim per group (DeepSeek-V4)
    o_lora_n_groups: int = 1                  # Number of wo_a output groups (Pro=16, Flash=8, Debug=2)
    linear_attn_ratio: float = 0.0            # Fraction of layers using linear attention (e.g. 69/93 KDA)
    sparse_attn_window_tokens: int = 2048     # Effective sparse attended tokens per query (DSA / fallback)
    # DeepSeek-V4 TorchTitan heterogeneous sparse-attention & indexer fields
    compress_ratios: tuple[int, ...] = ()     # Per-layer KV compress ratio (<=1 SWA, 4 CSA, 128 HCA)
    window_size: int = 128                    # Causal sliding window size (DeepSeek-V4 = 128)
    index_n_heads: int = 0                    # CSA lightning indexer heads (Pro/Flash = 64, Debug = 8)
    index_head_dim: int = 0                   # CSA lightning indexer head dim (Pro/Flash = 128, Debug = 64)
    index_topk: int = 0                       # CSA top-k compressed slots (Pro = 1024, Flash = 512)
    # MoE parameters
    is_moe: bool = False
    num_experts: int = 1
    moe_top_k: int = 1
    moe_layer_freq: float = 1.0               # Fraction of physical layers that are MoE
    dense_ffn_hidden_size: Optional[int] = None  # Dense layer FFN size when first_k_dense > 0
    moe_shared_experts: int = 0
    moe_capacity_factor: float = 1.0
    routed_expert_hidden_size: Optional[int] = None  # LatentMoE routed input dim (Kimi-K3 = 3584)
    n_hash_layers: int = 0                    # First-k MoE layers using tid2eid hash routing (DS-V4 = 3)
    # 2026 Frontier residual & depth innovations
    hc_mult: int = 1                          # Hyper-Connections residual stream count (DeepSeek-V4 mHC = 4)
    sinkhorn_iters: int = 20                  # FP32 Sinkhorn iterations in HcPre (DeepSeek-V4 = 20)
    attn_res_block_size: int = 0              # Cross-depth Attention Residuals block size (Kimi-K3 = 12)
    loop_layers: int = 0                      # Number of weight-shared looped layers (GLM-5.4 = 28)
    loop_iterations: int = 1                  # Loop execution count for looped block (GLM-5.4 = 2)
    n_mtp_layers: int = 0                     # Multi-Token Prediction auxiliary layers (DeepSeek-V4)
    # Reference published counts (optional annotation for validation/reporting)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {self.num_layers}")
        if self.hidden_size <= 0 or self.ffn_hidden_size <= 0:
            raise ValueError("hidden_size and ffn_hidden_size must be > 0")
        if self.num_attention_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("num_attention_heads and num_kv_heads must be > 0")
        if self.seq_len <= 0 or self.micro_batch_size <= 0 or self.global_batch_size <= 0:
            raise ValueError("seq_len, micro_batch_size, and global_batch_size must be > 0")
        if self.hc_mult < 1:
            raise ValueError(f"hc_mult must be >= 1, got {self.hc_mult}")
        if self.o_lora_n_groups < 1:
            raise ValueError(f"o_lora_n_groups must be >= 1, got {self.o_lora_n_groups}")
        if self.n_hash_layers < 0 or self.n_mtp_layers < 0:
            raise ValueError("n_hash_layers and n_mtp_layers must be >= 0")
        if self.loop_layers < 0 or self.loop_layers > self.num_layers:
            raise ValueError(f"loop_layers must be in [0, num_layers], got {self.loop_layers}")
        if self.loop_iterations < 1:
            raise ValueError(f"loop_iterations must be >= 1, got {self.loop_iterations}")
        if not (0.0 <= self.moe_layer_freq <= 1.0):
            raise ValueError(f"moe_layer_freq must be in [0, 1], got {self.moe_layer_freq}")
        if not (0.0 <= self.linear_attn_ratio <= 1.0):
            raise ValueError(f"linear_attn_ratio must be in [0, 1], got {self.linear_attn_ratio}")
        if isinstance(self.compress_ratios, list):
            self.compress_ratios = tuple(int(r) for r in self.compress_ratios)

    @property
    def head_dim(self) -> int:
        if self.head_dim_override is not None:
            return self.head_dim_override
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_hidden_size(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def resolved_o_lora_out_dim(self) -> int:
        """Total grouped output LoRA dimension feeding `wo_b` (`n_groups * o_lora_rank`)."""
        if self.o_lora_rank <= 0:
            return self.hidden_size
        return self.o_lora_rank * max(1, self.o_lora_n_groups)

    def layer_compress_ratio(self, layer_idx: int) -> int:
        """Return the KV compression ratio for physical layer `layer_idx`."""
        if not self.compress_ratios:
            return 4 if self.attention_type == "csa_hca_mqa" else 1
        return self.compress_ratios[layer_idx % len(self.compress_ratios)]

    @property
    def csa_layer_fraction(self) -> float:
        """Fraction of physical layers using CSA (`compress_ratio == 4`)."""
        if not self.compress_ratios:
            return 0.5 if self.attention_type == "csa_hca_mqa" else 0.0
        n = min(self.num_layers, len(self.compress_ratios))
        return sum(1 for r in self.compress_ratios[:n] if r == 4) / float(max(1, n))

    @property
    def hca_layer_fraction(self) -> float:
        """Fraction of physical layers using HCA (`compress_ratio > 4`, e.g. 128)."""
        if not self.compress_ratios:
            return 0.5 if self.attention_type == "csa_hca_mqa" else 0.0
        n = min(self.num_layers, len(self.compress_ratios))
        return sum(1 for r in self.compress_ratios[:n] if r > 4) / float(max(1, n))

    @property
    def swa_layer_fraction(self) -> float:
        """Fraction of physical layers using SWA (`compress_ratio <= 1`)."""
        if not self.compress_ratios:
            return 0.0 if self.attention_type == "csa_hca_mqa" else 1.0
        n = min(self.num_layers, len(self.compress_ratios))
        return sum(1 for r in self.compress_ratios[:n] if r <= 1) / float(max(1, n))

    @property
    def effective_num_layers(self) -> int:
        """Total effective forward-pass layer executions (accounts for Loop Transformer)."""
        if self.loop_layers > 0 and self.loop_iterations > 1:
            return self.num_layers + self.loop_layers * (self.loop_iterations - 1)
        return self.num_layers

    @property
    def loop_activation_multiplier(self) -> float:
        """Ratio of effective execution depth to physical weight layers."""
        return self.effective_num_layers / float(self.num_layers)


@dataclass
class HardwareConfig:
    """Accelerator (GPU/NPU), GPU-Host interconnect, and Host/Tiered DDR media specs."""

    name: str
    gpu_name: str
    gpu_hbm_gb: float
    gpu_bf16_tflops: float
    gpu_fp8_tflops: Optional[float] = None     # Auto-defaults to 2x BF16 if None
    gpu_fp4_tflops: Optional[float] = None     # None if GPU lacks native FP4 Tensor Cores (e.g. H100/H200)
    gpu_compute_eff: float = 0.48              # Achieved BF16 GEMM/Attn efficiency on layer compute
    gpu_hbm_bw_tb_s: float = 3.35
    gpus_per_node: int = 8
    num_nodes: int = 32
    # GPU <-> Host Interconnect (per GPU)
    interconnect_type: str = "PCIe Gen5 x16"
    pcie_bw_gb_s_unidir: float = 52.0      # Effective payload unidirectional BW per GPU (GB/s)
    pcie_duplex_eff: float = 0.85          # Efficiency under simultaneous bidirectional D2H + H2D
    # Intra-node / Inter-node collective network
    intra_node_bw_gb_s: float = 450.0      # Unidirectional NVLink/HCC BW per GPU
    inter_node_bw_gb_s: float = 50.0       # Per-GPU RDMA NIC BW (e.g., 400Gbps IB = 50 GB/s)
    # Host / Tiered DDR Media Specs (per node)
    numa_sockets_per_node: int = 2
    ddr_type: str = "DDR5-6400 RDIMM"
    ddr_channels_per_socket: int = 12
    ddr_mt_s: float = 6400.0
    ddr_bus_width_bytes: int = 8           # 64-bit data channel = 8 bytes
    ddr_capacity_per_node_gb: float = 2048.0
    ddr_read_eff: float = 0.78
    ddr_write_eff: float = 0.65
    ddr_mixed_rw_eff: float = 0.60
    ddr_base_latency_ns: float = 90.0
    ddr_p99_jitter_us: float = 25.0
    ddr_is_cxl: bool = False
    ddr_dimms_per_node: int = 24
    # Optional media-tier cost attributes (used by TCO analyzer if overridden)
    ddr_price_per_gb_usd: float = 9.5      # Typical enterprise DDR5-6400 RDIMM $/GB
    interconnect_upgrade_per_node_usd: float = 0.0  # CXL switch/PCIe6/platform delta per node
    dimm_active_extra_power_w: float = 11.0  # Incremental power per added/active 128GB DIMM (W)

    def __post_init__(self) -> None:
        if self.gpu_hbm_gb <= 0 or self.gpu_bf16_tflops <= 0:
            raise ValueError("gpu_hbm_gb and gpu_bf16_tflops must be > 0")
        if self.gpus_per_node <= 0 or self.num_nodes <= 0:
            raise ValueError("gpus_per_node and num_nodes must be > 0")
        if self.pcie_bw_gb_s_unidir <= 0 or self.ddr_mt_s <= 0:
            raise ValueError("pcie_bw_gb_s_unidir and ddr_mt_s must be > 0")
        if self.ddr_capacity_per_node_gb <= 0:
            raise ValueError("ddr_capacity_per_node_gb must be > 0")

    @property
    def total_gpus(self) -> int:
        return self.gpus_per_node * self.num_nodes

    @property
    def gpus_per_socket(self) -> float:
        return self.gpus_per_node / max(1, self.numa_sockets_per_node)

    @property
    def ddr_peak_bw_per_socket_gb_s(self) -> float:
        """Theoretical peak DDR bandwidth per NUMA socket (decimal GB/s)."""
        return self.ddr_channels_per_socket * self.ddr_mt_s * self.ddr_bus_width_bytes / 1000.0

    @property
    def ddr_peak_bw_per_node_gb_s(self) -> float:
        return self.ddr_peak_bw_per_socket_gb_s * self.numa_sockets_per_node

    @property
    def ddr_eff_read_bw_per_node_gb_s(self) -> float:
        return self.ddr_peak_bw_per_node_gb_s * self.ddr_read_eff

    @property
    def ddr_eff_write_bw_per_node_gb_s(self) -> float:
        return self.ddr_peak_bw_per_node_gb_s * self.ddr_write_eff

    @property
    def ddr_eff_mixed_bw_per_node_gb_s(self) -> float:
        return self.ddr_peak_bw_per_node_gb_s * self.ddr_mixed_rw_eff

    def supports_compute_precision(self, compute_dtype: ComputePrecision) -> bool:
        """Return True if this GPU natively supports the requested compute precision."""
        if compute_dtype == "fp4":
            return self.gpu_fp4_tflops is not None and self.gpu_fp4_tflops > 0
        return True

    def peak_tflops_for_precision(self, compute_dtype: ComputePrecision) -> float:
        """Return peak dense Tensor Core TFLOPS for the given compute precision."""
        if compute_dtype == "bf16":
            return self.gpu_bf16_tflops
        if compute_dtype == "fp8":
            return self.gpu_fp8_tflops if self.gpu_fp8_tflops is not None else self.gpu_bf16_tflops * 2.0
        if compute_dtype == "fp4":
            if self.gpu_fp4_tflops is not None:
                return self.gpu_fp4_tflops
            return self.peak_tflops_for_precision("fp8")
        raise ValueError(f"Unsupported compute_dtype: {compute_dtype}")

    def achieved_tflops_for_precision(self, compute_dtype: ComputePrecision) -> float:
        """Return achieved effective TFLOPS accounting for precision-specific kernel efficiency."""
        peak = self.peak_tflops_for_precision(compute_dtype)
        eff_scale = {"bf16": 1.0, "fp8": 0.90, "fp4": 0.80}[compute_dtype]
        return peak * self.gpu_compute_eff * eff_scale


@dataclass
class DistributedConfig:
    """Distributed training architecture and activation management configuration."""

    framework: FrameworkType = "megatron"
    tp_size: int = 8
    pp_size: int = 4
    cp_size: int = 1
    ep_size: int = 8
    dp_size: Optional[int] = None
    sequence_parallel: bool = True
    # Compute & Activation precision controls
    compute_dtype: ComputePrecision = "bf16"
    activation_dtype: Optional[ActivationPrecision] = None    # Overrides offload precision if set
    # Activation strategy (unified high-level knob + fine-grained controls)
    activation_strategy: ActivationStrategy = "ddr_offload_bf16"
    offload_ratio: float = 1.0              # Fraction of effective layers offloaded (when offload active)
    offload_granularity: Optional[OffloadGranularity] = None  # Auto-derived from activation_strategy if None
    offload_dtype_bytes: Optional[float] = None               # Auto-derived (2.0 BF16 / 1.0 FP8 / 0.5 FP4)
    prefetch_depth: int = 2                 # HBM staging buffer depth (2 = double buffering)
    overlap_efficiency: float = 0.85        # Effective compute window usable for async DMA overlap
    pinned_frag_factor: float = 1.25        # Slab fragmentation + pinned ring-buffer + NUMA alignment
    host_os_reserve_gb: float = 64.0        # Host OS / PyTorch / NCCL / dataloader RAM per node
    # FSDP / TorchTitan 2026 ActivationStore & torch_remat controls
    fsdp_sharding_strategy: FSDPShardingType = "FULL_SHARD"
    fsdp_hybrid_group_size: int = 8
    fsdp_cpu_offload: bool = False
    fsdp_prefetch_units: int = 2
    remat_policy: RematPolicyType = "legacy"  # "default_w13_recomp" mirrors DefaultActivationRematConfig
    offload_min_bytes: int = 1 << 20          # 1 MiB threshold (torchtitan/distributed/activation_store.py)
    keep_last_block_on_gpu: bool = False      # BlockRematOverride keeping stage's last block resident in HBM
    quantize_block_input: bool = True         # False under Float8Blockwise128Quantizer (block input stays BF16)
    fp8_blockwise_scale_overhead: bool = False  # True -> 1.03125 B/elem (e4m3fn + fp32 scale / 128)
    pinned_pool_pow2_rounding: bool = False   # True -> _PinnedBufferPool next-power-of-two host rounding
    torchtitan_activation_store_mode: bool = False  # Enable exact TorchTitan ActivationStore + Float8 rules
    # Megatron-specific
    pp_schedule: PPScheduleType = "1f1b"
    virtual_pipeline_stages: int = 1
    distributed_optimizer: bool = True
    # DeepSpeed-specific
    zero_stage: int = 3
    zero_offload_optimizer: bool = False
    zero_offload_param: bool = False
    ulysses_sp_size: int = 1
    ds_cpu_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.tp_size < 1 or self.pp_size < 1 or self.cp_size < 1 or self.ep_size < 1:
            raise ValueError("Parallelism sizes (tp, pp, cp, ep) must be >= 1")
        if not (0.0 <= self.offload_ratio <= 1.0):
            raise ValueError(f"offload_ratio must be in [0, 1], got {self.offload_ratio}")
        if self.prefetch_depth < 1:
            raise ValueError(f"prefetch_depth must be >= 1, got {self.prefetch_depth}")
        if not (0.0 < self.overlap_efficiency <= 1.0):
            raise ValueError(f"overlap_efficiency must be in (0, 1], got {self.overlap_efficiency}")
        if self.zero_stage not in (1, 2, 3):
            raise ValueError(f"zero_stage must be 1, 2, or 3, got {self.zero_stage}")
        if self.offload_min_bytes < 0:
            raise ValueError(f"offload_min_bytes must be >= 0, got {self.offload_min_bytes}")

    @property
    def effective_cp_size(self) -> int:
        if self.framework == "deepspeed":
            return max(self.cp_size, self.ulysses_sp_size)
        return self.cp_size

    @property
    def resolved_offload_enabled(self) -> bool:
        if self.framework == "deepspeed" and self.ds_cpu_checkpointing:
            return True
        return self.activation_strategy in (
            "ddr_offload_bf16",
            "ddr_offload_fp8",
            "ddr_offload_fp4",
            "hybrid_sac_offload",
        ) and self.offload_ratio > 0.0

    @property
    def resolved_granularity(self) -> OffloadGranularity:
        if self.offload_granularity is not None:
            return self.offload_granularity
        if self.framework == "deepspeed" and self.ds_cpu_checkpointing:
            return "checkpoint_boundary"
        mapping: dict[ActivationStrategy, OffloadGranularity] = {
            "no_opt": "none",
            "full_ac": "checkpoint_boundary",
            "selective_ac": "selective_attn_recompute",
            "ddr_offload_bf16": "full_layer",
            "ddr_offload_fp8": "full_layer",
            "ddr_offload_fp4": "full_layer",
            "hybrid_sac_offload": "selective_attn_recompute",
        }
        return mapping[self.activation_strategy]

    @property
    def resolved_activation_dtype_name(self) -> ActivationPrecision:
        if self.activation_dtype is not None:
            return self.activation_dtype
        if self.offload_dtype_bytes is not None:
            if self.offload_dtype_bytes <= 0.6:
                return "fp4"
            if self.offload_dtype_bytes <= 1.2:
                return "fp8"
            return "bf16"
        if self.activation_strategy == "ddr_offload_fp4":
            return "fp4"
        if self.activation_strategy == "ddr_offload_fp8":
            return "fp8"
        return "bf16"

    @property
    def resolved_offload_dtype_bytes(self) -> float:
        if self.offload_dtype_bytes is not None:
            return self.offload_dtype_bytes
        if self.activation_dtype is not None:
            return {"bf16": 2.0, "fp8": 1.0, "fp4": 0.5}[self.activation_dtype]
        if self.activation_strategy == "ddr_offload_fp4":
            return 0.5
        if self.activation_strategy == "ddr_offload_fp8":
            return 1.0
        return 2.0

    def resolve_dp(self, total_gpus: int) -> int:
        denom = self.tp_size * self.pp_size * self.effective_cp_size
        if self.dp_size is not None:
            if self.dp_size * denom != total_gpus:
                raise ValueError(
                    f"Parallelism mismatch: dp({self.dp_size}) * tp({self.tp_size}) * "
                    f"pp({self.pp_size}) * cp({self.effective_cp_size}) != total_gpus({total_gpus})"
                )
            return self.dp_size
        if total_gpus % denom != 0:
            raise ValueError(
                f"total_gpus({total_gpus}) is not divisible by tp({self.tp_size}) * "
                f"pp({self.pp_size}) * cp({self.effective_cp_size}) = {denom}"
            )
        return total_gpus // denom

    def resolve_edp_shard(self, total_gpus: int) -> int:
        """Resolve TorchTitan sparse expert-data-parallel shard degree.

        Enforces `torchtitan/config/parallelism.py:162`:
            dp_shard * cp * tp == edp_shard * ep
        where EP borrows ranks from the dense `(dp_shard, cp, tp)` region.
        """
        dp = self.resolve_dp(total_gpus)
        dp_shard = (
            min(dp, max(1, self.fsdp_hybrid_group_size))
            if self.fsdp_sharding_strategy == "HYBRID_SHARD"
            else dp
        )
        dense_region = dp_shard * self.effective_cp_size * self.tp_size
        if self.ep_size <= 1:
            return dense_region
        if dense_region % self.ep_size != 0:
            raise ValueError(
                f"TorchTitan mesh constraint violated: dp_shard({dp_shard}) * cp({self.effective_cp_size}) * "
                f"tp({self.tp_size}) = {dense_region} must be divisible by ep({self.ep_size})"
            )
        return dense_region // self.ep_size


@dataclass
class CostConfig:
    """Economic and TCO parameters for Recomputation vs. Activation Offloading evaluation."""

    gpu_hour_usd: float = 3.20            # Fully-loaded GPU-hour cost (CAPEX+DC+net amortised, e.g. H200/B200)
    baseline_node_ddr_gb: float = 1024.0  # Baseline DDR5 already included in standard 8-GPU node
    ddr_price_per_gb_usd: Optional[float] = None  # Defaults to HardwareConfig.ddr_price_per_gb_usd if None
    dimm_capacity_gb: float = 128.0       # Capacity per incremental DIMM module (GB)
    dimm_extra_power_w: Optional[float] = None  # Incremental active power per added DIMM (W)
    pue: float = 1.25                     # Datacenter Power Usage Effectiveness
    electricity_usd_per_kwh: float = 0.085
    hardware_amortization_years: float = 3.0
    cluster_utilization_factor: float = 0.85
    training_tokens_t: float = 15.0       # Total training token budget in Trillions (e.g., 15T pretraining)
    ras_downtime_pct_per_pb_ddr: float = 0.15  # Estimated cluster downtime/recovery % per PB of active DDR

    def __post_init__(self) -> None:
        if self.gpu_hour_usd <= 0 or self.training_tokens_t <= 0:
            raise ValueError("gpu_hour_usd and training_tokens_t must be > 0")
        if self.hardware_amortization_years <= 0 or not (0.0 < self.cluster_utilization_factor <= 1.0):
            raise ValueError("Invalid amortization years or utilization factor")

    @property
    def amortization_effective_hours(self) -> float:
        return self.hardware_amortization_years * 365.0 * 24.0 * self.cluster_utilization_factor


@dataclass
class LayerActivationBreakdown:
    """Detailed per-layer saved activation bytes on one rank for one microbatch."""

    attention_bytes: float
    mlp_bytes: float
    norm_residual_bytes: float
    moe_routing_bytes: float
    attn_res_bytes: float
    total_layer_bytes: float
    saved_after_recomp_bytes: float          # Bytes that survive recomputation (stored in HBM or offloaded)
    offloadable_bytes: float                 # Bytes actually transferred over DMA when offload is active
    hbm_retained_per_offloaded_layer_bytes: float
    recompute_bwd_flops_ratio: float         # Extra backward FLOPs fraction (e.g., 0.16 SAC, 0.50 Full AC)
    quant_overhead_ratio: float              # Extra compute fraction for FP8 activation quant/dequant


@dataclass
class ArchitectureAnalysisResult:
    """Per-GPU and per-step memory, timing, and traffic metrics from a distributed analyzer."""

    framework: str
    model_name: str
    hardware_name: str
    activation_strategy: str
    # Resolved parallelism
    dp_size: int
    tp_size: int
    pp_size: int
    cp_size: int
    ep_size: int
    total_gpus: int
    physical_layers_per_rank: float
    effective_layers_per_rank: float
    offloaded_layers_per_rank: float
    in_flight_microbatches_peak: float
    grad_accum_steps: int
    # Parameter stats
    total_params_b: float
    active_params_b: float
    # HBM Memory breakdown per GPU (GiB)
    hbm_weights_gb: float
    hbm_grads_gb: float
    hbm_optimizer_gb: float
    hbm_comm_workspace_gb: float
    hbm_act_no_opt_gb: float
    hbm_act_current_gb: float
    hbm_total_no_opt_gb: float
    hbm_total_current_gb: float
    hbm_saved_vs_no_opt_gb: float
    # Offloaded activation traffic & DDR net capacity (per GPU)
    offload_enabled: bool
    act_offload_per_layer_mb: float
    ddr_act_net_per_gpu_gb: float
    ddr_co_offload_per_gpu_gb: float
    # Timing per effective layer (ms)
    layer_fwd_compute_ms: float
    layer_fwd_comm_ms: float
    layer_bwd_compute_ms: float
    layer_bwd_comm_ms: float
    layer_fwd_window_ms: float
    layer_bwd_window_ms: float
    # Extra DDR traffic from FSDP CPUOffload / ZeRO-Offload per GPU (GB/s)
    co_offload_fwd_d2h_gb_s: float
    co_offload_fwd_h2d_gb_s: float
    co_offload_bwd_d2h_gb_s: float
    co_offload_bwd_h2d_gb_s: float
    cpu_adam_step_ddr_bytes_per_gpu: float
    # Step timing & FLOPs
    pp_bubble_fraction: float
    effective_model_flops_per_step: float   # Useful (non-recomputed) model FLOPs per step for MFU
    base_step_time_ms: float                # Step time including recompute/comm/bubble, excl. offload stall
    recompute_bwd_flops_ratio: float
    traffic_pattern_note: str
    extra_notes: list[str] = field(default_factory=list)


@dataclass
class DDRRequirementsReport:
    """Comprehensive 7-dimension quantitative specification of DDR media characteristic requirements."""

    arch: ArchitectureAnalysisResult
    # 1. Capacity Requirements
    req_ddr_cap_per_gpu_gb: float
    req_ddr_cap_per_node_gb: float
    recommended_node_ddr_gb: int
    ddr_cap_utilization_pct: float
    ddr_cap_sufficient: bool
    hbm_fits_no_opt: bool
    hbm_fits_current: bool
    # 2. Bandwidth Requirements (Zero-Stall Overlap)
    req_d2h_bw_per_gpu_gb_s: float
    req_h2d_bw_per_gpu_gb_s: float
    req_mixed_bw_per_gpu_gb_s: float
    req_node_ddr_write_bw_gb_s: float
    req_node_ddr_read_bw_gb_s: float
    req_node_ddr_mixed_bw_gb_s: float
    req_node_ddr_peak_bw_gb_s: float
    rw_asymmetry_ratio: float
    # Available vs Required
    avail_interconnect_unidir_per_gpu_gb_s: float
    avail_ddr_write_per_gpu_gb_s: float
    avail_ddr_read_per_gpu_gb_s: float
    avail_ddr_mixed_per_gpu_gb_s: float
    effective_d2h_bw_per_gpu_gb_s: float
    effective_h2d_bw_per_gpu_gb_s: float
    # 3. Performance Impact & Bottleneck Diagnosis
    primary_bottleneck: str
    fwd_stall_per_layer_ms: float
    bwd_stall_per_layer_ms: float
    cpu_adam_step_time_ms: float
    total_offload_stall_per_step_ms: float
    final_step_time_ms: float
    overlap_efficiency_achieved_pct: float
    step_slowdown_vs_base_pct: float
    tokens_per_sec: float
    mfu_pct: float
    # 4. Access Granularity, Latency & NUMA Topology
    dma_chunk_size_mb: float
    dma_ops_per_sec_per_node: float
    min_prefetch_depth_layers: int
    max_tolerable_tail_latency_ms: float
    numa_channels_per_gpu: float
    numa_balanced: bool
    # 5. Endurance, Power/Thermal & RAS Reliability
    node_write_bw_sustained_gb_s: float
    node_tbw_per_day: float
    dimm_tbw_per_day: float
    cluster_total_ddr_tb: float
    recommended_ras_tier: str
    thermal_throttling_risk: str
    # 6. Hardware Sizing Recommendations
    min_ddr_channels_per_socket_ddr5_6400: int
    min_pcie_gen_recommendation: str
    # 7. Precision & Granular Read/Write I/O Telemetry
    compute_dtype: str = "bf16"
    activation_dtype: str = "bf16"
    effective_gpu_peak_tflops: float = 0.0
    avg_write_gb_s_per_gpu: float = 0.0          # Time-averaged sustained write volume per second per GPU
    avg_read_gb_s_per_gpu: float = 0.0           # Time-averaged sustained read volume per second per GPU
    avg_read_gb_s_per_node: float = 0.0          # Time-averaged sustained read volume per second per node
    write_size_per_layer_mb: float = 0.0         # Macro per-layer DMA write payload size (MB)
    read_size_per_layer_mb: float = 0.0          # Macro per-layer DMA read payload size (MB)
    avg_write_size_per_tensor_mb: float = 0.0    # Micro per-tensor (`save_on_cpu`) avg write size (MB)
    writes_per_sec_per_gpu: float = 0.0          # Layer-level DMA write ops/s per GPU
    reads_per_sec_per_gpu: float = 0.0           # Layer-level DMA read ops/s per GPU
    write_bw_utilization_pct: float = 0.0        # Peak D2H write demand / Effective D2H write BW (%)
    read_bw_utilization_pct: float = 0.0         # Peak H2D read demand / Effective H2D read BW (%)
    recommendations: list[str] = field(default_factory=list)


@dataclass
class StrategyTCOResult:
    """Full system-benefit and incremental-cost breakdown for a single activation strategy."""

    strategy: ActivationStrategy
    report: DDRRequirementsReport
    feasible: bool                          # True if HBM fits and DDR capacity fits (or recommended sized)
    hbm_peak_gb: float
    hbm_headroom_gb: float
    mfu_pct: float
    tokens_per_sec: float
    step_time_ms: float
    training_hours: float
    training_days: float
    # Incremental DDR hardware sizing over baseline node DDR
    incremental_ddr_per_node_gb: float
    incremental_dimms_per_node: int
    # Cost components over full training run (USD)
    gpu_compute_cost_usd: float
    ddr_capex_amortized_usd: float
    interconnect_capex_amortized_usd: float
    ddr_power_opex_usd: float
    ras_downtime_cost_usd: float
    stall_hidden_cost_usd: float            # Portion of gpu_compute_cost attributable to exposed DMA stall
    recompute_compute_cost_usd: float       # Portion of gpu_compute_cost attributable to recomputation FLOPs
    total_incremental_offload_cost_usd: float  # ddr_capex + interconnect_capex + ddr_power_opex + ras_downtime
    total_training_tco_usd: float
    cost_per_million_tokens_usd: float


@dataclass
class StrategyComparisonReport:
    """Side-by-side Recomputation vs. Activation Offloading benefits & cost comparison."""

    model_name: str
    framework: str
    hardware_name: str
    baseline_strategy: ActivationStrategy
    strategies: dict[str, StrategyTCOResult]
    best_tco_strategy: str
    best_throughput_strategy: str
    # Key delta vs Full AC baseline for primary offload strategy (ddr_offload_bf16 / fp8 / hybrid)
    summary_insights: list[str] = field(default_factory=list)

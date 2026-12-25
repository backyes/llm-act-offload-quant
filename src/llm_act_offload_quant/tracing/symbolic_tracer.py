"""Zero-dependency single-machine symbolic TorchTitan / Megatron / DeepSpeed dry-run tracer.

Generates a full fine-grained `ExecutionTrace` (exact per-operator GEMM/Attention/Norm/MoE
shapes, exact collective comm stream ops with async `launch_op_id -> wait_op_id` DAG spans,
and exact Autograd/`torch_remat` saved activation tensors) on any single machine without
requiring PyTorch or GPUs.

For DeepSeek-V4 (`attention_type == "csa_hca_mqa"`), mirrors `pytorch/torchtitan/models/deepseek_v4/`:
  - Per-layer heterogeneous SWA (`ratio<=1`), CSA (`ratio==4`), and HCA (`ratio>4`) blocks
  - FP32 `HcPre` 20-step Sinkhorn & `[T, hc_mult, D]` `CHECKPOINT_INPUT` residual streams
  - Single common Attention TP AllGather (`S(0)->R`) feeding TP-replicated `wq_a`, `wkv`,
    FP32 `Compressor`, and `Indexer`
  - Grouped `wo_a` (`einsum`) + `RowParallelLinear wo_b` (`n_groups * o_lora_rank`)
  - CSA `SparseIndexerLoss._teacher` chunked BMM + TP `all_reduce("sum")` on `p_TK`
  - First `n_hash_layers` Hash-Routed MoE (`tid2eid`) vs learned `DeepSeekV4Router`
  - Dense/Sparse mesh borrowing (`dp_shard * cp * tp == edp_shard * ep`)
"""

from __future__ import annotations

from ..core.schemas import DistributedConfig, HardwareConfig, ModelConfig
from ..distributed.base import (
    compute_grad_accum_steps,
    compute_pp_inflight_and_bubble,
    sharded_param_count_per_rank,
)
from ..modeling.params_flops import (
    compute_dsv4_sparse_attention_fwd_flops,
    compute_model_params,
)
from .op_cost_model import RooflineOpCostModel
from .trace_ir import (
    CommOpRecord,
    ComputeOpRecord,
    ExecutionTrace,
    LayerTrace,
    SavedActivationRecord,
)


def _gemm_pair(
    op_counter: list[int],
    layer_idx: int,
    name: str,
    m: int,
    k: int,
    n: int,
    dt: int,
    *,
    compute_dtype: str = "bf16",
    remat_region: str = "",
) -> tuple[ComputeOpRecord, ComputeOpRecord]:
    """Build forward and backward GEMM ComputeOpRecords with exact `(M, K) x (K, N)` shapes."""
    fwd_flops = 2.0 * m * k * n
    fwd_bytes = float((m * k + k * n + m * n) * dt)
    op_counter[0] += 1
    fwd = ComputeOpRecord(
        op_id=op_counter[0],
        layer_idx=layer_idx,
        phase="forward",
        op_name=f"aten.mm::{name}",
        op_category="gemm",
        input_shapes=[(m, k), (k, n)],
        output_shapes=[(m, n)],
        flops=fwd_flops,
        hbm_bytes=fwd_bytes,
        compute_dtype=compute_dtype,
        remat_region=remat_region,
    )
    op_counter[0] += 1
    bwd = ComputeOpRecord(
        op_id=op_counter[0],
        layer_idx=layer_idx,
        phase="backward",
        op_name=f"aten.mm::{name}_bwd_dXdW",
        op_category="gemm",
        input_shapes=[(m, n), (n, k)],
        output_shapes=[(m, k)],
        flops=2.0 * fwd_flops,
        hbm_bytes=2.0 * fwd_bytes,
        compute_dtype=compute_dtype,
        remat_region=remat_region,
    )
    return fwd, bwd


def trace_symbolic_dryrun(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    *,
    calibrate_timing: bool = True,
) -> ExecutionTrace:
    """Execute a deterministic single-machine symbolic distributed dry-run trace."""
    dp = dist.resolve_dp(hw.total_gpus)
    grad_accum = compute_grad_accum_steps(model, dp)
    inflight, _, _ = compute_pp_inflight_and_bubble(
        dist.pp_size, grad_accum, dist.pp_schedule, dist.virtual_pipeline_stages
    )

    total_params, _, _, _ = compute_model_params(model)
    rank_base_params = sharded_param_count_per_rank(
        model, total_params, dist.tp_size, dist.pp_size, dist.ep_size
    )

    # Determine DP shard vs replicate (FSDP2/HSDP2 vs Megatron/DeepSpeed)
    if dist.framework == "fsdp":
        dp_shard = min(dp, dist.fsdp_hybrid_group_size) if dist.fsdp_sharding_strategy == "HYBRID_SHARD" else dp
        dp_rep = max(1, dp // dp_shard)
        w_bytes = int(rank_base_params * 2 / dp_shard) if dist.fsdp_sharding_strategy != "SHARD_GRAD_OP" else int(rank_base_params * 2)
        g_bytes = int(rank_base_params * 2 / dp_shard)
        opt_bytes = int(rank_base_params * 12 / dp_shard)
    elif dist.framework == "deepspeed":
        dp_shard = dp
        dp_rep = 1
        w_bytes = int(rank_base_params * 2 / dp) if dist.zero_stage == 3 else int(rank_base_params * 2)
        g_bytes = int(rank_base_params * 2 / dp) if dist.zero_stage >= 2 else int(rank_base_params * 2)
        opt_bytes = int(rank_base_params * 12 / dp)
    else:
        dp_shard = dp if dist.distributed_optimizer else 1
        dp_rep = 1 if dist.distributed_optimizer else dp
        w_bytes = int(rank_base_params * 2)
        g_bytes = int(rank_base_params * 4)
        opt_bytes = int(rank_base_params * 12 / max(1, dp_shard))

    try:
        edp_shard = dist.resolve_edp_shard(hw.total_gpus)
    except ValueError:
        edp_shard = max(1, (dp_shard * dist.effective_cp_size * dist.tp_size) // max(1, dist.ep_size))

    phys_layers_rank = max(1, round(model.num_layers / float(dist.pp_size)))
    eff_layers_rank = max(1, round(model.effective_num_layers / float(dist.pp_size)))

    b = model.micro_batch_size
    cp = dist.effective_cp_size
    s_local = max(1, model.seq_len // cp)
    tp = dist.tp_size
    sp_div = tp if (dist.sequence_parallel or tp == 1) else 1
    s_sp = max(1, s_local // sp_div)
    tokens_local = b * s_local
    tokens_sp = b * s_sp

    h = model.hidden_size
    n_q_local = max(1, model.num_attention_heads // tp)
    d_head = model.head_dim
    q_local = n_q_local * d_head
    kv_local = max(1, model.kv_hidden_size // (1 if model.num_kv_heads == 1 else tp))
    d_ff_local = max(1, model.ffn_hidden_size // tp)
    d_ff_dense_local = max(1, (model.dense_ffn_hidden_size or model.ffn_hidden_size) // tp)
    dt = model.dtype_bytes
    dtype_str = "bf16" if dt == 2 else "fp32"
    gemm_dt = dist.compute_dtype
    is_dsv4 = model.attention_type == "csa_hca_mqa"

    num_dense_total = model.num_layers - int(round(model.num_layers * model.moe_layer_freq))
    num_kda_total = int(round(model.num_layers * model.linear_attn_ratio))

    op_ctr = [0]
    comm_ctr = [0]
    act_ctr = [0]
    storage_ctr = [1000]
    layers: list[LayerTrace] = []

    avg_layer_param_bytes = int(
        (total_params - model.vocab_size * h * (1 if model.tie_word_embeddings else 2))
        / float(model.num_layers * tp * (dist.ep_size if model.is_moe else 1))
        * dt
    )

    for eff_idx in range(eff_layers_rank):
        phys_idx = eff_idx % phys_layers_rank
        is_moe_layer = model.is_moe and (phys_idx >= num_dense_total)
        is_kda_layer = (model.attention_type == "hybrid_kda_mla") and (phys_idx < num_kda_total)
        cr = model.layer_compress_ratio(phys_idx) if is_dsv4 else 1
        is_hash_routed = is_dsv4 and is_moe_layer and (phys_idx < model.n_hash_layers)

        if is_dsv4:
            attn_tag = "csa" if cr == 4 else ("hca" if cr > 4 else "swa")
            ltype = f"{attn_tag}_{'moe' if is_moe_layer else 'dense'}"
        else:
            ltype = "kda_moe" if is_kda_layer else ("moe" if is_moe_layer else "dense")

        fwd_ops: list[ComputeOpRecord] = []
        bwd_ops: list[ComputeOpRecord] = []
        fwd_comms: list[CommOpRecord] = []
        bwd_comms: list[CommOpRecord] = []
        saved_acts: list[SavedActivationRecord] = []

        def add_act(
            tname: str,
            prod: str,
            shape: tuple[int, ...],
            t_dtype: str = dtype_str,
            t_bytes: int = dt,
            offloadable: bool = True,
            sac_recomp: bool = False,
            remat_kind: str = "BACKWARD",
            remat_region: str = "",
            quantizable: bool | None = None,
            _acts: list[SavedActivationRecord] = saved_acts,
            _lidx: int = eff_idx,
        ) -> None:
            act_ctr[0] += 1
            storage_ctr[0] += 1
            numel = 1
            for dim in shape:
                numel *= dim
            nbytes = numel * t_bytes
            if quantizable is None:
                quantizable = (remat_kind != "CHECKPOINT_INPUT") and (t_dtype in ("bf16", "fp16"))
            _acts.append(
                SavedActivationRecord(
                    act_id=act_ctr[0],
                    layer_idx=_lidx,
                    tensor_name=tname,
                    producer_op=prod,
                    shape=shape,
                    dtype=t_dtype,
                    dtype_bytes=t_bytes,
                    nbytes=nbytes,
                    offloadable=offloadable,
                    recomputable_in_selective_ac=sac_recomp,
                    storage_id=storage_ctr[0],
                    remat_kind=remat_kind,
                    remat_region=remat_region,
                    pack_op_id=op_ctr[0],
                    quantizable=quantizable,
                )
            )

        layer_fwd_start_op = op_ctr[0] + 1

        # --- FSDP2 / ZeRO-3 Parameter AllGather (Forward & Backward, prefetched across layer) ---
        needs_param_ag = (
            (dist.framework == "fsdp" and dist.fsdp_sharding_strategy in ("FULL_SHARD", "HYBRID_SHARD"))
            or (dist.framework == "deepspeed" and dist.zero_stage == 3)
        )
        fwd_fsdp_ag_rec: CommOpRecord | None = None
        bwd_fsdp_ag_rec: CommOpRecord | None = None
        if needs_param_ag and dp_shard > 1:
            algo_b = avg_layer_param_bytes * ((dp_shard - 1) / float(dp_shard))
            comm_ctr[0] += 1
            fwd_fsdp_ag_rec = CommOpRecord(
                comm_id=comm_ctr[0],
                layer_idx=eff_idx,
                phase="forward",
                primitive="all_gather",
                mesh_dim="dp_shard",
                group_size=dp_shard,
                tensor_shape=(avg_layer_param_bytes // dt,),
                dtype_bytes=dt,
                payload_bytes=float(avg_layer_param_bytes),
                algo_bytes=algo_b,
                overlappable=True,
                overlap_fraction=0.75,
                launch_op_id=layer_fwd_start_op,
            )
            fwd_comms.append(fwd_fsdp_ag_rec)

            comm_ctr[0] += 1
            bwd_fsdp_ag_rec = CommOpRecord(
                comm_id=comm_ctr[0],
                layer_idx=eff_idx,
                phase="backward",
                primitive="all_gather",
                mesh_dim="dp_shard",
                group_size=dp_shard,
                tensor_shape=(avg_layer_param_bytes // dt,),
                dtype_bytes=dt,
                payload_bytes=float(avg_layer_param_bytes),
                algo_bytes=algo_b,
                overlappable=True,
                overlap_fraction=0.75,
            )
            bwd_comms.append(bwd_fsdp_ag_rec)

        # --- 1. Pre-Attention RMSNorm & mHC HcPre (FP32 Sinkhorn in DeepSeek-V4) ---
        op_ctr[0] += 1
        norm_bytes = float(tokens_sp * h * dt * (2 + model.hc_mult))
        sinkhorn_extra_flops = (
            float(tokens_sp * (2 * model.hc_mult * h * (2 + model.hc_mult) * model.hc_mult + 4 * model.sinkhorn_iters * (model.hc_mult ** 2)))
            if is_dsv4 and model.hc_mult > 1
            else 0.0
        )
        fwd_ops.append(
            ComputeOpRecord(
                op_id=op_ctr[0],
                layer_idx=eff_idx,
                phase="forward",
                op_name=(
                    f"mhc.hc_attn_pre_sinkhorn{model.sinkhorn_iters}"
                    if is_dsv4 and model.hc_mult > 1
                    else "aten.rms_norm::pre_attn" + (f"_mhc{model.hc_mult}" if model.hc_mult > 1 else "")
                ),
                op_category="norm",
                input_shapes=[(b, s_sp, model.hc_mult, h)],
                output_shapes=[(b, s_sp, h)],
                flops=float(6 * tokens_sp * h * model.hc_mult) + sinkhorn_extra_flops,
                hbm_bytes=norm_bytes,
                compute_dtype="fp32" if (is_dsv4 and model.hc_mult > 1) else "bf16",
                remat_region="hc_attn_pre",
            )
        )
        op_ctr[0] += 1
        bwd_ops.append(
            ComputeOpRecord(
                op_id=op_ctr[0],
                layer_idx=eff_idx,
                phase="backward",
                op_name="mhc.hc_attn_pre_bwd" if is_dsv4 else "aten.rms_norm::pre_attn_bwd",
                op_category="norm",
                input_shapes=[(b, s_sp, h)],
                output_shapes=[(b, s_sp, model.hc_mult, h)],
                flops=float(12 * tokens_sp * h * model.hc_mult) + 1.5 * sinkhorn_extra_flops,
                hbm_bytes=2.0 * norm_bytes,
                compute_dtype="fp32" if (is_dsv4 and model.hc_mult > 1) else "bf16",
                remat_region="hc_attn_pre",
            )
        )
        # Block input [T/sp, hc_mult, D]: CHECKPOINT_INPUT (never quantized by Float8Blockwise128!)
        add_act(
            "attn_residual_stream",
            "hc_attn_pre" if is_dsv4 else "pre_attn_norm",
            (b, s_sp, model.hc_mult, h),
            remat_kind="CHECKPOINT_INPUT",
            remat_region="block_input",
            quantizable=False,
        )
        add_act("pre_attn_norm_out", "attention_norm", (b, s_sp, h), remat_region="attention_norm")
        add_act(
            "pre_attn_norm_rstd",
            "attention_norm",
            (b, s_sp, 1),
            t_dtype="fp32",
            t_bytes=4,
            offloadable=True,
            remat_region="attention_norm",
            quantizable=False,
        )
        if model.hc_mult > 1:
            add_act(
                "mhc_attn_sinkhorn_weights",
                "hc_attn_pre",
                (b, s_sp, model.hc_mult, model.hc_mult),
                t_dtype="fp32",
                t_bytes=4,
                offloadable=True,
                remat_region="hc_attn_pre",
                quantizable=False,
            )
        if model.attn_res_block_size > 0:
            add_act("attn_res_depth_state", "attn_res_agg", (b, s_sp, h), remat_region="attn_res")

        # --- 2. Attention Projections + Core Attention ---
        if is_dsv4:
            # Common Attention boundary TP AllGather (S(0) -> R) shared by wq_a, wkv, compressor, indexer
            if tp > 1 and dist.sequence_parallel:
                ag_payload = float(tokens_local * h * dt)
                ag_algo = ag_payload * ((tp - 1) / float(tp))
                comm_ctr[0] += 1
                fwd_comms.append(
                    CommOpRecord(
                        comm_id=comm_ctr[0],
                        layer_idx=eff_idx,
                        phase="forward",
                        primitive="all_gather",
                        mesh_dim="tp",
                        group_size=tp,
                        tensor_shape=(b, s_local, h),
                        dtype_bytes=dt,
                        payload_bytes=ag_payload,
                        algo_bytes=ag_algo,
                        overlappable=True,
                        overlap_fraction=0.50,
                        launch_op_id=op_ctr[0],
                        wait_op_id=op_ctr[0] + 1,
                    )
                )
            # TP-replicated wq_a (dim -> q_lora) + TP-sharded wq_b (q_lora -> n_heads/tp * head_dim)
            q_lora = model.q_lora_rank or (h // 4)
            f_qa, b_qa = _gemm_pair(
                op_ctr, eff_idx, "attention.wq_a", tokens_local, h, q_lora, dt,
                compute_dtype=gemm_dt, remat_region="attention.wq_a.linear",
            )
            f_qb, b_qb = _gemm_pair(
                op_ctr, eff_idx, "attention.wq_b", tokens_local, q_lora, q_local, dt,
                compute_dtype=gemm_dt, remat_region="attention.wq_b.linear",
            )
            fwd_ops.extend([f_qa, f_qb])
            bwd_ops.extend([b_qb, b_qa])
            add_act("attn_qr_lora", "attention.wq_a", (b, s_local, q_lora), remat_region="attention.wq_a.linear")

            # TP-replicated single-head shared KV latent (wkv: dim -> head_dim)
            f_kv, b_kv = _gemm_pair(
                op_ctr, eff_idx, "attention.wkv_shared", tokens_local, h, d_head, dt,
                compute_dtype=gemm_dt, remat_region="attention.wkv.linear",
            )
            fwd_ops.append(f_kv)
            bwd_ops.append(b_kv)

            # CSA (`ratio == 4`) or HCA (`ratio > 4`) FP32 Compressor & Indexer
            if cr == 4:
                # Compressor (coff=2, FP32 autocast): wkv + wgate -> [T, 2*head_dim] each
                f_ckv, b_ckv = _gemm_pair(
                    op_ctr, eff_idx, "attention.compressor.wkv_fp32", tokens_local, h, 2 * d_head, 4,
                    compute_dtype="fp32", remat_region="attention.compressor.wkv.linear",
                )
                f_cg, b_cg = _gemm_pair(
                    op_ctr, eff_idx, "attention.compressor.wgate_fp32", tokens_local, h, 2 * d_head, 4,
                    compute_dtype="fp32", remat_region="attention.compressor.wgate.linear",
                )
                fwd_ops.extend([f_ckv, f_cg])
                bwd_ops.extend([b_cg, b_ckv])
                # Saved under remat.recompute_needs_tensor(kv, score) in FP32 (non-quantizable!)
                add_act(
                    "compressor_kv_score_fp32",
                    "attention.compressor",
                    (b, s_local, 4 * d_head),
                    t_dtype="fp32",
                    t_bytes=4,
                    remat_kind="SAVE_OUTPUT",
                    remat_region="attention.compressor",
                    quantizable=False,
                )
                add_act(
                    "compressor_cmp_k",
                    "attention.compressor",
                    (b, max(1, s_local // 4), d_head),
                    remat_region="attention.compressor",
                )
                # Indexer (wq_b, indexer.compressor, weights_proj, lightning_indexer)
                if model.index_n_heads > 0 and model.index_head_dim > 0:
                    idx_out = model.index_n_heads * model.index_head_dim
                    f_iq, b_iq = _gemm_pair(
                        op_ctr, eff_idx, "attention.indexer.wq_b", tokens_local, q_lora, idx_out, dt,
                        compute_dtype=gemm_dt, remat_region="attention.indexer.wq_b.linear",
                    )
                    f_ic, b_ic = _gemm_pair(
                        op_ctr, eff_idx, "attention.indexer.compressor_fp32", tokens_local, h, 4 * model.index_head_dim, 4,
                        compute_dtype="fp32", remat_region="attention.indexer.compressor",
                    )
                    f_iw, b_iw = _gemm_pair(
                        op_ctr, eff_idx, "attention.indexer.weights_proj", tokens_local, h, model.index_n_heads, dt,
                        compute_dtype=gemm_dt, remat_region="attention.indexer.weights_proj.linear",
                    )
                    fwd_ops.extend([f_iq, f_ic, f_iw])
                    bwd_ops.extend([b_iw, b_ic, b_iq])
                    topk_eff = min(model.index_topk or 512, max(1, model.seq_len // 4))
                    add_act("indexer_q", "attention.indexer.wq_b", (b, s_local, idx_out), remat_region="attention.indexer")
                    add_act(
                        "indexer_comp_fp32",
                        "attention.indexer.compressor",
                        (b, s_local, 4 * model.index_head_dim),
                        t_dtype="fp32",
                        t_bytes=4,
                        remat_region="attention.indexer",
                        quantizable=False,
                    )
                    add_act(
                        "indexer_topk_indices_scores",
                        "attention.indexer.inner_indexer",
                        (b, s_local, topk_eff),
                        t_dtype="int32",
                        t_bytes=8,  # int32 indices + fp32 topk_scores
                        offloadable=(tokens_local * topk_eff * 8 >= dist.offload_min_bytes),
                        remat_region="attention.indexer.inner_indexer",
                        quantizable=False,
                    )
                    # SparseIndexerLoss._teacher TP all_reduce("sum", tp_group) on p_TK [T, topk] (compressor.py:478)
                    if tp > 1:
                        p_tk_bytes = float(tokens_local * topk_eff * 4)
                        comm_ctr[0] += 1
                        fwd_comms.append(
                            CommOpRecord(
                                comm_id=comm_ctr[0],
                                layer_idx=eff_idx,
                                phase="forward",
                                primitive="all_reduce",
                                mesh_dim="tp",
                                group_size=tp,
                                tensor_shape=(tokens_local, topk_eff),
                                dtype_bytes=4,
                                payload_bytes=p_tk_bytes,
                                algo_bytes=2.0 * ((tp - 1) / float(tp)) * p_tk_bytes,
                                overlappable=False,
                                overlap_fraction=0.0,
                                launch_op_id=op_ctr[0],
                                wait_op_id=op_ctr[0],
                            )
                        )
            elif cr > 4:
                # HCA compressor_128 (coff=1, FP32 autocast)
                f_c128, b_c128 = _gemm_pair(
                    op_ctr, eff_idx, "attention.compressor_128_fp32", tokens_local, h, 2 * d_head, 4,
                    compute_dtype="fp32", remat_region="attention.compressor_128",
                )
                fwd_ops.append(f_c128)
                bwd_ops.append(b_c128)
                add_act(
                    "compressor_128_kv_score_fp32",
                    "attention.compressor_128",
                    (b, s_local, 2 * d_head),
                    t_dtype="fp32",
                    t_bytes=4,
                    remat_kind="SAVE_OUTPUT",
                    remat_region="attention.compressor_128",
                    quantizable=False,
                )

            # Core DeepSeekV4 gather_attn (exact TorchTitan DeepSeekV4Attention.Config.flops())
            attn_fwd_flops = compute_dsv4_sparse_attention_fwd_flops(model, cr) / float(tp * cp)
            attn_name = f"attn_gym.gather_attn::{attn_tag}"
            attn_hbm = float((2 * q_local + d_head * (1.25 if cr == 4 else 1.0)) * tokens_local * dt)
            op_ctr[0] += 1
            fwd_ops.append(
                ComputeOpRecord(
                    op_id=op_ctr[0],
                    layer_idx=eff_idx,
                    phase="forward",
                    op_name=attn_name,
                    op_category="attention",
                    input_shapes=[(b, n_q_local, s_local, d_head), (b, 1, s_local, d_head)],
                    output_shapes=[(b, n_q_local, s_local, d_head)],
                    flops=attn_fwd_flops,
                    hbm_bytes=attn_hbm,
                    compute_dtype=gemm_dt,
                    remat_region="attention.inner_attention",
                )
            )
            op_ctr[0] += 1
            bwd_ops.append(
                ComputeOpRecord(
                    op_id=op_ctr[0],
                    layer_idx=eff_idx,
                    phase="backward",
                    op_name=f"{attn_name}_bwd",
                    op_category="attention",
                    input_shapes=[(b, n_q_local, s_local, d_head)],
                    output_shapes=[(b, n_q_local, s_local, d_head)],
                    flops=2.5 * attn_fwd_flops,
                    hbm_bytes=2.2 * attn_hbm,
                    compute_dtype=gemm_dt,
                    remat_region="attention.inner_attention",
                )
            )
            add_act("attn_q", "attention.wq_b", (b, s_local, q_local), sac_recomp=True, remat_region="attention.inner_attention")
            add_act("attn_swa_kv", "attention.wkv_shared", (b, s_local, d_head), sac_recomp=True, remat_region="attention.inner_attention")
            add_act("attn_out", attn_name, (b, s_local, q_local), sac_recomp=True, remat_region="attention.inner_attention")
            add_act(
                "attn_lse_fp32",
                attn_name,
                (b, n_q_local, s_local),
                t_dtype="fp32",
                t_bytes=4,
                offloadable=False,
                remat_region="attention.inner_attention",
                quantizable=False,
            )

            # Grouped wo_a (einsum: [T, g_local, per_group_in] -> [T, g_local * o_lora_rank]) + RowParallel wo_b
            g_local = max(1, model.o_lora_n_groups // tp)
            per_group_in = max(1, q_local // g_local)
            o_lora_r = model.o_lora_rank or (h // 6)
            o_lora_local_out = g_local * o_lora_r
            # Grouped einsum FLOPs = 2 * tokens * g_local * per_group_in * o_lora_r
            op_ctr[0] += 1
            wo_a_fwd_flops = float(2 * tokens_local * g_local * per_group_in * o_lora_r)
            wo_a_hbm = float((tokens_local * q_local + g_local * per_group_in * o_lora_r + tokens_local * o_lora_local_out) * dt)
            fwd_ops.append(
                ComputeOpRecord(
                    op_id=op_ctr[0],
                    layer_idx=eff_idx,
                    phase="forward",
                    op_name="aten.einsum::attention.wo_a",
                    op_category="gemm",
                    input_shapes=[(g_local, tokens_local, per_group_in), (g_local, per_group_in, o_lora_r)],
                    output_shapes=[(g_local, tokens_local, o_lora_r)],
                    flops=wo_a_fwd_flops,
                    hbm_bytes=wo_a_hbm,
                    compute_dtype=gemm_dt,
                    remat_region="attention.wo_a.linear",
                )
            )
            op_ctr[0] += 1
            bwd_ops.append(
                ComputeOpRecord(
                    op_id=op_ctr[0],
                    layer_idx=eff_idx,
                    phase="backward",
                    op_name="aten.einsum::attention.wo_a_bwd",
                    op_category="gemm",
                    input_shapes=[(g_local, tokens_local, o_lora_r), (g_local, o_lora_r, per_group_in)],
                    output_shapes=[(g_local, tokens_local, per_group_in)],
                    flops=2.0 * wo_a_fwd_flops,
                    hbm_bytes=2.0 * wo_a_hbm,
                    compute_dtype=gemm_dt,
                    remat_region="attention.wo_a.linear",
                )
            )
            add_act(
                "attn_wo_a_grouped_out",
                "attention.wo_a",
                (b, s_local, o_lora_local_out),
                remat_region="attention.wo_a.linear",
            )
            f_wb, b_wb = _gemm_pair(
                op_ctr, eff_idx, "attention.wo_b", tokens_local, o_lora_local_out, h, dt,
                compute_dtype=gemm_dt, remat_region="attention.wo_b.linear",
            )
            fwd_ops.append(f_wb)
            bwd_ops.append(b_wb)
        else:
            # Non-DSV4 attention path (GQA / MLA / MLA+DSA / KDA+MLA)
            if model.q_lora_rank > 0:
                f_q1, b_q1 = _gemm_pair(op_ctr, eff_idx, "q_down_proj", tokens_local, h, model.q_lora_rank, dt, compute_dtype=gemm_dt)
                f_q2, b_q2 = _gemm_pair(op_ctr, eff_idx, "q_up_proj", tokens_local, model.q_lora_rank, q_local, dt, compute_dtype=gemm_dt)
                fwd_ops.extend([f_q1, f_q2])
                bwd_ops.extend([b_q2, b_q1])
                add_act("q_lora_latent", "q_down_proj", (b, s_sp, model.q_lora_rank))
            else:
                f_q, b_q = _gemm_pair(op_ctr, eff_idx, "q_proj", tokens_local, h, q_local, dt, compute_dtype=gemm_dt)
                fwd_ops.append(f_q)
                bwd_ops.append(b_q)

            f_kv, b_kv = _gemm_pair(op_ctr, eff_idx, "kv_proj", tokens_local, h, 2 * kv_local, dt, compute_dtype=gemm_dt)
            fwd_ops.append(f_kv)
            bwd_ops.append(b_kv)

            if is_kda_layer:
                attn_fwd_flops = float(4.0 * b * s_local * n_q_local * (d_head ** 2))
                attn_name = "kimi_delta_attn_chunk"
            elif model.attention_type == "mla_dsa":
                eff_span = min(model.seq_len, model.sparse_attn_window_tokens * 2)
                attn_fwd_flops = float(2.0 * b * s_local * eff_span * q_local)
                attn_name = f"sparse_attn::{model.attention_type}"
            else:
                attn_fwd_flops = float(2.0 * b * s_local * model.seq_len * q_local)
                attn_name = "aten._scaled_dot_product_flash_attention"

            attn_hbm = float((2 * q_local + 2 * kv_local) * tokens_local * dt)
            op_ctr[0] += 1
            fwd_ops.append(
                ComputeOpRecord(
                    op_id=op_ctr[0],
                    layer_idx=eff_idx,
                    phase="forward",
                    op_name=attn_name,
                    op_category="attention",
                    input_shapes=[(b, n_q_local, s_local, d_head), (b, max(1, model.num_kv_heads // tp), s_local, d_head)],
                    output_shapes=[(b, n_q_local, s_local, d_head)],
                    flops=attn_fwd_flops,
                    hbm_bytes=attn_hbm,
                    compute_dtype=gemm_dt,
                    remat_region="attention.inner_attention",
                )
            )
            op_ctr[0] += 1
            bwd_ops.append(
                ComputeOpRecord(
                    op_id=op_ctr[0],
                    layer_idx=eff_idx,
                    phase="backward",
                    op_name=f"{attn_name}_bwd",
                    op_category="attention",
                    input_shapes=[(b, n_q_local, s_local, d_head)],
                    output_shapes=[(b, n_q_local, s_local, d_head)],
                    flops=2.5 * attn_fwd_flops,
                    hbm_bytes=2.2 * attn_hbm,
                    compute_dtype=gemm_dt,
                    remat_region="attention.inner_attention",
                )
            )
            add_act("attn_q", "q_proj", (b, s_local, q_local), sac_recomp=True, remat_region="attention.inner_attention")
            add_act("attn_kv", "kv_proj", (b, s_local, 2 * kv_local), sac_recomp=True, remat_region="attention.inner_attention")
            add_act("attn_out", attn_name, (b, s_local, q_local), sac_recomp=True, remat_region="attention.inner_attention")
            add_act(
                "attn_lse",
                attn_name,
                (b, n_q_local, s_local),
                t_dtype="fp32",
                t_bytes=4,
                offloadable=False,
                remat_region="attention.inner_attention",
                quantizable=False,
            )

            f_o, b_o = _gemm_pair(op_ctr, eff_idx, "o_proj", tokens_local, q_local, h, dt, compute_dtype=gemm_dt)
            fwd_ops.append(f_o)
            bwd_ops.append(b_o)

        # CP Ring / Ulysses Comm
        if cp > 1:
            is_ulysses = dist.framework == "deepspeed" and dist.ulysses_sp_size > 1
            cp_prim = "all_to_all" if is_ulysses else "p2p_send_recv"
            kv_dim_comm = model.kv_lora_rank if model.kv_lora_rank > 0 else kv_local
            cp_payload = float((2 * q_local if is_ulysses else 2 * kv_dim_comm) * tokens_local * dt)
            cp_algo = cp_payload * ((cp - 1) / float(cp)) if is_ulysses else cp_payload * (cp - 1)
            for ph, clist in (("forward", fwd_comms), ("backward", bwd_comms)):
                comm_ctr[0] += 1
                clist.append(
                    CommOpRecord(
                        comm_id=comm_ctr[0],
                        layer_idx=eff_idx,
                        phase=ph,  # type: ignore[arg-type]
                        primitive=cp_prim,  # type: ignore[arg-type]
                        mesh_dim="cp",
                        group_size=cp,
                        tensor_shape=(b, s_local, kv_dim_comm),
                        dtype_bytes=dt,
                        payload_bytes=cp_payload,
                        algo_bytes=cp_algo,
                        overlappable=True,
                        overlap_fraction=0.35 if is_ulysses else 0.82,
                    )
                )

        # TP/SP Collective after Attention Out (`wo_b.tp_reduce`)
        if tp > 1:
            tp_payload = float(tokens_local * h * dt)
            # ReduceScatter moves (tp-1)/tp; AllReduce moves 2*(tp-1)/tp
            tp_prim = "reduce_scatter" if dist.sequence_parallel else "all_reduce"
            tp_algo = (1.0 if dist.sequence_parallel else 2.0) * ((tp - 1) / float(tp)) * tp_payload
            for ph, clist in (("forward", fwd_comms), ("backward", bwd_comms)):
                comm_ctr[0] += 1
                clist.append(
                    CommOpRecord(
                        comm_id=comm_ctr[0],
                        layer_idx=eff_idx,
                        phase=ph,  # type: ignore[arg-type]
                        primitive=tp_prim,  # type: ignore[arg-type]
                        mesh_dim="tp",
                        group_size=tp,
                        tensor_shape=(b, s_local, h),
                        dtype_bytes=dt,
                        payload_bytes=tp_payload,
                        algo_bytes=tp_algo,
                        overlappable=True,
                        overlap_fraction=0.65,
                        launch_op_id=op_ctr[0] - 1,
                        wait_op_id=op_ctr[0],
                    )
                )

        # --- 3. Pre-MLP Norm & mHC Residual (`hc_ffn_pre`) ---
        add_act("mlp_residual_stream", "hc_ffn_pre" if is_dsv4 else "pre_mlp_norm", (b, s_sp, model.hc_mult, h), remat_region="hc_ffn_pre")
        add_act("pre_mlp_norm_out", "ffn_norm", (b, s_sp, h), remat_region="ffn_norm")
        add_act(
            "pre_mlp_norm_rstd",
            "ffn_norm",
            (b, s_sp, 1),
            t_dtype="fp32",
            t_bytes=4,
            offloadable=True,
            remat_region="ffn_norm",
            quantizable=False,
        )
        if model.hc_mult > 1:
            add_act(
                "mhc_ffn_sinkhorn_weights",
                "hc_ffn_pre",
                (b, s_sp, model.hc_mult, model.hc_mult),
                t_dtype="fp32",
                t_bytes=4,
                offloadable=True,
                remat_region="hc_ffn_pre",
                quantizable=False,
            )

        # --- 4. MLP / MoE Block ---
        if is_moe_layer:
            h_routed = model.routed_expert_hidden_size or h
            routed_tokens = int(tokens_local * model.moe_top_k * model.moe_capacity_factor)

            # Learned Router GEMM (skipped on DeepSeek-V4 hash-routed layers 0..n_hash_layers-1!)
            if not is_hash_routed:
                f_rt, b_rt = _gemm_pair(
                    op_ctr, eff_idx, "feed_forward.router.gate", tokens_sp, h, model.num_experts, dt,
                    compute_dtype="fp32" if is_dsv4 else gemm_dt,
                    remat_region="feed_forward.router",
                )
                f_rt.op_category = "moe_route"
                b_rt.op_category = "moe_route"
                fwd_ops.append(f_rt)
                bwd_ops.append(b_rt)
                add_act(
                    "moe_router_logits",
                    "feed_forward.router",
                    (b, s_sp, model.num_experts),
                    t_dtype="fp32",
                    t_bytes=4,
                    offloadable=False,
                    remat_region="feed_forward.router",
                    quantizable=False,
                )

            # EP All-to-All Dispatch & Combine (overlapped partially with shared experts in TorchTitan)
            ep_fwd_rec: CommOpRecord | None = None
            ep_bwd_rec: CommOpRecord | None = None
            if dist.ep_size > 1:
                ep = dist.ep_size
                ep_payload = float(routed_tokens * h_routed * dt)
                ep_algo = 2.0 * ep_payload * ((ep - 1) / float(ep))
                comm_ctr[0] += 1
                ep_fwd_rec = CommOpRecord(
                    comm_id=comm_ctr[0],
                    layer_idx=eff_idx,
                    phase="forward",
                    primitive="all_to_all",
                    mesh_dim="ep",
                    group_size=ep,
                    tensor_shape=(routed_tokens, h_routed),
                    dtype_bytes=dt,
                    payload_bytes=ep_payload,
                    algo_bytes=ep_algo,
                    overlappable=True,
                    overlap_fraction=0.55,
                    launch_op_id=op_ctr[0],
                )
                fwd_comms.append(ep_fwd_rec)
                comm_ctr[0] += 1
                ep_bwd_rec = CommOpRecord(
                    comm_id=comm_ctr[0],
                    layer_idx=eff_idx,
                    phase="backward",
                    primitive="all_to_all",
                    mesh_dim="ep",
                    group_size=ep,
                    tensor_shape=(routed_tokens, h_routed),
                    dtype_bytes=dt,
                    payload_bytes=ep_payload,
                    algo_bytes=ep_algo,
                    overlappable=True,
                    overlap_fraction=0.55,
                )
                bwd_comms.append(ep_bwd_rec)

            # Routed Experts GroupedGEMM (w13 gate+up, w2 down)
            # Represent per-expert M for realistic small-M shape utilization in Roofline!
            local_experts = max(1, model.num_experts // max(1, dist.ep_size))
            m_per_expert = max(1, routed_tokens // local_experts)
            op_ctr[0] += 1
            w13_flops = float(2 * routed_tokens * h_routed * (2 * d_ff_local))
            w13_hbm = float((routed_tokens * h_routed + local_experts * h_routed * 2 * d_ff_local + routed_tokens * 2 * d_ff_local) * dt)
            f_gu = ComputeOpRecord(
                op_id=op_ctr[0],
                layer_idx=eff_idx,
                phase="forward",
                op_name="grouped_mm::feed_forward.routed_experts.w13",
                op_category="gemm",
                input_shapes=[(local_experts, m_per_expert, h_routed), (local_experts, h_routed, 2 * d_ff_local)],
                output_shapes=[(local_experts, m_per_expert, 2 * d_ff_local)],
                flops=w13_flops,
                hbm_bytes=w13_hbm,
                compute_dtype=gemm_dt,
                remat_region="feed_forward.routed_experts.w13.grouped_mm",
            )
            op_ctr[0] += 1
            b_gu = ComputeOpRecord(
                op_id=op_ctr[0],
                layer_idx=eff_idx,
                phase="backward",
                op_name="grouped_mm::feed_forward.routed_experts.w13_bwd",
                op_category="gemm",
                input_shapes=[(local_experts, m_per_expert, 2 * d_ff_local), (local_experts, 2 * d_ff_local, h_routed)],
                output_shapes=[(local_experts, m_per_expert, h_routed)],
                flops=2.0 * w13_flops,
                hbm_bytes=2.0 * w13_hbm,
                compute_dtype=gemm_dt,
                remat_region="feed_forward.routed_experts.w13.grouped_mm",
            )
            op_ctr[0] += 1
            w2_flops = float(2 * routed_tokens * d_ff_local * h_routed)
            w2_hbm = float((routed_tokens * d_ff_local + local_experts * d_ff_local * h_routed + routed_tokens * h_routed) * dt)
            f_dn = ComputeOpRecord(
                op_id=op_ctr[0],
                layer_idx=eff_idx,
                phase="forward",
                op_name="grouped_mm::feed_forward.routed_experts.w2",
                op_category="gemm",
                input_shapes=[(local_experts, m_per_expert, d_ff_local), (local_experts, d_ff_local, h_routed)],
                output_shapes=[(local_experts, m_per_expert, h_routed)],
                flops=w2_flops,
                hbm_bytes=w2_hbm,
                compute_dtype=gemm_dt,
                remat_region="feed_forward.routed_experts.w2.grouped_mm",
            )
            op_ctr[0] += 1
            b_dn = ComputeOpRecord(
                op_id=op_ctr[0],
                layer_idx=eff_idx,
                phase="backward",
                op_name="grouped_mm::feed_forward.routed_experts.w2_bwd",
                op_category="gemm",
                input_shapes=[(local_experts, m_per_expert, h_routed), (local_experts, h_routed, d_ff_local)],
                output_shapes=[(local_experts, m_per_expert, d_ff_local)],
                flops=2.0 * w2_flops,
                hbm_bytes=2.0 * w2_hbm,
                compute_dtype=gemm_dt,
                remat_region="feed_forward.routed_experts.w2.grouped_mm",
            )
            fwd_ops.extend([f_gu, f_dn])
            bwd_ops.extend([b_dn, b_gu])

            add_act(
                "moe_dispatched_tokens",
                "ep_dispatch",
                (routed_tokens, h_routed),
                remat_region="feed_forward.routed_experts.token_dispatcher.dispatch",
            )
            add_act(
                "moe_gate_up_out",
                "feed_forward.routed_experts.w13",
                (routed_tokens, 2 * d_ff_local),
                sac_recomp=True,
                remat_region="feed_forward.routed_experts.w13.grouped_mm",
            )
            add_act(
                "moe_swiglu_out",
                "silu_mul",
                (routed_tokens, d_ff_local),
                sac_recomp=True,
                remat_region="feed_forward.routed_experts.w2.grouped_mm",
            )

            # Shared Experts (overlaps with EP All-to-All dispatch/combine)
            if model.moe_shared_experts > 0:
                sh_ff = d_ff_local * model.moe_shared_experts
                f_sgu, b_sgu = _gemm_pair(
                    op_ctr, eff_idx, "feed_forward.shared_experts.w13", tokens_local, h, 2 * sh_ff, dt,
                    compute_dtype=gemm_dt, remat_region="feed_forward.shared_experts.w13.linear",
                )
                f_sdn, b_sdn = _gemm_pair(
                    op_ctr, eff_idx, "feed_forward.shared_experts.w2", tokens_local, sh_ff, h, dt,
                    compute_dtype=gemm_dt, remat_region="feed_forward.shared_experts.w2.linear",
                )
                fwd_ops.extend([f_sgu, f_sdn])
                bwd_ops.extend([b_sdn, b_sgu])
                add_act(
                    "shared_expert_act",
                    "feed_forward.shared_experts.w13",
                    (tokens_local, 3 * sh_ff),
                    sac_recomp=True,
                    remat_region="feed_forward.shared_experts.w13.linear",
                )
                if ep_fwd_rec is not None:
                    # Shared expert overlaps with EP All-to-All in forward & backward
                    ep_fwd_rec.wait_op_id = f_sdn.op_id
                if ep_bwd_rec is not None:
                    ep_bwd_rec.launch_op_id = b_sdn.op_id
                    ep_bwd_rec.wait_op_id = b_sgu.op_id
        else:
            f_gu, b_gu = _gemm_pair(op_ctr, eff_idx, "mlp_gate_up", tokens_local, h, 2 * d_ff_dense_local, dt, compute_dtype=gemm_dt)
            f_dn, b_dn = _gemm_pair(op_ctr, eff_idx, "mlp_down", tokens_local, d_ff_dense_local, h, dt, compute_dtype=gemm_dt)
            fwd_ops.extend([f_gu, f_dn])
            bwd_ops.extend([b_dn, b_gu])
            add_act("mlp_gate_up_out", "mlp_gate_up", (tokens_local, 2 * d_ff_dense_local), sac_recomp=True, remat_region="feed_forward.w13.linear")
            add_act("mlp_swiglu_out", "silu_mul", (tokens_local, d_ff_dense_local), sac_recomp=True, remat_region="feed_forward.w2.linear")

        # TP/SP Collective after MLP Out
        if tp > 1:
            tp_payload = float(tokens_local * h * dt)
            tp_prim = "reduce_scatter" if dist.sequence_parallel else "all_reduce"
            tp_algo = (1.0 if dist.sequence_parallel else 2.0) * ((tp - 1) / float(tp)) * tp_payload
            for ph, clist in (("forward", fwd_comms), ("backward", bwd_comms)):
                comm_ctr[0] += 1
                clist.append(
                    CommOpRecord(
                        comm_id=comm_ctr[0],
                        layer_idx=eff_idx,
                        phase=ph,  # type: ignore[arg-type]
                        primitive=tp_prim,  # type: ignore[arg-type]
                        mesh_dim="tp",
                        group_size=tp,
                        tensor_shape=(b, s_local, h),
                        dtype_bytes=dt,
                        payload_bytes=tp_payload,
                        algo_bytes=tp_algo,
                        overlappable=True,
                        overlap_fraction=0.65,
                        launch_op_id=op_ctr[0] - 1,
                        wait_op_id=op_ctr[0],
                    )
                )

        # Wire FSDP2 prefetch DAG span across layer forward/backward compute
        if fwd_fsdp_ag_rec is not None and len(fwd_ops) >= 2:
            fwd_fsdp_ag_rec.launch_op_id = fwd_ops[0].op_id
            fwd_fsdp_ag_rec.wait_op_id = fwd_ops[max(1, int(len(fwd_ops) * 0.75))].op_id
        if bwd_fsdp_ag_rec is not None and len(bwd_ops) >= 2:
            bwd_fsdp_ag_rec.launch_op_id = bwd_ops[0].op_id
            bwd_fsdp_ag_rec.wait_op_id = bwd_ops[max(1, int(len(bwd_ops) * 0.75))].op_id

        # FSDP2 / ZeRO-2/3 Gradient ReduceScatter (Backward)
        needs_grad_rs = (
            (dist.framework == "fsdp" and dp_shard > 1)
            or (dist.framework == "deepspeed" and dist.zero_stage >= 2 and dp_shard > 1)
        )
        if needs_grad_rs:
            algo_b = avg_layer_param_bytes * ((dp_shard - 1) / float(dp_shard))
            comm_ctr[0] += 1
            bwd_comms.append(
                CommOpRecord(
                    comm_id=comm_ctr[0],
                    layer_idx=eff_idx,
                    phase="backward",
                    primitive="reduce_scatter",
                    mesh_dim="dp_shard",
                    group_size=dp_shard,
                    tensor_shape=(avg_layer_param_bytes // dt,),
                    dtype_bytes=dt,
                    payload_bytes=float(avg_layer_param_bytes),
                    algo_bytes=algo_b,
                    overlappable=True,
                    overlap_fraction=0.75,
                    launch_op_id=bwd_ops[0].op_id if bwd_ops else 0,
                    wait_op_id=bwd_ops[max(0, int(len(bwd_ops) * 0.75))].op_id if bwd_ops else 0,
                )
            )

        # PP Stage Boundary P2P `[T/sp, hc_mult, D]`
        if dist.pp_size > 1 and eff_idx == eff_layers_rank - 1:
            p2p_shape = (b * s_sp, model.hc_mult, h)
            p2p_bytes = float(p2p_shape[0] * p2p_shape[1] * p2p_shape[2] * dt)
            comm_ctr[0] += 1
            fwd_comms.append(
                CommOpRecord(
                    comm_id=comm_ctr[0],
                    layer_idx=eff_idx,
                    phase="forward",
                    primitive="p2p_send_recv",
                    mesh_dim="pp",
                    group_size=dist.pp_size,
                    tensor_shape=p2p_shape,
                    dtype_bytes=dt,
                    payload_bytes=p2p_bytes,
                    algo_bytes=p2p_bytes,
                    overlappable=False,
                    overlap_fraction=0.0,
                    mesh_topology="inter_node",
                )
            )
            comm_ctr[0] += 1
            bwd_comms.append(
                CommOpRecord(
                    comm_id=comm_ctr[0],
                    layer_idx=eff_idx,
                    phase="backward",
                    primitive="p2p_send_recv",
                    mesh_dim="pp",
                    group_size=dist.pp_size,
                    tensor_shape=p2p_shape,
                    dtype_bytes=dt,
                    payload_bytes=p2p_bytes,
                    algo_bytes=p2p_bytes,
                    overlappable=False,
                    overlap_fraction=0.0,
                    mesh_topology="inter_node",
                )
            )

        layers.append(
            LayerTrace(
                layer_idx=eff_idx,
                physical_layer_idx=phys_idx,
                layer_type=ltype,
                forward_ops=fwd_ops,
                backward_ops=bwd_ops,
                forward_comms=fwd_comms,
                backward_comms=bwd_comms,
                saved_activations=saved_acts,
                compress_ratio=cr,
                is_hash_routed=is_hash_routed,
            )
        )

    trace = ExecutionTrace(
        model_name=model.name,
        framework=dist.framework,
        trace_backend="symbolic_dryrun",
        world_size=hw.total_gpus,
        dp_shard=dp_shard,
        dp_replicate=dp_rep,
        tp_size=dist.tp_size,
        pp_size=dist.pp_size,
        cp_size=cp,
        ep_size=dist.ep_size,
        edp_shard=edp_shard,
        compute_dtype=dist.compute_dtype,
        seq_len=model.seq_len,
        micro_batch_size=b,
        global_batch_size=model.global_batch_size,
        physical_layers_on_rank=phys_layers_rank,
        effective_layers_on_rank=eff_layers_rank,
        in_flight_microbatches_peak=inflight,
        grad_accum_steps=grad_accum,
        param_bytes_on_rank=w_bytes,
        grad_bytes_on_rank=g_bytes,
        optimizer_bytes_on_rank=opt_bytes,
        layers=layers,
        metadata={
            "attention_type": model.attention_type,
            "hc_mult": model.hc_mult,
            "loop_layers": model.loop_layers,
            "loop_iterations": model.loop_iterations,
            "pp_schedule": dist.pp_schedule,
            "compress_ratios_sample": list(model.compress_ratios[:8]),
            "n_hash_layers": model.n_hash_layers,
        },
    )

    if calibrate_timing:
        RooflineOpCostModel(hw, compute_dtype=dist.compute_dtype).calibrate_trace(trace)
    return trace

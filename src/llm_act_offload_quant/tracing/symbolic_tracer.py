"""Zero-dependency single-machine symbolic TorchTitan / Megatron / DeepSpeed dry-run tracer.

Generates a full fine-grained `ExecutionTrace` (exact per-operator GEMM/Attention/Norm/MoE
shapes, exact collective comm stream ops, and exact Autograd saved activation tensors)
on any single machine without requiring PyTorch or GPUs.
"""

from __future__ import annotations

from ..core.schemas import DistributedConfig, HardwareConfig, ModelConfig
from ..distributed.base import (
    compute_grad_accum_steps,
    compute_pp_inflight_and_bubble,
    sharded_param_count_per_rank,
)
from ..modeling.params_flops import compute_model_params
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
) -> tuple[ComputeOpRecord, ComputeOpRecord]:
    """Build forward and backward GEMM ComputeOpRecords with exact (M,K)x(K,N) shapes."""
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
    )
    # Backward = dX (M,N)x(N,K) + dW (K,M)x(M,N) -> 2x FLOPs, ~2x bytes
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
    )
    return fwd, bwd


def trace_symbolic_dryrun(
    model: ModelConfig,
    hw: HardwareConfig,
    dist: DistributedConfig,
    *,
    calibrate_timing: bool = True,
) -> ExecutionTrace:
    """Execute a deterministic single-machine symbolic distributed dry-run trace.

    Produces exact per-layer:
      - Compute stream ops (`aten.mm::*`, `flash_attn`, `rmsnorm`, `mhc_mix`, `swiglu`, `moe_grouped_gemm`)
      - Communication stream collectives (FSDP2/ZeRO-3 AllGather/ReduceScatter, TP/SP, CP/Ulysses, EP)
      - Saved Autograd activation tensors with exact local shard shapes & dtypes
    """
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

    num_dense_total = model.num_layers - int(round(model.num_layers * model.moe_layer_freq))
    num_kda_total = int(round(model.num_layers * model.linear_attn_ratio))

    op_ctr = [0]
    comm_ctr = [0]
    act_ctr = [0]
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
        ltype = ("kda_moe" if is_kda_layer else ("moe" if is_moe_layer else "dense"))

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
            _acts: list[SavedActivationRecord] = saved_acts,
            _lidx: int = eff_idx,
        ) -> None:
            act_ctr[0] += 1
            numel = 1
            for dim in shape:
                numel *= dim
            _acts.append(
                SavedActivationRecord(
                    act_id=act_ctr[0],
                    layer_idx=_lidx,
                    tensor_name=tname,
                    producer_op=prod,
                    shape=shape,
                    dtype=t_dtype,
                    dtype_bytes=t_bytes,
                    nbytes=numel * t_bytes,
                    offloadable=offloadable,
                    recomputable_in_selective_ac=sac_recomp,
                )
            )

        # --- FSDP2 / ZeRO-3 Parameter AllGather (Forward & Backward) ---
        needs_param_ag = (
            (dist.framework == "fsdp" and dist.fsdp_sharding_strategy in ("FULL_SHARD", "HYBRID_SHARD"))
            or (dist.framework == "deepspeed" and dist.zero_stage == 3)
        )
        if needs_param_ag and dp_shard > 1:
            algo_b = avg_layer_param_bytes * ((dp_shard - 1) / float(dp_shard))
            comm_ctr[0] += 1
            fwd_comms.append(
                CommOpRecord(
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
                )
            )
            comm_ctr[0] += 1
            bwd_comms.append(
                CommOpRecord(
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
            )

        # --- 1. Pre-Attention RMSNorm & mHC Residual Stream ---
        op_ctr[0] += 1
        norm_bytes = float(tokens_sp * h * dt * (2 + model.hc_mult))
        fwd_ops.append(
            ComputeOpRecord(
                op_id=op_ctr[0],
                layer_idx=eff_idx,
                phase="forward",
                op_name="aten.rms_norm::pre_attn" + (f"_mhc{model.hc_mult}" if model.hc_mult > 1 else ""),
                op_category="norm",
                input_shapes=[(b, s_sp, model.hc_mult, h)],
                output_shapes=[(b, s_sp, h)],
                flops=float(6 * tokens_sp * h * model.hc_mult),
                hbm_bytes=norm_bytes,
            )
        )
        op_ctr[0] += 1
        bwd_ops.append(
            ComputeOpRecord(
                op_id=op_ctr[0],
                layer_idx=eff_idx,
                phase="backward",
                op_name="aten.rms_norm::pre_attn_bwd",
                op_category="norm",
                input_shapes=[(b, s_sp, h)],
                output_shapes=[(b, s_sp, model.hc_mult, h)],
                flops=float(12 * tokens_sp * h * model.hc_mult),
                hbm_bytes=2.0 * norm_bytes,
            )
        )
        add_act("attn_residual_stream", "pre_attn_norm", (b, s_sp, model.hc_mult, h))
        add_act("pre_attn_norm_out", "pre_attn_norm", (b, s_sp, h))
        if model.attn_res_block_size > 0:
            add_act("attn_res_depth_state", "attn_res_agg", (b, s_sp, h))

        # --- 2. Attention Projections + Core Attention ---
        if model.q_lora_rank > 0:
            f_q1, b_q1 = _gemm_pair(op_ctr, eff_idx, "q_down_proj", tokens_local, h, model.q_lora_rank, dt)
            f_q2, b_q2 = _gemm_pair(op_ctr, eff_idx, "q_up_proj", tokens_local, model.q_lora_rank, q_local, dt)
            fwd_ops.extend([f_q1, f_q2])
            bwd_ops.extend([b_q2, b_q1])
            add_act("q_lora_latent", "q_down_proj", (b, s_sp, model.q_lora_rank))
        else:
            f_q, b_q = _gemm_pair(op_ctr, eff_idx, "q_proj", tokens_local, h, q_local, dt)
            fwd_ops.append(f_q)
            bwd_ops.append(b_q)

        f_kv, b_kv = _gemm_pair(op_ctr, eff_idx, "kv_proj", tokens_local, h, 2 * kv_local, dt)
        fwd_ops.append(f_kv)
        bwd_ops.append(b_kv)

        # Core Attention Op (FlashAttention / Sparse CSA-DSA / Linear KDA)
        if is_kda_layer:
            attn_fwd_flops = float(4.0 * b * s_local * n_q_local * (d_head ** 2))
            attn_name = "kimi_delta_attn_chunk"
        elif model.attention_type in ("csa_hca_mqa", "mla_dsa"):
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
            )
        )
        add_act("attn_q", "q_proj", (b, s_local, q_local), sac_recomp=True)
        add_act("attn_kv", "kv_proj", (b, s_local, 2 * kv_local), sac_recomp=True)
        add_act("attn_out", attn_name, (b, s_local, q_local), sac_recomp=True)
        add_act("attn_lse", attn_name, (b, n_q_local, s_local), t_dtype="fp32", t_bytes=4, offloadable=False)

        # Output projection
        f_o, b_o = _gemm_pair(op_ctr, eff_idx, "o_proj", tokens_local, q_local, h, dt)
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

        # TP/SP Collective after Attention Out
        if tp > 1:
            tp_payload = float(tokens_local * h * dt)
            tp_algo = 2.0 * ((tp - 1) / float(tp)) * tp_payload
            tp_prim = "reduce_scatter" if dist.sequence_parallel else "all_reduce"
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
                    )
                )

        # --- 3. Pre-MLP Norm & Residual ---
        add_act("mlp_residual_stream", "pre_mlp_norm", (b, s_sp, model.hc_mult, h))
        add_act("pre_mlp_norm_out", "pre_mlp_norm", (b, s_sp, h))

        # --- 4. MLP / MoE Block ---
        if is_moe_layer:
            h_routed = model.routed_expert_hidden_size or h
            routed_tokens = int(tokens_local * model.moe_top_k * model.moe_capacity_factor)

            # Router GEMM
            f_rt, b_rt = _gemm_pair(op_ctr, eff_idx, "moe_router", tokens_sp, h, model.num_experts, dt)
            f_rt.op_category = "moe_route"
            b_rt.op_category = "moe_route"
            fwd_ops.append(f_rt)
            bwd_ops.append(b_rt)
            add_act("moe_router_logits", "moe_router", (b, s_sp, model.num_experts), t_dtype="fp32", t_bytes=4, offloadable=False)

            # EP All-to-All Dispatch & Combine
            if dist.ep_size > 1:
                ep = dist.ep_size
                ep_payload = float(routed_tokens * h_routed * dt)
                ep_algo = 2.0 * ep_payload * ((ep - 1) / float(ep))  # dispatch + combine
                for ph, clist in (("forward", fwd_comms), ("backward", bwd_comms)):
                    comm_ctr[0] += 1
                    clist.append(
                        CommOpRecord(
                            comm_id=comm_ctr[0],
                            layer_idx=eff_idx,
                            phase=ph,  # type: ignore[arg-type]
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
                    )

            # Routed Experts GroupedGEMM (gate, up, down)
            f_gu, b_gu = _gemm_pair(op_ctr, eff_idx, "moe_grouped_gate_up", routed_tokens, h_routed, 2 * d_ff_local, dt)
            f_dn, b_dn = _gemm_pair(op_ctr, eff_idx, "moe_grouped_down", routed_tokens, d_ff_local, h_routed, dt)
            fwd_ops.extend([f_gu, f_dn])
            bwd_ops.extend([b_dn, b_gu])

            add_act("moe_dispatched_tokens", "ep_dispatch", (routed_tokens, h_routed))
            add_act("moe_gate_up_out", "moe_grouped_gate_up", (routed_tokens, 2 * d_ff_local), sac_recomp=True)
            add_act("moe_swiglu_out", "silu_mul", (routed_tokens, d_ff_local), sac_recomp=True)

            # Shared Experts
            if model.moe_shared_experts > 0:
                sh_ff = d_ff_local * model.moe_shared_experts
                f_sgu, b_sgu = _gemm_pair(op_ctr, eff_idx, "shared_expert_gate_up", tokens_local, h, 2 * sh_ff, dt)
                f_sdn, b_sdn = _gemm_pair(op_ctr, eff_idx, "shared_expert_down", tokens_local, sh_ff, h, dt)
                fwd_ops.extend([f_sgu, f_sdn])
                bwd_ops.extend([b_sdn, b_sgu])
                add_act("shared_expert_act", "shared_expert_gate_up", (tokens_local, 3 * sh_ff), sac_recomp=True)
        else:
            f_gu, b_gu = _gemm_pair(op_ctr, eff_idx, "mlp_gate_up", tokens_local, h, 2 * d_ff_dense_local, dt)
            f_dn, b_dn = _gemm_pair(op_ctr, eff_idx, "mlp_down", tokens_local, d_ff_dense_local, h, dt)
            fwd_ops.extend([f_gu, f_dn])
            bwd_ops.extend([b_dn, b_gu])
            add_act("mlp_gate_up_out", "mlp_gate_up", (tokens_local, 2 * d_ff_dense_local), sac_recomp=True)
            add_act("mlp_swiglu_out", "silu_mul", (tokens_local, d_ff_dense_local), sac_recomp=True)

        # TP/SP Collective after MLP Out
        if tp > 1:
            tp_payload = float(tokens_local * h * dt)
            tp_algo = 2.0 * ((tp - 1) / float(tp)) * tp_payload
            tp_prim = "reduce_scatter" if dist.sequence_parallel else "all_reduce"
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
                    )
                )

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
        },
    )

    if calibrate_timing:
        RooflineOpCostModel(hw).calibrate_trace(trace)
    return trace

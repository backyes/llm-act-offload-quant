"""Communication Roofline Model (alpha-beta latency/bandwidth + hierarchical topology).

Models collective and P2P communication duration using an explicit Roofline formulation:
    T_comm(S, G) = alpha_eff(topo, G) + V_algo(S, G) / beta_eff(topo, S)

where:
  - `alpha_eff(topo, G)` captures network launch + synchronization latency scaling with group size G.
  - `beta_eff(topo, S) = beta_peak(topo) * eta_proto * S / (S + S_half)` captures small-message
    bandwidth ramp-up (the Communication Roofline knee between latency-bound and BW-bound regimes).
  - Multi-node collectives (`group_size > gpus_per_node`) decompose hierarchically across
    intra-node NVLink/NVSwitch and inter-node RDMA IB/RoCE rails.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..core.constants import GB
from ..core.schemas import HardwareConfig
from .trace_ir import CommOpRecord


@dataclass(frozen=True)
class CommRooflinePoint:
    """Detailed Communication Roofline evaluation for a single collective/P2P operation."""

    duration_ms: float
    alpha_ms: float
    transfer_ms: float
    effective_bw_gb_s: float
    peak_bw_gb_s: float
    topology: str        # "intra_node" | "inter_node" | "hierarchical"
    regime: str          # "latency_bound" | "bw_bound"
    knee_bytes: float    # Half-bandwidth saturation message size S_{1/2}


class CommRooflineModel:
    """Topology-aware alpha-beta Communication Roofline timing model."""

    def __init__(
        self,
        hw: HardwareConfig,
        *,
        intra_alpha_ms: float = 0.015,
        inter_alpha_ms: float = 0.045,
        intra_bw_eff: float = 0.80,
        inter_bw_eff: float = 0.82,
        intra_s_half_bytes: float = 2.0 * 1024 * 1024,
        inter_s_half_bytes: float = 8.0 * 1024 * 1024,
        deepep_eff_bonus: float = 1.12,
    ) -> None:
        self.hw = hw
        self.intra_alpha_ms = intra_alpha_ms
        self.inter_alpha_ms = inter_alpha_ms
        self.intra_bw_eff = intra_bw_eff
        self.inter_bw_eff = inter_bw_eff
        self.intra_s_half_bytes = intra_s_half_bytes
        self.inter_s_half_bytes = inter_s_half_bytes
        self.deepep_eff_bonus = deepep_eff_bonus

    def resolve_topology(self, comm: CommOpRecord) -> str:
        """Determine physical interconnect tier for a collective or P2P operation."""
        if comm.mesh_topology in ("intra_node", "inter_node", "hierarchical"):
            return comm.mesh_topology
        if comm.group_size <= 1:
            return "intra_node"
        if comm.primitive == "p2p_send_recv" or comm.mesh_dim in ("pp", "dp_replicate"):
            return "inter_node" if self.hw.total_gpus > self.hw.gpus_per_node else "intra_node"
        if comm.group_size <= self.hw.gpus_per_node:
            return "intra_node"
        return "hierarchical"

    def _effective_bw(self, peak_bw_gb_s: float, proto_eff: float, msg_bytes: float, s_half: float) -> float:
        """Compute message-size-dependent effective bandwidth (Communication Roofline curve)."""
        ramp = msg_bytes / max(msg_bytes + s_half, 1.0)
        # Floor at 5% of peak to avoid divide-by-zero on tiny control tensors
        return max(peak_bw_gb_s * proto_eff * max(0.05, ramp), 0.1)

    def estimate_comm(self, comm: CommOpRecord) -> CommRooflinePoint:
        """Evaluate the Communication Roofline for one `CommOpRecord`."""
        if comm.group_size <= 1 or comm.algo_bytes <= 0:
            return CommRooflinePoint(
                duration_ms=0.0,
                alpha_ms=0.0,
                transfer_ms=0.0,
                effective_bw_gb_s=self.hw.intra_node_bw_gb_s,
                peak_bw_gb_s=self.hw.intra_node_bw_gb_s,
                topology="intra_node",
                regime="latency_bound",
                knee_bytes=self.intra_s_half_bytes,
            )

        topo = self.resolve_topology(comm)
        g = max(2, comm.group_size)
        log_steps = math.log2(float(g))
        msg_bytes = max(comm.payload_bytes, comm.algo_bytes, 1.0)

        # All-to-All splits payload across (G - 1) peers -> smaller per-peer messages
        per_peer_msg = (
            msg_bytes / float(max(1, g - 1))
            if comm.primitive == "all_to_all"
            else msg_bytes
        )
        ep_mult = self.deepep_eff_bonus if (comm.mesh_dim == "ep" and comm.primitive == "all_to_all") else 1.0

        if topo == "intra_node":
            alpha_ms = self.intra_alpha_ms * (1.0 + 0.18 * log_steps)
            peak_bw = self.hw.intra_node_bw_gb_s
            eff_bw = self._effective_bw(peak_bw, min(0.92, self.intra_bw_eff * ep_mult), per_peer_msg, self.intra_s_half_bytes)
            transfer_ms = (comm.algo_bytes / (eff_bw * GB)) * 1000.0
            knee = self.intra_s_half_bytes
        elif topo == "inter_node":
            alpha_ms = self.inter_alpha_ms * (1.0 + 0.25 * log_steps)
            peak_bw = self.hw.inter_node_bw_gb_s
            eff_bw = self._effective_bw(peak_bw, min(0.92, self.inter_bw_eff * ep_mult), per_peer_msg, self.inter_s_half_bytes)
            transfer_ms = (comm.algo_bytes / (eff_bw * GB)) * 1000.0
            knee = self.inter_s_half_bytes
        else:
            # Hierarchical 2D collective spanning intra-node NVLink + inter-node RDMA rails
            g_node = max(1, self.hw.gpus_per_node)
            n_nodes = max(2, math.ceil(g / float(g_node)))
            alpha_ms = (
                self.intra_alpha_ms * (1.0 + 0.15 * math.log2(max(2.0, float(g_node))))
                + self.inter_alpha_ms * (1.0 + 0.25 * math.log2(float(n_nodes)))
            )
            intra_bw = self._effective_bw(
                self.hw.intra_node_bw_gb_s, self.intra_bw_eff, per_peer_msg, self.intra_s_half_bytes
            )
            inter_bw = self._effective_bw(
                self.hw.inter_node_bw_gb_s, min(0.92, self.inter_bw_eff * ep_mult), per_peer_msg, self.inter_s_half_bytes
            )

            if comm.primitive == "all_to_all":
                # Intra-node and inter-node NIC transfers execute concurrently over distinct fabrics
                intra_frac = max(0.0, (g_node - 1) / float(max(1, g - 1)))
                inter_frac = max(0.0, 1.0 - intra_frac)
                t_intra = (comm.algo_bytes * intra_frac / (intra_bw * GB)) * 1000.0
                t_inter = (comm.algo_bytes * inter_frac / (inter_bw * GB)) * 1000.0
                transfer_ms = max(t_inter, t_intra)
            else:
                # Hierarchical ring/tree (e.g., FSDP2 AllGather/ReduceScatter across nodes):
                # RDMA rail ring carries inter-node volume while NVLink handles local scatter/gather
                t_inter = (comm.algo_bytes / (inter_bw * GB)) * 1000.0
                t_intra = (comm.algo_bytes / (intra_bw * GB)) * 1000.0
                transfer_ms = t_inter + 0.30 * t_intra

            peak_bw = self.hw.inter_node_bw_gb_s
            eff_bw = (comm.algo_bytes / max((transfer_ms / 1000.0) * GB, 1e-6))
            knee = self.inter_s_half_bytes

        total_ms = alpha_ms + transfer_ms
        regime = "latency_bound" if alpha_ms >= transfer_ms else "bw_bound"
        return CommRooflinePoint(
            duration_ms=total_ms,
            alpha_ms=alpha_ms,
            transfer_ms=transfer_ms,
            effective_bw_gb_s=eff_bw,
            peak_bw_gb_s=peak_bw,
            topology=topo,
            regime=regime,
            knee_bytes=knee,
        )

    def annotate_comm(self, comm: CommOpRecord) -> CommRooflinePoint:
        """Compute and write Roofline timing + diagnostics in-place onto `comm`."""
        pt = self.estimate_comm(comm)
        comm.duration_ms = pt.duration_ms
        comm.mesh_topology = pt.topology
        comm.roofline_regime = pt.regime
        comm.effective_bw_gb_s = pt.effective_bw_gb_s
        comm.alpha_ms = pt.alpha_ms
        return pt

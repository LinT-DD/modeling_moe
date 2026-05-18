#new file
from __future__ import annotations

import logging
import time

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch


logger = logging.getLogger(__name__)


# DD: cache replica groups so every MoE layer reuses the same process groups.
_REPLICA_GROUP_CACHE: Dict[Tuple[int, ...], torch.distributed.ProcessGroup] = {}


@dataclass
class ExpertReplicaLayout:
    base_num_experts: int
    logical_num_experts: int
    num_local_experts: int
    logical_to_base: List[int]
    base_to_logical: List[List[int]]
    rank_to_logical: List[List[int]]


@dataclass
class PlannerStats:
    owner_rank: int
    num_tokens: int
    num_assignments: int
    baseline_rank_loads: List[int]
    planned_rank_loads: List[int]
    baseline_distinct_ranks_per_token: float
    planned_distinct_ranks_per_token: float
    baseline_comm_proxy: float
    planned_comm_proxy: float
    baseline_message_proxy: float
    planned_message_proxy: float
    baseline_volume_proxy: float
    planned_volume_proxy: float
    baseline_load_proxy: float
    planned_load_proxy: float
    planned_logical_expert_loads: List[int]


def build_expert_replica_layout(
    base_num_experts: int, ep_size: int, replica_factor: int
) -> ExpertReplicaLayout:
    if replica_factor <= 1:
        assert base_num_experts % ep_size == 0, (
            "Expert replica layout expects num experts divisible by EP size"
        )
        logical_to_base = list(range(base_num_experts))
        base_to_logical = [[i] for i in range(base_num_experts)]
        num_local_experts = base_num_experts // ep_size
        rank_to_logical = [
            list(range(rank * num_local_experts, (rank + 1) * num_local_experts))
            for rank in range(ep_size)
        ]
        return ExpertReplicaLayout(
            base_num_experts=base_num_experts,
            logical_num_experts=base_num_experts,
            num_local_experts=num_local_experts,
            logical_to_base=logical_to_base,
            base_to_logical=base_to_logical,
            rank_to_logical=rank_to_logical,
        )

    assert replica_factor <= ep_size, (
        "Expert replication currently expects replica factor <= EP size"
    )

    rank_to_base = [[] for _ in range(ep_size)]
    for replica_idx in range(replica_factor):
        for base_expert in range(base_num_experts):
            rank = (base_expert + replica_idx) % ep_size
            rank_to_base[rank].append(base_expert)

    local_count = len(rank_to_base[0])
    assert all(len(bucket) == local_count for bucket in rank_to_base), (
        "Expert replication produced imbalanced rank buckets"
    )

    logical_to_base: List[int] = []
    rank_to_logical: List[List[int]] = []
    base_to_logical = [[] for _ in range(base_num_experts)]
    logical_id = 0
    for rank in range(ep_size):
        local_logical_ids = []
        for base_expert in rank_to_base[rank]:
            logical_to_base.append(base_expert)
            base_to_logical[base_expert].append(logical_id)
            local_logical_ids.append(logical_id)
            logical_id += 1
        rank_to_logical.append(local_logical_ids)

    return ExpertReplicaLayout(
        base_num_experts=base_num_experts,
        logical_num_experts=len(logical_to_base),
        num_local_experts=local_count,
        logical_to_base=logical_to_base,
        base_to_logical=base_to_logical,
        rank_to_logical=rank_to_logical,
    )


class ExpertGPUPlanner:
    def __init__(
        self,
        layout: ExpertReplicaLayout,
        mode: str,
        dispatch_alpha: float,
        dispatch_beta: float,
        comp_coeff: float,
    ):
        self.layout = layout
        self.mode = mode
        self.dispatch_alpha = dispatch_alpha
        self.dispatch_beta = dispatch_beta
        self.comp_coeff = comp_coeff
        # Pre-compute replica info for fast lookup
        self._base_to_first_logical = []
        self._base_to_first_rank = []
        self._base_to_natural_logical = []
        # Flat 2D arrays for direct indexing: [base_expert * replica_factor + ri]
        replica_factor = len(layout.base_to_logical[0])
        self._rep_ranks_flat = [0] * (layout.base_num_experts * replica_factor)
        self._rep_logicals_flat = [0] * (layout.base_num_experts * replica_factor)
        self._replica_factor = replica_factor
        # Also keep numpy arrays for backward compatibility
        self._replica_ranks_np = []
        self._replica_logicals_np = []
        self._precompute_replica_info()
        # Cache the base_idx_tensor for "none" mode (avoids GPU allocation every forward)
        self._base_idx_tensor = None
        # Cache tensor for baseline mode only.
        self._assignment_tensor = None
        # Call counter and log interval for skipping expensive stats when not logging
        self._call_count = 0
        self._log_interval = 0

    def _precompute_replica_info(self):
        layout = self.layout
        ep_size = len(layout.rank_to_logical)
        for base_idx in range(layout.base_num_experts):
            replicas = layout.base_to_logical[base_idx]
            self._base_to_first_logical.append(replicas[0])
            self._base_to_first_rank.append(replicas[0] // layout.num_local_experts)
            # Find the replica on the natural rank (base_idx % ep_size) for balanced default
            natural_rank = base_idx % ep_size
            natural_logical = None
            for le in replicas:
                if le // layout.num_local_experts == natural_rank:
                    natural_logical = le
                    break
            # Fallback: if no replica on natural rank, use first replica
            if natural_logical is None:
                natural_logical = replicas[0]
            self._base_to_natural_logical.append(natural_logical)
            for ri, le in enumerate(replicas):
                self._rep_ranks_flat[base_idx * self._replica_factor + ri] = le // layout.num_local_experts
                self._rep_logicals_flat[base_idx * self._replica_factor + ri] = le
            ranks = [le // layout.num_local_experts for le in replicas]
            self._replica_ranks_np.append(np.array(ranks, dtype=np.int32))
            self._replica_logicals_np.append(np.array(replicas, dtype=np.int32))

    def _compute_stats_on_cpu(
        self, routing_map_cpu, probs_cpu, owner_rank, ep_size, sample_size, token_bytes,
    ):
        """Compute baseline stats from CPU tensors. Only called when logging."""
        num_tokens = routing_map_cpu.shape[0]
        selected_np = routing_map_cpu.nonzero()
        if len(selected_np) == 0:
            return [0] * ep_size, 0.0, 0.0, 0.0
        expert_indices = selected_np[:, 1]
        token_indices = selected_np[:, 0]
        experts_per_rank = self.layout.base_num_experts // ep_size
        ranks = expert_indices // experts_per_rank
        baseline_rank_loads = np.bincount(ranks, minlength=ep_size).tolist()
        baseline_distinct_rank_sum = 0.0
        baseline_message_proxy = 0.0
        baseline_volume_proxy = 0.0
        baseline_sample_rank_seen = [set() for _ in range(sample_size)]
        token_ptr = 0
        for t in range(num_tokens):
            t_ranks = set()
            s_idx = t % sample_size
            while token_ptr < len(token_indices) and token_indices[token_ptr] == t:
                r = int(ranks[token_ptr])
                t_ranks.add(r)
                token_ptr += 1
            for r in t_ranks:
                if r != owner_rank:
                    if r not in baseline_sample_rank_seen[s_idx]:
                        baseline_message_proxy += 1.0
                    baseline_sample_rank_seen[s_idx].add(r)
                    baseline_volume_proxy += token_bytes
            baseline_distinct_rank_sum += len(t_ranks)
        return baseline_rank_loads, baseline_distinct_rank_sum, baseline_message_proxy, baseline_volume_proxy

    def _load_only_gpu(
        self, probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
        hidden_shape, hidden_dtype_size, log_interval, num_tokens, device,
    ):
        """MicroMoE-style load-only token scheduling.

        This follows MicroEP's two-step idea: first determine per-replica loads to
        minimize the maximum rank load, then route local token ranges to replicas
        with locality first. It replans for every micro-batch.
        """
        logical_num_experts = self.layout.logical_num_experts
        base_num_experts = self.layout.base_num_experts
        sample_size = hidden_shape[1] if len(hidden_shape) >= 2 else 1
        token_bytes = hidden_shape[-1] * hidden_dtype_size
        compute_stats = log_interval > 0 and self._call_count % log_interval == 0
        profile = compute_stats
        _t0 = time.perf_counter() if profile else None
        local_expert_loads = routing_map[:, :base_num_experts].sum(dim=0).long()
        _t1 = time.perf_counter() if profile else None
        gathered = [torch.empty_like(local_expert_loads) for _ in range(ep_size)]
        torch.distributed.all_gather(gathered, local_expert_loads, group=torch.distributed.group.WORLD)
        _t2 = time.perf_counter() if profile else None
        input_by_rank_expert = torch.stack(gathered, dim=0).cpu().numpy().astype(np.int64)
        total_expert_loads = input_by_rank_expert.sum(axis=0)
        _t3 = time.perf_counter() if profile else None

        rep_ranks_flat = self._rep_ranks_flat
        rep_logicals_flat = self._rep_logicals_flat
        replica_factor = self._replica_factor
        replica_capacity = np.zeros((base_num_experts, ep_size), dtype=np.int64)
        rank_loads = np.zeros(ep_size, dtype=np.int64)

        # Greedy integer solution for LPP 1: assign each expert's load units to the
        # currently least-loaded legal replica rank.
        for e in np.argsort(-total_expert_loads):
            for _ in range(int(total_expert_loads[e])):
                base_off = int(e) * replica_factor
                best_rank = rep_ranks_flat[base_off]
                best_load = rank_loads[best_rank]
                for ri in range(1, replica_factor):
                    rank = rep_ranks_flat[base_off + ri]
                    if rank_loads[rank] < best_load:
                        best_rank = rank
                        best_load = rank_loads[rank]
                replica_capacity[e, best_rank] += 1
                rank_loads[best_rank] += 1
        _t4 = time.perf_counter() if profile else None

        selected = routing_map[:, :base_num_experts].nonzero(as_tuple=False)
        _t5 = time.perf_counter() if profile else None
        if selected.numel() == 0:
            logical_routing_map_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
            logical_probs_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=probs.dtype, device=probs.device)
            stats = PlannerStats(
                owner_rank=owner_rank, num_tokens=num_tokens, num_assignments=0,
                baseline_rank_loads=[0]*ep_size, planned_rank_loads=rank_loads.tolist(),
                baseline_distinct_ranks_per_token=0.0, planned_distinct_ranks_per_token=0.0,
                baseline_comm_proxy=0.0, planned_comm_proxy=0.0,
                baseline_message_proxy=0.0, planned_message_proxy=0.0,
                baseline_volume_proxy=0.0, planned_volume_proxy=0.0,
                baseline_load_proxy=0.0, planned_load_proxy=0.0,
                planned_logical_expert_loads=[],
            )
            return logical_probs_out, logical_routing_map_out, stats

        selected_cpu = selected.cpu().numpy()
        _t6 = time.perf_counter() if profile else None
        token_idx_cpu = selected_cpu[:, 0]
        base_idx_cpu = selected_cpu[:, 1]
        logical_idx_cpu = np.empty(len(selected_cpu), dtype=np.int64)
        remaining = replica_capacity.copy()
        rank_for_assignment = np.empty(len(selected_cpu), dtype=np.int64)

        # Account for earlier source ranks deterministically, then route this rank.
        for src_rank in range(owner_rank):
            for e in range(base_num_experts):
                need = int(input_by_rank_expert[src_rank, e])
                if need == 0:
                    continue
                for rank in [src_rank] + [r for r in range(ep_size) if r != src_rank]:
                    take = min(need, int(remaining[e, rank]))
                    remaining[e, rank] -= take
                    need -= take
                    if need == 0:
                        break

        positions_by_expert = [[] for _ in range(base_num_experts)]
        for pos, e in enumerate(base_idx_cpu):
            positions_by_expert[int(e)].append(pos)
        for e, positions in enumerate(positions_by_expert):
            cursor = 0
            for rank in [owner_rank] + [r for r in range(ep_size) if r != owner_rank]:
                take = min(len(positions) - cursor, int(remaining[e, rank]))
                if take <= 0:
                    continue
                logical = None
                base_off = e * replica_factor
                for ri in range(replica_factor):
                    if rep_ranks_flat[base_off + ri] == rank:
                        logical = rep_logicals_flat[base_off + ri]
                        break
                if logical is None:
                    continue
                for pos in positions[cursor:cursor + take]:
                    logical_idx_cpu[pos] = logical
                    rank_for_assignment[pos] = rank
                cursor += take
                if cursor == len(positions):
                    break
        _t7 = time.perf_counter() if profile else None

        token_idx = selected[:, 0]
        base_idx = selected[:, 1]
        logical_idx = torch.from_numpy(logical_idx_cpu).to(device=device, dtype=torch.long)
        selected_probs = probs[token_idx, base_idx]
        logical_routing_map_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
        logical_routing_map_out[token_idx, logical_idx] = True
        logical_probs_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=probs.dtype, device=probs.device)
        logical_probs_out[token_idx, logical_idx] = selected_probs
        _t8 = time.perf_counter() if profile else None

        # Compute baseline stats only when logging
        if compute_stats:
            routing_map_cpu = routing_map.cpu()
            baseline_rank_loads, baseline_distinct_sum, baseline_msg, baseline_vol = \
                self._compute_stats_on_cpu(
                    routing_map_cpu, None, owner_rank, ep_size, sample_size, token_bytes)
            planned_distinct_sum = 0.0
            planned_msg = 0.0
            planned_vol = 0.0
        else:
            baseline_rank_loads = rank_loads.tolist()
            baseline_distinct_sum = 0.0
            baseline_msg = 0.0
            baseline_vol = 0.0
            planned_distinct_sum = 0.0
            planned_msg = 0.0
            planned_vol = 0.0
        _t9 = time.perf_counter() if profile else None

        stats = PlannerStats(
            owner_rank=owner_rank,
            num_tokens=num_tokens,
            num_assignments=int(total_expert_loads.sum()),
            baseline_rank_loads=baseline_rank_loads,
            planned_rank_loads=rank_loads.tolist(),
            baseline_distinct_ranks_per_token=baseline_distinct_sum / max(1, num_tokens),
            planned_distinct_ranks_per_token=planned_distinct_sum / max(1, num_tokens),
            baseline_comm_proxy=self.dispatch_alpha + self.dispatch_beta * (baseline_msg + baseline_vol),
            planned_comm_proxy=self.dispatch_alpha + self.dispatch_beta * (planned_msg + planned_vol),
            baseline_message_proxy=baseline_msg,
            planned_message_proxy=planned_msg,
            baseline_volume_proxy=baseline_vol,
            planned_volume_proxy=planned_vol,
            baseline_load_proxy=self.comp_coeff * float(max(baseline_rank_loads) if baseline_rank_loads else 0),
            planned_load_proxy=self.comp_coeff * float(max(rank_loads) if len(rank_loads) else 0),
            planned_logical_expert_loads=replica_capacity.reshape(-1).tolist(),
        )
        if profile and torch.distributed.get_rank() == 0:
            logger.info(
                "DD_PROFILE_PLANNER mode=load_only owner_ep_rank=%s tokens=%s assignments=%s local_count=%.3fms all_gather=%.3fms d2h=%.3fms replica_load_plan=%.3fms nonzero=%.3fms selected_d2h=%.3fms token_route_cpu=%.3fms gpu_build=%.3fms stats=%.3fms total=%.3fms",
                owner_rank,
                num_tokens,
                stats.num_assignments,
                (_t1 - _t0) * 1000.0,
                (_t2 - _t1) * 1000.0,
                (_t3 - _t2) * 1000.0,
                (_t4 - _t3) * 1000.0,
                (_t5 - _t4) * 1000.0,
                (_t6 - _t5) * 1000.0,
                (_t7 - _t6) * 1000.0,
                (_t8 - _t7) * 1000.0,
                (_t9 - _t8) * 1000.0,
                (_t9 - _t0) * 1000.0,
            )
        return logical_probs_out, logical_routing_map_out, stats

    def remap(
        self,
        probs: torch.Tensor,
        routing_map: torch.Tensor,
        owner_rank: int,
        ep_size: int,
        logical_num_local_experts: int,
        hidden_shape: torch.Size,
        hidden_dtype_size: int,
        log_interval: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, PlannerStats]:
        device = routing_map.device
        num_tokens = routing_map.size(0)
        logical_num_experts = self.layout.logical_num_experts
        sample_size = hidden_shape[1] if len(hidden_shape) >= 2 else 1
        token_bytes = hidden_shape[-1] * hidden_dtype_size

        self._call_count += 1
        compute_stats = log_interval > 0 and self._call_count % log_interval == 0
        # DD: Baseline mode - return original assignment without optimization
        if self.mode == "none":
            # Map each selected base expert to its natural-rank replica.
            # This gives a balanced default: each base expert goes to the replica
            # on its natural rank (base_expert % ep_size), avoiding the bias where
            # rank 0 gets extra experts from the layout iteration order.
            if self._base_idx_tensor is None or self._base_idx_tensor.device != device:
                self._base_idx_tensor = torch.tensor(
                    self._base_to_natural_logical, device=device, dtype=torch.long
                )
            logical_routing_map = torch.zeros(
                (num_tokens, logical_num_experts), dtype=torch.bool, device=device
            )
            logical_probs = torch.zeros(
                (num_tokens, logical_num_experts), dtype=probs.dtype, device=probs.device
            )
            selected = routing_map.nonzero(as_tuple=False)
            if selected.numel() > 0:
                token_idx = selected[:, 0]
                base_idx = selected[:, 1]
                logical_idx = self._base_idx_tensor[base_idx]
                logical_routing_map[token_idx, logical_idx] = True
                logical_probs[token_idx, logical_idx] = probs[token_idx, base_idx]

            # Only compute stats when logging (avoids GPU→CPU sync every forward)
            if compute_stats:
                rank_loads_np = np.zeros(ep_size, dtype=np.int64)
                selected_np = selected.cpu().numpy()
                if len(selected_np) > 0:
                    experts_per_rank = self.layout.base_num_experts // ep_size
                    ranks = selected_np[:, 1] // experts_per_rank
                    for r in range(ep_size):
                        rank_loads_np[r] = int(np.sum(ranks == r))
                rank_loads = rank_loads_np.tolist()
            else:
                rank_loads = [0] * ep_size

            stats = PlannerStats(
                owner_rank=owner_rank,
                num_tokens=num_tokens,
                num_assignments=0,
                baseline_rank_loads=rank_loads,
                planned_rank_loads=rank_loads,
                baseline_distinct_ranks_per_token=0.0,
                planned_distinct_ranks_per_token=0.0,
                baseline_comm_proxy=0.0,
                planned_comm_proxy=0.0,
                baseline_message_proxy=0.0,
                planned_message_proxy=0.0,
                baseline_volume_proxy=0.0,
                planned_volume_proxy=0.0,
                baseline_load_proxy=float(max(rank_loads)) if rank_loads else 0.0,
                planned_load_proxy=float(max(rank_loads)) if rank_loads else 0.0,
                planned_logical_expert_loads=[],
            )
            return logical_probs, logical_routing_map, stats

        # GPU-accelerated load_only path
        if self.mode == "load_only":
            return self._load_only_gpu(
                probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
                hidden_shape, hidden_dtype_size, log_interval, num_tokens, device,
            )

        # PDF2 comm_load: sample-aware greedy for x with y initialized by sample anchor,
        # followed by per-sample y update for combine cost. This replans every micro-batch.
        base_num_experts = self.layout.base_num_experts
        replica_factor = self._replica_factor
        dispatch_alpha = self.dispatch_alpha
        dispatch_beta = self.dispatch_beta
        comp_coeff = self.comp_coeff
        rep_ranks_flat = self._rep_ranks_flat
        rep_logicals_flat = self._rep_logicals_flat

        profile = compute_stats
        _t0 = time.perf_counter() if profile else None
        selected = routing_map[:, :base_num_experts].nonzero(as_tuple=False)
        _t1 = time.perf_counter() if profile else None
        if selected.numel() == 0:
            logical_routing_map_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
            logical_probs_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=probs.dtype, device=probs.device)
            stats = PlannerStats(
                owner_rank=owner_rank, num_tokens=num_tokens, num_assignments=0,
                baseline_rank_loads=[0]*ep_size, planned_rank_loads=[0]*ep_size,
                baseline_distinct_ranks_per_token=0.0, planned_distinct_ranks_per_token=0.0,
                baseline_comm_proxy=0.0, planned_comm_proxy=0.0,
                baseline_message_proxy=0.0, planned_message_proxy=0.0,
                baseline_volume_proxy=0.0, planned_volume_proxy=0.0,
                baseline_load_proxy=0.0, planned_load_proxy=0.0,
                planned_logical_expert_loads=[],
            )
            return logical_probs_out, logical_routing_map_out, stats

        selected_cpu = selected.cpu().numpy()
        _t2 = time.perf_counter() if profile else None
        sample_anchor = np.zeros(sample_size, dtype=np.int64)
        support = np.zeros((sample_size, ep_size), dtype=np.int64)
        for token, expert in selected_cpu:
            sample = int(token) % sample_size
            base_off = int(expert) * replica_factor
            for ri in range(replica_factor):
                support[sample, rep_ranks_flat[base_off + ri]] += 1
        for sample in range(sample_size):
            best = int(np.argmax(support[sample]))
            sample_anchor[sample] = best
        _t3 = time.perf_counter() if profile else None

        order = sorted(
            range(len(selected_cpu)),
            key=lambda i: (int(selected_cpu[i, 0]) % sample_size, int(selected_cpu[i, 0]), int(selected_cpu[i, 1])),
        )
        rank_loads = np.zeros(ep_size, dtype=np.int64)
        token_ranks = [set() for _ in range(num_tokens)]
        logical_idx_cpu = np.empty(len(selected_cpu), dtype=np.int64)
        rank_idx_cpu = np.empty(len(selected_cpu), dtype=np.int64)
        dispatch_volume = 0.0
        combine_volume = 0.0

        for idx in order:
            token = int(selected_cpu[idx, 0])
            expert = int(selected_cpu[idx, 1])
            sample = token % sample_size
            anchor = int(sample_anchor[sample])
            base_off = expert * replica_factor
            best_score = float('inf')
            best_rank = rep_ranks_flat[base_off]
            best_logical = rep_logicals_flat[base_off]
            for ri in range(replica_factor):
                rank = rep_ranks_flat[base_off + ri]
                logical = rep_logicals_flat[base_off + ri]
                new_dispatch = dispatch_volume
                new_combine = combine_volume
                if rank not in token_ranks[token]:
                    if rank != owner_rank:
                        new_dispatch += token_bytes
                    if rank != anchor:
                        new_combine += token_bytes
                new_max_load = max(int(rank_loads.max()), int(rank_loads[rank] + 1))
                comm_time = dispatch_alpha + dispatch_beta * (new_dispatch + new_combine)
                score = max(comm_time, comp_coeff * new_max_load)
                if score < best_score:
                    best_score = score
                    best_rank = rank
                    best_logical = logical
            logical_idx_cpu[idx] = best_logical
            rank_idx_cpu[idx] = best_rank
            if best_rank not in token_ranks[token]:
                if best_rank != owner_rank:
                    dispatch_volume += token_bytes
                if best_rank != int(sample_anchor[sample]):
                    combine_volume += token_bytes
                token_ranks[token].add(best_rank)
            rank_loads[best_rank] += 1
        _t4 = time.perf_counter() if profile else None

        # Fixed x, update y by independently choosing the cheapest sample aggregation GPU.
        combine_volume = 0.0
        for sample in range(sample_size):
            sample_tokens = range(sample, num_tokens, sample_size)
            best_cost = None
            best_anchor = 0
            for h in range(ep_size):
                cost = 0.0
                for token in sample_tokens:
                    for rank in token_ranks[token]:
                        if rank != h:
                            cost += token_bytes
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_anchor = h
            sample_anchor[sample] = best_anchor
            combine_volume += 0.0 if best_cost is None else best_cost
        _t5 = time.perf_counter() if profile else None

        token_idx = selected[:, 0]
        base_idx = selected[:, 1]
        logical_idx = torch.from_numpy(logical_idx_cpu).to(device=device, dtype=torch.long)
        logical_routing_map_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
        logical_routing_map_out[token_idx, logical_idx] = True
        logical_probs_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=probs.dtype, device=probs.device)
        logical_probs_out[token_idx, logical_idx] = probs[token_idx, base_idx]
        _t6 = time.perf_counter() if profile else None

        routing_map_cpu = routing_map.cpu()
        baseline_rank_loads, baseline_distinct_sum, baseline_msg, baseline_vol = self._compute_stats_on_cpu(
            routing_map_cpu, None, owner_rank, ep_size, sample_size, token_bytes
        )
        planned_distinct_sum = sum(len(ranks) for ranks in token_ranks)
        planned_comm = dispatch_alpha + dispatch_beta * (dispatch_volume + combine_volume)
        baseline_comm = dispatch_alpha + dispatch_beta * (baseline_msg + baseline_vol)
        _t7 = time.perf_counter() if profile else None

        stats = PlannerStats(
            owner_rank=owner_rank,
            num_tokens=num_tokens,
            num_assignments=int(selected.size(0)),
            baseline_rank_loads=baseline_rank_loads,
            planned_rank_loads=rank_loads.tolist(),
            baseline_distinct_ranks_per_token=baseline_distinct_sum / max(1, num_tokens),
            planned_distinct_ranks_per_token=planned_distinct_sum / max(1, num_tokens),
            baseline_comm_proxy=baseline_comm,
            planned_comm_proxy=planned_comm,
            baseline_message_proxy=baseline_msg,
            planned_message_proxy=0.0,
            baseline_volume_proxy=baseline_vol,
            planned_volume_proxy=dispatch_volume + combine_volume,
            baseline_load_proxy=comp_coeff * float(max(baseline_rank_loads) if baseline_rank_loads else 0),
            planned_load_proxy=comp_coeff * float(max(rank_loads) if len(rank_loads) else 0),
            planned_logical_expert_loads=np.bincount(logical_idx_cpu, minlength=logical_num_experts).tolist(),
        )
        if profile and torch.distributed.get_rank() == 0:
            logger.info(
                "DD_PROFILE_PLANNER mode=comm_load owner_ep_rank=%s tokens=%s assignments=%s nonzero=%.3fms selected_d2h=%.3fms anchor=%.3fms greedy_x=%.3fms update_y=%.3fms gpu_build=%.3fms stats=%.3fms total=%.3fms dispatch_vol=%.0f combine_vol=%.0f",
                owner_rank,
                num_tokens,
                stats.num_assignments,
                (_t1 - _t0) * 1000.0,
                (_t2 - _t1) * 1000.0,
                (_t3 - _t2) * 1000.0,
                (_t4 - _t3) * 1000.0,
                (_t5 - _t4) * 1000.0,
                (_t6 - _t5) * 1000.0,
                (_t7 - _t6) * 1000.0,
                (_t7 - _t0) * 1000.0,
                dispatch_volume,
                combine_volume,
            )
        return logical_probs_out, logical_routing_map_out, stats


# DD: replica parameters must stay equivalent for training to preserve base-expert semantics.
class ExpertReplicaSynchronizer:
    def __init__(self, layout: ExpertReplicaLayout, ep_group, local_logical_experts: List[int]):
        self.layout = layout
        self.ep_group = ep_group
        self.local_logical_experts = local_logical_experts
        self.base_to_group: Dict[int, torch.distributed.ProcessGroup] = {}
        self.base_to_src_rank: Dict[int, int] = {}
        self.local_expert_to_base = [layout.logical_to_base[idx] for idx in local_logical_experts]
        self.base_to_local_expert = {
            base_expert: local_idx
            for local_idx, base_expert in enumerate(self.local_expert_to_base)
        }

        if not torch.distributed.is_initialized():
            return

        ep_global_ranks = torch.distributed.get_process_group_ranks(ep_group)
        logical_experts_per_rank = layout.num_local_experts
        for base_expert, logical_experts in enumerate(layout.base_to_logical):
            replica_ep_ranks = sorted(
                {logical_expert // logical_experts_per_rank for logical_expert in logical_experts}
            )
            replica_global_ranks = [ep_global_ranks[rank] for rank in replica_ep_ranks]
            self.base_to_src_rank[base_expert] = replica_global_ranks[0]
            if len(replica_global_ranks) > 1:
                cache_key = tuple(replica_global_ranks)
                if cache_key not in _REPLICA_GROUP_CACHE:
                    _REPLICA_GROUP_CACHE[cache_key] = torch.distributed.new_group(replica_global_ranks)
                self.base_to_group[base_expert] = _REPLICA_GROUP_CACHE[cache_key]

    def _get_expert_params(self, experts, local_idx):
        """Get parameter tensors for a specific local expert index."""
        if isinstance(experts, (list, torch.nn.ModuleList)):
            return [p for p in experts[local_idx].parameters() if p.numel() > 0]
        elif hasattr(experts, 'weight1'):
            # GroupedMLP: weights are [num_local_experts * hidden, ...]
            num_local_experts = experts.num_local_experts
            params = []
            if experts.weight1.numel() > 0:
                params.append(experts.weight1.view(num_local_experts, -1)[local_idx])
            if experts.weight2.numel() > 0:
                params.append(experts.weight2.view(num_local_experts, -1)[local_idx])
            return params
        elif hasattr(experts, 'linear_fc1'):
            # TEGroupedMLP: per-expert weightN/biasN parameters
            params = []
            for fc in (experts.linear_fc1, experts.linear_fc2):
                w = getattr(fc, f'weight{local_idx}', None)
                if isinstance(w, torch.nn.Parameter) and w.numel() > 0:
                    params.append(w)
                b = getattr(fc, f'bias{local_idx}', None)
                if isinstance(b, torch.nn.Parameter) and b.numel() > 0:
                    params.append(b)
            return params
        else:
            return []

    def _get_expert_grads(self, experts, local_idx):
        """Get gradient tensors for a specific local expert index."""
        if isinstance(experts, (list, torch.nn.ModuleList)):
            return [p.grad for p in experts[local_idx].parameters() if p.grad is not None and p.numel() > 0]
        elif hasattr(experts, 'weight1'):
            num_local_experts = experts.num_local_experts
            grads = []
            if experts.weight1.grad is not None:
                grads.append(experts.weight1.grad.view(num_local_experts, -1)[local_idx])
            if experts.weight2.grad is not None:
                grads.append(experts.weight2.grad.view(num_local_experts, -1)[local_idx])
            return grads
        elif hasattr(experts, 'linear_fc1'):
            grads = []
            for fc in (experts.linear_fc1, experts.linear_fc2):
                w = getattr(fc, f'weight{local_idx}', None)
                if isinstance(w, torch.nn.Parameter) and w.numel() > 0 and w.grad is not None:
                    grads.append(w.grad)
                b = getattr(fc, f'bias{local_idx}', None)
                if isinstance(b, torch.nn.Parameter) and b.numel() > 0 and b.grad is not None:
                    grads.append(b.grad)
            return grads
        else:
            return []

    def sync_initial_parameters(self, experts):
        """Broadcast initial parameters from source rank to all replicas.

        CRITICAL: iterate over ALL base_experts in fixed order (0..N-1) so that
        every rank in a process group calls broadcast at the same step.
        Skipping base_experts not locally present is fine because those ranks
        are not members of that process group.
        """
        if not torch.distributed.is_initialized():
            return
        for base_expert in range(self.layout.base_num_experts):
            if base_expert not in self.base_to_group:
                continue
            pg = self.base_to_group[base_expert]
            src_rank = self.base_to_src_rank[base_expert]
            local_idx = self.base_to_local_expert.get(base_expert)
            if local_idx is None:
                continue
            params = self._get_expert_params(experts, local_idx)
            for p in params:
                torch.distributed.broadcast(p.data, src=src_rank, group=pg)

    def sync_sequential_initial_parameters(self, experts):
        self.sync_initial_parameters(experts)

    def sync_te_grouped_initial_parameters(self, experts):
        self.sync_initial_parameters(experts)

    def sync_grouped_gradients(self, experts):
        """All-reduce gradients across replicas.

        Same fixed-order iteration as sync_initial_parameters.
        """
        if not torch.distributed.is_initialized():
            return
        handles = []
        for base_expert in range(self.layout.base_num_experts):
            if base_expert not in self.base_to_group:
                continue
            pg = self.base_to_group[base_expert]
            local_idx = self.base_to_local_expert.get(base_expert)
            if local_idx is None:
                continue
            grads = self._get_expert_grads(experts, local_idx)
            for g in grads:
                h = torch.distributed.all_reduce(g, group=pg, async_op=True)
                handles.append(h)
        for h in handles:
            h.wait()

    def sync_sequential_gradients(self, experts):
        self.sync_grouped_gradients(experts)

    def sync_te_grouped_gradients(self, experts):
        self.sync_grouped_gradients(experts)

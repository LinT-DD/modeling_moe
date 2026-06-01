#new file
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import math
import time

import torch
import torch.distributed as dist

# HiGHS LP solver for MicroMoE LPP (§5.1)
# Falls back to greedy algorithm if highspy is not installed.
try:
    import highspy
    _HIGHS_AVAILABLE = True
except ImportError:
    highspy = None
    _HIGHS_AVAILABLE = False

# DD: cache replica groups so every MoE layer reuses the same process groups.
_REPLICA_GROUP_CACHE: Dict[Tuple[int, ...], torch.distributed.ProcessGroup] = {}

# CUDA Graph cache for router operations
_CUDA_GRAPH_CACHE: Dict[str, any] = {}

# Stream for async operations
_CUDA_GRAPH_STREAM: torch.cuda.Stream = None


def _get_cuda_graph_stream(device: torch.device):
    """Get or create a dedicated stream for CUDA graph operations."""
    global _CUDA_GRAPH_STREAM
    if _CUDA_GRAPH_STREAM is None or _CUDA_GRAPH_STREAM.device != device:
        _CUDA_GRAPH_STREAM = torch.cuda.Stream(device)
    return _CUDA_GRAPH_STREAM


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
    # Fine-grained timing (ms)
    t_allgather: float = 0.0
    t_solver: float = 0.0
    t_route_kernel: float = 0.0
    t_output: float = 0.0

    def summary(self) -> str:
        loads = self.planned_rank_loads
        if loads and any(l > 0 for l in loads):
            max_l = max(loads)
            min_l = min(l for l in loads if l > 0) if any(l > 0 for l in loads) else 0
            imbalance = max_l / min_l if min_l > 0 else float('inf')
        else:
            max_l = min_l = 0
            imbalance = 0.0
        timing = (f"allgather={self.t_allgather:.2f}ms solver={self.t_solver:.2f}ms "
                  f"route_kernel={self.t_route_kernel:.2f}ms output={self.t_output:.2f}ms")
        return (
            f"rank={self.owner_rank} tokens={self.num_tokens} "
            f"assignments={self.num_assignments} "
            f"rank_loads={loads} max={max_l} min={min_l} imbalance={imbalance:.2f} "
            f"comm_proxy={self.planned_comm_proxy:.1f} "
            f"volume_proxy={self.planned_volume_proxy:.1f} "
            f"load_proxy={self.planned_load_proxy:.3f} "
            f"{timing}"
        )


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


# Global flag for torch.compile availability
_TORCH_COMPILE_AVAILABLE = hasattr(torch, 'compile')


# Fully vectorized LPP routing kernel - zero Python loops
def vectorized_lpp_route_kernel(
    base_idx: torch.Tensor,
    quota: torch.Tensor,
    expert_replica_logicals: torch.Tensor,
    device: torch.device
) -> torch.Tensor:
    """Fully vectorized LPP routing - no Python loops.

    Uses torch.searchsorted for efficient bucket assignment.
    """
    # Compute cumulative quota for all experts
    # quota: [num_experts, replica_factor]
    cumsum_quota = torch.cumsum(quota, dim=1)  # [num_num_experts, replica_factor]

    # Compute global token order within each expert using sorting
    num_tokens = base_idx.size(0)

    # Use argsort on base_idx to group by expert
    sorted_order = torch.argsort(base_idx, stable=True)
    sorted_base_idx = base_idx[sorted_order]

    # Compute local positions within each expert - fully vectorized
    # Find boundaries where expert changes
    expert_changes = torch.cat([
        torch.tensor([True], device=device),
        sorted_base_idx[1:] != sorted_base_idx[:-1]
    ])
    expert_starts = expert_changes.nonzero(as_tuple=False).view(-1)

    # Vectorized local position computation using scatter
    # Create a tensor of positions [0, 1, 2, ..., num_tokens-1]
    positions = torch.arange(num_tokens, device=device)

    # Compute offsets for each expert start
    offsets = torch.zeros(num_tokens, device=device, dtype=torch.long)
    offsets.scatter_(0, expert_starts, expert_starts)

    # Cumulative maximum to propagate offsets
    offsets = torch.cummax(offsets, dim=0).values

    # Local position = global position - expert start offset
    local_pos = positions - offsets

    # Find replica assignment using searchsorted
    cumsum_for_tokens = cumsum_quota[sorted_base_idx]  # [num_tokens, replica_factor]

    # searchsorted finds the insertion point = replica index
    replica_idx_sorted = torch.searchsorted(
        cumsum_for_tokens.contiguous(),
        local_pos.unsqueeze(1).contiguous(),
        right=False
    ).squeeze(1)

    # Clamp to valid range
    replica_idx_sorted = torch.clamp(replica_idx_sorted, 0, quota.size(1) - 1)

    # Map back to original order
    replica_idx = torch.empty_like(replica_idx_sorted)
    replica_idx[sorted_order] = replica_idx_sorted

    return replica_idx


# Compile the kernel for better performance if available
if _TORCH_COMPILE_AVAILABLE:
    try:
        vectorized_lpp_route_kernel_compiled = torch.compile(
            vectorized_lpp_route_kernel,
            mode="reduce-overhead",
            fullgraph=False,
            dynamic=True
        )
    except Exception:
        # Fallback to non-compiled version
        vectorized_lpp_route_kernel_compiled = vectorized_lpp_route_kernel
else:
    vectorized_lpp_route_kernel_compiled = vectorized_lpp_route_kernel


def _vectorized_algo1_owner_quota(
    input_by_rank_expert: torch.Tensor,
    quota: torch.Tensor,
    expert_replica_ranks: torch.Tensor,
    owner_rank: int,
    device: torch.device,
) -> torch.Tensor:
    """Vectorized MicroMoE Algorithm 1 for RF=2: computes owner_quota on GPU.

    Processes all experts in parallel for each source GPU iteration.
    Eliminates the Python/numpy loop over experts, keeping everything on GPU.

    Returns owner_quota [E, R]: tokens from owner_rank assigned to each replica.
    """
    E = quota.size(0)
    R = quota.size(1)
    ep_size = input_by_rank_expert.size(0)

    remain_quota = quota.clone()  # [E, R]
    owner_quota = torch.zeros(E, R, dtype=torch.long, device=device)
    zeros_e = torch.zeros(E, dtype=torch.long, device=device)

    for g in range(ep_size):
        tokens = input_by_rank_expert[g].long()  # [E]

        # Determine which experts have g as replica 0 or replica 1
        g_is_r0 = (expert_replica_ranks[:, 0] == g)  # [E]
        g_is_r1 = (expert_replica_ranks[:, 1] == g)  # [E]
        g_has_local = g_is_r0 | g_is_r1  # [E]

        # Local replica index: 0 if g==r0, 1 if g==r1 (meaningful only when g_has_local)
        local_r = g_is_r1.long()  # [E]: 0 or 1
        remote_r = 1 - local_r  # [E]

        # Phase 1: Assign local tokens (for experts where g has a local replica)
        local_avail = remain_quota.gather(1, local_r.unsqueeze(1)).squeeze(1)  # [E]
        assign_local = torch.where(g_has_local, torch.min(tokens, local_avail), zeros_e)
        remaining = tokens - assign_local

        # Update remain_quota for local replica
        remain_quota.scatter_(1, local_r.unsqueeze(1), (local_avail - assign_local).unsqueeze(1))

        # Phase 2: Assign remaining to remote replica (for experts with local replica)
        remote_avail = remain_quota.gather(1, remote_r.unsqueeze(1)).squeeze(1)  # [E]
        assign_remote = torch.where(g_has_local, torch.min(remaining, remote_avail), zeros_e)

        # Update remain_quota for remote replica
        remain_quota.scatter_(1, remote_r.unsqueeze(1), (remote_avail - assign_remote).unsqueeze(1))

        # Phase 3: For experts where g has NO local replica, assign to r0 then r1
        no_local = ~g_has_local
        r0_assign = torch.where(no_local, torch.min(tokens, remain_quota[:, 0]), zeros_e)
        remain_quota[:, 0] -= r0_assign

        after_r0 = tokens - r0_assign
        r1_assign = torch.where(no_local, torch.min(after_r0, remain_quota[:, 1]), zeros_e)
        remain_quota[:, 1] -= r1_assign

        # Collect owner_quota for this source GPU
        if g == owner_rank:
            # Local experts: assign_local → local_r, assign_remote → remote_r
            owner_quota.scatter_add_(1, local_r.unsqueeze(1), assign_local.unsqueeze(1))
            owner_quota.scatter_add_(1, remote_r.unsqueeze(1), assign_remote.unsqueeze(1))
            # Non-local experts: r0_assign → col 0, r1_assign → col 1
            owner_quota[:, 0] += r0_assign
            owner_quota[:, 1] += r1_assign

    return owner_quota


def vectorized_lpp_route_kernel_with_buffers(
    base_idx: torch.Tensor,
    quota: torch.Tensor,
    expert_replica_logicals: torch.Tensor,
    device: torch.device,
    sorted_order_buffer: torch.Tensor = None,
    local_pos_buffer: torch.Tensor = None,
    local_expert_loads: torch.Tensor = None,
    input_by_rank_expert: torch.Tensor = None,
    owner_rank: int = 0,
    expert_replica_ranks: torch.Tensor = None,
) -> torch.Tensor:
    """Route tokens to replicas using MicroMoE Algorithm 1 (locality-aware).

    quota is GLOBAL: quota[e, r] = total tokens for expert e's replica r across all GPUs.
    input_by_rank_expert is [ep_size, base_num_experts]: per-source-GPU token counts.

    MicroMoE Algorithm 1 (deterministic, all ranks produce identical results):
    For each expert, iterate through source GPUs in a fixed order:
      1. Route local tokens to local replicas first (minimize communication)
      2. Route remaining tokens to remote replicas with remaining capacity
    Since all ranks run the same algorithm with the same inputs, the remain_quota
    deductions are globally consistent. Each rank then extracts its own local_quota.
    """
    num_tokens = base_idx.size(0)
    base_num_experts = quota.size(0)
    replica_factor = quota.size(1)

    # Compute local quota using MicroMoE Algorithm 1
    if input_by_rank_expert is not None and expert_replica_ranks is not None:
        ep_size = input_by_rank_expert.size(0)

        # Use CPU numpy for Algorithm 1 (faster than GPU kernel launches for small tensors)
        remain_quota = quota.clone()
        owner_quota = torch.zeros(base_num_experts, replica_factor, dtype=torch.long, device=device)

        input_np = input_by_rank_expert.cpu().numpy()
        quota_np = remain_quota.cpu().numpy()
        owner_quota_np = owner_quota.cpu().numpy()
        ranks_np = expert_replica_ranks.cpu().numpy()

        for e in range(base_num_experts):
            for g in range(ep_size):
                local_tokens = int(input_np[g, e])
                if local_tokens == 0:
                    continue
                remaining = local_tokens

                for r in range(replica_factor):
                    if remaining <= 0:
                        break
                    if int(ranks_np[e, r]) == g:
                        assign = min(remaining, int(quota_np[e, r]))
                        if assign > 0:
                            quota_np[e, r] -= assign
                            remaining -= assign
                            if g == owner_rank:
                                owner_quota_np[e, r] = assign
                        break

                if remaining > 0:
                    for r in range(replica_factor):
                        if remaining <= 0:
                            break
                        if int(ranks_np[e, r]) != g:
                            assign = min(remaining, int(quota_np[e, r]))
                            if assign > 0:
                                quota_np[e, r] -= assign
                                remaining -= assign
                                if g == owner_rank:
                                    owner_quota_np[e, r] += assign

        local_quota = torch.from_numpy(owner_quota_np).to(device=device, dtype=torch.long)
    else:
        # Fallback: scale global quota to local proportions
        if local_expert_loads is not None:
            global_loads = quota.sum(dim=1)
            safe_global = torch.where(global_loads > 0, global_loads.float(), torch.ones_like(global_loads, dtype=torch.float))
            local_e = local_expert_loads[:base_num_experts].float()
            quota_frac = quota.float() / safe_global.unsqueeze(1)
            local_quota = torch.round(local_e.unsqueeze(1) * quota_frac).long()
            local_quota_sums = local_quota.sum(dim=1)
            diffs = local_expert_loads[:base_num_experts] - local_quota_sums
            max_replica = local_quota.argmax(dim=1)
            local_quota.scatter_(1, max_replica.unsqueeze(1), local_quota.gather(1, max_replica.unsqueeze(1)) + diffs.unsqueeze(1))
            local_quota = local_quota.clamp(min=0)
        else:
            local_quota = quota

    cumsum_quota = torch.cumsum(local_quota, dim=1)

    # Use pre-allocated buffer if available and large enough
    if sorted_order_buffer is not None and sorted_order_buffer.size(0) >= num_tokens:
        torch.argsort(base_idx, stable=True, out=sorted_order_buffer[:num_tokens])
        sorted_order = sorted_order_buffer[:num_tokens]
    else:
        sorted_order = torch.argsort(base_idx, stable=True)

    sorted_base_idx = base_idx[sorted_order]

    # Compute local positions
    expert_changes = torch.cat([
        torch.tensor([True], device=device),
        sorted_base_idx[1:] != sorted_base_idx[:-1]
    ])
    expert_starts = expert_changes.nonzero(as_tuple=False).view(-1)

    positions = torch.arange(num_tokens, device=device)
    offsets = torch.zeros(num_tokens, device=device, dtype=torch.long)
    offsets.scatter_(0, expert_starts, expert_starts)
    offsets = torch.cummax(offsets, dim=0).values
    local_pos = positions - offsets

    # Find replica assignment
    cumsum_for_tokens = cumsum_quota[sorted_base_idx]
    replica_idx_sorted = torch.searchsorted(
        cumsum_for_tokens.contiguous(),
        local_pos.unsqueeze(1).contiguous(),
        right=False
    ).squeeze(1)
    replica_idx_sorted = torch.clamp(replica_idx_sorted, 0, replica_factor - 1)

    # Map back to original order
    replica_idx = torch.empty_like(replica_idx_sorted)
    replica_idx[sorted_order] = replica_idx_sorted

    return replica_idx


class DoubleBufferAsyncAllGather:
    """Double-buffered asynchronous all-gather for maximum overlap.

    Overlaps current iteration's communication with next iteration's computation.
    """

    def __init__(self, ep_size: int, device: torch.device, num_experts: int):
        self.ep_size = ep_size
        self.device = device
        self.num_experts = num_experts
        self._handles = [None, None]
        self._outputs = [None, None]
        self._inputs = [None, None]
        self._active_buffer = 0
        self._ready_buffer = 1

        # Pre-allocate buffers
        self._preallocate()

    def _preallocate(self):
        """Pre-allocate buffers to avoid runtime allocation."""
        for i in range(2):
            self._outputs[i] = [
                torch.empty(self.num_experts, dtype=torch.long, device=self.device)
                for _ in range(self.ep_size)
            ]
            self._inputs[i] = torch.empty(self.num_experts, dtype=torch.long, device=self.device)

    def start(self, input_tensor: torch.Tensor) -> 'DoubleBufferAsyncAllGather':
        """Start asynchronous all-gather using current active buffer."""
        # Copy input to pre-allocated buffer (non-blocking)
        self._inputs[self._active_buffer].copy_(input_tensor)

        # Start async all_gather
        handle = dist.all_gather(
            self._outputs[self._active_buffer],
            self._inputs[self._active_buffer],
            group=dist.group.WORLD,
            async_op=True
        )
        self._handles[self._active_buffer] = handle
        return self

    def wait(self) -> torch.Tensor:
        """Wait for all-gather and return result."""
        handle = self._handles[self._active_buffer]
        if handle is not None:
            handle.wait()
            self._handles[self._active_buffer] = None

        result = torch.stack(self._outputs[self._active_buffer], dim=0)

        # Swap buffers for next iteration
        self._active_buffer, self._ready_buffer = self._ready_buffer, self._active_buffer

        return result

    def is_completed(self) -> bool:
        """Check if all-gather is completed without blocking."""
        handle = self._handles[self._active_buffer]
        return handle is None or handle.is_completed()


class AsyncAllGather:
    """Asynchronous all-gather with computation overlap."""

    def __init__(self, ep_size: int, device: torch.device):
        self.ep_size = ep_size
        self.device = device
        self._handles = []
        self._output = None
        self._input = None

    def start(self, input_tensor: torch.Tensor) -> 'AsyncAllGather':
        """Start asynchronous all-gather."""
        self._input = input_tensor
        self._output = [torch.empty_like(input_tensor) for _ in range(self.ep_size)]

        # Use async all_gather
        handle = dist.all_gather(
            self._output,
            input_tensor,
            group=dist.group.WORLD,
            async_op=True
        )
        self._handles.append(handle)
        return self

    def wait(self) -> torch.Tensor:
        """Wait for all-gather to complete and return stacked result."""
        for handle in self._handles:
            handle.wait()
        self._handles.clear()
        result = torch.stack(self._output, dim=0)
        self._output = None
        self._input = None
        return result

    def is_completed(self) -> bool:
        """Check if all-gather is completed without blocking."""
        return all(handle.is_completed() for handle in self._handles)


class SimpleCUDAGraphRouter:
    """Simplified CUDA Graph router with fixed-shape operations only.

    Only captures the core routing computation (replica assignment),
    avoiding dynamic shapes from nonzero operations.
    """

    def __init__(self, device: torch.device, base_num_experts: int, replica_factor: int,
                 max_tokens: int, logical_num_experts: int):
        self.device = device
        self.base_num_experts = base_num_experts
        self.replica_factor = replica_factor
        self.max_tokens = max_tokens
        self.logical_num_experts = logical_num_experts

        # Fixed-size static buffers
        self._static_base_idx = None
        self._static_quota = None
        self._static_expert_replica_logicals = None
        self._static_replica_idx = None

        self._graph = None
        self._warmup_done = False

    def _build_graph(self):
        """Build CUDA graph for fixed-shape replica assignment."""
        # Allocate fixed-size buffers
        self._static_base_idx = torch.zeros(
            self.max_tokens, dtype=torch.long, device=self.device
        )
        self._static_quota = torch.zeros(
            (self.base_num_experts, self.replica_factor),
            dtype=torch.long, device=self.device
        )
        self._static_expert_replica_logicals = torch.zeros(
            (self.base_num_experts, self.replica_factor),
            dtype=torch.long, device=self.device
        )
        self._static_replica_idx = torch.zeros(
            self.max_tokens, dtype=torch.long, device=self.device
        )

        # Warmup on side stream
        s = torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(s):
            for _ in range(3):
                self._run_kernel(
                    self._static_base_idx,
                    self._static_quota,
                    self._static_expert_replica_logicals,
                    self._static_replica_idx
                )

        torch.cuda.current_stream().wait_stream(s)

        # Capture
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._run_kernel(
                self._static_base_idx,
                self._static_quota,
                self._static_expert_replica_logicals,
                self._static_replica_idx
            )

        self._warmup_done = True

    def _run_kernel(self, base_idx, quota, expert_replica_logicals, output_replica_idx):
        """Core kernel: compute replica assignment for fixed-size input."""
        num_tokens = base_idx.size(0)

        # Compute cumulative quota
        cumsum_quota = torch.cumsum(quota, dim=1)

        # Sort by base_idx
        sorted_order = torch.argsort(base_idx, stable=True)
        sorted_base_idx = base_idx[sorted_order]

        # Compute local positions (vectorized)
        expert_changes = torch.cat([
            torch.tensor([True], device=self.device),
            sorted_base_idx[1:] != sorted_base_idx[:-1]
        ])
        expert_starts = expert_changes.nonzero(as_tuple=False).view(-1)

        positions = torch.arange(num_tokens, device=self.device)
        offsets = torch.zeros(num_tokens, device=self.device, dtype=torch.long)
        offsets.scatter_(0, expert_starts, expert_starts)
        offsets = torch.cummax(offsets, dim=0).values
        local_pos = positions - offsets

        # Find replica assignment
        cumsum_for_tokens = cumsum_quota[sorted_base_idx]
        replica_idx_sorted = torch.searchsorted(
            cumsum_for_tokens,
            local_pos.unsqueeze(1),
            right=False
        ).squeeze(1)
        replica_idx_sorted = torch.clamp(replica_idx_sorted, 0, quota.size(1) - 1)

        # Map back to original order
        output_replica_idx[sorted_order] = replica_idx_sorted

    def replay(self, base_idx: torch.Tensor, quota: torch.Tensor,
               expert_replica_logicals: torch.Tensor) -> torch.Tensor:
        """Replay captured graph."""
        if not self._warmup_done:
            self._build_graph()

        num_tokens = base_idx.size(0)
        assert num_tokens <= self.max_tokens, f"num_tokens {num_tokens} exceeds max {self.max_tokens}"

        # Copy inputs to static buffers
        self._static_base_idx[:num_tokens].copy_(base_idx)
        self._static_quota.copy_(quota)
        self._static_expert_replica_logicals.copy_(expert_replica_logicals)

        # Replay
        self._graph.replay()

        # Return result
        return self._static_replica_idx[:num_tokens].clone()


class CUDAGraphRouter:
    """CUDA Graph captured router for minimal launch overhead."""

    def __init__(self, device: torch.device, base_num_experts: int, replica_factor: int,
                 num_tokens: int, ep_size: int, max_expert_load: int = 64):
        self.device = device
        self.base_num_experts = base_num_experts
        self.replica_factor = replica_factor
        self.num_tokens = num_tokens
        self.ep_size = ep_size
        self.max_expert_load = max_expert_load

        # Static buffers for graph capture
        self._static_routing_map = None
        self._static_probs = None
        self._static_output_map = None
        self._static_output_probs = None
        self._static_quota = None
        self._graph = None
        self._warmup_done = False

    def _build_graph(self, routing_map: torch.Tensor, probs: torch.Tensor,
                     expert_replica_logicals: torch.Tensor, quota: torch.Tensor):
        """Build CUDA graph for the routing computation."""
        # Create static buffers
        num_tokens = routing_map.size(0)
        logical_num_experts = expert_replica_logicals.size(0) * expert_replica_logicals.size(1)

        self._static_routing_map = torch.zeros_like(routing_map)
        self._static_probs = torch.zeros_like(probs)
        self._static_output_map = torch.zeros(
            (num_tokens, logical_num_experts),
            dtype=torch.bool, device=self.device
        )
        self._static_output_probs = torch.zeros(
            (num_tokens, logical_num_experts),
            dtype=probs.dtype, device=self.device
        )
        self._static_quota = torch.zeros_like(quota)

        # Warmup
        s = torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(s):
            for _ in range(3):
                self._run_kernel(
                    self._static_routing_map, self._static_probs,
                    expert_replica_logicals, self._static_quota,
                    self._static_output_map, self._static_output_probs
                )

        torch.cuda.current_stream().wait_stream(s)

        # Capture
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._run_kernel(
                self._static_routing_map, self._static_probs,
                expert_replica_logicals, self._static_quota,
                self._static_output_map, self._static_output_probs
            )

        self._warmup_done = True

    def _run_kernel(self, routing_map: torch.Tensor, probs: torch.Tensor,
                   expert_replica_logicals: torch.Tensor, quota: torch.Tensor,
                   output_map: torch.Tensor, output_probs: torch.Tensor):
        """Core routing kernel to be captured in graph."""
        base_num_experts = quota.size(0)

        # Find selected tokens
        selected = routing_map[:, :base_num_experts].nonzero(as_tuple=False)

        if selected.numel() == 0:
            return output_map, output_probs

        token_idx = selected[:, 0]
        base_idx = selected[:, 1]

        # Compute cumulative quota for routing
        cumsum_quota = torch.cumsum(quota, dim=1)

        # Vectorized routing: compute replica assignment
        # Build expert token counts
        expert_counts = torch.bincount(base_idx, minlength=base_num_experts)

        # Compute global token indices for each expert
        expert_offsets = torch.cumsum(expert_counts, dim=0) - expert_counts

        # For each token, compute its local position within its expert
        local_positions = torch.arange(base_idx.size(0), device=self.device)
        # Subtract expert offset to get local position
        local_pos = local_positions - expert_offsets[base_idx]

        # Find replica assignment using cumsum comparison
        # Expand: [num_tokens, 1] < [1, replica_factor] -> [num_tokens, replica_factor]
        expanded_pos = local_pos.unsqueeze(1)
        expanded_cumsum = cumsum_quota[base_idx]  # [num_tokens, replica_factor]

        mask = expanded_pos < expanded_cumsum
        replica_idx = mask.long().argmax(dim=1)

        # Handle overflow
        total_quota = cumsum_quota[base_idx, -1]
        overflow = local_pos >= total_quota
        replica_idx = torch.where(overflow, torch.tensor(0, device=self.device), replica_idx)

        # Map to logical experts
        logical_idx = expert_replica_logicals[base_idx, replica_idx]
        selected_probs = probs[token_idx, base_idx]

        # Scatter to output
        output_map[token_idx, logical_idx] = True
        output_probs[token_idx, logical_idx] = selected_probs

        return output_map, output_probs

    def replay(self, routing_map: torch.Tensor, probs: torch.Tensor,
              expert_replica_logicals: torch.Tensor, quota: torch.Tensor):
        """Replay captured graph with new inputs."""
        if not self._warmup_done:
            self._build_graph(routing_map, probs, expert_replica_logicals, quota)

        # Copy inputs to static buffers
        self._static_routing_map.copy_(routing_map)
        self._static_probs.copy_(probs)
        self._static_quota.copy_(quota)

        # Replay
        self._graph.replay()

        return self._static_output_map.clone(), self._static_output_probs.clone()


def _makespan_feasible_rf2_np(
    load_np, input_np, ranks_np,
    ep_size, base_num_experts,
    compute_cap, comm_cap,
):
    """Fast makespan feasibility check for replica_factor=2.

    With 2 replicas per expert (local + remote), the assignment is much simpler:
    Phase 1: Place local tokens first (no communication cost).
    Phase 2: For remaining tokens, decide how many go to each replica's rank.

    This vectorizes the expert loop and avoids the expensive per-token
    greedy inner loop of the general _makespan_feasible_np.
    """
    compute_tokens = np.zeros(ep_size, dtype=np.int64)
    send_tokens = np.zeros(ep_size, dtype=np.int64)
    recv_tokens = np.zeros(ep_size, dtype=np.int64)
    quota = np.zeros((base_num_experts, 2), dtype=np.int64)
    remaining_input = input_np.copy()

    sorted_experts = np.argsort(-load_np)

    for e in sorted_experts:
        le = int(load_np[e])
        if le == 0:
            break

        remaining = le
        g0 = int(ranks_np[e, 0])
        g1 = int(ranks_np[e, 1])

        # Phase 1: Place local tokens first (replica 0 = local)
        for r, g in ((0, g0), (1, g1)):
            if remaining <= 0:
                break
            local_avail = int(remaining_input[g, e])
            can_place = min(remaining, local_avail,
                           compute_cap - int(compute_tokens[g]))
            if can_place <= 0:
                continue
            quota[e, r] = can_place
            compute_tokens[g] += can_place
            remaining_input[g, e] -= can_place
            remaining -= can_place

        if remaining <= 0:
            continue

        # Phase 2: Place remaining tokens (remote sources)
        # With rf=2, remaining tokens must come from ranks other than g0/g1
        # and be assigned to whichever replica has capacity
        for r, g in ((0, g0), (1, g1)):
            if remaining <= 0:
                break
            ca = compute_cap - int(compute_tokens[g])
            ra = comm_cap - int(recv_tokens[g])
            if ca <= 0 or ra <= 0:
                continue

            # Find available remote sources for this expert
            for s in range(ep_size):
                if s == g:
                    continue
                sa = int(remaining_input[s, e])
                if sa <= 0:
                    continue
                se = comm_cap - int(send_tokens[s])
                if se <= 0:
                    continue

                batch = min(remaining, ca, ra, sa, se)
                if batch <= 0:
                    continue

                quota[e, r] += batch
                compute_tokens[g] += batch
                recv_tokens[g] += batch
                send_tokens[s] += batch
                remaining_input[s, e] -= batch
                remaining -= batch
                ca -= batch
                ra -= batch

                if remaining <= 0 or ca <= 0 or ra <= 0:
                    break

        if remaining > 0:
            return False, None

    return True, quota


def _makespan_feasible_np(
    load_np, input_np, ranks_np,
    ep_size, replica_factor, base_num_experts,
    compute_cap, comm_cap,
):
    """Numpy-accelerated makespan feasibility check.

    Two-phase greedy assignment:
    1. Place local tokens first (no send/recv overhead)
    2. Place remote tokens greedily using score-based selection

    Returns (feasible: bool, quota: np.ndarray[base_num_experts, replica_factor]).
    """
    compute_tokens = np.zeros(ep_size, dtype=np.int64)
    send_tokens = np.zeros(ep_size, dtype=np.int64)
    recv_tokens = np.zeros(ep_size, dtype=np.int64)
    quota = np.zeros((base_num_experts, replica_factor), dtype=np.int64)
    remaining_input = input_np.copy()

    sorted_experts = np.argsort(-load_np)
    inv_compute_cap = 1.0 / max(compute_cap, 1)
    inv_comm_cap = 1.0 / max(comm_cap, 1)

    for e in sorted_experts:
        le = int(load_np[e])
        if le == 0:
            continue

        remaining = le

        # Phase 1: Place local tokens first
        for r in range(replica_factor):
            if remaining <= 0:
                break
            g = int(ranks_np[e, r])
            local_avail = int(remaining_input[g, e])
            can_place = min(remaining, local_avail,
                           compute_cap - int(compute_tokens[g]))
            if can_place <= 0:
                continue
            quota[e, r] = can_place
            compute_tokens[g] += can_place
            remaining_input[g, e] -= can_place
            remaining -= can_place

        # Phase 2: Place remote tokens greedily (batched for speed)
        if remaining <= 0:
            continue

        expert_input = remaining_input[:, e]  # view, not copy

        # Pre-compute rank and source indices that are valid
        valid_pairs = []
        for r in range(replica_factor):
            g = int(ranks_np[e, r])
            ct_g = int(compute_tokens[g])
            ca = compute_cap - ct_g
            if ca <= 0:
                continue
            rt_g = int(recv_tokens[g])
            ra = comm_cap - rt_g
            if ra <= 0:
                continue

            for s in range(ep_size):
                if s == g:
                    continue
                sa = int(expert_input[s])
                if sa <= 0:
                    continue
                se = comm_cap - int(send_tokens[s])
                if se <= 0:
                    continue

                valid_pairs.append((r, g, s, ca, ra, sa, se, ct_g, rt_g))

        # Batch assign tokens using vectorized operations
        while remaining > 0 and valid_pairs:
            # Compute batch sizes for all valid pairs at once
            batch_sizes = np.array([min(ca, ra, sa, se) for (_, _, _, ca, ra, sa, se, _, _) in valid_pairs], dtype=np.int64)

            # Filter out zero-capacity pairs
            valid_mask = batch_sizes > 0
            if not np.any(valid_mask):
                break

            valid_pairs = [vp for vp, vm in zip(valid_pairs, valid_mask) if vm]
            batch_sizes = batch_sizes[valid_mask]

            # Find the pair with minimum score (bottleneck-aware)
            scores = np.full(len(valid_pairs), np.inf, dtype=np.float64)
            for i, (r, g, s, ca, ra, sa, se, ct_g, rt_g) in enumerate(valid_pairs):
                batch = batch_sizes[i]
                score_g = (ct_g + batch) * inv_compute_cap
                r_score = (rt_g + batch) * inv_comm_cap
                s_score = (int(send_tokens[s]) + batch) * inv_comm_cap
                scores[i] = max(score_g, r_score, s_score)

            # Assign to the best pair
            best_idx = np.argmin(scores)
            best_r, best_g, best_s, ca, ra, sa, se, ct_g, rt_g = valid_pairs[best_idx]
            best_batch = batch_sizes[best_idx]

            if best_batch <= 0:
                return False, None

            quota[e, best_r] += best_batch
            compute_tokens[best_g] += best_batch
            recv_tokens[best_g] += best_batch
            send_tokens[best_s] += best_batch
            remaining_input[best_s, e] -= best_batch
            remaining -= best_batch

            # Update capacities for next iteration
            new_ct = ct_g + best_batch
            new_rt = rt_g + best_batch
            new_se = se - best_batch
            valid_pairs[best_idx] = (best_r, best_g, best_s, compute_cap - new_ct, comm_cap - new_rt, sa, new_se, new_ct, new_rt)

            # Remove pairs that are now invalid
            valid_pairs = [(r, g, s, ca, ra, sa, se, ct, rt) for r, g, s, ca, ra, sa, se, ct, rt in valid_pairs
                          if ca > 0 and ra > 0 and sa > 0 and se > 0]

        if remaining > 0:
            return False, None

    return True, quota


class ExpertGPUPlanner:
    def __init__(
        self,
        layout: ExpertReplicaLayout,
        mode: str,
        dispatch_alpha: float,
        dispatch_beta: float,
        comp_coeff: float,
        enable_cuda_graph: bool = False,
        local_preference: float = 0.5,
        lpp_solver: str = "auto",
    ):
        self.layout = layout
        self.mode = mode
        self.dispatch_alpha = dispatch_alpha
        self.dispatch_beta = dispatch_beta
        self.comp_coeff = comp_coeff
        self.local_preference = local_preference
        self._enable_cuda_graph = enable_cuda_graph

        # Determine LPP solver to use (MicroMoE §5.1)
        if lpp_solver == "highs":
            if not _HIGHS_AVAILABLE:
                raise ImportError(
                    "lpp_solver='highs' requires the 'highspy' package. "
                    "Install it with: pip install highspy"
                )
            self._use_highs_solver = True
        elif lpp_solver == "greedy":
            self._use_highs_solver = False
        else:  # "auto"
            self._use_highs_solver = _HIGHS_AVAILABLE

        # HiGHS LP solver state (persistent per MoE layer for warm-start)
        self._highs = None              # HiGHS solver instance
        self._highs_built = False       # Whether constraint matrix has been built
        self._highs_num_experts = 0
        self._highs_ep_size = 0
        self._highs_rf = 0

        # Pre-compute replica info
        replica_factor = len(layout.base_to_logical[0])
        self._rep_ranks_flat = [0] * (layout.base_num_experts * replica_factor)
        self._rep_logicals_flat = [0] * (layout.base_num_experts * replica_factor)
        self._replica_factor = replica_factor
        self._base_to_natural_logical = []
        self._precompute_replica_info()

        # Cache tensors
        self._base_idx_tensor = None
        self._expert_replica_ranks_cache = None
        self._expert_replica_logicals_cache = None
        self._comm_costs_cache = None

        # Local-first routing caches (comm_load_local_first mode)
        self._local_first_logicals_cache = None
        self._local_first_ranks_cache = None

        # Numpy caches for makespan solver
        self._ranks_np_cache = None
        self._natural_to_local_first_cache = None

        # CUDA Graph cache
        self._cuda_graph_router = None

        # Async all-gather
        self._async_allgather = None

        # Pre-allocated buffers for sorting (avoid repeated allocations)
        self._sorted_order_buffer = None
        self._local_pos_buffer = None
        self._max_tokens_for_buffers = 0

        # Pre-allocated output buffers (avoid repeated allocation)
        self._routing_map_buffer = None
        self._probs_buffer = None
        self._output_buffer_shape = None

        # Stats deferral: avoid CPU-GPU sync on every call
        self._deferred_stats_tensors = None  # stored GPU tensors for lazy stats

        
    def _precompute_replica_info(self):
        layout = self.layout
        ep_size = len(layout.rank_to_logical)

        for base_idx in range(layout.base_num_experts):
            replicas = layout.base_to_logical[base_idx]
            natural_rank = base_idx % ep_size
            natural_logical = None
            for le in replicas:
                if le // layout.num_local_experts == natural_rank:
                    natural_logical = le
                    break
            if natural_logical is None:
                natural_logical = replicas[0]
            self._base_to_natural_logical.append(natural_logical)

            for ri, le in enumerate(replicas):
                self._rep_ranks_flat[base_idx * self._replica_factor + ri] = le // layout.num_local_experts
                self._rep_logicals_flat[base_idx * self._replica_factor + ri] = le

    def _get_cached_replica_tensors(self, device: torch.device):
        """Get cached replica tensors on the specified device."""
        if self._expert_replica_ranks_cache is None or self._expert_replica_ranks_cache.device != device:
            base_num_experts = self.layout.base_num_experts
            replica_factor = self._replica_factor

            rep_ranks_flat = torch.tensor(self._rep_ranks_flat, device=device, dtype=torch.long)
            rep_logicals_flat = torch.tensor(self._rep_logicals_flat, device=device, dtype=torch.long)

            self._expert_replica_ranks_cache = torch.zeros(
                (base_num_experts, replica_factor), device=device, dtype=torch.long
            )
            self._expert_replica_logicals_cache = torch.zeros(
                (base_num_experts, replica_factor), device=device, dtype=torch.long
            )

            for e in range(base_num_experts):
                base_off = e * replica_factor
                for ri in range(replica_factor):
                    self._expert_replica_ranks_cache[e, ri] = rep_ranks_flat[base_off + ri]
                    self._expert_replica_logicals_cache[e, ri] = rep_logicals_flat[base_off + ri]

        return self._expert_replica_ranks_cache, self._expert_replica_logicals_cache

    def _get_or_resize_sort_buffers(self, num_tokens: int, device: torch.device):
        """Get or resize pre-allocated sort buffers."""
        if self._sorted_order_buffer is None or self._sorted_order_buffer.device != device:
            # Initial allocation with some headroom
            self._max_tokens_for_buffers = max(int(num_tokens * 1.5), 1024)
            self._sorted_order_buffer = torch.empty(
                self._max_tokens_for_buffers, dtype=torch.long, device=device
            )
            self._local_pos_buffer = torch.empty(
                self._max_tokens_for_buffers, dtype=torch.long, device=device
            )
        elif self._max_tokens_for_buffers < num_tokens:
            # Resize if needed
            self._max_tokens_for_buffers = int(num_tokens * 1.5)
            self._sorted_order_buffer = torch.empty(
                self._max_tokens_for_buffers, dtype=torch.long, device=device
            )
            self._local_pos_buffer = torch.empty(
                self._max_tokens_for_buffers, dtype=torch.long, device=device
            )
        return self._sorted_order_buffer, self._local_pos_buffer

    def _solve_lpp_quota_np(
        self, load_np, ranks_np, ep_size, replica_factor,
        local_preference=0.5, owner_rank=None,
    ):
        """Solve LPP quota on CPU (numpy): assign tokens to replicas to minimize max GPU load.

        Greedy algorithm (LPT-style): process experts by load descending,
        for each expert assign tokens to the least-loaded replica GPU.

        Args:
            load_np: [base_num_experts] numpy array of global token count per expert
            ranks_np: [base_num_experts, replica_factor] numpy array of GPU ranks
            ep_size: number of GPU ranks
            replica_factor: number of replicas per expert
            local_preference: 0.5 = pure load balance, >0.5 = prefer local replica
            owner_rank: current GPU rank (needed for local_preference != 0.5)

        Returns:
            quota_np: [base_num_experts, replica_factor] numpy int64 array
        """
        base_num_experts = load_np.shape[0]

        quota_np = np.zeros((base_num_experts, replica_factor), dtype=np.int64)
        gpu_loads = np.zeros(ep_size, dtype=np.float64)
        sorted_experts = np.argsort(-load_np)

        comm_penalty = (local_preference - 0.5) * 2.0

        if comm_penalty > 0 and owner_rank is not None:
            gpu_remote = np.zeros(ep_size, dtype=np.float64)
            for e in sorted_experts:
                le = int(load_np[e])
                if le == 0:
                    continue

                # Pre-compute replica ranks and remote mask
                replica_ranks = ranks_np[e].astype(np.int64)
                is_remote = (replica_ranks != owner_rank).astype(np.float64)

                per_replica = np.zeros(replica_factor, dtype=np.int64)
                remaining = le

                # Batch assignment: compute all costs at once
                while remaining > 0:
                    # Vectorized cost computation
                    compute_costs = gpu_loads[replica_ranks] + per_replica
                    remote_costs = (gpu_remote[replica_ranks] + per_replica * is_remote) * comm_penalty
                    total_costs = compute_costs + remote_costs

                    # Find best replica
                    best_r = int(np.argmin(total_costs))
                    per_replica[best_r] += 1
                    remaining -= 1

                # Update loads in batch
                for r in range(replica_factor):
                    g = replica_ranks[r]
                    quota_np[e, r] = per_replica[r]
                    gpu_loads[g] += per_replica[r]
                    gpu_remote[g] += per_replica[r] * is_remote[r]
        elif replica_factor == 2:
            # Fast path for replica_factor=2: analytical split
            for e in sorted_experts:
                le = int(load_np[e])
                if le == 0:
                    break
                g0 = int(ranks_np[e, 0])
                g1 = int(ranks_np[e, 1])
                total = gpu_loads[g0] + gpu_loads[g1] + le
                target = total / 2.0
                to_g0 = max(0, min(le, int(round(target - gpu_loads[g0]))))
                quota_np[e, 0] = to_g0
                quota_np[e, 1] = le - to_g0
                gpu_loads[g0] += to_g0
                gpu_loads[g1] += le - to_g0
        else:
            # General case: batch greedy assignment (optimized)
            for e in sorted_experts:
                le = int(load_np[e])
                if le == 0:
                    break

                # Pre-compute replica ranks once
                replica_ranks = ranks_np[e].astype(np.int64)

                # Fast batch assignment: compute optimal split in one step
                # For each replica, compute the load after assignment
                # Use vectorized operations where possible
                per_replica = np.zeros(replica_factor, dtype=np.int64)

                # Batch greedy: assign half to min load, half to second min
                # This is much faster than per-token assignment
                remaining = le
                while remaining > 0:
                    # Compute current loads for all replicas at once
                    current_loads = gpu_loads[replica_ranks] + per_replica

                    # Find the two least-loaded replicas
                    sorted_indices = np.argsort(current_loads)
                    min_r = sorted_indices[0]

                    if len(sorted_indices) > 1:
                        second_min_load = current_loads[sorted_indices[1]]
                        current_load = current_loads[min_r]
                        # Assign enough tokens to bring min up to second min
                        batch = min(remaining, max(1, int(second_min_load - current_load)))
                    else:
                        batch = remaining

                    per_replica[min_r] += batch
                    remaining -= batch

                # Update gpu_loads in one vectorized operation
                for r in range(replica_factor):
                    gpu_loads[replica_ranks[r]] += per_replica[r]
                    quota_np[e, r] = per_replica[r]

        return quota_np

    def _build_highs_model(self, ranks_np, ep_size, replica_factor):
        """Build the HiGHS LP model for the MicroMoE LPP (§5.1).

        Constructs the constraint matrix (expert placement) which is fixed across
        micro-batches. Only the RHS (load_e) changes per micro-batch.

        Variables: x[e,r] for e in [0, E), r in [0, R)  +  m (max GPU load)
        Objective: minimize m
        Constraints:
          (E equalities)  sum_r x[e,r] = load[e]   for each expert e
          (G inequalities) sum_{(e,r): ranks[e,r]=g} x[e,r] - m <= 0  for each GPU g
          x[e,r] >= 0, m >= 0

        Args:
            ranks_np: [E, R] numpy array of GPU ranks for each expert's replicas
            ep_size: number of GPU ranks
            replica_factor: number of replicas per expert (R)
        """
        import highspy as _highspy

        num_experts = ranks_np.shape[0]
        num_x = num_experts * replica_factor  # x[e,r] variables
        m_idx = num_x  # index of the m variable
        num_vars = num_x + 1

        h = _highspy.Highs()
        h.setOptionValue('solver', 'simplex')
        h.setOptionValue('output_flag', False)

        # Add variables: x[e,r] >= 0 (cost 0), m >= 0 (cost 1)
        lower = np.zeros(num_vars, dtype=np.float64)
        upper = np.full(num_vars, 1e20, dtype=np.float64)
        h.addVars(num_vars, lower, upper)
        cost = np.zeros(num_vars, dtype=np.float64)
        cost[m_idx] = 1.0  # minimize m
        h.changeColsCost(num_vars, np.arange(num_vars, dtype=np.int32), cost)

        # Equality constraints: sum_r x[e,r] = load[e]
        # RHS will be updated per micro-batch via changeRowBounds.
        # Initialize with dummy RHS = 0 (will be overwritten on first solve).
        for e in range(num_experts):
            indices = np.array(
                [e * replica_factor + r for r in range(replica_factor)],
                dtype=np.int32,
            )
            values = np.ones(replica_factor, dtype=np.float64)
            h.addRow(0.0, 0.0, replica_factor, indices, values)

        # Inequality constraints: sum_{(e,r): ranks[e,r]=g} x[e,r] - m <= 0
        for g in range(ep_size):
            indices_list = []
            for e in range(num_experts):
                for r in range(replica_factor):
                    if int(ranks_np[e, r]) == g:
                        indices_list.append(e * replica_factor + r)
            indices_list.append(m_idx)  # coefficient -1 for m
            n_entries = len(indices_list)
            indices = np.array(indices_list, dtype=np.int32)
            values = np.ones(n_entries, dtype=np.float64)
            values[-1] = -1.0  # ... - m <= 0
            h.addRow(-1e20, 0.0, n_entries, indices, values)

        self._highs = h
        self._highs_built = True
        self._highs_num_experts = num_experts
        self._highs_ep_size = ep_size
        self._highs_rf = replica_factor

    @staticmethod
    def _round_quota(x_float, load_np, num_experts, replica_factor):
        """Round LP solution from floats to integer token counts.

        For each expert e:
        1. floor all x[e,r] to get base integer allocation
        2. Distribute remainder tokens to replicas with largest fractional parts

        Guarantees: sum_r quota[e,r] == load[e] for all e.
        """
        quota = np.floor(x_float[:num_experts * replica_factor]).astype(np.int64)
        quota = quota.reshape(num_experts, replica_factor)

        for e in range(num_experts):
            remainder = int(load_np[e]) - int(quota[e].sum())
            if remainder <= 0:
                continue
            # Fractional parts determine priority for remainder allocation
            fractions = x_float[e * replica_factor: (e + 1) * replica_factor] - np.floor(
                x_float[e * replica_factor: (e + 1) * replica_factor]
            )
            # Assign remainder to replicas with largest fractional parts
            top_indices = np.argsort(-fractions)[:remainder]
            for idx in top_indices:
                quota[e, idx] += 1

        return quota

    def _solve_lpp_highs(self, load_np, ranks_np, ep_size, replica_factor):
        """Solve LPP using HiGHS LP solver (MicroMoE §5.1).

        Minimizes max GPU load via linear programming with warm-start.
        The constraint matrix (expert placement) is fixed across micro-batches;
        only the RHS (load_e) changes, enabling efficient warm-start.

        Returns:
            quota_np: [E, R] numpy int64 array of token allocations per replica
        """
        num_experts = load_np.shape[0]

        # Build model if not yet built or if dimensions changed
        needs_rebuild = (
            not self._highs_built
            or self._highs_num_experts != num_experts
            or self._highs_ep_size != ep_size
            or self._highs_rf != replica_factor
        )
        if needs_rebuild:
            self._build_highs_model(ranks_np, ep_size, replica_factor)

        h = self._highs

        # Update RHS of equality constraints with current load_e (warm-start)
        for e in range(num_experts):
            h.changeRowBounds(e, float(load_np[e]), float(load_np[e]))

        # Solve (simplex will warm-start from previous basis)
        status = h.run()
        if status != highspy.HighsStatus.kOk:
            # Fallback to greedy if LP fails
            return self._solve_lpp_quota_np(
                load_np, ranks_np, ep_size, replica_factor,
            )

        # Extract solution
        sol = h.getSolution()
        x_float = np.array(sol.col_value, dtype=np.float64)

        # Round to integers
        quota_np = self._round_quota(x_float, load_np, num_experts, replica_factor)

        return quota_np

    def _solve_lpp_quota(
        self, load_e, expert_replica_ranks, ep_size, replica_factor, device,
        local_preference=0.5, owner_rank=None,
    ):
        """Solve LPP quota: GPU wrapper that returns torch tensor.

        Calls _solve_lpp_quota_np on CPU and transfers result to GPU.
        """
        load_np = load_e.cpu().numpy()
        if self._ranks_np_cache is None or self._ranks_np_cache.shape != (load_np.shape[0], replica_factor):
            self._ranks_np_cache = expert_replica_ranks.cpu().numpy()
        ranks_np = self._ranks_np_cache
        quota_np = self._solve_lpp_quota_np(
            load_np, ranks_np, ep_size, replica_factor,
            local_preference=local_preference, owner_rank=owner_rank,
        )
        return torch.from_numpy(quota_np).to(device=device, dtype=torch.long)

    def _solve_makespan_quota(
        self, load_e, input_by_rank_expert, expert_replica_ranks,
        ep_size, replica_factor, device, hidden_shape, hidden_dtype_size,
        comp_coeff=1.0, dispatch_alpha=0.0, dispatch_beta=1.0,
        num_binary_steps=3,
    ):
        """Solve makespan-minimizing quota via binary search on T.

        Minimizes T_step = max_r max(T_compute_r, T_comm_r) where:
          T_compute_r = comp_coeff * compute_tokens_r
          T_comm_r    = dispatch_alpha + dispatch_beta * max(send_bytes_r, recv_bytes_r)

        Uses LPP solution as warm start to narrow binary search range.
        For replica_factor=2, uses optimized fast-path feasibility check.
        """
        base_num_experts = load_e.size(0)
        token_bytes = hidden_shape[-1] * hidden_dtype_size
        total_tokens = load_e.sum().item()

        if total_tokens == 0:
            return torch.zeros(base_num_experts, replica_factor, dtype=torch.long, device=device)

        input_np = input_by_rank_expert.cpu().numpy()
        load_np = load_e.cpu().numpy()

        # Cache ranks_np since expert_replica_ranks doesn't change
        if self._ranks_np_cache is None or self._ranks_np_cache.shape != (base_num_experts, replica_factor):
            self._ranks_np_cache = expert_replica_ranks.cpu().numpy()
        ranks_np = self._ranks_np_cache

        # Step 1: Compute LPP quota as warm start (pure numpy, no GPU transfer)
        if self._use_highs_solver:
            lpp_quota_np = self._solve_lpp_highs(
                load_np, ranks_np, ep_size, replica_factor,
            )
        else:
            lpp_quota_np = self._solve_lpp_quota_np(
                load_np, ranks_np, ep_size, replica_factor,
            )

        # Step 2: Compute T_lpp from LPP quota (upper bound on optimal makespan)
        # Vectorized compute_per_gpu
        compute_per_gpu = np.zeros(ep_size, dtype=np.int64)
        np.add.at(compute_per_gpu, ranks_np.ravel(), lpp_quota_np.ravel())

        T_lpp = float(np.max(compute_per_gpu)) * comp_coeff

        # Vectorized communication cost
        remote_tokens = np.maximum(
            lpp_quota_np - input_np[ranks_np.astype(np.intp), np.arange(base_num_experts)[:, None]], 0)
        recv_per_gpu = np.zeros(ep_size, dtype=np.int64)
        np.add.at(recv_per_gpu, ranks_np.ravel(), remote_tokens.ravel())
        if np.any(recv_per_gpu > 0):
            T_lpp = max(T_lpp, dispatch_alpha + dispatch_beta * float(np.max(recv_per_gpu)) * token_bytes)

        # Step 3: Binary search with narrow range
        compute_lower = total_tokens / ep_size
        T_low = max(compute_lower * comp_coeff, dispatch_alpha)
        T_high = T_lpp  # Use LPP makespan as tight upper bound

        # If T_low >= T_high, LPP solution is already optimal
        if T_low >= T_high * 0.99:
            return torch.from_numpy(lpp_quota_np).to(device=device, dtype=torch.long)

        # If communication cost is negligible compared to compute (T_lpp dominated by compute),
        # the LPP solution is already near-optimal for makespan — skip binary search.
        T_compute_lpp = float(np.max(compute_per_gpu)) * comp_coeff
        if T_compute_lpp > 0 and T_lpp / T_compute_lpp < 1.05:
            return torch.from_numpy(lpp_quota_np).to(device=device, dtype=torch.long)

        best_quota = lpp_quota_np  # LPP quota is always feasible

        # Select feasibility checker based on replica_factor
        feasible_fn = _makespan_feasible_rf2_np if replica_factor == 2 else _makespan_feasible_np

        for _ in range(num_binary_steps):
            T = (T_low + T_high) / 2.0
            compute_cap = int(T / comp_coeff) if comp_coeff > 0 else total_tokens
            comm_cap = int((T - dispatch_alpha) / (dispatch_beta * token_bytes)) if dispatch_beta > 0 and token_bytes > 0 else total_tokens
            if comm_cap < 0:
                comm_cap = 0

            if replica_factor == 2:
                feasible, quota_np = _makespan_feasible_rf2_np(
                    load_np, input_np, ranks_np,
                    ep_size, base_num_experts,
                    compute_cap, comm_cap,
                )
            else:
                feasible, quota_np = _makespan_feasible_np(
                    load_np, input_np, ranks_np,
                    ep_size, replica_factor, base_num_experts,
                    compute_cap, comm_cap,
                )

            if feasible:
                best_quota = quota_np
                T_high = T
            else:
                T_low = T

        return torch.from_numpy(best_quota).to(device=device, dtype=torch.long)


    def _load_only_gpu_optimized(
        self, probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
        hidden_shape, hidden_dtype_size, num_tokens, device,
    ):
        """Two-phase token scheduling:
        Phase 1: Solve LPP for quota (minimize max GPU compute load)
        Phase 2: Route tokens to replicas based on quota (round-robin within each expert)
        """
        logical_num_experts = self.layout.logical_num_experts
        base_num_experts = self.layout.base_num_experts
        replica_factor = self._replica_factor

        # Get cached replica tensors
        expert_replica_ranks, expert_replica_logicals = self._get_cached_replica_tensors(device)

        # Step 1: Fast local load computation
        local_expert_loads = routing_map[:, :base_num_experts].sum(dim=0).long()

        # Step 2: Async all-gather
        if self._async_allgather is None or self._async_allgather.ep_size != ep_size:
            self._async_allgather = AsyncAllGather(ep_size, device)

        async_gather = self._async_allgather.start(local_expert_loads)

        # Step 3: Prepare token selection (overlap with all-gather)
        selected = routing_map[:, :base_num_experts].nonzero(as_tuple=False)

        if selected.numel() == 0:
            input_by_rank_expert = async_gather.wait()

            logical_routing_map_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
            logical_probs_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=probs.dtype, device=device)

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

        token_idx = selected[:, 0]
        base_idx = selected[:, 1]

        # Wait for all-gather
        input_by_rank_expert = async_gather.wait()
        load_e = input_by_rank_expert.sum(dim=0)

        # Phase 1: Solve LPP for quota (minimize max GPU compute load)
        if self._use_highs_solver:
            load_np = load_e.cpu().numpy()
            if self._ranks_np_cache is None or self._ranks_np_cache.shape != (load_np.shape[0], replica_factor):
                self._ranks_np_cache = expert_replica_ranks.cpu().numpy()
            ranks_np = self._ranks_np_cache
            quota_np = self._solve_lpp_highs(load_np, ranks_np, ep_size, replica_factor)
            quota = torch.from_numpy(quota_np).to(device=device, dtype=torch.long)
        else:
            quota = self._solve_lpp_quota(load_e, expert_replica_ranks, ep_size, replica_factor, device)

        # Phase 2: Route tokens to replicas based on quota (MicroMoE Algorithm 1)
        sorted_order_buffer, _ = self._get_or_resize_sort_buffers(base_idx.size(0), device)
        replica_idx = vectorized_lpp_route_kernel_with_buffers(
            base_idx, quota, expert_replica_logicals, device,
            sorted_order_buffer=sorted_order_buffer,
            local_expert_loads=local_expert_loads,
            input_by_rank_expert=input_by_rank_expert,
            owner_rank=owner_rank,
            expert_replica_ranks=expert_replica_ranks,
        )

        # Generate output
        logical_idx = expert_replica_logicals[base_idx, replica_idx]
        selected_probs = probs[token_idx, base_idx]

        logical_routing_map_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
        logical_probs_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=probs.dtype, device=device)

        logical_routing_map_out[token_idx, logical_idx] = True
        logical_probs_out[token_idx, logical_idx] = selected_probs

        # [PERF] Stats and timing disabled for clean benchmarking.
        stats = PlannerStats(
            owner_rank=owner_rank,
            num_tokens=num_tokens,
            num_assignments=selected.size(0),
            baseline_rank_loads=[0]*ep_size,
            planned_rank_loads=[0]*ep_size,
            baseline_distinct_ranks_per_token=0.0,
            planned_distinct_ranks_per_token=0.0,
            baseline_comm_proxy=0.0,
            planned_comm_proxy=0.0,
            baseline_message_proxy=0.0,
            planned_message_proxy=0.0,
            baseline_volume_proxy=0.0,
            planned_volume_proxy=0.0,
            baseline_load_proxy=0.0,
            planned_load_proxy=0.0,
            planned_logical_expert_loads=[],
            t_allgather=0.0,
            t_solver=0.0,
            t_route_kernel=0.0,
            t_output=0.0,
        )
        self._deferred_stats_tensors = None
        return logical_probs_out, logical_routing_map_out, stats

    def _replica_only_optimized(
        self, probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
        hidden_shape, hidden_dtype_size, num_tokens, device,
    ):
        """Replication-only baseline: assign all tokens to the first replica.

        No load balancing or communication optimization. Tokens for expert e
        go to replica 0 (the natural GPU rank). This measures the pure overhead
        of the ExpertGPUPlanner + replicated expert table.
        """
        logical_num_experts = self.layout.logical_num_experts
        base_num_experts = self.layout.base_num_experts
        replica_factor = self._replica_factor
        token_bytes = hidden_shape[-1] * hidden_dtype_size

        expert_replica_ranks, expert_replica_logicals = self._get_cached_replica_tensors(device)

        # Step 1: Local load + async all-gather
        local_expert_loads = routing_map[:, :base_num_experts].sum(dim=0).long()

        if self._async_allgather is None or self._async_allgather.ep_size != ep_size:
            self._async_allgather = AsyncAllGather(ep_size, device)

        async_gather = self._async_allgather.start(local_expert_loads)

        # Step 2: Prepare token selection (overlap with all-gather)
        selected = routing_map[:, :base_num_experts].nonzero(as_tuple=False)

        if selected.numel() == 0:
            input_by_rank_expert = async_gather.wait()

            logical_routing_map_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
            logical_probs_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=probs.dtype, device=device)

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

        token_idx = selected[:, 0]
        base_idx = selected[:, 1]

        # Wait for all-gather
        input_by_rank_expert = async_gather.wait()
        load_e = input_by_rank_expert.sum(dim=0)

        # Step 3: All tokens go to replica 0 (no load balancing)
        quota = torch.zeros(base_num_experts, replica_factor, dtype=torch.long, device=device)
        quota[:, 0] = load_e

        # Step 4: Route tokens - all go to replica 0
        replica_idx = torch.zeros(base_idx.size(0), dtype=torch.long, device=device)

        # Step 5: Generate output - reuse pre-allocated buffers
        logical_idx = expert_replica_logicals[base_idx, replica_idx]
        selected_probs = probs[token_idx, base_idx]

        logical_routing_map_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
        logical_probs_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=probs.dtype, device=device)

        logical_routing_map_out[token_idx, logical_idx] = True
        logical_probs_out[token_idx, logical_idx] = selected_probs

        # [PERF] Stats and timing disabled for clean benchmarking.
        stats = PlannerStats(
            owner_rank=owner_rank,
            num_tokens=num_tokens,
            num_assignments=selected.size(0),
            baseline_rank_loads=[0]*ep_size,
            planned_rank_loads=[0]*ep_size,
            baseline_distinct_ranks_per_token=0.0,
            planned_distinct_ranks_per_token=0.0,
            baseline_comm_proxy=0.0,
            planned_comm_proxy=0.0,
            baseline_message_proxy=0.0,
            planned_message_proxy=0.0,
            baseline_volume_proxy=0.0,
            planned_volume_proxy=0.0,
            baseline_load_proxy=0.0,
            planned_load_proxy=0.0,
            planned_logical_expert_loads=[],
            t_allgather=0.0,
            t_solver=0.0,
            t_route_kernel=0.0,
            t_output=0.0,
        )
        self._deferred_stats_tensors = None
        return logical_probs_out, logical_routing_map_out, stats

    def _comm_load_local_first_optimized(
        self, probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
        hidden_shape, hidden_dtype_size, num_tokens, device,
    ):
        """Makespan-minimizing routing: minimize max(T_compute, T_comm).

        Uses binary search on T with greedy feasibility check to find the quota
        allocation that minimizes the step bottleneck. Phase 1 of feasibility
        places local tokens first (reducing communication), Phase 2 places
        remote tokens greedily using score-based selection.
        """
        logical_num_experts = self.layout.logical_num_experts
        base_num_experts = self.layout.base_num_experts
        replica_factor = self._replica_factor
        token_bytes = hidden_shape[-1] * hidden_dtype_size

        expert_replica_ranks, expert_replica_logicals = self._get_cached_replica_tensors(device)

        # Build local-first mapping: for each expert, put the local replica at index 0
        if self._local_first_logicals_cache is None or self._local_first_logicals_cache.device != device:
            local_first_logicals = expert_replica_logicals.clone()
            local_first_ranks = expert_replica_ranks.clone()
            for e in range(base_num_experts):
                local_mask = expert_replica_ranks[e] == owner_rank
                if local_mask.any():
                    local_idx = local_mask.nonzero(as_tuple=False)[0, 0].item()
                    if local_idx != 0:
                        local_first_logicals[e, 0] = expert_replica_logicals[e, local_idx]
                        local_first_ranks[e, 0] = expert_replica_ranks[e, local_idx]
                        pos = 1
                        for r in range(replica_factor):
                            if r != local_idx:
                                local_first_logicals[e, pos] = expert_replica_logicals[e, r]
                                local_first_ranks[e, pos] = expert_replica_ranks[e, r]
                                pos += 1
            self._local_first_logicals_cache = local_first_logicals
            self._local_first_ranks_cache = local_first_ranks

        # Step 1: Local load + async all-gather
        local_expert_loads = routing_map[:, :base_num_experts].sum(dim=0).long()

        if self._async_allgather is None or self._async_allgather.ep_size != ep_size:
            self._async_allgather = AsyncAllGather(ep_size, device)
        async_gather = self._async_allgather.start(local_expert_loads)

        # Step 2: Prepare token selection (overlap with all-gather)
        selected = routing_map[:, :base_num_experts].nonzero(as_tuple=False)

        if selected.numel() == 0:
            input_by_rank_expert = async_gather.wait()
            logical_routing_map_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
            logical_probs_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=probs.dtype, device=device)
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

        token_idx = selected[:, 0]
        base_idx = selected[:, 1]

        # Wait for all-gather
        input_by_rank_expert = async_gather.wait()
        load_e = input_by_rank_expert.sum(dim=0)

        # Step 3: Makespan-minimizing quota via binary search
        quota_natural = self._solve_makespan_quota(
            load_e, input_by_rank_expert, expert_replica_ranks,
            ep_size, replica_factor, device,
            hidden_shape=hidden_shape, hidden_dtype_size=hidden_dtype_size,
            comp_coeff=self.comp_coeff, dispatch_alpha=self.dispatch_alpha,
            dispatch_beta=self.dispatch_beta,
        )

        # Reorder quota from natural order to local-first order using cached mapping
        if self._natural_to_local_first_cache is None or self._natural_to_local_first_cache.shape[0] != base_num_experts:
            # Build permutation: natural_to_local_first[e, r_natural] = r_local
            perm = torch.zeros(base_num_experts, replica_factor, dtype=torch.long, device=device)
            for e in range(base_num_experts):
                for r_natural in range(replica_factor):
                    g = expert_replica_ranks[e, r_natural]
                    for r_local in range(replica_factor):
                        if self._local_first_ranks_cache[e, r_local] == g:
                            perm[e, r_natural] = r_local
                            break
            self._natural_to_local_first_cache = perm

        perm = self._natural_to_local_first_cache
        # quota[e, perm[e, r]] = quota_natural[e, r]
        quota = torch.zeros_like(quota_natural).scatter_(
            1, perm, quota_natural
        )

        # Step 4: Route using LOCAL-FIRST logical mapping
        # The LPP kernel fills replicas in order 0, 1, ... so with local replica
        # at index 0, local tokens are assigned first, only overflowing to remote.
        sorted_order_buffer, _ = self._get_or_resize_sort_buffers(base_idx.size(0), device)
        replica_idx = vectorized_lpp_route_kernel_with_buffers(
            base_idx, quota, self._local_first_logicals_cache, device,
            sorted_order_buffer=sorted_order_buffer,
            local_expert_loads=local_expert_loads,
            input_by_rank_expert=input_by_rank_expert,
            owner_rank=owner_rank,
            expert_replica_ranks=self._local_first_ranks_cache,
        )

        # Step 5: Generate output using local-first logical mapping - reuse buffers
        logical_idx = self._local_first_logicals_cache[base_idx, replica_idx]
        selected_probs = probs[token_idx, base_idx]

        logical_routing_map_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
        logical_probs_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=probs.dtype, device=device)

        logical_routing_map_out[token_idx, logical_idx] = True
        logical_probs_out[token_idx, logical_idx] = selected_probs

        # [PERF] Stats and timing disabled for clean benchmarking.
        stats = PlannerStats(
            owner_rank=owner_rank,
            num_tokens=num_tokens,
            num_assignments=selected.size(0),
            baseline_rank_loads=[0]*ep_size,
            planned_rank_loads=[0]*ep_size,
            baseline_distinct_ranks_per_token=0.0,
            planned_distinct_ranks_per_token=0.0,
            baseline_comm_proxy=0.0,
            planned_comm_proxy=0.0,
            baseline_message_proxy=0.0,
            planned_message_proxy=0.0,
            baseline_volume_proxy=0.0,
            planned_volume_proxy=0.0,
            baseline_load_proxy=0.0,
            planned_load_proxy=0.0,
            planned_logical_expert_loads=[],
            t_allgather=0.0,
            t_solver=0.0,
            t_route_kernel=0.0,
            t_output=0.0,
        )
        self._deferred_stats_tensors = None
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
    ) -> tuple[torch.Tensor, torch.Tensor, PlannerStats]:
        device = routing_map.device
        num_tokens = routing_map.size(0)
        logical_num_experts = self.layout.logical_num_experts
        token_bytes = hidden_shape[-1] * hidden_dtype_size

        # Baseline mode - fast path
        if self.mode == "none":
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
                baseline_load_proxy=0.0,
                planned_load_proxy=0.0,
                planned_logical_expert_loads=[],
            )
            return logical_probs, logical_routing_map, stats

        # Replica-only: no load balancing, all tokens to first replica
        if self.mode == "replica_only":
            return self._replica_only_optimized(
                probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
                hidden_shape, hidden_dtype_size, num_tokens, device,
            )

        # Load-only: LPP greedy load balancing (compute only)
        if self.mode == "load_only":
            return self._load_only_gpu_optimized(
                probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
                hidden_shape, hidden_dtype_size, num_tokens, device,
            )

        # comm_load: makespan minimization (min max(T_compute, T_comm))
        if self.mode == "comm_load":
            return self._comm_load_local_first_optimized(
                probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
                hidden_shape, hidden_dtype_size, num_tokens, device,
            )

        # comm_load_local_first: same as comm_load (makespan with local-first)
        if self.mode == "comm_load_local_first":
            return self._comm_load_local_first_optimized(
                probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
                hidden_shape, hidden_dtype_size, num_tokens, device,
            )

        # Default: replica_only
        return self._replica_only_optimized(
            probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
            hidden_shape, hidden_dtype_size, num_tokens, device,
        )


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

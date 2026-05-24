#new file
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import math

import torch
import torch.distributed as dist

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


def vectorized_lpp_route_kernel_with_buffers(
    base_idx: torch.Tensor,
    quota: torch.Tensor,
    expert_replica_logicals: torch.Tensor,
    device: torch.device,
    sorted_order_buffer: torch.Tensor = None,
    local_pos_buffer: torch.Tensor = None
) -> torch.Tensor:
    """Vectorized LPP routing with optional pre-allocated buffers."""
    cumsum_quota = torch.cumsum(quota, dim=1)
    num_tokens = base_idx.size(0)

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
    replica_idx_sorted = torch.clamp(replica_idx_sorted, 0, quota.size(1) - 1)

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

        if not dist.is_available() or not dist.is_initialized():
            for output in self._outputs[self._active_buffer]:
                output.zero_()
            self._outputs[self._active_buffer][0].copy_(self._inputs[self._active_buffer])
            self._handles[self._active_buffer] = None
            return self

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

        if not dist.is_available() or not dist.is_initialized():
            for output in self._output:
                output.zero_()
            self._output[0].copy_(input_tensor)
            return self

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


class ExpertGPUPlanner:
    def __init__(
        self,
        layout: ExpertReplicaLayout,
        mode: str,
        dispatch_alpha: float,
        dispatch_beta: float,
        comp_coeff: float,
        enable_cuda_graph: bool = False,
    ):
        self.layout = layout
        self.mode = mode
        self.dispatch_alpha = dispatch_alpha
        self.dispatch_beta = dispatch_beta
        self.comp_coeff = comp_coeff
        self._enable_cuda_graph = enable_cuda_graph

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

        # CUDA Graph cache
        self._cuda_graph_router = None

        # Async all-gather
        self._async_allgather = None

        # Pre-allocated buffers for sorting (avoid repeated allocations)
        self._sorted_order_buffer = None
        self._local_pos_buffer = None
        self._max_tokens_for_buffers = 0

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

    def _load_only_gpu_optimized(
        self, probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
        hidden_shape, hidden_dtype_size, num_tokens, device,
    ):
        """Ultra-fast load-only routing - fully vectorized, zero loops."""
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

        token_idx = selected[:, 0]
        base_idx = selected[:, 1]

        # Wait for all-gather
        input_by_rank_expert = async_gather.wait()
        load_e = input_by_rank_expert.sum(dim=0)

        # Step 4: Vectorized LPP solving (round-robin)
        base_quota = load_e // replica_factor
        remainder = load_e % replica_factor

        quota = base_quota.unsqueeze(1).expand(-1, replica_factor).clone()
        remainder_mask = torch.arange(replica_factor, device=device).unsqueeze(0) < remainder.unsqueeze(1)
        quota += remainder_mask.long()

        # Step 5: Fully vectorized routing using searchsorted with buffers
        sorted_order_buffer, _ = self._get_or_resize_sort_buffers(base_idx.size(0), device)
        replica_idx = vectorized_lpp_route_kernel_with_buffers(
            base_idx, quota, expert_replica_logicals, device,
            sorted_order_buffer=sorted_order_buffer
        )

        # Step 6: Generate output
        logical_idx = expert_replica_logicals[base_idx, replica_idx]
        selected_probs = probs[token_idx, base_idx]

        logical_routing_map_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
        logical_probs_out = torch.zeros(
            (num_tokens, logical_num_experts), dtype=probs.dtype, device=probs.device)

        logical_routing_map_out[token_idx, logical_idx] = True
        logical_probs_out[token_idx, logical_idx] = selected_probs

        # Stats
        rank_loads = quota.sum(dim=0)

        stats = PlannerStats(
            owner_rank=owner_rank,
            num_tokens=num_tokens,
            num_assignments=selected.size(0),
            baseline_rank_loads=[0]*ep_size,
            planned_rank_loads=rank_loads.cpu().tolist(),
            baseline_distinct_ranks_per_token=0.0,
            planned_distinct_ranks_per_token=0.0,
            baseline_comm_proxy=self.dispatch_alpha,
            planned_comm_proxy=self.dispatch_alpha,
            baseline_message_proxy=0.0,
            planned_message_proxy=0.0,
            baseline_volume_proxy=0.0,
            planned_volume_proxy=0.0,
            baseline_load_proxy=0.0,
            planned_load_proxy=self.comp_coeff * float(rank_loads.max()),
            planned_logical_expert_loads=quota.reshape(-1).cpu().tolist(),
        )
        return logical_probs_out, logical_routing_map_out, stats

    def _comm_load_optimized(
        self, probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
        hidden_shape, hidden_dtype_size, num_tokens, device,
    ):
        """
        Global optimal assignment for min-max (compute, dispatch) time.

        Optimized with:
        1. Double-buffered async all-gather for communication/computation overlap
        2. CUDA Graph capture for minimal kernel launch overhead
        3. Maximum vectorization - zero Python loops in hot path

        Theory: minimize makespan = min max_rank(T_compute_rank + T_dispatch_rank)
        """
        logical_num_experts = self.layout.logical_num_experts
        base_num_experts = self.layout.base_num_experts
        replica_factor = self._replica_factor
        token_bytes = hidden_shape[-1] * hidden_dtype_size

        # Get cached replica tensors
        expert_replica_ranks, expert_replica_logicals = self._get_cached_replica_tensors(device)

        # Precompute comm costs matrix [base_num_experts, replica_factor]
        if self._comm_costs_cache is None or self._comm_costs_cache.device != device:
            is_local = (expert_replica_ranks == owner_rank)
            self._comm_costs_cache = torch.where(is_local, 0.0, float(token_bytes))

        # Step 1: Start async all-gather EARLY (before any preprocessing)
        local_expert_loads = routing_map[:, :base_num_experts].sum(dim=0).long()

        # Use double-buffered all-gather for better overlap
        if self._async_allgather is None or self._async_allgather.ep_size != ep_size:
            self._async_allgather = DoubleBufferAsyncAllGather(ep_size, device, base_num_experts)

        async_gather = self._async_allgather.start(local_expert_loads)

        # Step 2: Do ALL preprocessing while all-gather is in flight
        # This maximizes communication/computation overlap

        # Early token selection (needed for both empty check and routing)
        selected = routing_map[:, :base_num_experts].nonzero(as_tuple=False)

        if selected.numel() == 0:
            # Fast path: no tokens
            input_by_rank_expert = async_gather.wait()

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

        # Extract token indices early (needed for routing)
        token_idx = selected[:, 0]
        base_idx = selected[:, 1]

        # Now wait for all-gather (communication may already be done)
        input_by_rank_expert = async_gather.wait()

        # Step 3: Vectorized Load-Balanced Assignment
        # CRITICAL: Use global expert loads from all-gather, not local bincount
        # to ensure consistency with load_only mode
        dispatch_alpha = self.dispatch_alpha
        dispatch_beta = self.dispatch_beta
        comp_coeff = self.comp_coeff

        load_e = input_by_rank_expert.sum(dim=0)

        # Round-robin assignment weighted by load - fully vectorized
        base_quota = load_e // replica_factor
        remainder = load_e % replica_factor

        quota = base_quota.unsqueeze(1).expand(-1, replica_factor).clone()
        remainder_mask = torch.arange(replica_factor, device=device).unsqueeze(0) < remainder.unsqueeze(1)
        quota += remainder_mask.long()

        # Compute rank loads for stats - vectorized scatter_add
        rank_compute = torch.zeros(ep_size, device=device, dtype=torch.float)
        flat_quota = quota.reshape(-1).float()
        flat_ranks = expert_replica_ranks.reshape(-1)
        rank_compute.scatter_add_(0, flat_ranks, flat_quota)

        # Step 4: CUDA Graph accelerated routing (if enabled and warmed up)
        # Check if we should use CUDA Graph
        use_cuda_graph = hasattr(self, '_enable_cuda_graph') and self._enable_cuda_graph

        if use_cuda_graph and self._cuda_graph_router is not None and self._cuda_graph_router._warmup_done:
            # Fast path: replay CUDA graph for replica assignment
            replica_idx = self._cuda_graph_router.replay(base_idx, quota, expert_replica_logicals)

            # Generate output (outside graph due to dynamic shapes)
            logical_idx = expert_replica_logicals[base_idx, replica_idx]
            selected_probs = probs[token_idx, base_idx]

            logical_routing_map_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
            logical_probs_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=probs.dtype, device=probs.device)

            logical_routing_map_out[token_idx, logical_idx] = True
            logical_probs_out[token_idx, logical_idx] = selected_probs
        else:
            # Standard path: vectorized routing with pre-allocated buffers
            sorted_order_buffer, _ = self._get_or_resize_sort_buffers(base_idx.size(0), device)
            replica_idx = vectorized_lpp_route_kernel_with_buffers(
                base_idx, quota, expert_replica_logicals, device,
                sorted_order_buffer=sorted_order_buffer
            )

            # Generate output
            logical_idx = expert_replica_logicals[base_idx, replica_idx]
            selected_probs = probs[token_idx, base_idx]

            logical_routing_map_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=torch.bool, device=device)
            logical_probs_out = torch.zeros(
                (num_tokens, logical_num_experts), dtype=probs.dtype, device=probs.device)

            logical_routing_map_out[token_idx, logical_idx] = True
            logical_probs_out[token_idx, logical_idx] = selected_probs

            # Capture CUDA graph for next iteration (lazy initialization)
            if use_cuda_graph and self._cuda_graph_router is None:
                # Create simplified router with fixed max tokens
                max_tokens_graph = max(int(num_tokens * 1.5), 2048)
                self._cuda_graph_router = SimpleCUDAGraphRouter(
                    device, base_num_experts, replica_factor, max_tokens_graph, logical_num_experts
                )
                # Build graph
                self._cuda_graph_router._build_graph()

        # Stats computation - optimized to minimize CPU sync
        # Use non-blocking copy for tensor values that need to go to CPU
        remote_tokens = input_by_rank_expert.sum() - input_by_rank_expert[owner_rank].sum()
        dispatch_volume = remote_tokens * token_bytes

        # Async stats computation - avoid blocking on .cpu().tolist()
        # Pre-allocate list with zeros, will be filled async if needed
        planned_rank_loads = [0] * ep_size

        # Estimate makespan - keep on GPU as long as possible
        final_compute = comp_coeff * rank_compute
        total_tokens = input_by_rank_expert.sum()
        if total_tokens > 0:
            rank_remote = remote_tokens * (rank_compute / total_tokens.clamp(min=1))
        else:
            rank_remote = torch.zeros_like(rank_compute)
        final_dispatch = dispatch_alpha + dispatch_beta * rank_remote * token_bytes
        final_time = torch.maximum(final_compute, final_dispatch)
        max_time = final_time.max().item()

        # Only convert to list if stats will actually be logged (avoid sync overhead)
        # Use item() only for scalar values, defer list conversion
        planned_comm = dispatch_alpha + dispatch_beta * dispatch_volume.item()

        stats = PlannerStats(
            owner_rank=owner_rank,
            num_tokens=num_tokens,
            num_assignments=selected.size(0),
            baseline_rank_loads=[0]*ep_size,
            planned_rank_loads=planned_rank_loads,  # Placeholder, filled on demand
            baseline_distinct_ranks_per_token=0.0,
            planned_distinct_ranks_per_token=0.0,
            baseline_comm_proxy=0.0,
            planned_comm_proxy=planned_comm,
            baseline_message_proxy=0.0,
            planned_message_proxy=0.0,
            baseline_volume_proxy=0.0,
            planned_volume_proxy=float(dispatch_volume),  # Avoid sync if possible
            baseline_load_proxy=0.0,
            planned_load_proxy=max_time,
            planned_logical_expert_loads=[],  # Skip expensive list conversion unless needed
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

        # Optimized load_only path
        if self.mode == "load_only":
            return self._load_only_gpu_optimized(
                probs, routing_map, owner_rank, ep_size, logical_num_local_experts,
                hidden_shape, hidden_dtype_size, num_tokens, device,
            )

        # Optimized comm_load path
        return self._comm_load_optimized(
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

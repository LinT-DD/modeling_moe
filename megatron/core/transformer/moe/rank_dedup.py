# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from dataclasses import dataclass
from typing import List, Tuple

import torch


# DD: shared rank-level dedup plan used by MoE dispatchers.
@dataclass
class RankDedupPlan:
    rank_routing_map: torch.Tensor
    rank_local_routing_map: torch.Tensor
    rank_local_probs: torch.Tensor
    rank_permuted_token_indices: torch.Tensor
    input_splits: torch.Tensor
    output_splits: torch.Tensor
    # Lazy-computed stats — avoid .item() in the hot path.
    _input_token_expert_count_tensor: torch.Tensor = None
    _output_token_rank_count_tensor: torch.Tensor = None

    @property
    def input_token_expert_count(self) -> int:
        if self._input_token_expert_count_tensor is not None:
            return int(self._input_token_expert_count_tensor.item())
        return 0

    @property
    def output_token_rank_count(self) -> int:
        if self._output_token_rank_count_tensor is not None:
            return int(self._output_token_rank_count_tensor.item())
        return 0


def build_rank_dedup_plan(
    routing_map: torch.Tensor,
    probs: torch.Tensor,
    ep_size: int,
    num_local_experts: int,
    output_splits: torch.Tensor = None,
    rank_routing_map: torch.Tensor = None,
    rank_local_routing_map: torch.Tensor = None,
) -> Tuple[RankDedupPlan, torch.Tensor, torch.Tensor]:
    """Build token-rank payloads from token-expert routing.

    The original MoE dispatcher sends one hidden-state copy per token-expert assignment. This
    plan sends one hidden-state copy per token-rank pair and carries local expert bitmap/probs as
    metadata so the receiver can expand back to local expert inputs.
    """
    num_tokens = routing_map.size(0)
    assert routing_map.dim() == 2 and probs.dim() == 2
    assert routing_map.shape == probs.shape
    assert routing_map.size(1) == ep_size * num_local_experts
    if rank_local_routing_map is None:
        rank_local_routing_map = routing_map.view(num_tokens, ep_size, num_local_experts)
    rank_local_probs = probs.view(num_tokens, ep_size, num_local_experts)
    if rank_routing_map is None:
        rank_routing_map = rank_local_routing_map.any(dim=2)
    input_splits = rank_routing_map.sum(dim=0).long()

    # Vectorized: single nonzero + argsort replaces per-rank Python loop
    rank_pairs = rank_routing_map.nonzero(as_tuple=False)  # [N, 2] (token, rank)
    if rank_pairs.numel() > 0:
        token_indices = rank_pairs[:, 0]
        rank_indices = rank_pairs[:, 1]
        # Sort by rank (stable preserves token order within each rank)
        sort_order = rank_indices.argsort(stable=True)
        sorted_tokens = token_indices[sort_order]
        sorted_ranks = rank_indices[sort_order]

        rank_permuted_token_indices = sorted_tokens
        local_maps = rank_local_routing_map[sorted_tokens, sorted_ranks, :].to(torch.uint8)
        local_probs = rank_local_probs[sorted_tokens, sorted_ranks, :]
    else:
        rank_permuted_token_indices = torch.empty(0, device=routing_map.device, dtype=torch.long)
        local_maps = torch.empty(
            (0, num_local_experts), device=routing_map.device, dtype=torch.uint8
        )
        local_probs = torch.empty((0, num_local_experts), device=probs.device, dtype=probs.dtype)

    plan = RankDedupPlan(
        rank_routing_map=rank_routing_map,
        rank_local_routing_map=rank_local_routing_map,
        rank_local_probs=rank_local_probs,
        rank_permuted_token_indices=rank_permuted_token_indices,
        input_splits=input_splits,
        output_splits=output_splits,
        _input_token_expert_count_tensor=routing_map.sum().long(),
        _output_token_rank_count_tensor=rank_permuted_token_indices.new_tensor(
            rank_permuted_token_indices.numel(), dtype=torch.long
        ),
    )
    return plan, local_maps, local_probs


def expand_rank_dedup_tokens(
    hidden_states: torch.Tensor,
    local_maps: torch.Tensor,
    local_probs: torch.Tensor,
    num_local_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand received token-rank payloads into local expert-ordered token inputs.

    Vectorized implementation: replaces per-expert Python loop with single
    nonzero + argsort, eliminating num_local_experts GPU-CPU sync points.
    """
    local_maps_bool = local_maps.to(torch.bool)
    # Keep tokens_per_expert on GPU — the caller transfers it to CPU asynchronously
    # when needed (matching the non-dedup path's _maybe_dtoh_and_synchronize pattern).
    tokens_per_expert = local_maps_bool.sum(dim=0).long()

    if local_maps_bool.any():
        # Get all (token, expert) pairs at once — single GPU-CPU sync
        nonzero_idx = local_maps_bool.nonzero(as_tuple=False)  # [N, 2]
        token_indices = nonzero_idx[:, 0]
        expert_indices = nonzero_idx[:, 1]

        # Sort by expert index to match the original per-expert-concatenation order
        sort_order = expert_indices.argsort(stable=True)
        sorted_token_indices = token_indices[sort_order]
        sorted_expert_indices = expert_indices[sort_order]

        # Gather hidden states and probs in sorted order
        expanded_hidden = hidden_states[sorted_token_indices]
        expanded_probs_tensor = local_probs[sorted_token_indices, sorted_expert_indices]
        expanded_to_rank_indices = sorted_token_indices
    else:
        expanded_to_rank_indices = torch.empty(0, device=hidden_states.device, dtype=torch.long)
        expanded_hidden = hidden_states[:0]
        expanded_probs_tensor = torch.empty(0, device=hidden_states.device, dtype=local_probs.dtype)

    return expanded_hidden, tokens_per_expert, expanded_probs_tensor, expanded_to_rank_indices


def reduce_rank_dedup_tokens(
    hidden_states: torch.Tensor, expanded_to_rank_indices: torch.Tensor, num_rank_tokens: int
) -> torch.Tensor:
    """Aggregate local expert outputs back to one output per received token-rank payload."""
    rank_hidden = torch.zeros(
        (num_rank_tokens, hidden_states.size(-1)), device=hidden_states.device, dtype=hidden_states.dtype
    )
    if expanded_to_rank_indices.numel() > 0:
        rank_hidden.index_add_(0, expanded_to_rank_indices, hidden_states)
    return rank_hidden


def restore_rank_dedup_tokens(
    hidden_states: torch.Tensor,
    rank_permuted_token_indices: torch.Tensor,
    restore_shape: torch.Size,
) -> torch.Tensor:
    """Restore returned token-rank outputs to the original local token order."""
    output = torch.zeros(restore_shape, device=hidden_states.device, dtype=hidden_states.dtype)
    if rank_permuted_token_indices.numel() > 0:
        output.index_add_(0, rank_permuted_token_indices, hidden_states)
    return output
# DD
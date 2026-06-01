# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
from dataclasses import dataclass
from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _rank_dedup_count_slots_kernel(
        local_expert_indices,
        tokens_per_expert,
        num_rank_tokens: tl.constexpr,
        num_slots: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < num_rank_tokens * num_slots
        expert_idx = tl.load(local_expert_indices + offsets, mask=mask, other=-1)
        valid = mask & (expert_idx >= 0)
        tl.atomic_add(tokens_per_expert + expert_idx, 1, sem="relaxed", mask=valid)


    @triton.jit
    def _rank_dedup_fill_indices_kernel(
        local_expert_indices,
        expert_offsets,
        expert_counters,
        sorted_token_indices,
        sorted_slot_indices,
        num_rank_tokens: tl.constexpr,
        num_slots: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < num_rank_tokens * num_slots
        expert_idx = tl.load(local_expert_indices + offsets, mask=mask, other=-1)
        valid = mask & (expert_idx >= 0)
        local_pos = tl.atomic_add(expert_counters + expert_idx, 1, sem="relaxed", mask=valid)
        expert_start = tl.load(expert_offsets + expert_idx, mask=valid, other=0)
        write_pos = expert_start + local_pos
        token_idx = offsets // num_slots
        slot_idx = offsets - token_idx * num_slots
        tl.store(sorted_token_indices + write_pos, token_idx, mask=valid)
        tl.store(sorted_slot_indices + write_pos, slot_idx, mask=valid)


ENABLE_TRITON_EXPAND = os.environ.get("MEGATRON_RANK_DEDUP_TRITON_EXPAND", "0") == "1"




@dataclass
class RankDedupPlan:
    rank_routing_map: torch.Tensor
    rank_local_routing_map: torch.Tensor
    rank_local_probs: torch.Tensor
    rank_permuted_token_indices: torch.Tensor
    input_splits: torch.Tensor
    output_splits: torch.Tensor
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
    max_rank_experts: int = None,
    collect_stats: bool = True,
) -> Tuple[RankDedupPlan, torch.Tensor, torch.Tensor]:
    """Build token-rank payloads from token-expert routing.

    The original MoE dispatcher sends one hidden-state copy per token-expert assignment. This
    plan sends one hidden-state copy per token-rank pair and carries local expert bitmap/probs as
    metadata so the receiver can expand back to local expert inputs.
    """
    num_tokens = routing_map.size(0)
    if max_rank_experts is None:
        max_rank_experts = num_local_experts
    max_rank_experts = min(max_rank_experts, num_local_experts)
    assert routing_map.dim() == 2 and probs.dim() == 2
    assert routing_map.shape == probs.shape
    assert routing_map.size(1) == ep_size * num_local_experts
    if rank_local_routing_map is None:
        rank_local_routing_map = routing_map.view(num_tokens, ep_size, num_local_experts)
    rank_local_probs = probs.view(num_tokens, ep_size, num_local_experts)
    if rank_routing_map is None:
        rank_routing_map = rank_local_routing_map.any(dim=2)
    input_splits = rank_routing_map.sum(dim=0).long()

    # Transpose before nonzero to produce rank-major order directly:
    # all tokens for rank 0, then rank 1, etc. This avoids a cumsum+scatter permutation.
    rank_indices, token_indices = rank_routing_map.t().contiguous().nonzero(as_tuple=True)
    num_pairs = token_indices.size(0)

    if num_pairs == 0:
        # Edge case: no tokens routed to any expert on this rank
        rank_permuted_token_indices = torch.empty(0, dtype=torch.long, device=routing_map.device)
        local_expert_indices = torch.empty(
            0, max_rank_experts, dtype=torch.long, device=routing_map.device
        )
        local_probs = torch.empty(0, max_rank_experts, dtype=probs.dtype, device=routing_map.device)
    else:
        rank_permuted_token_indices = token_indices
        selected_probs = rank_local_probs[token_indices, rank_indices, :]

        # Compact metadata payload: each rank-token can only reference up to topk local experts,
        # so send fixed topk expert-id/prob slots instead of dense num_local_experts bitmap/probs.
        local_probs, local_expert_indices = torch.topk(
            selected_probs, k=max_rank_experts, dim=1, sorted=False
        )
        valid_local_experts = local_probs > 0
        local_expert_indices = torch.where(
            valid_local_experts,
            local_expert_indices,
            torch.full_like(local_expert_indices, -1),
        )
        local_probs = torch.where(valid_local_experts, local_probs, torch.zeros_like(local_probs))

    input_token_expert_count_tensor = routing_map.sum().long() if collect_stats else None

    plan = RankDedupPlan(
        rank_routing_map=rank_routing_map,
        rank_local_routing_map=rank_local_routing_map,
        rank_local_probs=rank_local_probs,
        rank_permuted_token_indices=rank_permuted_token_indices,
        input_splits=input_splits,
        output_splits=output_splits,
        _input_token_expert_count_tensor=input_token_expert_count_tensor,
        _output_token_rank_count_tensor=rank_permuted_token_indices.new_tensor(
            rank_permuted_token_indices.numel(), dtype=torch.long
        ),
    )
    return plan, local_expert_indices, local_probs


def expand_rank_dedup_tokens(
    hidden_states: torch.Tensor,
    local_expert_indices: torch.Tensor,
    local_probs: torch.Tensor,
    num_local_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand received token-rank payloads into local expert-ordered token inputs.

    local_expert_indices is a compact [num_rank_tokens, max_rank_experts] tensor with -1
    sentinels for unused slots. This keeps all-to-all metadata proportional to topk instead of
    num_local_experts.

    Dense bool metadata from older callers is still accepted for unit-test and debugging use.
    """
    if local_expert_indices.dtype == torch.bool:
        local_maps_bool = local_expert_indices
        local_expert_indices = torch.full(
            local_maps_bool.shape,
            -1,
            dtype=torch.long,
            device=local_maps_bool.device,
        )
        row_indices, expert_indices = local_maps_bool.nonzero(as_tuple=True)
        local_expert_indices[row_indices, expert_indices] = expert_indices

    # Triton expand is opt-in. In real MoE training, rank-token counts vary by layer/iteration;
    # shape-specialized Triton kernels can repeatedly JIT and dominate runtime.
    if ENABLE_TRITON_EXPAND and HAVE_TRITON and local_expert_indices.is_cuda:
        try:
            return _expand_rank_dedup_tokens_triton(
                hidden_states, local_expert_indices, local_probs, num_local_experts
            )
        except Exception:
            pass

    return _expand_rank_dedup_tokens_torch(
        hidden_states, local_expert_indices, local_probs, num_local_experts
    )


def _expand_rank_dedup_tokens_torch(
    hidden_states: torch.Tensor,
    local_expert_indices: torch.Tensor,
    local_probs: torch.Tensor,
    num_local_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PyTorch fallback for rank-dedup expansion."""

    valid_slots = local_expert_indices >= 0
    rank_token_indices, slot_indices = valid_slots.nonzero(as_tuple=True)
    total_expanded = rank_token_indices.size(0)

    # tokens_per_expert: [num_local_experts] — how many tokens each expert gets
    tokens_per_expert = torch.zeros(
        num_local_experts, dtype=torch.long, device=hidden_states.device
    )

    if total_expanded == 0:
        expanded_to_rank_indices = torch.empty(0, device=hidden_states.device, dtype=torch.long)
        return hidden_states[:0], tokens_per_expert, local_probs.new_empty(0), expanded_to_rank_indices

    expert_indices = local_expert_indices[rank_token_indices, slot_indices]
    tokens_per_expert.index_add_(
        0, expert_indices, torch.ones_like(expert_indices, dtype=torch.long)
    )

    expert_order = torch.argsort(expert_indices)
    sorted_token_indices = rank_token_indices[expert_order]
    sorted_slot_indices = slot_indices[expert_order]
    expanded_to_rank_indices = sorted_token_indices

    expanded_hidden = hidden_states.index_select(0, sorted_token_indices)
    expanded_probs_tensor = local_probs[sorted_token_indices, sorted_slot_indices]

    return expanded_hidden, tokens_per_expert, expanded_probs_tensor, expanded_to_rank_indices


def _expand_rank_dedup_tokens_triton(
    hidden_states: torch.Tensor,
    local_expert_indices: torch.Tensor,
    local_probs: torch.Tensor,
    num_local_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triton fused index/count generation for rank-dedup expansion.

    Hidden/prob gathers remain PyTorch ops so autograd for hidden states and router
    probabilities stays intact. The Triton kernels replace nonzero+argsort over topk metadata.
    """
    num_rank_tokens, num_slots = local_expert_indices.shape
    tokens_per_expert = torch.zeros(
        num_local_experts, dtype=torch.long, device=hidden_states.device
    )
    if num_rank_tokens == 0:
        expanded_to_rank_indices = torch.empty(0, device=hidden_states.device, dtype=torch.long)
        return hidden_states[:0], tokens_per_expert, local_probs.new_empty(0), expanded_to_rank_indices

    block_size = 256
    grid = (triton.cdiv(num_rank_tokens * num_slots, block_size),)
    _rank_dedup_count_slots_kernel[grid](
        local_expert_indices,
        tokens_per_expert,
        num_rank_tokens,
        num_slots,
        BLOCK_SIZE=block_size,
    )
    total_expanded = int(tokens_per_expert.sum().item())
    if total_expanded == 0:
        expanded_to_rank_indices = torch.empty(0, device=hidden_states.device, dtype=torch.long)
        return hidden_states[:0], tokens_per_expert, local_probs.new_empty(0), expanded_to_rank_indices

    expert_offsets = torch.zeros_like(tokens_per_expert)
    expert_offsets[1:] = tokens_per_expert[:-1].cumsum(0)
    expert_counters = torch.zeros_like(tokens_per_expert)
    sorted_token_indices = torch.empty(total_expanded, dtype=torch.long, device=hidden_states.device)
    sorted_slot_indices = torch.empty(total_expanded, dtype=torch.long, device=hidden_states.device)
    _rank_dedup_fill_indices_kernel[grid](
        local_expert_indices,
        expert_offsets,
        expert_counters,
        sorted_token_indices,
        sorted_slot_indices,
        num_rank_tokens,
        num_slots,
        BLOCK_SIZE=block_size,
    )

    expanded_hidden = hidden_states.index_select(0, sorted_token_indices)
    expanded_probs_tensor = local_probs[sorted_token_indices, sorted_slot_indices]
    return expanded_hidden, tokens_per_expert, expanded_probs_tensor, sorted_token_indices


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

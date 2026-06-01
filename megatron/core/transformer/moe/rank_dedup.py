# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from dataclasses import dataclass
from typing import List, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAVE_TRITON = False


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


if _HAVE_TRITON:

    @triton.jit
    def _assign_rank_dedup_positions_kernel(
        local_maps,
        local_probs,
        expert_offsets,
        expert_counters,
        pair_positions,
        expanded_to_rank,
        expanded_probs,
        num_slots: tl.constexpr,
        total_pairs: tl.constexpr,
    ):
        pair = tl.program_id(0)
        if pair < total_pairs:
            selected = tl.load(local_maps + pair).to(tl.int32)
            if selected != 0:
                rank_token = pair // num_slots
                expert = pair - rank_token * num_slots
                local_pos = tl.atomic_add(expert_counters + expert, 1, sem="relaxed")
                out_pos = tl.load(expert_offsets + expert) + local_pos
                tl.store(pair_positions + pair, out_pos)
                tl.store(expanded_to_rank + out_pos, rank_token)
                tl.store(expanded_probs + out_pos, tl.load(local_probs + pair))

    @triton.jit
    def _expand_rank_dedup_tokens_fused_kernel(
        hidden_states,
        local_maps,
        local_probs,
        expert_offsets,
        expert_counters,
        expanded_hidden,
        expanded_to_rank,
        expanded_probs,
        hidden_size: tl.constexpr,
        num_slots: tl.constexpr,
        total_pairs: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pair = tl.program_id(0)
        if pair < total_pairs:
            selected = tl.load(local_maps + pair).to(tl.int32)
            if selected != 0:
                rank_token = pair // num_slots
                expert = pair - rank_token * num_slots
                local_pos = tl.atomic_add(expert_counters + expert, 1, sem="relaxed")
                out_pos = tl.load(expert_offsets + expert) + local_pos
                tl.store(expanded_to_rank + out_pos, rank_token)
                tl.store(expanded_probs + out_pos, tl.load(local_probs + pair))
                for start in range(0, hidden_size, BLOCK_H):
                    cols = start + tl.arange(0, BLOCK_H)
                    mask = cols < hidden_size
                    vals = tl.load(hidden_states + rank_token * hidden_size + cols, mask=mask)
                    tl.store(expanded_hidden + out_pos * hidden_size + cols, vals, mask=mask)

    @triton.jit
    def _gather_rank_dedup_hidden_kernel(
        hidden_states,
        pair_positions,
        expanded_hidden,
        hidden_size: tl.constexpr,
        num_slots: tl.constexpr,
        total_pairs: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pair = tl.program_id(0)
        h_block = tl.program_id(1)
        cols = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        if pair < total_pairs:
            out_pos = tl.load(pair_positions + pair).to(tl.int64)
            if out_pos >= 0:
                rank_token = pair // num_slots
                mask = cols < hidden_size
                vals = tl.load(hidden_states + rank_token * hidden_size + cols, mask=mask)
                tl.store(expanded_hidden + out_pos * hidden_size + cols, vals, mask=mask)

    @triton.jit
    def _restore_rank_dedup_tokens_kernel(
        hidden_states,
        rank_permuted_token_indices,
        output,
        num_rank_tokens: tl.constexpr,
        hidden_size: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        rank_token = tl.program_id(0)
        h_block = tl.program_id(1)
        cols = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        if rank_token < num_rank_tokens:
            output_token = tl.load(rank_permuted_token_indices + rank_token).to(tl.int64)
            mask = cols < hidden_size
            vals = tl.load(hidden_states + rank_token * hidden_size + cols, mask=mask)
            tl.atomic_add(output + output_token * hidden_size + cols, vals, sem="relaxed", mask=mask)

    @triton.jit
    def _restore_rank_dedup_tokens_store_kernel(
        hidden_states,
        rank_permuted_token_indices,
        output,
        num_rank_tokens: tl.constexpr,
        hidden_size: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        rank_token = tl.program_id(0)
        h_block = tl.program_id(1)
        cols = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        if rank_token < num_rank_tokens:
            output_token = tl.load(rank_permuted_token_indices + rank_token).to(tl.int64)
            mask = cols < hidden_size
            vals = tl.load(hidden_states + rank_token * hidden_size + cols, mask=mask)
            tl.store(output + output_token * hidden_size + cols, vals, mask=mask)

    @triton.jit
    def _mark_duplicate_tokens_kernel(
        token_indices,
        seen,
        has_duplicate,
        num_tokens: tl.constexpr,
    ):
        idx = tl.program_id(0)
        if idx < num_tokens:
            token = tl.load(token_indices + idx).to(tl.int64)
            old = tl.atomic_xchg(seen + token, 1, sem="relaxed")
            if old != 0:
                tl.store(has_duplicate, 1)

    @triton.jit
    def _reduce_rank_dedup_scan_kernel(
        hidden_states,
        expanded_to_rank,
        rank_hidden,
        num_rank_tokens: tl.constexpr,
        num_expanded_tokens: tl.constexpr,
        hidden_size: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        rank_token = tl.program_id(0)
        h_block = tl.program_id(1)
        cols = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        acc = tl.zeros((BLOCK_H,), tl.float32)
        for start in range(0, num_expanded_tokens, BLOCK_E):
            for j in range(0, BLOCK_E):
                e = start + j
                owner = tl.load(expanded_to_rank + e, mask=e < num_expanded_tokens, other=-1)
                if owner == rank_token:
                    mask = cols < hidden_size
                    vals = tl.load(hidden_states + e * hidden_size + cols, mask=mask, other=0.0)
                    acc += vals.to(tl.float32)
        mask = cols < hidden_size
        tl.store(rank_hidden + rank_token * hidden_size + cols, acc, mask=mask)


def _has_duplicate_indices(indices: torch.Tensor, restore_num_tokens: int) -> bool:
    if indices.numel() <= 1:
        return False
    seen = torch.zeros((restore_num_tokens,), device=indices.device, dtype=torch.int32)
    has_duplicate = torch.zeros((1,), device=indices.device, dtype=torch.int32)
    _mark_duplicate_tokens_kernel[(indices.numel(),)](
        indices,
        seen,
        has_duplicate,
        indices.numel(),
        num_warps=4,
    )
    return bool(has_duplicate.item())

def _expand_rank_dedup_tokens_triton(
    hidden_states: torch.Tensor,
    local_maps: torch.Tensor,
    local_probs: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    num_expanded_tokens: int,
):
    num_rank_tokens = local_maps.size(0)
    num_slots = local_maps.size(1)
    hidden_size = hidden_states.size(-1)

    expanded_hidden = hidden_states.new_empty((num_expanded_tokens, hidden_size))
    expanded_probs_tensor = local_probs.new_empty((num_expanded_tokens,))
    expanded_to_rank_indices = torch.empty(
        num_expanded_tokens, device=hidden_states.device, dtype=torch.long
    )
    if num_expanded_tokens == 0:
        return expanded_hidden, expanded_probs_tensor, expanded_to_rank_indices

    local_maps = local_maps.contiguous()
    local_probs = local_probs.contiguous()
    hidden_states = hidden_states.contiguous()
    total_pairs = num_rank_tokens * num_slots
    counts_i32 = tokens_per_expert.to(torch.int32)
    expert_offsets = (torch.cumsum(counts_i32, dim=0) - counts_i32).contiguous()
    expert_counters = torch.zeros_like(counts_i32)

    block_h = 64
    _expand_rank_dedup_tokens_fused_kernel[(total_pairs,)](
        hidden_states,
        local_maps,
        local_probs,
        expert_offsets,
        expert_counters,
        expanded_hidden,
        expanded_to_rank_indices,
        expanded_probs_tensor,
        hidden_size,
        num_slots,
        total_pairs,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return expanded_hidden, expanded_probs_tensor, expanded_to_rank_indices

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

    # `rank_routing_map.T.nonzero()` returns row-major `(rank, token)` pairs, so the payload is
    # already grouped by destination rank with tokens in ascending order inside each rank. This is
    # equivalent to concatenating one `nonzero` result per rank, without the Python loop.
    rank_token_pairs = rank_routing_map.T.contiguous().nonzero(as_tuple=False)
    sorted_ranks = rank_token_pairs[:, 0].contiguous()
    sorted_tokens = rank_token_pairs[:, 1].contiguous()
    rank_permuted_token_indices = sorted_tokens
    local_maps = rank_local_routing_map[sorted_tokens, sorted_ranks, :].to(torch.uint8)
    local_probs = rank_local_probs[sorted_tokens, sorted_ranks, :]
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
    num_expanded_tokens = int(tokens_per_expert.sum().item())

    if num_expanded_tokens == 0:
        expanded_to_rank_indices = torch.empty(0, device=hidden_states.device, dtype=torch.long)
        expanded_hidden = hidden_states[:0]
        expanded_probs_tensor = torch.empty(0, device=hidden_states.device, dtype=local_probs.dtype)
    elif _HAVE_TRITON and hidden_states.is_cuda:
        expanded_hidden, expanded_probs_tensor, expanded_to_rank_indices = (
            _expand_rank_dedup_tokens_triton(
                hidden_states, local_maps, local_probs, tokens_per_expert, num_expanded_tokens
            )
        )
    else:
        # CPU fallback and non-Triton environments.
        nonzero_idx = local_maps_bool.nonzero(as_tuple=False)
        token_indices = nonzero_idx[:, 0]
        expert_indices = nonzero_idx[:, 1]
        sort_order = expert_indices.argsort(stable=True)
        sorted_token_indices = token_indices[sort_order]
        sorted_expert_indices = expert_indices[sort_order]
        expanded_hidden = hidden_states[sorted_token_indices]
        expanded_probs_tensor = local_probs[sorted_token_indices, sorted_expert_indices]
        expanded_to_rank_indices = sorted_token_indices

    return expanded_hidden, tokens_per_expert, expanded_probs_tensor, expanded_to_rank_indices


def reduce_rank_dedup_tokens(
    hidden_states: torch.Tensor, expanded_to_rank_indices: torch.Tensor, num_rank_tokens: int
) -> torch.Tensor:
    """Aggregate local expert outputs back to one output per received token-rank payload."""
    rank_hidden = torch.zeros(
        (num_rank_tokens, hidden_states.size(-1)), device=hidden_states.device, dtype=hidden_states.dtype
    )
    if expanded_to_rank_indices.numel() > 0:
        use_scan_reduce = (
            _HAVE_TRITON
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and expanded_to_rank_indices.numel() <= num_rank_tokens * 8
        )
        if use_scan_reduce:
            hidden_size = hidden_states.size(-1)
            block_h = 64
            block_e = 16
            grid = (num_rank_tokens, triton.cdiv(hidden_size, block_h))
            _reduce_rank_dedup_scan_kernel[grid](
                hidden_states.contiguous(),
                expanded_to_rank_indices.contiguous(),
                rank_hidden,
                num_rank_tokens,
                expanded_to_rank_indices.numel(),
                hidden_size,
                BLOCK_E=block_e,
                BLOCK_H=block_h,
                num_warps=2,
            )
        else:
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
        if _HAVE_TRITON and hidden_states.is_cuda:
            hidden_size = hidden_states.size(-1)
            block_h = 64
            grid = (rank_permuted_token_indices.numel(), triton.cdiv(hidden_size, block_h))
            # BF16 atomics are not generally supported. If each original token appears once in the
            # returned rank-token layout, a plain store is equivalent and safe; otherwise fall back
            # to index_add_ for correctness.
            if hidden_states.dtype == torch.bfloat16:
                if rank_permuted_token_indices.numel() == restore_shape[0]:
                    _restore_rank_dedup_tokens_store_kernel[grid](
                        hidden_states.contiguous(),
                        rank_permuted_token_indices,
                        output,
                        rank_permuted_token_indices.numel(),
                        hidden_size,
                        BLOCK_H=block_h,
                        num_warps=2,
                    )
                elif rank_permuted_token_indices.numel() > restore_shape[0]:
                    output.index_add_(0, rank_permuted_token_indices, hidden_states)
                elif _has_duplicate_indices(rank_permuted_token_indices, restore_shape[0]):
                    output.index_add_(0, rank_permuted_token_indices, hidden_states)
                else:
                    _restore_rank_dedup_tokens_store_kernel[grid](
                        hidden_states.contiguous(),
                        rank_permuted_token_indices,
                        output,
                        rank_permuted_token_indices.numel(),
                        hidden_size,
                        BLOCK_H=block_h,
                        num_warps=2,
                    )
            else:
                _restore_rank_dedup_tokens_kernel[grid](
                    hidden_states.contiguous(),
                    rank_permuted_token_indices,
                    output,
                    rank_permuted_token_indices.numel(),
                    hidden_size,
                    BLOCK_H=block_h,
                    num_warps=2,
                )
        else:
            output.index_add_(0, rank_permuted_token_indices, hidden_states)
    return output
# DD

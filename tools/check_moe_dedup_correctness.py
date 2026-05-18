# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from megatron.core.transformer.moe.expert_replica_routing import (
    ExpertGPUPlanner,
    ExpertReplicaSynchronizer,
    build_expert_replica_layout,
)
from megatron.core.transformer.moe.rank_dedup import (
    build_rank_dedup_plan,
    expand_rank_dedup_tokens,
    reduce_rank_dedup_tokens,
    restore_rank_dedup_tokens,
)


def check_rank_dedup_plan():
    routing = torch.tensor(
        [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=torch.bool
    )
    probs = routing.to(torch.float32)
    plan, local_indices, rank_probs = build_rank_dedup_plan(
        routing, probs, ep_size=2, num_local_experts=2, max_rank_experts=2, output_splits=torch.tensor([1, 2])
    )

    hidden = torch.arange(12, dtype=torch.float32).view(3, 4).requires_grad_(True)
    baseline = torch.zeros_like(hidden)
    for token_idx in range(hidden.size(0)):
        for expert_idx in range(routing.size(1)):
            if routing[token_idx, expert_idx]:
                baseline[token_idx] += hidden[token_idx] * probs[token_idx, expert_idx]
    baseline_loss = baseline.square().sum()
    baseline_loss.backward()
    baseline_grad = hidden.grad.detach().clone()

    hidden.grad = None
    sent = hidden[plan.rank_permuted_token_indices]
    expanded, tokens_per_expert, expanded_probs, expanded_to_rank = expand_rank_dedup_tokens(
        sent, local_indices, rank_probs, 2
    )
    weighted = expanded * expanded_probs.unsqueeze(-1)
    reduced = reduce_rank_dedup_tokens(weighted, expanded_to_rank, sent.size(0))
    restored = restore_rank_dedup_tokens(
        reduced, plan.rank_permuted_token_indices, hidden.shape
    )
    restored_loss = restored.square().sum()
    restored_loss.backward()

    assert plan.input_token_expert_count == 6
    assert plan.output_token_rank_count == 4
    assert expanded.size(0) == 6
    assert tokens_per_expert.tolist() == [3, 3]
    torch.testing.assert_close(restored, baseline)
    torch.testing.assert_close(hidden.grad, baseline_grad)
    print("DD correctness rank_dedup_plan ok")


def check_gpu_planner_preserves_topk():
    layout = build_expert_replica_layout(base_num_experts=4, ep_size=4, replica_factor=2)
    planner = ExpertGPUPlanner(
        layout, mode="comm_load", dispatch_alpha=0.1, dispatch_beta=0.01, comp_coeff=0.05
    )
    routing = torch.tensor(
        [
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            [1, 0, 0, 1],
        ],
        dtype=torch.bool,
    )
    probs = torch.tensor(
        [
            [0.7, 0.3, 0.0, 0.0],
            [0.0, 0.6, 0.4, 0.0],
            [0.0, 0.0, 0.8, 0.2],
            [0.55, 0.0, 0.0, 0.45],
        ],
        dtype=torch.float32,
    )
    logical_probs, logical_routing, stats = planner.remap(
        probs,
        routing,
        owner_rank=0,
        ep_size=4,
        logical_num_local_experts=layout.num_local_experts,
        hidden_shape=torch.Size([routing.size(0), 2, 8]),
        hidden_dtype_size=2,
    )

    restored_base_routing = torch.zeros_like(routing)
    restored_base_probs = torch.zeros_like(probs)
    for logical_expert, base_expert in enumerate(layout.logical_to_base):
        restored_base_routing[:, base_expert] |= logical_routing[:, logical_expert]
        restored_base_probs[:, base_expert] += logical_probs[:, logical_expert]

    torch.testing.assert_close(restored_base_routing, routing)
    torch.testing.assert_close(restored_base_probs, probs)
    assert int(logical_routing.sum().item()) == int(routing.sum().item()) == stats.num_assignments
    print("DD correctness gpu_planner_preserves_topk ok")


class DummyExperts:
    def __init__(self, num_local_experts: int, device: torch.device, rank: int):
        self.weight1 = torch.nn.Parameter(
            torch.arange(24, device=device, dtype=torch.float32).view(4, 6) + rank * 1000
        )
        self.weight2 = torch.nn.Parameter(
            torch.arange(24, device=device, dtype=torch.float32).view(6, 4) + rank * 1000
        )
        assert self.weight1.size(1) % num_local_experts == 0
        assert self.weight2.size(0) % num_local_experts == 0


class DummySequentialExpert(torch.nn.Module):
    def __init__(self, device: torch.device, rank: int, local_idx: int):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.full((4, 4), float(rank * 100 + local_idx), device=device)
        )
        self.weight.main_grad = torch.full_like(self.weight, float(rank + local_idx + 1))


class DummyTEGroupedExperts(torch.nn.Module):
    def __init__(self, num_local_experts: int, device: torch.device, rank: int):
        super().__init__()
        self.linear_fc1 = torch.nn.Module()
        self.linear_fc2 = torch.nn.Module()
        for local_idx in range(num_local_experts):
            weight1 = torch.nn.Parameter(
                torch.full((4, 4), float(rank * 100 + local_idx), device=device)
            )
            weight2 = torch.nn.Parameter(
                torch.full((4, 4), float(rank * 1000 + local_idx), device=device)
            )
            weight1.main_grad = torch.full_like(weight1, float(rank + local_idx + 1))
            weight2.main_grad = torch.full_like(weight2, float(rank + local_idx + 2))
            self.linear_fc1.register_parameter(f"weight{local_idx}", weight1)
            self.linear_fc2.register_parameter(f"weight{local_idx}", weight2)


def _expert_slice(tensor: torch.Tensor, local_expert_idx: int, num_local_experts: int, dim: int):
    chunk = tensor.size(dim) // num_local_experts
    return tensor.narrow(dim, local_expert_idx * chunk, chunk)


def check_replica_sync():
    assert torch.cuda.is_available(), "replica sync check requires CUDA"
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl")
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    assert world_size >= 2, "replica sync check requires at least 2 ranks"
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    device = torch.device("cuda")

    layout = build_expert_replica_layout(base_num_experts=world_size, ep_size=world_size, replica_factor=2)
    experts = DummyExperts(layout.num_local_experts, device, rank)
    synchronizer = ExpertReplicaSynchronizer(layout, torch.distributed.group.WORLD, layout.rank_to_logical[rank])

    synchronizer.sync_initial_parameters(experts)

    # After initialization sync, every base expert slice must match its canonical replica.
    for base_expert in range(layout.base_num_experts):
        local_idx = synchronizer.base_to_local_expert.get(base_expert)
        if local_idx is None:
            continue
        src_rank = synchronizer.base_to_src_rank[base_expert]
        group = synchronizer.base_to_group[base_expert]
        for tensor, dim in ((experts.weight1, 1), (experts.weight2, 0)):
            local_slice = _expert_slice(tensor, local_idx, layout.num_local_experts, dim).contiguous()
            src_slice = local_slice.clone()
            torch.distributed.broadcast(src_slice, src=src_rank, group=group)
            torch.testing.assert_close(local_slice, src_slice)

    experts.weight1.main_grad = torch.ones_like(experts.weight1) * float(rank + 1)
    experts.weight2.main_grad = torch.ones_like(experts.weight2) * float(rank + 1)
    synchronizer.sync_grouped_gradients(experts)

    # Post-backward all-reduce uses sum semantics: every replica slice of the same base expert
    # sees the total gradient across all replicas.
    for base_expert in range(layout.base_num_experts):
        local_idx = synchronizer.base_to_local_expert.get(base_expert)
        if local_idx is None:
            continue
        src_rank = synchronizer.base_to_src_rank[base_expert]
        group = synchronizer.base_to_group[base_expert]
        for grad, dim in ((experts.weight1.main_grad, 1), (experts.weight2.main_grad, 0)):
            local_slice = _expert_slice(grad, local_idx, layout.num_local_experts, dim).contiguous()
            src_slice = local_slice.clone()
            torch.distributed.broadcast(src_slice, src=src_rank, group=group)
            torch.testing.assert_close(local_slice, src_slice)

    if rank == 0:
        print("DD correctness replica_sync ok")

    sequential_layout = build_expert_replica_layout(
        base_num_experts=world_size, ep_size=world_size, replica_factor=2
    )
    sequential_experts = torch.nn.ModuleList(
        [
            DummySequentialExpert(device, rank, local_idx)
            for local_idx in range(sequential_layout.num_local_experts)
        ]
    )
    sequential_synchronizer = ExpertReplicaSynchronizer(
        sequential_layout, torch.distributed.group.WORLD, sequential_layout.rank_to_logical[rank]
    )
    sequential_synchronizer.sync_sequential_initial_parameters(sequential_experts)
    sequential_synchronizer.sync_sequential_gradients(sequential_experts)

    for base_expert in range(sequential_layout.base_num_experts):
        local_idx = sequential_synchronizer.base_to_local_expert.get(base_expert)
        if local_idx is None:
            continue
        src_rank = sequential_synchronizer.base_to_src_rank[base_expert]
        group = sequential_synchronizer.base_to_group[base_expert]
        local_param = sequential_experts[local_idx].weight.data.contiguous()
        src_param = local_param.clone()
        torch.distributed.broadcast(src_param, src=src_rank, group=group)
        torch.testing.assert_close(local_param, src_param)
        local_grad = sequential_experts[local_idx].weight.main_grad.contiguous()
        src_grad = local_grad.clone()
        torch.distributed.broadcast(src_grad, src=src_rank, group=group)
        torch.testing.assert_close(local_grad, src_grad)

    if rank == 0:
        print("DD correctness sequential_replica_sync ok")

    te_grouped_experts = DummyTEGroupedExperts(
        sequential_layout.num_local_experts, device, rank
    )
    sequential_synchronizer.sync_te_grouped_initial_parameters(te_grouped_experts)
    sequential_synchronizer.sync_te_grouped_gradients(te_grouped_experts)
    for base_expert in range(sequential_layout.base_num_experts):
        local_idx = sequential_synchronizer.base_to_local_expert.get(base_expert)
        if local_idx is None:
            continue
        src_rank = sequential_synchronizer.base_to_src_rank[base_expert]
        group = sequential_synchronizer.base_to_group[base_expert]
        for module_name in ("linear_fc1", "linear_fc2"):
            param = getattr(getattr(te_grouped_experts, module_name), f"weight{local_idx}")
            src_param = param.data.clone()
            torch.distributed.broadcast(src_param, src=src_rank, group=group)
            torch.testing.assert_close(param.data, src_param)
            src_grad = param.main_grad.clone()
            torch.distributed.broadcast(src_grad, src=src_rank, group=group)
            torch.testing.assert_close(param.main_grad, src_grad)

    if rank == 0:
        print("DD correctness te_grouped_replica_sync ok")
    torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replica-sync", action="store_true")
    args = parser.parse_args()
    check_rank_dedup_plan()
    check_gpu_planner_preserves_topk()
    if args.replica_sync:
        check_replica_sync()


if __name__ == "__main__":
    main()

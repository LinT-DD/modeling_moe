# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import argparse
import os
import sys
from pathlib import Path

import numpy as np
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
    plan, local_maps, rank_probs = build_rank_dedup_plan(
        routing, probs, ep_size=2, num_local_experts=2, output_splits=torch.tensor([1, 2])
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
        sent, local_maps, rank_probs, 2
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


def _has_feasible_rank_cap(layout, total_expert_loads, max_rank_load):
    base_num_experts = layout.base_num_experts
    ep_size = len(layout.rank_to_logical)
    source = 0
    expert_offset = 1
    rank_offset = expert_offset + base_num_experts
    sink = rank_offset + ep_size
    graph = [[] for _ in range(sink + 1)]

    def add_edge(u, v, cap):
        graph[u].append([v, cap, len(graph[v])])
        graph[v].append([u, 0, len(graph[u]) - 1])

    total_load = int(total_expert_loads.sum())
    for expert, load in enumerate(total_expert_loads.tolist()):
        add_edge(source, expert_offset + expert, int(load))
        for logical_expert in layout.base_to_logical[expert]:
            rank = logical_expert // layout.num_local_experts
            add_edge(expert_offset + expert, rank_offset + rank, int(load))
    for rank in range(ep_size):
        add_edge(rank_offset + rank, sink, int(max_rank_load))

    flow = 0
    while True:
        parent = [None] * len(graph)
        parent[source] = (-1, -1)
        queue = [source]
        for u in queue:
            for edge_idx, (v, cap, _) in enumerate(graph[u]):
                if cap > 0 and parent[v] is None:
                    parent[v] = (u, edge_idx)
                    queue.append(v)
                    if v == sink:
                        break
            if parent[sink] is not None:
                break
        if parent[sink] is None:
            return flow == total_load
        pushed = total_load - flow
        v = sink
        while v != source:
            u, edge_idx = parent[v]
            pushed = min(pushed, graph[u][edge_idx][1])
            v = u
        v = sink
        while v != source:
            u, edge_idx = parent[v]
            rev = graph[u][edge_idx][2]
            graph[u][edge_idx][1] -= pushed
            graph[v][rev][1] += pushed
            v = u
        flow += pushed


def _sample_fake_loads(rng, num_experts, pattern):
    if pattern == "uniform":
        return rng.poisson(64, size=num_experts).astype(np.int64)
    if pattern == "small":
        return rng.poisson(16, size=num_experts).astype(np.int64)
    if pattern == "hot":
        loads = rng.poisson(24, size=num_experts).astype(np.int64)
        hot_count = max(1, min(num_experts // 8, 8))
        hot = rng.choice(num_experts, size=hot_count, replace=False)
        loads[hot] += rng.integers(128, 1024, size=hot_count)
        return loads
    loads = rng.poisson(8, size=num_experts).astype(np.int64)
    loads[int(rng.integers(0, num_experts))] += int(rng.integers(512, 4096))
    return loads


def check_fake_ep_load_only_planner(trials: int, seed: int):
    rng = np.random.default_rng(seed)
    configs = [(8, 64, 2)]
    for _ in range(trials):
        ep_size = int(rng.choice([2, 4, 8]))
        experts_per_rank = int(rng.choice([1, 2, 4, 8]))
        num_experts = ep_size * experts_per_rank
        replica_factor = int(rng.integers(1, ep_size + 1))
        configs.append((ep_size, num_experts, replica_factor))

    checked = 0
    max_observed_imbalance = 0
    for ep_size, num_experts, replica_factor in configs:
        layout = build_expert_replica_layout(num_experts, ep_size, replica_factor)
        planner = ExpertGPUPlanner(
            layout, mode="load_only", dispatch_alpha=0.0, dispatch_beta=0.0, comp_coeff=1.0
        )
        if not hasattr(planner, "_solve_load_only_replica_quotas"):
            print("DD correctness fake_ep_load_only skipped: planner has no quota solver helper")
            return
        for pattern in ("uniform", "small", "hot", "single_hot"):
            loads = _sample_fake_loads(rng, num_experts, pattern)
            quota, rank_loads = planner._solve_load_only_replica_quotas(loads, ep_size)
            assert int(quota.sum()) == int(loads.sum())
            assert np.array_equal(quota.sum(axis=1), loads)
            assert np.array_equal(quota.sum(axis=0), rank_loads)
            for expert in range(num_experts):
                legal_ranks = {
                    logical_expert // layout.num_local_experts
                    for logical_expert in layout.base_to_logical[expert]
                }
                for rank in range(ep_size):
                    if rank not in legal_ranks:
                        assert int(quota[expert, rank]) == 0
            max_rank_load = int(rank_loads.max())
            if max_rank_load > 0:
                assert not _has_feasible_rank_cap(layout, loads, max_rank_load - 1)
            max_observed_imbalance = max(
                max_observed_imbalance, int(rank_loads.max() - rank_loads.min())
            )
            checked += 1
    print(
        "DD correctness fake_ep_load_only ok "
        f"cases={checked} seed={seed} max_observed_imbalance={max_observed_imbalance}"
    )


class DummyExperts:
    def __init__(self, num_local_experts: int, device: torch.device, rank: int):
        self.num_local_experts = num_local_experts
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
        self.weight.grad = torch.full_like(self.weight, float(rank + local_idx + 1))


class DummyTEGroupedExperts(torch.nn.Module):
    def __init__(self, num_local_experts: int, device: torch.device, rank: int):
        super().__init__()
        self.num_local_experts = num_local_experts
        self.linear_fc1 = torch.nn.Module()
        self.linear_fc2 = torch.nn.Module()
        for local_idx in range(num_local_experts):
            weight1 = torch.nn.Parameter(
                torch.full((4, 4), float(rank * 100 + local_idx), device=device)
            )
            weight2 = torch.nn.Parameter(
                torch.full((4, 4), float(rank * 1000 + local_idx), device=device)
            )
            weight1.grad = torch.full_like(weight1, float(rank + local_idx + 1))
            weight2.grad = torch.full_like(weight2, float(rank + local_idx + 2))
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

    # After initialization sync, every base expert shard must match its canonical replica.
    for base_expert in range(layout.base_num_experts):
        local_idx = synchronizer.base_to_local_expert.get(base_expert)
        if local_idx is None:
            continue
        src_rank = synchronizer.base_to_src_rank[base_expert]
        group = synchronizer.base_to_group[base_expert]
        for param in synchronizer._get_expert_params(experts, local_idx):
            src_param = param.detach().clone()
            torch.distributed.broadcast(src_param, src=src_rank, group=group)
            torch.testing.assert_close(param.detach(), src_param)

    experts.weight1.grad = torch.ones_like(experts.weight1) * float(rank + 1)
    experts.weight2.grad = torch.ones_like(experts.weight2) * float(rank + 1)
    synchronizer.sync_grouped_gradients(experts)

    # Post-backward all-reduce uses sum semantics: every replica shard of the same base expert
    # sees the total gradient across all replicas.
    for base_expert in range(layout.base_num_experts):
        local_idx = synchronizer.base_to_local_expert.get(base_expert)
        if local_idx is None:
            continue
        src_rank = synchronizer.base_to_src_rank[base_expert]
        group = synchronizer.base_to_group[base_expert]
        for grad in synchronizer._get_expert_grads(experts, local_idx):
            src_grad = grad.detach().clone()
            torch.distributed.broadcast(src_grad, src=src_rank, group=group)
            torch.testing.assert_close(grad.detach(), src_grad)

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
        local_grad = sequential_experts[local_idx].weight.grad.contiguous()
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
            src_grad = param.grad.clone()
            torch.distributed.broadcast(src_grad, src=src_rank, group=group)
            torch.testing.assert_close(param.grad, src_grad)

    if rank == 0:
        print("DD correctness te_grouped_replica_sync ok")
    torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replica-sync", action="store_true")
    parser.add_argument("--fake-ep-trials", type=int, default=24)
    parser.add_argument("--fake-ep-seed", type=int, default=1234)
    args = parser.parse_args()
    check_rank_dedup_plan()
    check_gpu_planner_preserves_topk()
    if args.fake_ep_trials > 0:
        check_fake_ep_load_only_planner(args.fake_ep_trials, args.fake_ep_seed)
    if args.replica_sync:
        check_replica_sync()


if __name__ == "__main__":
    main()

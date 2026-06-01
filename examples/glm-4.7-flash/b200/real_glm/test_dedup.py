#!/usr/bin/env python3
"""
正确的 Rank Dedup 效果分析

核心思路：
  - 无 dedup (expert-level dispatch): 每个 token 按它被路由到的每个专家各发一份
    → 通信量 = sum of token-expert pairs = routing_map.sum()
  - 有 dedup (rank-level dispatch): 同一个 token 发往同一个 rank 只发一份，附带 local expert bitmap
    → 通信量 = sum of (rank, token) pairs = rank_routing_map.sum()

  Dedup 节省的是：同一个 token 被路由到同一 rank 上的多个专家时，合并为一次发送。

  之前的分析错误地把 "本地 token 数 (512)" 和 "全局 (rank,token) 对数 (1751)" 比较，
  这是拿苹果比橘子。正确做法是比较 expert-level 和 rank-level 的通信量。
"""

import torch
import numpy as np

def analyze_dedup(num_tokens=512, ep_size=8, num_local_experts=8, topk=4, seed=42):
    """分析 dedup 效果，返回详细统计。"""

    # 模拟 routing_map: [num_tokens, ep_size * num_local_experts]
    routing_map = torch.zeros(num_tokens, ep_size * num_local_experts, dtype=torch.bool)
    probs = torch.zeros(num_tokens, ep_size * num_local_experts, dtype=torch.float32)
    torch.manual_seed(seed)
    for i in range(num_tokens):
        expert_ids = torch.randperm(ep_size * num_local_experts)[:topk]
        routing_map[i, expert_ids] = True
        probs[i, expert_ids] = torch.rand(topk)

    # reshape: [num_tokens, ep_size, num_local_experts]
    rank_local_routing_map = routing_map.view(num_tokens, ep_size, num_local_experts)
    rank_local_probs = probs.view(num_tokens, ep_size, num_local_experts)

    # rank_routing_map: [num_tokens, ep_size] — 每个 token 是否路由到每个 rank
    rank_routing_map = rank_local_routing_map.any(dim=2)

    # ============ 全局统计 ============
    # 无 dedup: token-expert 对数 (每个专家各发一份)
    expert_level_total = int(routing_map.sum().item())
    # 有 dedup: (rank, token) 对数 (同一 rank 只发一份)
    rank_level_total = int(rank_routing_map.sum().item())
    global_saved = expert_level_total - rank_level_total
    global_saved_pct = global_saved / expert_level_total * 100 if expert_level_total > 0 else 0

    # ============ Per-rank 统计 ============
    # 无 dedup: 每个 rank 需要接收的 token-expert 对数
    # rank_local_routing_map: [num_tokens, ep_size, num_local_experts]
    # 对每个 rank，求和所有 token 在该 rank 上的专家数
    per_rank_expert_pairs = rank_local_routing_map.sum(dim=(0, 2)).long()  # [ep_size]
    # 有 dedup: 每个 rank 需要接收的唯一 token 数
    per_rank_unique_tokens = rank_routing_map.sum(dim=0).long()  # [ep_size]

    per_rank_saved = per_rank_expert_pairs - per_rank_unique_tokens
    per_rank_saved_pct = (per_rank_saved.float() / per_rank_expert_pairs.float().clamp(min=1)) * 100

    # ============ 每个 token 路由到多少个 rank ============
    tokens_ranks_count = rank_routing_map.sum(dim=1)  # [num_tokens]
    # 每个 token 在每个 rank 上路由到多少个专家
    experts_per_rank_per_token = rank_local_routing_map.sum(dim=2)  # [num_tokens, ep_size]

    return {
        'num_tokens': num_tokens,
        'ep_size': ep_size,
        'num_local_experts': num_local_experts,
        'topk': topk,
        'expert_level_total': expert_level_total,
        'rank_level_total': rank_level_total,
        'global_saved': global_saved,
        'global_saved_pct': global_saved_pct,
        'per_rank_expert_pairs': per_rank_expert_pairs,
        'per_rank_unique_tokens': per_rank_unique_tokens,
        'per_rank_saved': per_rank_saved,
        'per_rank_saved_pct': per_rank_saved_pct,
        'tokens_ranks_count': tokens_ranks_count,
        'experts_per_rank_per_token': experts_per_rank_per_token,
    }


def print_analysis(result):
    """打印分析结果。"""
    print("=" * 70)
    print("Rank Dedup 效果分析（正确的度量方式）")
    print("=" * 70)

    print(f"\n配置: num_tokens={result['num_tokens']}, ep_size={result['ep_size']}, "
          f"num_local_experts={result['num_local_experts']}, topk={result['topk']}")

    # ── 全局对比 ──
    print(f"\n{'─' * 70}")
    print("1. 全局通信量对比")
    print(f"{'─' * 70}")
    print(f"  无 dedup (expert-level):  {result['expert_level_total']:>6d}  token-expert 对")
    print(f"  有 dedup (rank-level):    {result['rank_level_total']:>6d}  rank-token 对")
    print(f"  节省:                     {result['global_saved']:>6d}  ({result['global_saved_pct']:.1f}%)")

    # ── 之前错误的对比 ──
    print(f"\n{'─' * 70}")
    print("2. 之前错误对比的纠正")
    print(f"{'─' * 70}")
    print(f"  ❌ 之前: 本地 token 数 ({result['num_tokens']}) vs dedup 后 ({result['rank_level_total']})")
    print(f"     → 得出 dedup 增加 242% 的错误结论")
    print(f"  ✅ 正确: expert-level ({result['expert_level_total']}) vs rank-level ({result['rank_level_total']})")
    print(f"     → dedup 实际节省 {result['global_saved_pct']:.1f}%")

    # ── Per-rank 对比 ──
    print(f"\n{'─' * 70}")
    print("3. Per-rank 通信量对比 (核心指标)")
    print(f"{'─' * 70}")
    print(f"  {'Rank':>6s}  {'Expert-level':>13s}  {'Rank-level':>11s}  {'节省':>6s}  {'节省%':>7s}")
    print(f"  {'─'*6}  {'─'*13}  {'─'*11}  {'─'*6}  {'─'*7}")
    for r in range(result['ep_size']):
        ep = result['per_rank_expert_pairs'][r].item()
        rk = result['per_rank_unique_tokens'][r].item()
        sv = result['per_rank_saved'][r].item()
        sv_pct = result['per_rank_saved_pct'][r].item()
        print(f"  {r:>6d}  {ep:>13d}  {rk:>11d}  {sv:>6d}  {sv_pct:>6.1f}%")

    total_ep = result['per_rank_expert_pairs'].sum().item()
    total_rk = result['per_rank_unique_tokens'].sum().item()
    total_sv = total_ep - total_rk
    total_pct = total_sv / total_ep * 100 if total_ep > 0 else 0
    print(f"  {'─'*6}  {'─'*13}  {'─'*11}  {'─'*6}  {'─'*7}")
    print(f"  {'Total':>6s}  {total_ep:>13d}  {total_rk:>11d}  {total_sv:>6d}  {total_pct:>6.1f}%")

    # ── Token 分布统计 ──
    print(f"\n{'─' * 70}")
    print("4. 每个 token 路由到的 rank 数量分布")
    print(f"{'─' * 70}")
    tokens_ranks = result['tokens_ranks_count']
    for n_ranks in range(1, result['ep_size'] + 1):
        count = (tokens_ranks == n_ranks).sum().item()
        if count > 0:
            pct = count / result['num_tokens'] * 100
            print(f"  路由到 {n_ranks} 个 rank: {count:>4d} tokens ({pct:.1f}%)")
    print(f"  平均: {tokens_ranks.float().mean().item():.2f} ranks/token")

    # ── 同 rank 多专家统计 (dedup 的直接来源) ──
    print(f"\n{'─' * 70}")
    print("5. 同一 rank 上的多专家合并机会 (dedup 的直接来源)")
    print(f"{'─' * 70}")
    # 对于每个 (token, rank) 对，该 token 在该 rank 上路由到了几个专家
    epr = result['experts_per_rank_per_token']  # [num_tokens, ep_size]
    # 只看实际有路由的 (token, rank) 对
    active_mask = epr > 0
    active_counts = epr[active_mask]

    for n_experts in range(1, result['num_local_experts'] + 1):
        count = (active_counts == n_experts).sum().item()
        if count > 0:
            pct = count / active_counts.numel() * 100
            print(f"  1 个 rank 上路由到 {n_experts} 个专家: {count:>5d} 次 ({pct:.1f}%)")
    print(f"  平均: {active_counts.float().mean().item():.2f} experts/rank-token 对")

    # dedup 节省来自：那些 1 个 rank 上有 >1 个专家的 (token,rank) 对
    # 比如一个 token 在 rank 3 上路由到 2 个专家，expert-level 发 2 份，rank-level 发 1 份，省 1 份
    multi_expert_pairs = (active_counts > 1).sum().item()
    print(f"\n  有多专家合并机会的 (token,rank) 对: {multi_expert_pairs} / {active_counts.numel()} "
          f"({multi_expert_pairs / active_counts.numel() * 100:.1f}%)")

    # ── 结论 ──
    print(f"\n{'─' * 70}")
    print("6. 结论")
    print(f"{'─' * 70}")
    if result['global_saved_pct'] > 0:
        print(f"  ✅ Dedup 有效: 节省了 {result['global_saved_pct']:.1f}% 通信量")
        print(f"     原因: topk={result['topk']} 个专家分布在 ~{tokens_ranks.float().mean().item():.1f} 个 rank 上，")
        print(f"     平均每个 rank-token 对上有 {active_counts.float().mean().item():.2f} 个专家，")
        print(f"     合并后每个 rank-token 对只发 1 份 hidden state。")
    else:
        print(f"  ❌ Dedup 无效果")
        print(f"     原因: 每个 token 的 topk 个专家恰好分布在不同 rank 上，没有合并机会。")

    print()


def sweep_configs():
    """扫描不同配置下的 dedup 效果。"""
    print("\n" + "=" * 70)
    print("不同配置下的 Dedup 效果扫描")
    print("=" * 70)

    configs = [
        # (num_tokens, ep_size, num_local_experts, topk, description)
        (512, 8, 8, 4, "当前配置 (512 tokens, ep=8, 64 experts, topk=4)"),
        (512, 8, 8, 2, "topk=2"),
        (512, 8, 8, 1, "topk=1 (dedup 无意义)"),
        (512, 4, 16, 4, "ep=4, 每rank 16专家"),
        (512, 2, 32, 4, "ep=2, 每rank 32专家"),
        (512, 8, 8, 8, "topk=8 (极端)"),
        (2048, 8, 8, 4, "更大batch (2048 tokens)"),
        (512, 8, 8, 4, "seed=0", ),
    ]

    print(f"\n{'配置':<45s} {'Expert-level':>12s} {'Rank-level':>11s} {'节省':>8s} {'节省%':>7s}")
    print(f"{'─'*45} {'─'*12} {'─'*11} {'─'*8} {'─'*7}")

    for i, cfg in enumerate(configs):
        if len(cfg) == 5:
            num_tokens, ep_size, num_local_experts, topk, desc = cfg
            seed = 42
        else:
            num_tokens, ep_size, num_local_experts, topk, desc, seed = cfg

        result = analyze_dedup(num_tokens, ep_size, num_local_experts, topk, seed=seed)
        print(f"  {desc:<43s} {result['expert_level_total']:>12d} {result['rank_level_total']:>11d} "
              f"{result['global_saved']:>8d} {result['global_saved_pct']:>6.1f}%")

    print()


if __name__ == "__main__":
    # 主分析：当前配置
    result = analyze_dedup(num_tokens=512, ep_size=8, num_local_experts=8, topk=4, seed=42)
    print_analysis(result)

    # 扫描不同配置
    sweep_configs()

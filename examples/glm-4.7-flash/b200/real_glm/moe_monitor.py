#!/usr/bin/env python3
"""
MoE Monitor - 插入到 Megatron 代码中用于监控性能
"""

import torch
import torch.distributed as dist
import time
from collections import defaultdict
import os

class MoEMonitor:
    """MoE 性能监控器"""

    def __init__(self, enabled=True):
        self.enabled = enabled and dist.is_initialized()
        self.rank = dist.get_rank() if self.enabled else 0
        self.world_size = dist.get_world_size() if self.enabled else 1

        # 统计信息
        self.dedup_stats = {
            'dispatch_tokens': 0,      # 分发前的 token 数
            'sent_tokens': 0,          # 实际发送的 token 数 (dedup 后)
            'recv_tokens': 0,          # 接收的 token 数
            'restored_tokens': 0,      # 恢复后的 token 数
        }

        self.expert_loads = defaultdict(lambda: defaultdict(int))
        self.layer_times = defaultdict(list)
        self.comm_times = defaultdict(list)

        # 时间记录
        self._timers = {}
        self._start_times = {}

        # 创建监控目录
        self.monitor_dir = os.environ.get('MOE_MONITOR_DIR', '/tmp/moe_monitor')
        if self.enabled and self.rank == 0:
            os.makedirs(self.monitor_dir, exist_ok=True)

    def start_timer(self, name: str):
        """开始计时"""
        if not self.enabled:
            return
        self._start_times[name] = time.time()

    def end_timer(self, name: str):
        """结束计时并记录"""
        if not self.enabled or name not in self._start_times:
            return None

        elapsed = (time.time() - self._start_times[name]) * 1000  # 转换为毫秒
        self.layer_times[name].append(elapsed)
        del self._start_times[name]
        return elapsed

    def record_dedup(self, dispatch_tokens: int, sent_tokens: int):
        """记录 dedup 统计"""
        if not self.enabled:
            return

        self.dedup_stats['dispatch_tokens'] += dispatch_tokens
        self.dedup_stats['sent_tokens'] += sent_tokens

        # 同步所有 rank 的统计
        if self.world_size > 1:
            tensor = torch.tensor([dispatch_tokens, sent_tokens], dtype=torch.long, device='cuda')
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            if self.rank == 0:
                self.dedup_stats['dispatch_tokens'] = tensor[0].item()
                self.dedup_stats['sent_tokens'] = tensor[1].item()

    def record_expert_load(self, layer_idx: int, expert_ids: torch.Tensor):
        """记录专家负载"""
        if not self.enabled or expert_ids.numel() == 0:
            return

        unique_experts, counts = torch.unique(expert_ids, return_counts=True)
        for exp_id, count in zip(unique_experts, counts):
            self.expert_loads[f"layer_{layer_idx}"][f"expert_{exp_id.item()}"] += count.item()

    def get_dedup_ratio(self) -> float:
        """获取 dedup 比率"""
        if self.dedup_stats['dispatch_tokens'] == 0:
            return 0.0
        return 1.0 - (self.dedup_stats['sent_tokens'] / self.dedup_stats['dispatch_tokens'])

    def print_summary(self):
        """打印汇总信息"""
        if not self.enabled or self.rank != 0:
            return

        print("\n" + "="*70)
        print("MoE Performance Summary")
        print("="*70)

        # Dedup 统计
        print("\n[1] Dedup Statistics:")
        dispatch = self.dedup_stats['dispatch_tokens']
        sent = self.dedup_stats['sent_tokens']
        if dispatch > 0:
            ratio = (dispatch - sent) / dispatch * 100
            print(f"  Dispatch tokens (all ranks): {dispatch:,}")
            print(f"  Sent tokens (after dedup):   {sent:,}")
            print(f"  Reduction:                   {dispatch - sent:,} ({ratio:.2f}%)")
        else:
            print("  No dedup data recorded")

        # 专家负载
        print("\n[2] Expert Load Distribution (per layer):")
        for layer_name in sorted(self.expert_loads.keys()):
            experts = self.expert_loads[layer_name]
            loads = list(experts.values())
            if loads:
                print(f"  {layer_name}:")
                print(f"    Min: {min(loads):,}  Max: {max(loads):,}  Avg: {sum(loads)/len(loads):,.1f}")

                # 计算负载均衡度 (标准差 / 均值)
                avg = sum(loads) / len(loads)
                std = (sum((x - avg)**2 for x in loads) / len(loads)) ** 0.5
                cv = std / avg if avg > 0 else 0
                print(f"    Load imbalance (CV): {cv:.3f}")

        # 时间统计
        print("\n[3] Operation Timing (ms):")
        # 按类型分组
        op_types = defaultdict(list)
        for name, times in self.layer_times.items():
            if times:
                op_type = name.split('_')[0] if '_' in name else name
                op_types[op_type].extend(times)

        for op_type, times in sorted(op_types.items()):
            if times:
                avg = sum(times) / len(times)
                print(f"  {op_type:30s}: avg={avg:8.2f}ms, count={len(times):4d}")

        print("="*70 + "\n")

    def save_to_file(self, filename: str = None):
        """保存统计到文件"""
        if not self.enabled:
            return

        if filename is None:
            filename = f"{self.monitor_dir}/moe_stats_rank{self.rank}.txt"

        with open(filename, 'w') as f:
            f.write(f"Rank {self.rank} MoE Stats\n")
            f.write("="*50 + "\n\n")

            f.write("Dedup Stats:\n")
            for k, v in self.dedup_stats.items():
                f.write(f"  {k}: {v:,}\n")

            f.write("\nExpert Loads:\n")
            for layer_name, experts in sorted(self.expert_loads.items()):
                f.write(f"  {layer_name}:\n")
                for exp_name, count in sorted(experts.items()):
                    f.write(f"    {exp_name}: {count:,}\n")

            f.write("\nTiming:\n")
            for name, times in sorted(self.layer_times.items()):
                if times:
                    avg = sum(times) / len(times)
                    f.write(f"  {name}: avg={avg:.2f}ms, count={len(times)}\n")

        print(f"[Rank {self.rank}] Stats saved to {filename}")


# 全局监控器实例
_monitor = None

def get_monitor() -> MoEMonitor:
    """获取全局监控器"""
    global _monitor
    if _monitor is None:
        _monitor = MoEMonitor(enabled=os.environ.get('MOE_MONITOR', '0') == '1')
    return _monitor


# ============== 便捷函数 ==============

def monitor_dedup(dispatch_tokens: int, sent_tokens: int):
    """记录 dedup 统计"""
    get_monitor().record_dedup(dispatch_tokens, sent_tokens)

def monitor_expert_load(layer_idx: int, expert_ids: torch.Tensor):
    """记录专家负载"""
    get_monitor().record_expert_load(layer_idx, expert_ids)

def monitor_start(name: str):
    """开始计时"""
    get_monitor().start_timer(name)

def monitor_end(name: str):
    """结束计时"""
    return get_monitor().end_timer(name)

def print_monitor_summary():
    """打印监控汇总"""
    get_monitor().print_summary()

def save_monitor_stats():
    """保存监控统计"""
    get_monitor().save_to_file()
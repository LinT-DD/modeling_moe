#!/usr/bin/env python3
"""
MoE Dedup and Performance Monitor
==================================
这个脚本可以插入到 Megatron 的 MoE 代码中来监控：
1. Dedup 效果 - 追踪实际发送的 token 数量
2. 专家负载分配 - 每个专家处理的 token 数量
3. 通信时间 - All-to-All 通信耗时

使用方法：
1. 设置环境变量: export MOE_DEBUG=1
2. 运行训练脚本
3. 查看 /tmp/moe_debug_rank*.txt 文件
"""

import os
import torch
import torch.distributed as dist
import time
from collections import defaultdict
from datetime import datetime

# 是否启用监控
MOE_DEBUG = os.environ.get('MOE_DEBUG', '0') == '1'

class MoEDebugMonitor:
    """MoE 调试监控器"""

    def __init__(self):
        if not MOE_DEBUG:
            self.enabled = False
            return

        self.enabled = True
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

        # 统计
        self.stats = {
            'dispatch_batch_count': 0,
            'total_original_tokens': 0,
            'total_sent_tokens': 0,
            'total_recv_tokens': 0,
            'dedup_savings': 0.0,
            'expert_loads': defaultdict(lambda: defaultdict(int)),
            'layer_forward_times': defaultdict(list),
            'comm_times': defaultdict(list),
            'alltoall_send_times': [],
            'alltoall_recv_times': [],
        }

        self._timer_stack = []

        # 输出文件
        self.output_file = f"/tmp/moe_debug_rank{self.rank}.txt"
        self._init_output()

    def _init_output(self):
        """初始化输出文件"""
        if self.enabled and self.rank == 0:
            with open(self.output_file, 'w') as f:
                f.write(f"MoE Debug Monitor - Started at {datetime.now()}\n")
                f.write("="*70 + "\n\n")

    def log(self, msg: str):
        """写入日志"""
        if not self.enabled:
            return
        with open(self.output_file, 'a') as f:
            f.write(f"[{datetime.now().strftime('%H:%M:%S.%f')}] {msg}\n")

    def record_dispatch(self, original_count: int, sent_count: int, recv_count: int):
        """记录分发统计"""
        if not self.enabled:
            return

        self.stats['dispatch_batch_count'] += 1
        self.stats['total_original_tokens'] += original_count
        self.stats['total_sent_tokens'] += sent_count
        self.stats['total_recv_tokens'] += recv_count

        if original_count > 0:
            saving = (original_count - sent_count) / original_count * 100
            self.stats['dedup_savings'] = (
                self.stats['dedup_savings'] * 0.99 + saving * 0.01
            )  # 移动平均

        if self.stats['dispatch_batch_count'] % 10 == 0:
            self.log(f"Dispatch batch #{self.stats['dispatch_batch_count']}: "
                    f"original={original_count}, sent={sent_count}, recv={recv_count}, "
                    f"saving={saving:.1f}%")

    def record_expert_load(self, layer_idx: int, expert_ids: torch.Tensor):
        """记录专家负载"""
        if not self.enabled or expert_ids.numel() == 0:
            return

        unique, counts = torch.unique(expert_ids, return_counts=True)
        for exp_id, count in zip(unique, counts):
            self.stats['expert_loads'][f"layer_{layer_idx}"][f"expert_{exp_id.item()}"] += count.item()

    def record_comm_time(self, op: str, duration_ms: float):
        """记录通信时间"""
        if not self.enabled:
            return
        self.stats['comm_times'][op].append(duration_ms)

    def record_forward_time(self, layer_idx: int, op: str, duration_ms: float):
        """记录前向时间"""
        if not self.enabled:
            return
        self.stats['layer_forward_times'][f"layer_{layer_idx}_{op}"].append(duration_ms)

    def print_summary(self):
        """打印汇总"""
        if not self.enabled or self.rank != 0:
            return

        self.log("\n" + "="*70)
        self.log("MoE DEBUG SUMMARY")
        self.log("="*70)

        # Dedup 统计
        self.log("\n[DEDUP STATS]")
        orig = self.stats['total_original_tokens']
        sent = self.stats['total_sent_tokens']
        recv = self.stats['total_recv_tokens']

        if orig > 0:
            reduction = (orig - sent) / orig * 100
            self.log(f"  Total original tokens: {orig:,}")
            self.log(f"  Total sent tokens:     {sent:,}")
            self.log(f"  Total recv tokens:     {recv:,}")
            self.log(f"  Reduction:             {reduction:.2f}%")
            self.log(f"  Avg dedup savings:     {self.stats['dedup_savings']:.2f}%")
        else:
            self.log("  No dispatch data recorded")

        # 专家负载
        self.log("\n[EXPERT LOAD]")
        for layer_name in sorted(self.stats['expert_loads'].keys()):
            experts = self.stats['expert_loads'][layer_name]
            loads = list(experts.values())
            if loads:
                avg = sum(loads) / len(loads)
                std = (sum((x - avg)**2 for x in loads) / len(loads)) ** 0.5
                cv = std / avg if avg > 0 else 0
                self.log(f"  {layer_name}:")
                self.log(f"    Min={min(loads):,}, Max={max(loads):,}, Avg={avg:,.0f}, CV={cv:.3f}")

        # 时间统计
        self.log("\n[COMMUNICATION TIME]")
        for op, times in sorted(self.stats['comm_times'].items()):
            if times:
                avg = sum(times) / len(times)
                self.log(f"  {op:30s}: avg={avg:8.2f}ms, count={len(times):4d}")

        self.log("\n[LAYER FORWARD TIME]")
        layers = defaultdict(dict)
        for key, times in self.stats['layer_forward_times'].items():
            parts = key.split('_')
            layer_idx = int(parts[1])
            op_name = '_'.join(parts[2:])
            layers[layer_idx][op_name] = sum(times) / len(times) if times else 0

        for layer_idx in sorted(layers.keys()):
            self.log(f"  Layer {layer_idx}:")
            for op_name, avg_time in sorted(layers[layer_idx].items()):
                self.log(f"    {op_name:30s}: {avg_time:.2f}ms")

        self.log("="*70 + "\n")

# 全局实例
_monitor = None

def get_monitor() -> MoEDebugMonitor:
    """获取监控器"""
    global _monitor
    if _monitor is None and MOE_DEBUG:
        _monitor = MoEDebugMonitor()
    return _monitor


# ============== 便捷函数 ==============

def log_dispatch(original: int, sent: int, recv: int):
    """记录分发"""
    m = get_monitor()
    if m.enabled:
        m.record_dispatch(original, sent, recv)

def log_expert_load(layer_idx: int, expert_ids: torch.Tensor):
    """记录专家负载"""
    m = get_monitor()
    if m.enabled:
        m.record_expert_load(layer_idx, expert_ids)

def log_comm(op: str, duration_ms: float):
    """记录通信时间"""
    m = get_monitor()
    if m.enabled:
        m.record_comm_time(op, duration_ms)

def log_forward(layer_idx: int, op: str, duration_ms: float):
    """记录前向时间"""
    m = get_monitor()
    if m.enabled:
        m.record_forward_time(layer_idx, op, duration_ms)

def print_summary():
    """打印汇总"""
    m = get_monitor()
    if m.enabled:
        m.print_summary()


# ============== 插入代码示例 ==============

# 在 megatron/core/transformer/moe/token_dispatcher.py 中找到以下位置插入：

INSERT_CODE_EXAMPLE = '''
# ===== 在 token_dispatcher.py 文件顶部添加 =====
import os
MOE_DEBUG = os.environ.get('MOE_DEBUG', '0') == '1'
if MOE_DEBUG:
    from examples.glm-4.7-flash.real_glm.insert_moe_monitor import log_dispatch, log_expert_load, log_comm, log_forward

# ===== 在 dispatch 方法中插入 (约第 300 行) =====
# 在 tokens_per_expert = self.local_map.sum(dim=0).long().cpu() 之后添加:
if MOE_DEBUG:
    log_dispatch(
        original_count=hidden_states.shape[0],
        sent_count=tokens_per_expert.sum().item(),
        recv_count=-1  # 未知
    )
    log_expert_load(layer_idx, self.local_expert_indices[0] + torch.arange(len(tokens_per_expert)).cuda())

# ===== 在 combine_postprocess 方法中插入 (约第 1100 行) =====
# 在 output = unpermute(...) 之后添加:
if MOE_DEBUG:
    log_dispatch(
        original_count=-1,  # 未知
        sent_count=-1,  # 未知
        recv_count=output.shape[0]
    )

# ===== 在 alltoall 通信处插入 =====
# 在 torch.distributed.all_to_all 之前和之后添加计时
if MOE_DEBUG:
    start_time = time.time()
    # ... original all_to_all code ...
    elapsed = (time.time() - start_time) * 1000
    log_comm('all_to_all', elapsed)
'''

if __name__ == "__main__":
    print("MoE Debug Monitor")
    print("="*60)
    print("\n使用方法:")
    print("1. 设置环境变量: export MOE_DEBUG=1")
    print("2. 在 token_dispatcher.py 中插入监控代码")
    print("\n插入代码示例:")
    print(INSERT_CODE_EXAMPLE)
    print("\n输出文件: /tmp/moe_debug_rank*.txt")
    print("="*60)
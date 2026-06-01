#!/usr/bin/env python3
"""
MoE Performance Profiler
用于分析：
1. Dedup 效果 - 追踪发送的 token 数量
2. 专家负载分配
3. 每层操作的时间
"""

import os
import torch
import torch.distributed as dist
from collections import defaultdict
import json
from datetime import datetime

# 全局统计变量
STATS = {
    'dedup': {
        'original_tokens': 0,
        'after_dedup_tokens': 0,
        'total_saved': 0,
    },
    'expert_loads': defaultdict(list),
    'layer_times': defaultdict(list),
    'comm_times': defaultdict(list),
}

def reset_stats():
    """重置统计信息"""
    global STATS
    STATS = {
        'dedup': {
            'original_tokens': 0,
            'after_dedup_tokens': 0,
            'total_saved': 0,
        },
        'expert_loads': defaultdict(list),
        'layer_times': defaultdict(list),
        'comm_times': defaultdict(list),
    }

def get_rank():
    """获取当前 rank"""
    if dist.is_initialized():
        return dist.get_rank()
    return 0

def record_dedup_stats(original_tokens: int, after_dedup_tokens: int):
    """记录 dedup 统计信息"""
    STATS['dedup']['original_tokens'] += original_tokens
    STATS['dedup']['after_dedup_tokens'] += after_dedup_tokens
    STATS['dedup']['total_saved'] += (original_tokens - after_dedup_tokens)

def record_expert_loads(layer_idx: int, expert_ids: torch.Tensor, num_tokens: int):
    """记录专家负载"""
    if expert_ids.numel() > 0:
        unique_experts = torch.unique(expert_ids)
        for exp_id in unique_experts:
            STATS['expert_loads'][f"layer_{layer_idx}_expert_{exp_id.item()}"].append(
                (expert_ids == exp_id).sum().item()
            )

def record_layer_time(layer_idx: int, op_name: str, duration_ms: float):
    """记录层操作时间"""
    STATS['layer_times'][f"layer_{layer_idx}_{op_name}"].append(duration_ms)

def record_comm_time(op_name: str, duration_ms: float):
    """记录通信时间"""
    STATS['comm_times'][op_name].append(duration_ms)

def print_dedup_summary():
    """打印 dedup 汇总"""
    rank = get_rank()
    if rank == 0:
        print("\n" + "="*60)
        print("DEDUP SUMMARY")
        print("="*60)
        original = STATS['dedup']['original_tokens']
        after = STATS['dedup']['after_dedup_tokens']
        saved = STATS['dedup']['total_saved']

        if original > 0:
            reduction_pct = (saved / original) * 100
            print(f"Original tokens (all ranks): {original}")
            print(f"After dedup (all ranks):     {after}")
            print(f"Tokens saved:                {saved} ({reduction_pct:.2f}%)")
        else:
            print("No dedup data recorded")
        print("="*60 + "\n")

def print_expert_load_summary():
    """打印专家负载汇总"""
    rank = get_rank()
    if rank == 0:
        print("\n" + "="*60)
        print("EXPERT LOAD SUMMARY")
        print("="*60)

        # 按层分组
        layers = defaultdict(dict)
        for key, values in STATS['expert_loads'].items():
            parts = key.split('_')
            layer_idx = int(parts[1])
            expert_id = int(parts[3])
            avg_load = sum(values) / len(values) if values else 0
            layers[layer_idx][expert_id] = avg_load

        for layer_idx in sorted(layers.keys()):
            experts = layers[layer_idx]
            print(f"\nLayer {layer_idx}:")
            loads = list(experts.values())
            if loads:
                print(f"  Min:  {min(loads):.1f}")
                print(f"  Max:  {max(loads):.1f}")
                print(f"  Avg:  {sum(loads)/len(loads):.1f}")
                print(f"  Std:  {(sum((x - sum(loads)/len(loads))**2 for x in loads) / len(loads))**0.5:.1f}")

                # 显示负载分布
                print(f"  Distribution:")
                for exp_id in sorted(experts.keys()):
                    bar_len = int(experts[exp_id] / max(loads) * 20)
                    print(f"    Expert {exp_id:2d}: {'#' * bar_len} {experts[exp_id]:.1f}")
        print("="*60 + "\n")

def print_timing_summary():
    """打印时间汇总"""
    rank = get_rank()
    if rank == 0:
        print("\n" + "="*60)
        print("TIMING SUMMARY (ms)")
        print("="*60)

        # 层操作时间
        print("\nLayer Operations:")
        layers = defaultdict(dict)
        for key, values in STATS['layer_times'].items():
            parts = key.split('_')
            layer_idx = int(parts[1])
            op_name = '_'.join(parts[2:])
            avg_time = sum(values) / len(values) if values else 0
            layers[layer_idx][op_name] = avg_time

        for layer_idx in sorted(layers.keys()):
            print(f"\nLayer {layer_idx}:")
            for op_name, avg_time in sorted(layers[layer_idx].items()):
                print(f"  {op_name:30s}: {avg_time:.2f} ms")

        # 通信时间
        print("\nCommunication:")
        for op_name, values in sorted(STATS['comm_times'].items()):
            avg_time = sum(values) / len(values) if values else 0
            print(f"  {op_name:30s}: {avg_time:.2f} ms")

        print("="*60 + "\n")

def save_stats_to_file(filename: str = None):
    """保存统计信息到文件"""
    if filename is None:
        filename = f"moe_stats_rank{get_rank()}.json"

    # 转换 defaultdict 为普通 dict
    stats_to_save = {
        'dedup': STATS['dedup'],
        'expert_loads': {k: list(v) for k, v in STATS['expert_loads'].items()},
        'layer_times': {k: list(v) for k, v in STATS['layer_times'].items()},
        'comm_times': {k: list(v) for k, v in STATS['comm_times'].items()},
    }

    with open(filename, 'w') as f:
        json.dump(stats_to_save, f, indent=2)

    print(f"Stats saved to {filename}")

# ============== PyTorch Profiler 集成 ==============

def setup_profiler(output_dir: str = "./profiler_output"):
    """设置 PyTorch profiler"""
    os.makedirs(output_dir, exist_ok=True)

    profiler = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(output_dir),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    )
    return profiler, output_dir

# ============== Nsight Systems 集成 ==============

def get_nsight_command(script_path: str, output_file: str = "trace.qdrep") -> str:
    """生成 Nsight Systems 命令"""
    return f"""
# 使用 Nsight Systems 进行分析
nsys profile -t cuda,nvtx -o {output_file} --capture-range=cudaProfilerApi \
    python {script_path}

# 查看结果
nsys view {output_file}
"""

def get_cuda_kernel_timing_command() -> str:
    """生成 CUDA kernel  timing 命令"""
    return """
# 使用 CUDA Events 测量时间
nvcc -o timing_test timing_test.cu -lcuda
./timing_test

# 或者使用 Nsight Compute
ncu --set full ./your_program
"""

# ============== 主函数 ==============

if __name__ == "__main__":
    print("MoE Performance Profiler")
    print("="*60)
    print("\n使用方法:")
    print("1. 在代码中导入: from profile_moe import *")
    print("2. 在关键位置调用 record_* 函数")
    print("3. 运行后调用 print_*_summary() 查看结果")
    print("\n推荐的分析方法:")
    print("1. PyTorch Profiler - 细粒度 GPU/CPU 时间分析")
    print("2. Nsight Systems - CUDA 应用整体分析")
    print("3. Nsight Compute - CUDA kernel 级别分析")
    print("="*60)
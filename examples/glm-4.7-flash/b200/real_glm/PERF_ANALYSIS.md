# MoE 性能分析指南

本文档详细说明如何使用 PyTorch Profiler 和代码插桩来分析 MoE 训练性能，包括：
1. Dedup 效果验证
2. 专家负载分布
3. 各层操作时间
4. 通信开销

---

## 目录

1. [环境准备](#1-环境准备)
2. [方法一：代码插桩监控](#2-方法一代码插桩监控)
3. [方法二：PyTorch Profiler](#3-方法二pytorch-profiler)
4. [方法三：Nsight Systems](#4-方法三nsight-systems)
5. [运行分析](#5-运行分析)
6. [结果解读](#6-结果解读)
7. [优化建议](#7-优化建议)

---

## 1. 环境准备

```bash
# 激活环境
source /opt/conda/bin/activate megatron-b200

# 设置环境变量
export PATH=/opt/conda/envs/megatron-b200/bin:$PATH
export CONDA_DEFAULT_ENV=megatron-b200
export CUDA_HOME=/opt/conda/envs/megatron-b200
export LD_LIBRARY_PATH=/opt/conda/envs/megatron-b200/lib:${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST="10.0"
export TORCHINDUCTOR_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
```

---

## 2. 方法一：代码插桩监控

### 2.1 监控原理

我在 `token_dispatcher.py` 中添加了监控代码，用于追踪：

1. **Dedup 统计**
   - `dispatch_tokens`: 分发前原始 token 数
   - `sent_tokens`: dedup 后实际发送的 token 数
   - `recv_tokens`: 接收的 token 数

2. **专家负载**
   - 每个专家处理的 token 数量
   - 负载不均衡度 (CV = 标准差/均值)

3. **时间统计**
   - 每层前向/后向时间
   - All-to-All 通信时间

### 2.2 插入的代码

#### 位置 1: token_dispatcher.py 顶部（约第 37 行）

```python
# 添加监控相关导入
import os
import time
import torch.distributed as dist

# 监控开关
MOE_DEBUG = os.environ.get('MOE_DEBUG', '0') == '1'

# 统计变量
if MOE_DEBUG:
    _moe_debug_stats = {
        'dispatch_count': 0,
        'original_tokens': 0,
        'sent_tokens': 0,
        'recv_tokens': 0,
        'expert_loads': {},  # {layer_idx: {expert_id: count}}
        'layer_times': {},   # {layer_idx: {op: [times]}}
        'comm_times': {},    # {op: [times]}
    }
```

#### 位置 2: dispatch 方法中（约第 300 行）

在 `def preprocess(self, routing_map)` 方法中，找到：
```python
tokens_per_expert = self.local_map.sum(dim=0).long().cpu()
```

在这行之后添加：
```python
# ===== MOE DEBUG: 记录 dedup 统计 =====
if MOE_DEBUG:
    original_count = hidden_states.shape[0]
    sent_count = int(tokens_per_expert.sum().item())

    # 记录全局统计
    if dist.is_initialized():
        tensor = torch.tensor([original_count, sent_count], dtype=torch.long, device='cuda')
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        if dist.get_rank() == 0:
            _moe_debug_stats['original_tokens'] += tensor[0].item()
            _moe_debug_stats['sent_tokens'] += tensor[1].item()
            _moe_debug_stats['dispatch_count'] += 1

            # 每 10 次打印一次
            if _moe_debug_stats['dispatch_count'] % 10 == 0:
                orig = _moe_debug_stats['original_tokens']
                sent = _moe_debug_stats['sent_tokens']
                reduction = (orig - sent) / orig * 100 if orig > 0 else 0
                print(f"[MOE DEBUG] Dedup: orig={orig}, sent={sent}, reduction={reduction:.2f}%")
```

#### 位置 3: 记录专家负载（约第 310 行）

在 `permuted_local_hidden_states, _, self.reversed_local_input_permutation_mapping = permute(...)` 之后添加：
```python
# ===== MOE DEBUG: 记录专家负载 =====
if MOE_DEBUG:
    layer_idx = self.layer_idx if hasattr(self, 'layer_idx') else 0
    unique_experts = torch.unique(self.local_expert_indices)
    for exp_id in unique_experts:
        key = f"layer_{layer_idx}_expert_{exp_id.item()}"
        count = (self.local_expert_indices == exp_id).sum().item()
        if key not in _moe_debug_stats['expert_loads']:
            _moe_debug_stats['expert_loads'][key] = 0
        _moe_debug_stats['expert_loads'][key] += count
```

#### 位置 4: 通信计时（约第 900 行）

在 `all_to_all` 调用前后添加计时：
```python
# ===== MOE DEBUG: 通信计时 =====
if MOE_DEBUG:
    comm_start = time.time()

# 原有的 all_to_all 代码
output = torch.distributed.all_to_all(...)

if MOE_DEBUG:
    comm_elapsed = (time.time() - comm_start) * 1000
    key = 'all_to_all_dispatch'
    if key not in _moe_debug_stats['comm_times']:
        _moe_debug_stats['comm_times'][key] = []
    _moe_debug_stats['comm_times'][key].append(comm_elapsed)
```

#### 位置 5: 打印汇总（约在文件末尾）

在 `__init__` 方法中添加：
```python
def print_moe_debug_summary(self):
    """打印 MoE 调试汇总"""
    if not MOE_DEBUG or dist.get_rank() != 0:
        return

    print("\n" + "="*70)
    print("MoE DEBUG SUMMARY")
    print("="*70)

    # Dedup
    orig = _moe_debug_stats['original_tokens']
    sent = _moe_debug_stats['sent_tokens']
    if orig > 0:
        reduction = (orig - sent) / orig * 100
        print(f"\n[Dedup Statistics]")
        print(f"  Original tokens: {orig:,}")
        print(f"  Sent tokens:     {sent:,}")
        print(f"  Reduction:       {reduction:.2f}%")

    # Expert loads
    print(f"\n[Expert Load Distribution]")
    for key, count in sorted(_moe_debug_stats['expert_loads'].items())[:20]:
        print(f"  {key}: {count:,}")

    # Comm times
    print(f"\n[Communication Time (ms)]")
    for key, times in sorted(_moe_debug_stats['comm_times'].items()):
        if times:
            avg = sum(times) / len(times)
            print(f"  {key}: avg={avg:.2f}, count={len(times)}")

    print("="*70 + "\n")
```

### 2.3 启用监控

```bash
# 启用监控
export MOE_DEBUG=1

# 运行测试
cd /ossfs/workspace/Megatron-LM
torchrun --nproc_per_node=8 pretrain_gpt.py ... (your args)

# 查看输出
# 监控信息会打印在训练输出中
```

---

## 3. 方法二：PyTorch Profiler

### 3.1 原理

PyTorch Profiler 可以自动追踪：
- CPU 和 CUDA 时间
- CUDA kernel 详情
- 内存使用
- GPU 利用率

### 3.2 使用方法

```python
# 在训练代码中添加
from torch.profiler import profile, ProfilerActivity, schedule

with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA,
    ],
    schedule=schedule(wait=1, warmup=1, active=3, repeat=1),
    on_trace_ready=torch.profiler.tensorboard_trace_handler('./profiler_output'),
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
    for step in range(10):
        train_step()
        prof.step()

# 查看结果
# tensorboard --logdir=./profiler_output
```

### 3.3 运行命令

```bash
cd /ossfs/workspace/Megatron-LM

# 运行并生成 profiler 输出
python -m torch.profiler \
    --export_chrome trace.json \
    -- activities cpu,cuda \
    --interval 1000 \
    python pretrain_gpt.py ... (your args)

# 或者使用脚本
bash examples/glm-4.7-flash/real_glm/run_with_profile.sh profile test0
```

---

## 4. 方法三：Nsight Systems

### 4.1 原理

Nsight Systems 是 NVIDIA 的系统级性能分析工具，可以：
- 显示 CUDA 程序的时间线
- 追踪 GPU 和 CPU 活动
- 分析通信模式
- 识别瓶颈

### 4.2 基本用法

```bash
# 基础分析
nsys profile -t cuda,nvtx -o output.qdrep -- <your command>

# 详细分析
nsys profile \
    -t cuda,nvtx,cudnn,cublas \
    -o output.qdrep \
    --capture-range=cudaProfilerApi \
    --sample=cpu \
    --gpu-metrics-device=all \
    -- <your command>

# 查看结果
nsys view output.qdrep
```

### 4.3 常用参数

| 参数 | 说明 |
|------|------|
| `-t cuda,nvtx` | 追踪 CUDA 和 NVTX 事件 |
| `-o output.qdrep` | 输出文件 |
| `--capture-range=cudaProfilerApi` | 只分析 CUDA API 范围 |
| `--sample=cpu` | CPU 采样 |
| `--gpu-metrics-device=all` | 收集 GPU 指标 |

### 4.4 生成报告

```bash
# 查看 GPU trace
nsys stats output.qdrep --report gputrace

# 查看 NVTX 事件
nsys stats output.qdrep --report nvtx

# 查看 CUDA API 调用
nsys stats output.qdrep --report cudaapisum
```

---

## 5. 运行分析

### 5.1 快速运行脚本

我已经创建了自动化脚本：

```bash
cd /ossfs/workspace/Megatron-LM/examples/glm-4.7-flash/real_glm

# 运行 Test 0 (基准)
bash run_with_profile.sh profile test0

# 运行 Test 1 (Replication only)
bash run_with_profile.sh profile test1

# 运行 Test 2 (Load Only)
bash run_with_profile.sh profile test2

# 运行 Test 3 (Comm Load - 我们的方案)
bash run_with_profile.sh profile test3
```

### 5.2 使用 Nsight Systems

```bash
cd /ossfs/workspace/Megatron-LM/examples/glm-4.7-flash/real_glm

# 分析 Test 0
REPLICATION=1 MODE=none bash analyze_performance.sh test0

# 分析 Test 3
REPLICATION=2 MODE=comm_load bash analyze_performance.sh test3
```

---

## 6. 结果解读

### 6.1 Dedup 效果

查看日志中的：
```
[MOE DEBUG] Dedup: orig=XXX, sent=XXX, reduction=XX.XX%
```

- **reduction > 0**: dedup 生效，发送的 token 减少了
- **reduction = 0**: dedup 未生效或没有重复 token

### 6.2 专家负载

负载不均衡度 = 标准差 / 均值 (CV)
- CV < 0.1: 负载均衡
- CV 0.1-0.3: 中等不均衡
- CV > 0.3: 严重不均衡，需要优化

### 6.3 时间分析

关键指标：
- **forward_time**: 前向传播时间
- **backward_time**: 反向传播时间
- **all_to_all**: MoE 通信时间
- **expert_compute**: 专家计算时间

通信占比 = all_to_all / total_time

---

## 7. 优化建议

### 7.1 如果 Dedup 效果不好

1. 检查数据中是否有足够的重复 token
2. 调整 `dispatch-alpha` 和 `dispatch-beta` 参数
3. 考虑使用更大的 batch size

### 7.2 如果专家负载不均衡

1. 使用 GPU router 的 load_only 或 comm_load 模式
2. 调整 expert-model-parallel-size
3. 考虑使用不同的 router-topk

### 7.3 如果通信是瓶颈

1. 减少 expert-model-parallel-size
2. 使用 expert replication
3. 优化网络配置 (RDMA, GPUDirect)
4. 使用 fused MoE kernel

---

## 附录：文件说明

| 文件 | 说明 |
|------|------|
| `moe_monitor.py` | 独立的监控模块 |
| `insert_moe_monitor.py` | 插桩代码示例 |
| `profile_moe.py` | 性能分析工具 |
| `run_with_profile.sh` | PyTorch Profiler 运行脚本 |
| `analyze_performance.sh` | Nsight Systems 运行脚本 |
| `PERF_ANALYSIS.md` | 本文档 |

---

## 常见问题

**Q: Nsight Systems 需要安装吗？**
A: 通常随 CUDA 一起安装。检查：`which nsys`

**Q: Profiler 输出太大怎么办？**
A: 使用 `--max-trace-size` 限制大小

**Q: 如何分析多 GPU 训练？**
A: Nsight Systems 会自动追踪所有 GPU

**Q: 如何只分析特定层？**
A: 使用 NVTX 标记：`torch.cuda.nvtx.range_push("layer_name")`
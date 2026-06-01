# GPU Router 性能分析报告

## 1. 测试结果

### 基准配置 (seq=2048, micro-batch=1, 8xNPU)

| 模式 | 稳定迭代时间 (ms) | 说明 |
|------|-------------------|------|
| test0 (无复制) | ~260 | 基线，无专家复制 |
| test1 (复制+dedup) | ~312 | 专家复制+去重 |
| test2 (load_only) | ~308-354 | GPU router, 负载均衡模式 |
| test3 (comm_load) | ~320-380 | GPU router, 通信+负载模式 |
| test3_para (comm_load, 不同参数) | ~315 | 同上，不同超参 |

### 大规模配置 (seq=8192, micro-batch=1)

| 模式 | 迭代时间 (ms) |
|------|-------------|
| test2 (load_only) | ~669 |
| test3 (comm_load) | ~673 |

**结论：comm_load 与 load_only 性能持平，没有带来改善。**

---

## 2. 根因分析：为什么 comm_load 没有优于 load_only

### 2.1 核心发现：comm_load 和 load_only 使用完全相同的路由算法

经过代码审查，`_comm_load_optimized` 和 `_load_only_gpu_optimized` 的路由决策完全一致：

```python
# 两个方法都使用相同的 quota 计算：
base_quota = load_e // replica_factor      # 均分
remainder = load_e % replica_factor
quota = base_quota.unsqueeze(1).expand(-1, replica_factor).clone()
quota += remainder_mask.long()

# 两个方法都调用相同的路由 kernel：
replica_idx = vectorized_lpp_route_kernel_with_buffers(
    base_idx, quota, expert_replica_logicals, device,
    sorted_order_buffer=sorted_order_buffer
)
```

**`dispatch_alpha`、`dispatch_beta`、`comp_coeff` 这三个参数只用于 stats 输出，从未参与路由决策。** `_comm_costs_cache` 矩阵虽然被计算，但从未被读取——是死代码。

这意味着 comm_load 模式的 token 分配结果和 load_only **完全相同**，只是多了：
- 一次 `scatter_add_` 计算 rank_compute（用于 stats）
- 一次 makespan 估算（用于 stats）
- 使用 `DoubleBufferAsyncAllGather` 而非 `AsyncAllGather`

额外的计算带来了少量开销，但没有改变路由结果，因此不可能优于 load_only。

### 2.2 验证：profiling 数据确认两种模式分配一致

使用新增的 `--gpu-router-log-interval` 参数采集的 profiling 数据：

```
# load_only (layer=2, rank=0):
rank_loads=[8075, 8518, 8316, 7905, 8132, 8243, 8249, 8098]
imbalance=1.08  volume_proxy=24801280

# comm_load_local_first (layer=2, rank=0):
rank_loads=[8117, 8520, 8296, 7905, 8135, 8230, 8222, 8111]
imbalance=1.08  volume_proxy=234881024
```

rank_loads 基本一致（微小差异来自不同迭代的 token 输入），证实两种模式的路由结果相同。

---

## 3. MoE 层时间分解

通过 CUDA event 计时，单层 MoE 的时间分布：

| 阶段 | 时间 (ms) | 占比 | 说明 |
|------|----------|------|------|
| route | ~3-5 | ~15-20% | Router 计算 + GPU planner remap |
| dispatch | ~0.3-0.7 | ~2-3% | AlltoAll 发送（token 到远程 expert） |
| compute | ~8-22 | ~40-65% | Expert MLP 前向计算 |
| combine | ~1-12 | ~5-35% | AlltoAll 接收（expert 输出回原 rank） |
| **total** | **~14-31** | 100% | 单层 |

**关键发现：**
- **dispatch（发送通信）只占 2-3%**，远小于 compute（40-65%）
- **通信不是瓶颈**，计算才是
- 即使完全消除 dispatch 通信，最多节省 0.7ms/层，7层共 ~5ms，仅占总迭代时间 ~1.5%
- route 本身开销 ~4ms/层，7层共 ~28ms，占迭代时间 ~8%

---

## 4. 为什么 local-first 路由也没有减少通信量

### 4.1 local-first 的设计思路

`comm_load_local_first` 模式将每个 expert 的本地 replica 排在 index 0，使 LPP kernel 优先填充本地 replica，期望减少 alltoall 通信量。

### 4.2 实际效果

```
# load_only: volume_proxy (rank 0-7) = 24.8M ~ 33.5M
# local_first: volume_proxy (rank 0-7) = 23.5M ~ 33.6M
```

**通信量几乎没有减少**。原因：

1. **quota 是均分的**：`quota = load_e // replica_factor`，每个 expert 的两个 replica 各分到 50% 的 token。local-first 只改变了"先填哪个 replica"，但两个 replica 的容量是相同的。

2. **round-robin 的本质**：当 quota[e,0] == quota[e,1] 时，先填 replica 0 还是先填 replica 1，最终分配到每个 rank 的 token 总量是一样的。只有当某些 expert 的 token 数为奇数时，remainder 分配才会产生差异（1 个 token 的差别）。

3. **举例**：expert e 有 100 个 token，replica_factor=2。
   - load_only: quota[e] = [50, 50]，replica 0 分 50，replica 1 分 50
   - local_first: quota[e] = [50, 50]，local replica 分 50，remote 分 50
   - **结果完全一样**

### 4.3 要真正减少通信量，需要不均匀的 quota

```python
# 当前：均分
quota = load_e // replica_factor  # [50, 50]

# 需要：偏重本地
local_quota = int(load_e * 0.7)   # 70
remote_quota = load_e - local_quota  # 30
quota = [local_quota, remote_quota]  # [70, 30]
```

但这会导致**负载不均衡**——本地 rank 承担更多计算，远程 rank 空闲。这是计算均衡 vs 通信均衡的 trade-off。

---

## 5. Token 分布分析：mock data 导致专家负载过于均匀

### 5.1 当前负载均衡度

```
layer=2: rank_loads=[8075, 8518, 8316, 7905, 8132, 8243, 8249, 8098]  imbalance=1.08
layer=3: rank_loads=[7837, 8654, 9165, 8353, 8497, 8022, 7271, 7737]  imbalance=1.26
layer=4: rank_loads=[8510, 8390, 8256, 7854, 7476, 8393, 8525, 8132]  imbalance=1.14
```

**rank 间的 imbalance 只有 1.08-1.26**，非常均匀。理想均衡是 1.0，8192 个 token / 8 个 rank = 1024/rank（每 rank 8 个 expert × top-4），偏差仅 8-26%。

### 5.2 为什么这么均匀？

1. **mock data**：`--mock-data` 生成的是随机 token，不包含真实语言的模式
2. **aux_loss**：`--moe-aux-loss-coeff 1e-4` 在训练 loader balance loss，推动 router 均匀分配
3. **expert bias**：`--moe-router-enable-expert-bias --moe-router-bias-update-rate 1e-3` 进一步调节负载
4. **64 experts, top-4**：每个 token 选 4 个 expert，大 top-k + 多 expert 天然降低方差
5. **replica_factor=2**：每个 expert 有 2 个副本，进一步平滑负载

### 5.3 真实场景 vs mock data

在真实训练中：
- **hot expert** 会更明显：某些 expert（如常见词的 expert）可能收到 3-5x 的 token 量
- **负载不均衡**会更高：rank 间 imbalance 可能达到 1.5-3.0
- **通信优化更有价值**：hot expert 导致某些 rank 成为瓶颈，通信优化可以缓解

但在当前 mock data + aux_loss 的配置下，负载已经非常均衡，comm_load 没有优化空间。

---

## 6. 总结

| 问题 | 原因 | 影响 |
|------|------|------|
| comm_load 不优于 load_only | 两者使用相同的路由算法（均分 quota + round-robin），comm_load 的通信参数只用于 stats | comm_load 多了无用计算，反而略慢 |
| local-first 不减少通信量 | quota 均分导致本地/远程各得 50%，改变填充顺序不改变总量 | 通信量无变化 |
| 整体优化空间有限 | dispatch 只占 2-3%，compute 占 40-65% | 即使消除所有通信也只省 ~1.5% |
| 负载过于均衡 | mock data + aux_loss + 大 top-k + 多副本 | 无 hot expert，无优化空间 |

### 建议

1. **如果目标是验证 comm_load 的价值**：需要使用真实数据或有 hot expert 的 mock 数据（如 Zipf 分布的 expert 负载），让 rank 间出现显著不均衡
2. **如果目标是减少通信量**：需要实现不均匀 quota（如本地偏重 70/30），但这会引入计算不均衡，需要权衡
3. **如果目标是优化端到端性能**：当前瓶颈是 compute（40-65%），不是通信。应该关注 expert 计算优化（如 grouped GEMM 效率、recompute 策略等）
4. **comm_load 参数（dispatch_alpha, dispatch_beta, comp_coeff）**：当前未被使用，需要实现真正的 makespan 优化路由才能发挥作用

---

## 7. 不平衡测试验证

为验证"hot expert 是否能让路由优化生效"，使用了不平衡配置：
- `--moe-router-load-balancing-type none`（去掉 aux_loss）
- `--moe-router-score-function softmax`（更尖锐的分布）
- 去掉 `--moe-router-enable-expert-bias`

### 结果：即使去掉负载均衡，imbalance 仍然只有 1.05-1.19

```
load_only (unbalanced):    imbalance=1.05~1.19  volume_proxy≈24.3M~25.2M
comm_load_local_first:     imbalance=1.05~1.18  volume_proxy≈24.3M~25.2M
```

**volume_proxy 仍然完全一致**，local-first 没有减少通信量。

### 原因：mock data 无法产生 hot expert

mock data 使用随机 token 输入，router 权重也是随机初始化的。即使去掉所有负载均衡约束：
1. 随机权重 + 随机输入 → expert 分数接近均匀分布
2. softmax 只微弱放大差异（64 个 expert 的 softmax 在均匀输入下几乎等概率）
3. top-4 选择进一步平滑了分布（每个 token 选 4 个 expert）

**真正的 hot expert 只能在真实语言数据上出现**，因为：
- 常见词（the, is, a）会集中路由到少数 expert
- 稀有词（专业术语）会路由到其他 expert
- 这种 Zipf 式分布会造成某些 expert 收到 5-10x 的 token 量

### 当前 quota 均分机制的根本局限

即使出现 hot expert，当前的 quota 计算仍然是均分的：

```python
quota = load_e // replica_factor  # 每个 replica 分到 50%
```

这意味着无论 local-first 还是 round-robin，每个 expert 的两个 replica 都分到相等的 token 数。**要真正减少通信，需要不均匀的 quota**，例如给本地 replica 分配更多 token。

但这样做会引入计算不均衡：本地 rank 承担更多计算，可能成为瓶颈。需要在通信节省和计算均衡之间做 trade-off，这正是 `dispatch_alpha`、`comp_coeff` 参数应该发挥作用的地方——但目前它们没有被接入路由决策。
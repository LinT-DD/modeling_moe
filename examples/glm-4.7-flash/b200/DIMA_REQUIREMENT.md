# FineMoE GPU Router 优化 - DIMA 需求

## 需求背景

### 原始目标（需修正）
- 优化目标：最小化最大负载（min max load）
- 问题：这是**实现方式**，而非**最终目标**

### 正确目标
- **最终目标**：最大化吞吐量 (max throughput)
- **等价目标**：在 batch size 和序列长度确定的情况下，最小化单步迭代时间 $\min T_{step}$
- **子目标**：负载均衡（负载均衡是实现最大吞吐量的手段，而非目的本身）

---

## 当前进展
### 已完成

#### 1. 方案设计与验证
- [x] 实现了 4 种路由模式：
  - `replica_only`：仅复制，无负载均衡
  - `load_only`：LPP 负载均衡
  - `comm_load`：考虑通信的 makespan 优化
  - `local_first`：本地优先路由

#### 2. 性能测试结果
| 模式 | 迭代时间 (ms) | 说明 |
|------|---------------|------|
| test0 (无复制) | ~350 | 基线 |
| test1 (复制) | ~380 | +30ms |
| test2 (load_only) | ~415 | +65ms |
| test3 (comm_load) | ~430 | +80ms |

**结论**：当前所有复制方案均**劣于**无复制基线，GPU Router 引入的开销大于收益。

#### 3. 根因分析
- [x] ~~发现 comm_load 与 load_only 使用**完全相同**的路由算法~~（已修正）
  - `dispatch_alpha`、`dispatch_beta`、`comp_coeff` **已经**接入 makespan solver
  - 但 `_makespan_feasible_np` 的 Phase 2 嵌套循环是主要瓶颈
- [x] 通信不是瓶颈：dispatch 只占 2-3%，compute 占 40-65%
- [x] local-first 不减少通信量：quota 均分导致本地/远程各得 50%
- [x] mock data 导致负载过于均衡：rank 间 imbalance 仅 1.08-1.26

#### 4. 优化实现
- [x] Numpy solver（消除 GPU sync）- 节省 ~135ms/iter
- [x] LPP warm start for makespan solver - 节省 ~125ms/iter
- [x] 避免 GPU↔CPU 往返
- [x] Cache ranks_np 避免重复转换
- [x] **Bug 修复**：`_solve_makespan_quota` line 1062 返回未定义变量 `lpp_quota` → 修正为 `lpp_quota_np`
- [x] **代码优化 1**：向量化 `_makespan_feasible_np` Phase 2 内层循环
  - 原来的实现：每次只分配 1 个 token，嵌套循环导致 O(n²) 复杂度
  - 优化后：批量预计算所有 valid pairs，一次性计算 scores 并批量分配
- [x] **代码优化 2**：修复重复定义 `base_num_experts` (line 915)
- [x] **代码优化 3**：向量化 LPP solver 的 comm_penalty 路径
  - 使用 numpy 向量化操作替代逐个 token 的 Python 循环
- [x] **代码优化 4**：优化 LPP solver 一般情况 (replica_factor > 2)
  - 预计算 replica_ranks 数组，避免重复转换
  - 使用 numpy argsort 替代 Python sort

---

## 待解决问题

### 核心问题
当前 GPU Router 的路由决策**未能**最小化 $T_{step}$，原因：

1. **路由算法问题**：
   - ~~comm_load 的通信成本参数未接入路由决策~~（已接入，但实现效率低）
   - quota 均分机制无法适应真实负载分布

2. **测试环境问题**：
   - mock data 无法产生真实的 hot expert
   - 需要真实数据或有偏的 mock 数据（Zipf 分布）

3. **开销问题**：
   - Planner solver 方差大（CPU 调度抖动）
   - 7 层 MoE 的 planner 开销 ~10-35ms

---

## 需求详情

### 需求 1：修正路由目标函数
**描述**：将路由目标从"最小化最大负载"修正为"最小化 T_step"

**技术要求**：
- 路由决策应考虑：计算时间 + 通信时间
- 集成 `dispatch_alpha`、`dispatch_beta`、`comp_coeff` 到路由算法
- 目标函数：$\min T_{step} = \min (T_{compute} + T_{comm})$

**状态**：已实现（但需要进一步优化效率）

---

### 需求 2：实现不均匀 quota 分配
**描述**：允许本地 replica 分配更多 token，以减少通信量

**技术要求**：
- 支持可配置的本地/远程 quota 比例（如 70/30）
- 引入 trade-off 机制：通信节省 vs 计算均衡
- 与需求 1 联动：基于 $T_{step}$ 目标自动调整比例

**状态**：规划中

---

### 需求 3：真实场景验证
**描述**：使用真实数据或有偏 mock 数据验证优化效果

**技术要求**：
- 实现 Zipf 分布的 expert 负载模拟
- 在真实训练数据上测试 hot expert 场景
- 验证 rank 间 imbalance 达到 1.5-3.0 时路由优化的效果

**状态**：待开始

---

### 需求 4：降低 planner 开销
**描述**：减少路由规划的计算开销

**技术要求**：
- 减少 solver 方差（固定 rank 执行顺序）
- ~~优化 `_makespan_feasible_np` 内层循环~~（已完成向量化）
- 考虑层级间 planner 结果复用

**状态**：进行中

---

## 里程碑

| 阶段 | 目标 | 状态 |
|------|------|------|
| M1 | 修正路由目标函数，接入通信成本参数 | ✅ 已完成 |
| M2 | 实现不均匀 quota 分配机制 | 待开始 |
| M3 | 真实场景验证（Zipf 分布/真实数据） | 待开始 |
| M4 | 优化 planner 降低开销 | 🔄 进行中 |
| M5 | 端到端验证：$T_{step}$ 优于基线 | 待开始 |

---

## 本次代码修改

### 1. Bug 修复 (expert_replica_routing.py:1062)
```python
# 修复前：
if T_low >= T_high * 0.99:
    return lpp_quota  # BUG: lpp_quota 未定义！

# 修复后：
if T_low >= T_high * 0.99:
    return torch.from_numpy(lpp_quota_np).to(device=device, dtype=torch.long)
```

### 2. Bug 修复 (expert_replica_routing.py:915)
```python
# 修复前：
base_num_experts = load_np.shape[0]
base_num_experts = load_np.shape[0]  # 重复定义

# 修复后：
base_num_experts = load_np.shape[0]  # 只定义一次
```

### 3. 性能优化 - makespan solver Phase 2 向量化

**问题**：原来的 Phase 2 实现每次只分配 1 个 token，嵌套循环导致 O(n²) 复杂度

**优化方案**：
1. 预计算所有 valid (replica, source) pairs
2. 批量计算每个 pair 的 score（考虑 compute/recv/send 容量）
3. 一次性选择最优 pair 并批量分配 token

### 4. 性能优化 - LPP solver 向量化

**comm_penalty 路径优化**：
- 使用 numpy 向量化操作替代逐个 token 的 Python 循环
- 预计算 is_remote 数组，避免重复判断

**一般情况 (replica_factor > 2) 优化**：
- 预计算 replica_ranks 数组，避免循环中重复转换
- 使用 numpy argsort 替代 Python sort

---

## 风险与依赖

1. **依赖真实数据**：mock data 无法验证优化效果
2. **trade-off 复杂**：通信与计算的均衡需要仔细调参
3. **硬件相关**：NPU 特性可能影响优化策略的适用性

---

## 备注

- 当前所有测试均在 mock data + aux_loss 配置下进行
- 负载均衡度（imbalance 1.08-1.26）远好于预期，说明优化空间有限
- 需要重新评估 GPU Router 在当前硬件配置下的必要性
- **下一步**：在真实数据或有偏 mock 数据上验证 makespan 优化的效果
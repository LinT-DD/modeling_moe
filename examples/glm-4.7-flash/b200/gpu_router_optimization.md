# GPU Router Optimization Log

## Test Configuration
- 8 NPU, 64 experts, top-k=4, zipf-bias=5.0, expert-replication-factor=2
- 8 MoE layers (layer 2-8), seq-len=2048, micro-batch=1

## Test Definitions
| Test | Mode | Description |
|------|------|-------------|
| test0 | (no gpu-router) | No replication baseline |
| test1 | replica_only | Replication only, all tokens to first replica |
| test2 | load_only | Replication + LPP load balancing |
| test3 | comm_load | Replication + makespan minimization (min max(compute, comm)) |

## Iteration Timing (stable, ms/iter)
| Test | Time | vs test0 | vs test1 |
|------|------|----------|----------|
| test0 | ~350 | - | - |
| test1 | ~380 | +30 | - |
| test2 | ~415 | +65 | +35 |
| test3 | ~430 | +80 | +50 |

## Planner Timing Breakdown (per MoE layer, stable state)
| Component | replica_only | load_only | comm_load |
|-----------|-------------|-----------|-----------|
| allgather | 0.05ms | 0.05ms | 0.05ms |
| solver | 0.02ms | 0.3-3.2ms | 1.4-6.0ms |
| route_kernel | 0.01ms | 0.37ms | 0.38ms |
| output | 0.10ms | 0.09ms | 0.09ms |

## Key Findings

1. **route_kernel is fast (~0.4ms)** after CUDA warmup. The 40ms seen in earlier runs was JIT compilation on first iteration.
2. **solver is the main overhead**: replica_only=0.02ms, load_only median~1.5ms, comm_load median~2.5ms.
3. **Solver variance is high** (0.3ms vs 3.2ms for same mode) due to CPU scheduling jitter across ranks.
4. **7 MoE layers total planner overhead**: test1 ~0.3ms, test2 ~10-20ms, test3 ~15-35ms.
5. The iteration gap test1 vs test2/test3 is NOT primarily from planner overhead. Most of the gap comes from **different token routing patterns** affecting alltoall communication volume and compute load distribution.

## Optimizations Applied

### 1. Numpy solver (eliminated GPU sync)
- `_solve_lpp_quota`: moved from torch GPU tensors (with `.item()` calls) to numpy CPU arrays
- Saved ~135ms per iteration (test2 dropped from ~550ms to ~415ms)

### 2. LPP warm start for makespan solver
- `_solve_makespan_quota`: use LPP solution as T_high upper bound, reducing binary search from 5 to 3 steps
- Saved ~125ms per iteration (test3 dropped from ~570ms to ~445ms)

### 3. Avoid GPU↔CPU round-trip in makespan solver
- Extracted `_solve_lpp_quota_np()` that returns numpy array directly
- `_solve_makespan_quota` calls `_solve_lpp_quota_np()` instead of `_solve_lpp_quota()`, avoiding `torch.from_numpy().to(device)` then `.cpu().numpy()` round-trip
- `_solve_lpp_quota()` now wraps `_solve_lpp_quota_np()` + GPU transfer for load_only mode

### 4. Cache ranks_np in _solve_lpp_quota
- `_ranks_np_cache` avoids repeated `expert_replica_ranks.cpu().numpy()` (~0.1ms saved)

### 5. Vectorized T_lpp computation in makespan solver
- Replaced Python loops with `np.add.at()` for compute_per_gpu and communication cost
- Minor improvement for 64-expert case

## Remaining Bottlenecks

1. **Solver variance**: CPU scheduling jitter causes 10x variance in solver time across ranks. The planner runs on all 8 ranks independently but the slowest rank determines the step time.
2. **_makespan_feasible_np inner loop**: Phase 2 (remote token placement) has nested Python loops. Hard to vectorize due to sequential dependencies.
3. **Communication overhead**: test2/test3 send more tokens to remote replicas than test1, increasing alltoall volume. This is inherent to load balancing and cannot be reduced by solver optimization.

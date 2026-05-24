# moe_infra

This directory contains the MoE-infra patch files extracted from the local Megatron-LM 0.16.0 tree.

## Contents

- `megatron/core/transformer/moe/expert_replica_routing.py`: expert replica planner; `none`, `load_only`, and `comm_load` planning.
- `megatron/core/transformer/moe/moe_layer.py`: MoE integration and replica synchronization hooks.
- `megatron/core/transformer/moe/token_dispatcher.py`: all-to-all dispatcher changes and optional rank-level dedup dispatch.
- `megatron/core/transformer/moe/rank_dedup.py`: token-rank dedup helper for dispatch/combine.
- `megatron/core/transformer/transformer_config.py`: config fields for GPU router, expert replication, and dedup dispatch.
- `megatron/training/arguments.py`: CLI flags.
- `megatron/core/distributed/finalize_model_grads.py`: replica gradient sync hook.
- `megatron/training/training.py`: replica parameter sync after optimizer step.
- `examples/glm-4.7-flash/`: GLM test scripts, including H100/B200 variants.
- `paper/moe_dispatch_optimization.md`: design notes for MoE dispatch optimization.

## GLM-4.7-Flash 8-GPU Results After All Optimizations

Configuration: `micro-batch-size=1`, `train-samples=400`.

| Seq Length | `test_0` | `test_1` | `test_2` | `test_3` | `test_3_para` |
| --- | --- | --- | --- | --- | --- |
| `2048` | `260ms` | `312ms` | `308ms` | `320ms` | `315ms` |
| `8192` | `580ms` | `637ms` | `669ms` | `673ms` | `670ms` |

Legend:

- `test_0`: no replication baseline
- `test_1`: expert replication only
- `test_2`: `load_only`
- `test_3`: `comm_load`
- `test_3_para`: `comm_load` params v1

| Test | Before | After All Optimizations | Improvement |
| --- | --- | --- | --- |
| `test2` (`load_only`) | `~370-400ms` | `~370-400ms` | baseline |
| `test3` (`comm_load`) | `~510ms` | `346-420ms` | `~18-30%` |

Latest `test3` iterations reached `346-380ms`, slightly better than `test2` in the best rounds.

Commands:

```bash
bash examples/glm-4.7-flash/test_2_load_only.sh
bash examples/glm-4.7-flash/test_3_comm_load_params_v1.sh
```

Implemented optimizations:

- Eliminate Python loops: `vectorized_lpp_route_kernel` uses scatter + cummax instead of for loops.
- `torch.compile`: automatic kernel fusion to reduce launch overhead.
- Deferred stats computation: avoid `.cpu().tolist()` synchronization and use `float()` conversion.
- Preallocated sort buffers: `_get_or_resize_sort_buffers` avoids repeated allocation.
- Simplified CUDA Graph: `SimpleCUDAGraphRouter` uses fixed shapes to avoid dynamic-shape issues.

## Apply To Another Megatron-LM Tree

From this `moe_infra` directory, copy files into the target Megatron-LM checkout:

```bash
TARGET=/path/to/Megatron-LM
cp -r megatron "$TARGET"/
cp -r examples/glm-4.7-flash "$TARGET/examples"/
cp -r tools "$TARGET"/ 2>/dev/null || true
```

Then verify:

```bash
cd "$TARGET"
python -m py_compile \
  megatron/core/transformer/moe/expert_replica_routing.py \
  megatron/core/transformer/moe/moe_layer.py \
  megatron/core/transformer/moe/token_dispatcher.py \
  megatron/core/transformer/moe/rank_dedup.py \
  megatron/core/transformer/transformer_config.py \
  megatron/training/arguments.py \
  megatron/core/distributed/finalize_model_grads.py \
  megatron/training/training.py
```

## Real Dedup Dispatch

Use `--enable-rank-dedup-dispatch` together with `--enable-gpu-router` to reduce real all-to-all hidden-state payload from token-expert copies to token-rank copies.

The supported path is currently:

- `--moe-token-dispatcher-type alltoall`
- `--tensor-model-parallel-size 1`
- `--expert-tensor-parallel-size 1`
- `--no-moe-permute-fusion` or default non-fused permute
- no `drop_and_pad`
- no shared expert overlap

The GLM `test_3_comm_load.sh` script enables rank-dedup dispatch only when `ENABLE_RANK_DEDUP_DISPATCH=1` is set.

Check logs for:

```text
DD runtime_dedup dispatch_payload token_expert=... token_rank=...
```

`token_rank < token_expert` means the real dispatch/combine payload was deduplicated.

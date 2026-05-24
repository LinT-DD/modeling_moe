# DD MoE Experiment Notes

## Purpose

This patch adds an experimental MoE path for validating:

1. Expert replication across EP ranks
2. GPU replica selection after fixed top-k expert routing
3. Online logging for load/communication proxy comparison

The changes are experimental and are marked in code with `DD` comments.

## Modified Files

### Added

- `megatron/core/transformer/moe/expert_replica_routing.py`

### Updated

- `megatron/core/transformer/moe/moe_layer.py`
- `megatron/core/transformer/moe/token_dispatcher.py`
- `megatron/core/transformer/transformer_config.py`
- `megatron/training/arguments.py`

## What Changed

### 1. Expert Replication Layout

File: `megatron/core/transformer/moe/expert_replica_routing.py`

Added:

- `ExpertReplicaLayout`
- `build_expert_replica_layout(...)`

This builds:

- base expert -> logical expert replicas
- base expert -> candidate logical replicas
- EP rank -> local logical experts

### 2. GPU Replica Planner

File: `megatron/core/transformer/moe/expert_replica_routing.py`

Added:

- `ExpertGPUPlanner`
- `PlannerStats`

Planner behavior:

1. Keep top-k expert choice fixed
2. For each selected expert, choose one GPU replica
3. Score each choice using:
   - communication proxy
   - load proxy

The current planner supports two modes:

- `load_only`: optimize only the compute-side proxy
- `comm_load`: optimize the joint proxy

In `comm_load` mode, the online greedy score approximates:

```text
min max{Tdispatch(x), Tcomp(x)}
```

with proxies:

```text
Tdispatch_proxy = dispatch_alpha + dispatch_beta * (message_proxy + volume_proxy)
Tcomp_proxy = comp_coeff * max_g L_g
```

### 3. MoE Layer Hook

File: `megatron/core/transformer/moe/moe_layer.py`

Updated areas marked with `DD` comments:

- replaced static local expert assignment with replicated logical layout
- created optional `ExpertGPUPlanner`
- inserted planner call in `preprocess(...)`
- added runtime logging on rank 0

Current logging includes:

- baseline vs planned distinct-rank usage per token
- baseline vs planned rank loads
- planned logical expert loads
- per-layer running averages

### 4. Dispatcher Expert Count

File: `megatron/core/transformer/moe/token_dispatcher.py`

Updated `MoEAlltoAllTokenDispatcher` so `self.num_experts` uses:

`config.num_moe_experts * expert_replication_factor`

This allows routing maps expanded to logical replicas to flow through the existing dispatcher path.

### 5. Config / CLI Flags

Files:

- `megatron/core/transformer/transformer_config.py`
- `megatron/training/arguments.py`

Added flags:

- `--enable-gpu-router`
- `--expert-replication-factor`
- `--gpu-router-mode`
- `--dispatch-alpha`
- `--dispatch-beta`
- `--comp-coeff`
- `--gpu-router-log-interval`

## Current Correctness Scope

Supported and validated path:

- `moe-token-dispatcher-type=alltoall`
- `tensor-model-parallel-size=1`
- `pipeline-model-parallel-size=1`
- `moe_permute_fusion=False`
- `moe_pad_expert_input_to_capacity=False`
- no shared expert overlap
- `SequentialMLP` or `GroupedMLP` expert implementation

Correctness mechanisms:

- initialize logical replicas from a canonical base expert replica
- synchronize replica gradients after backward/DP sync and before `optimizer.step()`
- synchronize replica parameters after successful `optimizer.step()`
- synchronize replica parameters after checkpoint load
- rank-level dispatch dedup expands/reduces without changing MoE mathematical output

Unsupported paths intentionally assert instead of silently changing training semantics:

- pipeline parallelism greater than 1
- expert tensor parallelism greater than 1
- fused MoE permute
- token drop/pad capacity
- shared expert overlap
- flex/DeepEP dispatcher

## Runtime Logs

When enabled, rank 0 logs lines like:

```text
DD layer=1 owner_ep_rank=0 tokens=32 assignments=64 baseline_distinct=1.000 planned_distinct=1.000 baseline_max_load=64.0 planned_max_load=32.0 baseline_loads=[64, 0] planned_loads=[32, 32]
DD layer=1 planned_logical_expert_loads=[(0, 5), (1, 7), ...]
DD summary layer=1 calls=1 avg_baseline_comm=32.000 avg_planned_comm=32.000 avg_baseline_load=64.000 avg_planned_load=32.000
```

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

## Validated Smoke Test

Validated locally with:

- 2 GPUs
- mock data
- 2 layers
- 1 train iteration
- checkpoint save enabled

The modified path reached:

- model build
- training
- validation
- checkpoint save

## Recommended Commands

### 0. Correctness Checks

```bash
cd /mnt/sdb1/ltt/ltt/ant/Megatron-LM

tools/check_dd_moe_readiness.sh

python tools/check_moe_dedup_correctness.py

python -m torch.distributed.run --nproc_per_node 2 \
  tools/check_moe_dedup_correctness.py --replica-sync
```

Optional full readiness checks:

```bash
RUN_REPLICA_SYNC=1 REPLICA_SYNC_GPUS=2 tools/check_dd_moe_readiness.sh

RUN_REPLICA_SYNC=1 RUN_SMOKE=1 GPUS_PER_NODE=2 TRAIN_ITERS=2 \
  tools/check_dd_moe_readiness.sh
```

The smoke script also validates common layout errors before launching distributed workers:

- positive integer GPU/node/expert/top-k/replica settings
- `NODE_RANK < NNODES`
- `WORLD_SIZE % TENSOR_MODEL_PARALLEL_SIZE == 0`
- `PIPELINE_MODEL_PARALLEL_SIZE == 1`
- `EXPERT_TENSOR_PARALLEL_SIZE == 1`
- `(WORLD_SIZE / TENSOR_MODEL_PARALLEL_SIZE) % EXPERT_MODEL_PARALLEL_SIZE == 0`
- `MOE_ROUTER_TOPK <= NUM_EXPERTS`
- `(NUM_EXPERTS * EXPERT_REPLICATION_FACTOR) % EXPERT_MODEL_PARALLEL_SIZE == 0`
- `NUM_ATTENTION_HEADS % TENSOR_MODEL_PARALLEL_SIZE == 0`

Ordinary dense TP can be tested with this path if expert TP stays disabled. Megatron defaults
`expert_tensor_parallel_size` to `tensor_model_parallel_size`, so always pass
`--expert-tensor-parallel-size 1` when `--tensor-model-parallel-size > 1`.

For a single 8-GPU node:

```text
TP=1, EP=8 is valid.
TP=2, EP=4 is valid.
TP=4, EP=2 is valid.
TP=2, EP=8 requires at least 16 GPUs because EP is carved inside the DP dimension.
```

To validate only the smoke-script configuration without launching training:

```bash
DD_SMOKE_PREFLIGHT_ONLY=1 GPUS_PER_NODE=8 NUM_EXPERTS=8 \
  TENSOR_MODEL_PARALLEL_SIZE=1 EXPERT_TENSOR_PARALLEL_SIZE=1 \
  EXPERT_MODEL_PARALLEL_SIZE=8 EXPERT_REPLICATION_FACTOR=2 \
  MOE_ROUTER_TOPK=2 examples/dd_moe_topk_replica_smoke.sh
```

Dense-TP smoke preflight example:

```bash
DD_SMOKE_PREFLIGHT_ONLY=1 GPUS_PER_NODE=8 TENSOR_MODEL_PARALLEL_SIZE=2 \
  EXPERT_TENSOR_PARALLEL_SIZE=1 EXPERT_MODEL_PARALLEL_SIZE=4 \
  NUM_EXPERTS=8 EXPERT_REPLICATION_FACTOR=2 MOE_ROUTER_TOPK=2 \
  examples/dd_moe_topk_replica_smoke.sh
```

### Multi-GPU Top-k Smoke Script

```bash
cd /mnt/sdb1/ltt/ltt/ant/Megatron-LM

GPUS_PER_NODE=8 \
NUM_EXPERTS=8 \
EXPERT_MODEL_PARALLEL_SIZE=8 \
EXPERT_REPLICATION_FACTOR=2 \
MOE_ROUTER_TOPK=2 \
GPU_ROUTER_LOG_INTERVAL=10 \
TRAIN_ITERS=20 \
examples/dd_moe_topk_replica_smoke.sh
```

Use `GPU_ROUTER_LOG_INTERVAL=0` to disable DD planner/dedup logs on large runs.

### 1. Tiny Smoke Test

```bash
cd /mnt/sdb1/ltt/ltt/ant/Megatron-LM

mkdir -p /mnt/sdb1/ltt/ltt/ant/tmp_dd_smoke_ckpt

python -m torch.distributed.run --nproc_per_node 2 pretrain_gpt.py \
  --use-mcore-models \
  --transformer-impl local \
  --normalization LayerNorm \
  --position-embedding-type rope \
  --rope-type rope \
  --rotary-base 10000 \
  --no-rope-fusion \
  --no-persist-layer-norm \
  --disable-bias-linear \
  --num-layers 2 \
  --hidden-size 128 \
  --ffn-hidden-size 256 \
  --num-attention-heads 4 \
  --seq-length 32 \
  --max-position-embeddings 32 \
  --num-experts 4 \
  --expert-model-parallel-size 2 \
  --moe-router-topk 2 \
  --moe-router-load-balancing-type none \
  --moe-aux-loss-coeff 0.0 \
  --moe-layer-freq 1 \
  --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1 \
  --micro-batch-size 1 \
  --global-batch-size 2 \
  --train-iters 1 \
  --eval-interval 1 \
  --eval-iters 1 \
  --lr 1e-4 \
  --min-lr 1e-5 \
  --lr-decay-style cosine \
  --weight-decay 0.1 \
  --clip-grad 1.0 \
  --bf16 \
  --mock-data \
  --tokenizer-type NullTokenizer \
  --vocab-size 1024 \
  --split 100,0,0 \
  --save /mnt/sdb1/ltt/ltt/ant/tmp_dd_smoke_ckpt \
  --save-interval 1 \
  --log-interval 1 \
  --enable-gpu-router \
  --expert-replication-factor 2 \
  --gpu-router-mode comm_load \
  --dispatch-alpha 0.0 \
  --dispatch-beta 1.0 \
  --comp-coeff 1.0
```

### 2. Slightly Larger Check

```bash
cd /mnt/sdb1/ltt/ltt/ant/Megatron-LM

python -m torch.distributed.run --nproc_per_node 4 pretrain_gpt.py \
  --use-mcore-models \
  --transformer-impl local \
  --normalization LayerNorm \
  --position-embedding-type rope \
  --rope-type rope \
  --rotary-base 10000 \
  --no-rope-fusion \
  --no-persist-layer-norm \
  --disable-bias-linear \
  --num-layers 4 \
  --hidden-size 512 \
  --ffn-hidden-size 1024 \
  --num-attention-heads 8 \
  --seq-length 128 \
  --max-position-embeddings 128 \
  --num-experts 8 \
  --expert-model-parallel-size 4 \
  --moe-router-topk 2 \
  --moe-router-load-balancing-type none \
  --moe-aux-loss-coeff 0.0 \
  --moe-layer-freq 1 \
  --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1 \
  --micro-batch-size 1 \
  --global-batch-size 4 \
  --train-iters 2 \
  --eval-interval 2 \
  --eval-iters 1 \
  --lr 1e-4 \
  --min-lr 1e-5 \
  --lr-decay-style cosine \
  --weight-decay 0.1 \
  --clip-grad 1.0 \
  --bf16 \
  --mock-data \
  --tokenizer-type NullTokenizer \
  --vocab-size 2048 \
  --split 100,0,0 \
  --save /mnt/sdb1/ltt/ltt/ant/tmp_dd_smoke_ckpt_4gpu \
  --save-interval 2 \
  --log-interval 1 \
  --enable-gpu-router \
  --expert-replication-factor 2 \
  --gpu-router-mode comm_load \
  --dispatch-alpha 0.0 \
  --dispatch-beta 1.0 \
  --comp-coeff 1.0
```

## Current Limitation

This version is an experimental online validation path.

Important limitation:

- replicated experts are logical replicas in the current routing/dispatch path
- there is no explicit parameter tying or synchronization between replicas yet

So this patch is appropriate for:

- validating planner behavior
- validating online logging and load/comm proxy changes
- validating code-path feasibility

It is not yet the final semantics-preserving replicated-expert training system.

## Calibration Workflow

Recommended workflow:

1. Before training, measure constants for the current model shape.
2. Read the measured values from json.
3. Pass them into the training command.

### Measure constants

```bash
cd /mnt/sdb1/ltt/ltt/ant/Megatron-LM

python -m torch.distributed.run --nproc_per_node 2 tools/measure_moe_constants.py \
  --hidden-size 128 \
  --ffn-hidden-size 256 \
  --dtype bf16 \
  --output /mnt/sdb1/ltt/ltt/ant/moe_constants_2gpu.json
```

### Use the measured values

Map the json fields as:

- `comm_fit.intercept_ms` -> `--dispatch-alpha`
- `comm_fit.slope_ms_per_unit` -> `--dispatch-beta`
- `compute_fit.slope_ms_per_unit` -> `--comp-coeff`

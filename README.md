# moe_infra

This directory contains the MoE-infra patch files extracted from the local Megatron-LM tree.

## Contents

- `megatron/core/transformer/moe/expert_replica_routing.py`: expert replica planner; `load_only` and `comm_load` planning; `DD_PROFILE_PLANNER` logs.
- `megatron/core/transformer/moe/moe_layer.py`: MoE integration, replica synchronization hooks, `DD_PROFILE` logs.
- `megatron/core/transformer/moe/token_dispatcher.py`: dispatcher changes and optional rank dedup dispatch gate.
- `megatron/core/transformer/moe/rank_dedup.py`: rank-level dedup helper.
- `megatron/core/transformer/transformer_config.py`: config fields for GPU router and expert replication.
- `megatron/training/arguments.py`: CLI flags.
- `megatron/core/distributed/finalize_model_grads.py`: replica gradient sync hook.
- `megatron/training/training.py`: replica parameter sync after optimizer step.
- `examples/glm-4.7-flash/`: GLM test scripts and logs directory.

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
  megatron/core/transformer/transformer_config.py \
  megatron/training/arguments.py \
  megatron/core/distributed/finalize_model_grads.py \
  megatron/training/training.py
```

## Profiling Logs

Run `test_2_load_only.sh` or `test_3_comm_load.sh`, then inspect:

```bash
grep "DD_PROFILE" examples/glm-4.7-flash/log/*.log
grep "DD_PROFILE_PLANNER" examples/glm-4.7-flash/log/*.log
```

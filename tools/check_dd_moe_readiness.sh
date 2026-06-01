#!/bin/bash

# DD: one-command readiness check before moving the experimental MoE path to larger machines.

set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

cd "${ROOT_DIR}"

printf 'DD readiness: python syntax\n'
python -m py_compile \
  megatron/core/transformer/transformer_config.py \
  megatron/training/arguments.py \
  megatron/core/transformer/moe/moe_layer.py \
  megatron/core/transformer/moe/token_dispatcher.py \
  megatron/core/transformer/moe/expert_replica_routing.py \
  megatron/core/transformer/moe/rank_dedup.py \
  megatron/core/distributed/finalize_model_grads.py \
  megatron/training/training.py \
  tools/check_moe_dedup_correctness.py \
  tools/measure_moe_constants.py

printf 'DD readiness: shell syntax\n'
bash -n examples/dd_moe_topk_replica_smoke.sh

printf 'DD readiness: local dedup correctness\n'
python tools/check_moe_dedup_correctness.py

printf 'DD readiness: smoke preflight\n'
DD_SMOKE_PREFLIGHT_ONLY=1 examples/dd_moe_topk_replica_smoke.sh

if [[ "${RUN_REPLICA_SYNC:-0}" == "1" ]]; then
  REPLICA_SYNC_GPUS=${REPLICA_SYNC_GPUS:-2}
  printf 'DD readiness: distributed replica correctness with %s GPU(s)\n' "${REPLICA_SYNC_GPUS}"
  python -m torch.distributed.run --nproc_per_node "${REPLICA_SYNC_GPUS}" \
    tools/check_moe_dedup_correctness.py --replica-sync
else
  printf 'DD readiness: skip distributed replica correctness (set RUN_REPLICA_SYNC=1 to enable)\n'
fi

if [[ "${RUN_SMOKE:-0}" == "1" ]]; then
  printf 'DD readiness: smoke training\n'
  GPUS_PER_NODE=${GPUS_PER_NODE:-2} \
  NUM_EXPERTS=${NUM_EXPERTS:-${GPUS_PER_NODE:-2}} \
  EXPERT_MODEL_PARALLEL_SIZE=${EXPERT_MODEL_PARALLEL_SIZE:-${GPUS_PER_NODE:-2}} \
  EXPERT_REPLICATION_FACTOR=${EXPERT_REPLICATION_FACTOR:-2} \
  MOE_ROUTER_TOPK=${MOE_ROUTER_TOPK:-2} \
  TRAIN_ITERS=${TRAIN_ITERS:-2} \
  GPU_ROUTER_LOG_INTERVAL=${GPU_ROUTER_LOG_INTERVAL:-1} \
  examples/dd_moe_topk_replica_smoke.sh
else
  printf 'DD readiness: skip smoke training (set RUN_SMOKE=1 to enable)\n'
fi

printf 'DD readiness: ok\n'

#!/bin/bash

# DD: multi-GPU smoke test for top-k MoE expert replicas with rank-level dispatch dedup.

set -euo pipefail

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

GPUS_PER_NODE=${GPUS_PER_NODE:-2}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6000}

NUM_LAYERS=${NUM_LAYERS:-2}
HIDDEN_SIZE=${HIDDEN_SIZE:-128}
FFN_HIDDEN_SIZE=${FFN_HIDDEN_SIZE:-256}
NUM_ATTENTION_HEADS=${NUM_ATTENTION_HEADS:-4}
SEQ_LENGTH=${SEQ_LENGTH:-64}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$((GPUS_PER_NODE * NNODES))}
TRAIN_ITERS=${TRAIN_ITERS:-5}
TENSOR_MODEL_PARALLEL_SIZE=${TENSOR_MODEL_PARALLEL_SIZE:-1}
EXPERT_TENSOR_PARALLEL_SIZE=${EXPERT_TENSOR_PARALLEL_SIZE:-1}
PIPELINE_MODEL_PARALLEL_SIZE=${PIPELINE_MODEL_PARALLEL_SIZE:-1}

NUM_EXPERTS=${NUM_EXPERTS:-$GPUS_PER_NODE}
MOE_ROUTER_TOPK=${MOE_ROUTER_TOPK:-2}
EXPERT_REPLICATION_FACTOR=${EXPERT_REPLICATION_FACTOR:-2}
EXPERT_MODEL_PARALLEL_SIZE=${EXPERT_MODEL_PARALLEL_SIZE:-$GPUS_PER_NODE}

GPU_ROUTER_MODE=${GPU_ROUTER_MODE:-comm_load}
DISPATCH_ALPHA=${DISPATCH_ALPHA:-0.05763804851329956}
DISPATCH_BETA=${DISPATCH_BETA:-8.518401637300705e-09}
COMP_COEFF=${COMP_COEFF:-1.3222685295768413e-05}

WORLD_SIZE=$((GPUS_PER_NODE * NNODES))

fail() {
  printf 'DD smoke preflight failed: %s\n' "$1" >&2
  exit 1
}

is_positive_int() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

is_nonnegative_int() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

# DD: fail before launching distributed workers when the replicated MoE layout is invalid.
is_positive_int "${GPUS_PER_NODE}" || fail "GPUS_PER_NODE must be a positive integer, got ${GPUS_PER_NODE}"
is_positive_int "${NNODES}" || fail "NNODES must be a positive integer, got ${NNODES}"
is_nonnegative_int "${NODE_RANK}" || fail "NODE_RANK must be a non-negative integer, got ${NODE_RANK}"
(( NODE_RANK < NNODES )) || fail "NODE_RANK (${NODE_RANK}) must be smaller than NNODES (${NNODES})"
is_positive_int "${NUM_EXPERTS}" || fail "NUM_EXPERTS must be a positive integer, got ${NUM_EXPERTS}"
is_positive_int "${MOE_ROUTER_TOPK}" || fail "MOE_ROUTER_TOPK must be a positive integer, got ${MOE_ROUTER_TOPK}"
is_positive_int "${EXPERT_REPLICATION_FACTOR}" || fail "EXPERT_REPLICATION_FACTOR must be a positive integer, got ${EXPERT_REPLICATION_FACTOR}"
is_positive_int "${EXPERT_MODEL_PARALLEL_SIZE}" || fail "EXPERT_MODEL_PARALLEL_SIZE must be a positive integer, got ${EXPERT_MODEL_PARALLEL_SIZE}"
is_positive_int "${TENSOR_MODEL_PARALLEL_SIZE}" || fail "TENSOR_MODEL_PARALLEL_SIZE must be a positive integer, got ${TENSOR_MODEL_PARALLEL_SIZE}"
is_positive_int "${EXPERT_TENSOR_PARALLEL_SIZE}" || fail "EXPERT_TENSOR_PARALLEL_SIZE must be a positive integer, got ${EXPERT_TENSOR_PARALLEL_SIZE}"
is_positive_int "${PIPELINE_MODEL_PARALLEL_SIZE}" || fail "PIPELINE_MODEL_PARALLEL_SIZE must be a positive integer, got ${PIPELINE_MODEL_PARALLEL_SIZE}"
(( WORLD_SIZE % TENSOR_MODEL_PARALLEL_SIZE == 0 )) || fail "WORLD_SIZE (${WORLD_SIZE}) must be divisible by TENSOR_MODEL_PARALLEL_SIZE (${TENSOR_MODEL_PARALLEL_SIZE})"
(( PIPELINE_MODEL_PARALLEL_SIZE == 1 )) || fail "DD replica correctness currently requires PIPELINE_MODEL_PARALLEL_SIZE=1"
(( EXPERT_TENSOR_PARALLEL_SIZE == 1 )) || fail "DD rank dedup currently requires EXPERT_TENSOR_PARALLEL_SIZE=1; ordinary TP may be >1"
(( EXPERT_MODEL_PARALLEL_SIZE <= WORLD_SIZE )) || fail "EXPERT_MODEL_PARALLEL_SIZE (${EXPERT_MODEL_PARALLEL_SIZE}) cannot exceed WORLD_SIZE (${WORLD_SIZE})"
(( WORLD_SIZE % (TENSOR_MODEL_PARALLEL_SIZE * PIPELINE_MODEL_PARALLEL_SIZE) == 0 )) || fail "WORLD_SIZE must be divisible by TENSOR_MODEL_PARALLEL_SIZE * PIPELINE_MODEL_PARALLEL_SIZE"
(( (WORLD_SIZE / (TENSOR_MODEL_PARALLEL_SIZE * PIPELINE_MODEL_PARALLEL_SIZE)) % EXPERT_MODEL_PARALLEL_SIZE == 0 )) || fail "data-parallel group size must be divisible by EXPERT_MODEL_PARALLEL_SIZE"
(( MOE_ROUTER_TOPK <= NUM_EXPERTS )) || fail "MOE_ROUTER_TOPK (${MOE_ROUTER_TOPK}) cannot exceed NUM_EXPERTS (${NUM_EXPERTS})"
(( NUM_EXPERTS * EXPERT_REPLICATION_FACTOR >= EXPERT_MODEL_PARALLEL_SIZE )) || fail "NUM_EXPERTS * EXPERT_REPLICATION_FACTOR must cover EP ranks"
(( (NUM_EXPERTS * EXPERT_REPLICATION_FACTOR) % EXPERT_MODEL_PARALLEL_SIZE == 0 )) || fail "NUM_EXPERTS * EXPERT_REPLICATION_FACTOR must be divisible by EXPERT_MODEL_PARALLEL_SIZE"
(( HIDDEN_SIZE % NUM_ATTENTION_HEADS == 0 )) || fail "HIDDEN_SIZE (${HIDDEN_SIZE}) must be divisible by NUM_ATTENTION_HEADS (${NUM_ATTENTION_HEADS})"
(( NUM_ATTENTION_HEADS % TENSOR_MODEL_PARALLEL_SIZE == 0 )) || fail "NUM_ATTENTION_HEADS (${NUM_ATTENTION_HEADS}) must be divisible by TENSOR_MODEL_PARALLEL_SIZE (${TENSOR_MODEL_PARALLEL_SIZE})"

printf 'DD smoke config: world_size=%s tp=%s etp=%s pp=%s ep=%s num_experts=%s topk=%s replica=%s router=%s\n' \
  "${WORLD_SIZE}" "${TENSOR_MODEL_PARALLEL_SIZE}" "${EXPERT_TENSOR_PARALLEL_SIZE}" \
  "${PIPELINE_MODEL_PARALLEL_SIZE}" "${EXPERT_MODEL_PARALLEL_SIZE}" \
  "${NUM_EXPERTS}" "${MOE_ROUTER_TOPK}" "${EXPERT_REPLICATION_FACTOR}" \
  "${GPU_ROUTER_MODE}"

if [[ "${DD_SMOKE_PREFLIGHT_ONLY:-0}" == "1" ]]; then
  printf 'DD smoke preflight ok\n'
  exit 0
fi

python -m torch.distributed.run \
  --nproc_per_node "${GPUS_PER_NODE}" \
  --nnodes "${NNODES}" \
  --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  pretrain_gpt.py \
  --use-mcore-models \
  --transformer-impl local \
  --num-layers "${NUM_LAYERS}" \
  --hidden-size "${HIDDEN_SIZE}" \
  --ffn-hidden-size "${FFN_HIDDEN_SIZE}" \
  --num-attention-heads "${NUM_ATTENTION_HEADS}" \
  --seq-length "${SEQ_LENGTH}" \
  --max-position-embeddings "${SEQ_LENGTH}" \
  --micro-batch-size "${MICRO_BATCH_SIZE}" \
  --global-batch-size "${GLOBAL_BATCH_SIZE}" \
  --train-iters "${TRAIN_ITERS}" \
  --lr 1e-4 \
  --min-lr 1e-5 \
  --lr-decay-style cosine \
  --weight-decay 0.01 \
  --clip-grad 1.0 \
  --bf16 \
  --mock-data \
  --tokenizer-type NullTokenizer \
  --vocab-size 1024 \
  --split 100,0,0 \
  --tensor-model-parallel-size "${TENSOR_MODEL_PARALLEL_SIZE}" \
  --expert-tensor-parallel-size "${EXPERT_TENSOR_PARALLEL_SIZE}" \
  --pipeline-model-parallel-size "${PIPELINE_MODEL_PARALLEL_SIZE}" \
  --num-experts "${NUM_EXPERTS}" \
  --moe-layer-freq 1 \
  --moe-router-topk "${MOE_ROUTER_TOPK}" \
  --moe-router-load-balancing-type none \
  --moe-aux-loss-coeff 0.0 \
  --expert-model-parallel-size "${EXPERT_MODEL_PARALLEL_SIZE}" \
  --moe-token-dispatcher-type alltoall \
  --disable-bias-linear \
  --swiglu \
  --enable-gpu-router \
  --expert-replication-factor "${EXPERT_REPLICATION_FACTOR}" \
  --gpu-router-mode "${GPU_ROUTER_MODE}" \
  --dispatch-alpha "${DISPATCH_ALPHA}" \
  --dispatch-beta "${DISPATCH_BETA}" \
  --comp-coeff "${COMP_COEFF}" \
  --no-rope-fusion \
  --no-persist-layer-norm \
  --log-interval 1 \
  --eval-iters 0 \
  --eval-interval 1000 \
  --save-interval 1000

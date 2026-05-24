#!/bin/bash
# Shared GLM-4.7-Flash H100 large benchmark launcher.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

source /opt/conda/bin/activate megatron 2>/dev/null || echo "Using system Python"

TEST_NAME=${TEST_NAME:?TEST_NAME is required}
OUTPUT_NAME=${OUTPUT_NAME:?OUTPUT_NAME is required}
EXPERT_REPLICATION_FACTOR=${EXPERT_REPLICATION_FACTOR:?EXPERT_REPLICATION_FACTOR is required}
GPU_ROUTER_MODE=${GPU_ROUTER_MODE:?GPU_ROUTER_MODE is required}

NNODES=${NNODES:-1}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29600}
TRAIN_SAMPLES=${TRAIN_SAMPLES:-1600}
SEQ_LENGTH=${SEQ_LENGTH:-2048}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
LOG_INTERVAL=${LOG_INTERVAL:-1}
LOG_DIR=${LOG_DIR:-${SCRIPT_DIR}/log}
OUTPUT_PATH=${OUTPUT_PATH:-${REPO_ROOT}/output/${OUTPUT_NAME}}
DISPATCH_ALPHA=${DISPATCH_ALPHA:-0.0}
DISPATCH_BETA=${DISPATCH_BETA:-0.0}
COMP_COEFF=${COMP_COEFF:-1.0}
ENABLE_RANK_DEDUP_DISPATCH=${ENABLE_RANK_DEDUP_DISPATCH:-0}
mkdir -p "${LOG_DIR}" "${OUTPUT_PATH}"

if [[ "${ENABLE_RANK_DEDUP_DISPATCH}" != "0" && "${ENABLE_RANK_DEDUP_DISPATCH}" != "1" ]]; then
    echo "ENABLE_RANK_DEDUP_DISPATCH must be 0 or 1, got: ${ENABLE_RANK_DEDUP_DISPATCH}" >&2
    exit 1
fi

DEDUP_SUFFIX="no_dedup"
if [[ "${ENABLE_RANK_DEDUP_DISPATCH}" == "1" ]]; then
    DEDUP_SUFFIX="dedup"
fi
LOG_FILE="${LOG_DIR}/${TEST_NAME}_${DEDUP_SUFFIX}_${TRAIN_SAMPLES}s_${SEQ_LENGTH}seq.log"

echo "========== GLM-4.7-Flash H100 Large: ${TEST_NAME} =========="
echo "REPO_ROOT=${REPO_ROOT}"
echo "TRAIN_SAMPLES=${TRAIN_SAMPLES} SEQ_LENGTH=${SEQ_LENGTH} GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE}"
echo "EXPERT_REPLICATION_FACTOR=${EXPERT_REPLICATION_FACTOR} GPU_ROUTER_MODE=${GPU_ROUTER_MODE}"
echo "DISPATCH_ALPHA=${DISPATCH_ALPHA} DISPATCH_BETA=${DISPATCH_BETA} COMP_COEFF=${COMP_COEFF}"
echo "ENABLE_RANK_DEDUP_DISPATCH=${ENABLE_RANK_DEDUP_DISPATCH}"
echo "LOG_FILE=${LOG_FILE}"

DISTRIBUTED_ARGS="
    --nproc_per_node=${NPUS_PER_NODE}
    --nnodes=${NNODES}
    --master_addr=${MASTER_ADDR}
    --master_port=${MASTER_PORT}
"

MODEL_ARGS="
    --num-layers 8
    --hidden-size 2048
    --ffn-hidden-size 10240
    --num-attention-heads 20
    --num-query-groups 20
    --kv-channels 1
    --max-position-embeddings 202752
    --make-vocab-size-divisible-by 1
    --position-embedding-type rope
    --rotary-base 1000000
    --normalization RMSNorm
    --norm-epsilon 1e-5
    --swiglu
    --untie-embeddings-and-output-weights
    --disable-bias-linear
    --init-method-std 0.02
    --multi-latent-attention
    --q-lora-rank 768
    --kv-lora-rank 512
    --qk-head-dim 192
    --qk-pos-emb-head-dim 64
    --v-head-dim 256
    --qk-layernorm
    --rotary-scaling-factor 1.0
    --mscale 1.0
    --mscale-all-dim 1.0
    --num-experts 64
    --moe-layer-freq "[0]+[1]*7"
    --moe-ffn-hidden-size 1536
    --moe-shared-expert-intermediate-size 1536
    --moe-router-topk 4
    --moe-router-topk-scaling-factor 1.8
    --moe-router-load-balancing-type aux_loss
    --moe-aux-loss-coeff 1e-4
    --moe-router-score-function sigmoid
    --moe-router-enable-expert-bias
    --moe-router-bias-update-rate 1e-3
    --moe-router-pre-softmax
    --moe-router-dtype fp32
    --moe-router-num-groups 1
    --moe-router-group-topk 1
    --moe-token-dispatcher-type alltoall
    --moe-token-drop-policy probs
    --moe-grouped-gemm
    --mtp-num-layers 1
    --mtp-loss-scaling-factor 0.1
    --attention-dropout 0.0
    --hidden-dropout 0.0
"

TRAINING_ARGS="
    --micro-batch-size ${MICRO_BATCH_SIZE}
    --global-batch-size ${GLOBAL_BATCH_SIZE}
    --train-samples ${TRAIN_SAMPLES}
    --seq-length ${SEQ_LENGTH}
    --tokenizer-type NullTokenizer
    --vocab-size 154880
    --mock-data
    --split 99,1,0
    --optimizer adam
    --adam-beta1 0.9
    --adam-beta2 0.95
    --adam-eps 1e-8
    --lr 1e-4
    --min-lr 1e-5
    --lr-warmup-init 1e-6
    --lr-decay-style cosine
    --lr-warmup-samples 16
    --lr-decay-samples 128
    --weight-decay 0.1
    --clip-grad 1.0
    --bf16
    --tensor-model-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --use-distributed-optimizer
    --recompute-granularity selective
    --moe-layer-recompute
    --save-interval 10000
    --no-save-optim
    --auto-detect-ckpt-format
    --eval-iters 0
    --eval-interval 10000
    --log-interval ${LOG_INTERVAL}
    --log-throughput
    --logging-level 20
    --use-mcore-models
    --use-flash-attn
    --no-masked-softmax-fusion
    --no-rope-fusion
    --manual-gc
    --manual-gc-interval 10
    --no-check-for-nan-in-loss-and-grad
    --num-workers 2
    --no-create-attention-mask-in-dataloader
    --distributed-timeout-minutes 5
    --enable-experimental
    --enable-gpu-router
    --expert-replication-factor ${EXPERT_REPLICATION_FACTOR}
    --gpu-router-mode ${GPU_ROUTER_MODE}
    --dispatch-alpha ${DISPATCH_ALPHA}
    --dispatch-beta ${DISPATCH_BETA}
    --comp-coeff ${COMP_COEFF}
    --gpu-router-log-interval 0
"

if [[ "${ENABLE_RANK_DEDUP_DISPATCH}" == "1" ]]; then
    TRAINING_ARGS+=" --enable-rank-dedup-dispatch"
fi

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}"

torchrun ${DISTRIBUTED_ARGS} pretrain_gpt.py ${MODEL_ARGS} ${TRAINING_ARGS} 2>&1 | tee "${LOG_FILE}"

echo "${TEST_NAME} completed: ${LOG_FILE}"

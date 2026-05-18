#!/bin/bash
# ==============================================================================
# GLM-4.7-Flash Configuration - Base Training Script
# ==============================================================================
# Based on: GLM-4.7-Flash config
# - hidden_size: 2048
# - num_layers: 8 (reduced from 47 for testing)
# - num_attention_heads: 20
# - num_key_value_heads: 20
# - vocab_size: 154880
# - max_position_embeddings: 202752
# - num_experts: 64 (routed) + 1 (shared)
# - num_experts_per_tok: 4
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

source /opt/conda/bin/activate megatron 2>/dev/null || echo "Using system Python"

echo "========== GLM-4.7-Flash Training =========="

OUTPUT_PATH="${OUTPUT_PATH:-${REPO_ROOT}/output/glm47_flash}"
mkdir -p "${OUTPUT_PATH}"

NNODES=${NNODES:-1}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29510}

DISTRIBUTED_ARGS="
    --nproc_per_node=${NPUS_PER_NODE}
    --nnodes=${NNODES}
    --master_addr=${MASTER_ADDR}
    --master_port=${MASTER_PORT}
"

# GLM-4.7-Flash Model Configuration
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
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0.0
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
    --micro-batch-size 1
    --global-batch-size 8
    --train-samples 400
    --seq-length 2048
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
    --log-interval 1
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
    --expert-replication-factor 2
    --gpu-router-mode comm_load
    --dispatch-alpha 10.0
    --dispatch-beta 0.001
    --comp-coeff 0.00137
    --gpu-router-log-interval 10
"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}"

torchrun ${DISTRIBUTED_ARGS} pretrain_gpt.py ${MODEL_ARGS} ${TRAINING_ARGS} 2>&1 | tee "${SCRIPT_DIR}/log_glm47_flash.log"

echo "GLM-4.7-Flash training completed!"

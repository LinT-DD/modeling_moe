#!/bin/bash

# Runs a DeepSeek-v4-pro-like MoE GPT training job with mock data.

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-"6000"}
NNODES=${SLURM_NNODES:-"1"}
NODE_RANK=${RANK:-"0"}
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

CHECKPOINT_PATH=${1:-"checkpoints/deepseek_v4_pro_mock"}

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NNODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)

MODEL_ARGS=(
    --use-mcore-models
    --transformer-impl local
    --normalization RMSNorm
    --position-embedding-type rope
    --rope-type rope
    --rotary-base 10000
    --no-rope-fusion
    --no-persist-layer-norm
    --disable-bias-linear
    --swiglu
    --untie-embeddings-and-output-weights
    --num-layers ${NUM_LAYERS:-4}
    --hidden-size ${HIDDEN_SIZE:-7168}
    --ffn-hidden-size ${FFN_HIDDEN_SIZE:-18432}
    --num-attention-heads ${NUM_ATTENTION_HEADS:-128}
    --num-query-groups ${NUM_QUERY_GROUPS:-1}
    --seq-length ${SEQ_LENGTH:-512}
    --max-position-embeddings ${MAX_POSITION_EMBEDDINGS:-512}
    --attention-dropout 0.0
    --hidden-dropout 0.0
)

MOE_ARGS=(
    --num-experts ${NUM_EXPERTS:-384}
    --moe-router-topk ${MOE_ROUTER_TOPK:-6}
    --moe-router-load-balancing-type ${MOE_ROUTER_LOAD_BALANCING_TYPE:-none}
    --moe-aux-loss-coeff ${MOE_AUX_LOSS_COEFF:-0.0}
    --moe-layer-freq ${MOE_LAYER_FREQ:-1}
    --moe-shared-expert-intermediate-size ${MOE_SHARED_EXPERT_INTERMEDIATE_SIZE:-3072}
    --expert-model-parallel-size ${EXPERT_MODEL_PARALLEL_SIZE:-4}
)

DATA_ARGS=(
    --mock-data
    --tokenizer-type NullTokenizer
    --vocab-size ${VOCAB_SIZE:-129280}
    --split ${DATA_SPLIT:-100,0,0}
)

TRAINING_ARGS=(
    --micro-batch-size ${MICRO_BATCH_SIZE:-1}
    --global-batch-size ${GLOBAL_BATCH_SIZE:-4}
    --train-iters ${TRAIN_ITERS:-10}
    --lr ${LR:-1e-4}
    --min-lr ${MIN_LR:-1e-5}
    --lr-decay-style cosine
    --weight-decay ${WEIGHT_DECAY:-0.1}
    --clip-grad ${CLIP_GRAD:-1.0}
    --bf16
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size ${TENSOR_MODEL_PARALLEL_SIZE:-1}
    --pipeline-model-parallel-size ${PIPELINE_MODEL_PARALLEL_SIZE:-1}
)

LOGGING_ARGS=(
    --log-interval ${LOG_INTERVAL:-1}
    --save-interval ${SAVE_INTERVAL:-10}
    --save $CHECKPOINT_PATH
    --tensorboard-dir "${CHECKPOINT_PATH}/tensorboard"
)

if [ -n "${WANDB_API_KEY}" ]; then
    LOGGING_ARGS+=(
        --wandb-project ${WANDB_PROJECT:-"DeepSeekV4ProMock"}
        --wandb-exp-name ${WANDB_NAME:-"deepseek_v4_pro_mock"}
    )
fi

PYTHONUNBUFFERED=1 python -m torch.distributed.run ${DISTRIBUTED_ARGS[@]} pretrain_gpt.py \
    ${MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${LOGGING_ARGS[@]}

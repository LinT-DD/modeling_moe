#!/bin/bash
# ==============================================================================
# Mixtral-8x7B - real-data expert-load imbalance test
# Uses sampled Wikipedia text and the Mixtral tokenizer.
#
# Note: this script does not load HuggingFace safetensors directly. Unless you add
# a converted Megatron checkpoint via CHECKPOINT_PATH/LOAD_CHECKPOINT, router
# weights are randomly initialized.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export TORCHINDUCTOR_DISABLE=${TORCHINDUCTOR_DISABLE:-1}
export TORCH_COMPILE_DISABLE=${TORCH_COMPILE_DISABLE:-1}
export TORCHDYNAMO_DISABLE=${TORCHDYNAMO_DISABLE:-1}

echo "========== Environment Info =========="
echo "Python: $(which python)"
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "======================================="

echo ""
echo "========== Mixtral real-data expert-load test =========="

NNODES=${NNODES:-1}
GPUS_PER_NODE=${GPUS_PER_NODE:-2}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29541}
NODE_RANK=${NODE_RANK:-0}

MIXTRAL_DIR=${MIXTRAL_DIR:-/mnt/sdb1/ltt/ltt/moe/model/Mixtral-8x7B}
TOKENIZER_MODEL=${TOKENIZER_MODEL:-${MIXTRAL_DIR}/tokenizer.model}
RAW_TEXT=${RAW_TEXT:-/mnt/sdb1/ltt/ltt/ant/data/wiki-data/wiki_text_100k.txt}
JSONL_TEXT=${JSONL_TEXT:-/mnt/sdb1/ltt/ltt/ant/data/wiki-data/wiki_text_100k.jsonl}
DATA_BASE_PREFIX=${DATA_BASE_PREFIX:-/mnt/sdb1/ltt/ltt/ant/data/wiki-data/wiki_text_100k}
DATA_PREFIX=${DATA_PREFIX:-${DATA_BASE_PREFIX}_text_document}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-}
LOAD_CHECKPOINT=${LOAD_CHECKPOINT:-0}

if [ ! -f "${TOKENIZER_MODEL}" ]; then
    echo "Missing tokenizer: ${TOKENIZER_MODEL}" >&2
    exit 1
fi

if [ ! -f "${RAW_TEXT}" ]; then
    echo "Missing raw text: ${RAW_TEXT}" >&2
    exit 1
fi

if [ ! -f "${DATA_PREFIX}.bin" ] || [ ! -f "${DATA_PREFIX}.idx" ]; then
    if [ ! -f "${JSONL_TEXT}" ]; then
        echo "Converting plain text to JSONL: ${JSONL_TEXT}"
        python - <<PY
import json
from pathlib import Path

src = Path("${RAW_TEXT}")
dst = Path("${JSONL_TEXT}")
with src.open("r", encoding="utf-8") as r, dst.open("w", encoding="utf-8") as w:
    for line in r:
        text = line.strip()
        if text:
            w.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
PY
    fi
    echo "Megatron indexed dataset not found. Preprocessing ${RAW_TEXT} ..."
    python tools/preprocess_data.py \
        --input "${JSONL_TEXT}" \
        --json-keys text \
        --output-prefix "${DATA_BASE_PREFIX}" \
        --tokenizer-type Llama2Tokenizer \
        --tokenizer-model "${TOKENIZER_MODEL}" \
        --append-eod \
        --workers ${PREPROCESS_WORKERS:-8}
fi

DISTRIBUTED_ARGS=(
    --nproc_per_node "${GPUS_PER_NODE}"
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
)

MODEL_ARGS=(
    --use-mcore-models
    --disable-bias-linear
    --seq-length ${SEQ_LENGTH:-512}
    --max-position-embeddings 32768
    --num-layers ${NUM_LAYERS:-2}
    --hidden-size 4096
    --ffn-hidden-size 14336
    --num-attention-heads 32
    --init-method-std 0.01
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --normalization RMSNorm
    --norm-epsilon 1e-5
    --position-embedding-type rope
    --swiglu
    --untie-embeddings-and-output-weights
    --group-query-attention
    --num-query-groups 8
    --no-masked-softmax-fusion
    --no-position-embedding
    --rotary-base 1000000
)

MOE_ARGS=(
    --num-experts 8
    --moe-router-topk 2
    --moe-router-load-balancing-type none
    --moe-router-score-function softmax
    --moe-router-pre-softmax
    --moe-router-dtype fp32
    --moe-grouped-gemm
    --moe-token-dispatcher-type alltoall
)

DATA_ARGS=(
    --tokenizer-type Llama2Tokenizer
    --tokenizer-model "${TOKENIZER_MODEL}"
    --vocab-size 32000
    --data-path "${DATA_PREFIX}"
    --split 99,1,0
)

TRAINING_ARGS=(
    --micro-batch-size ${MICRO_BATCH_SIZE:-1}
    --global-batch-size ${GLOBAL_BATCH_SIZE:-2}
    --train-samples ${TRAIN_SAMPLES:-16}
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
    --expert-model-parallel-size ${EXPERT_MODEL_PARALLEL_SIZE:-2}
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-size ${PIPELINE_MODEL_PARALLEL_SIZE:-1}
    --context-parallel-size 1
    --recompute-granularity selective
    --moe-layer-recompute
    --eval-iters 0
    --eval-interval 10000
    --log-interval 1
    --log-throughput
    --logging-level 20
    --use-flash-attn
    --manual-gc
    --manual-gc-interval 10
    --no-check-for-nan-in-loss-and-grad
    --num-workers 2
    --distributed-timeout-minutes 5
    --enable-experimental
    --enable-gpu-router
    --expert-replication-factor ${EXPERT_REPLICATION_FACTOR:-1}
    --gpu-router-mode ${GPU_ROUTER_MODE:-load_only}
    --gpu-router-log-interval ${GPU_ROUTER_LOG_INTERVAL:-1}
)

CHECKPOINT_ARGS=()
if [ "${LOAD_CHECKPOINT}" = "1" ]; then
    if [ -z "${CHECKPOINT_PATH}" ]; then
        echo "LOAD_CHECKPOINT=1 requires CHECKPOINT_PATH=/path/to/megatron/checkpoint" >&2
        exit 1
    fi
    CHECKPOINT_ARGS+=(--load "${CHECKPOINT_PATH}" --no-load-optim --no-load-rng)
fi

torchrun "${DISTRIBUTED_ARGS[@]}" pretrain_gpt.py \
    "${MODEL_ARGS[@]}" \
    "${MOE_ARGS[@]}" \
    "${DATA_ARGS[@]}" \
    "${TRAINING_ARGS[@]}" \
    "${CHECKPOINT_ARGS[@]}"

echo "Mixtral real-data test complete."

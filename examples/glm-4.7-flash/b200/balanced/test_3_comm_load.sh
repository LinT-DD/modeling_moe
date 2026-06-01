#!/bin/bash
# ==============================================================================
# GLM-4.7-Flash - Experiment 3: Communication + Load (Comm_Load)
# ==============================================================================
# 启用专家复制 + GPU router (comm_load模式)
# 同时优化通信开销和计算负载
# 使用校准后的Alpha-Beta参数
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"


# 激活 conda 环境
export PATH=/opt/conda/envs/megatron-b200/bin:$PATH
export CONDA_DEFAULT_ENV=megatron-b200
export CUDA_HOME=/opt/conda/envs/megatron-b200
export LD_LIBRARY_PATH=/opt/conda/envs/megatron-b200/lib:${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST="10.0"
export TORCHINDUCTOR_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1

# 清理缓存
rm -rf ~/.cache/torch_extensions /tmp/torch_extensions /root/.cache/torch_extensions
rm -rf ~/.triton/cache ~/.cache/triton

echo "========== Environment Info =========="
echo "Python: $(which python)"
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "======================================="

echo ""
echo "Python: $(which python)"
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "======================================="


echo "========== GLM-4.7-Flash: Comm + Load (50 iterations) =========="

OUTPUT_PATH="${OUTPUT_PATH:-${REPO_ROOT}/output/glm47_comm_load}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/log}"
mkdir -p "${OUTPUT_PATH}" "${LOG_DIR}"

NNODES=${NNODES:-1}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29512}
ENABLE_RANK_DEDUP_DISPATCH=${ENABLE_RANK_DEDUP_DISPATCH:-0}
if [[ "${ENABLE_RANK_DEDUP_DISPATCH}" != "0" && "${ENABLE_RANK_DEDUP_DISPATCH}" != "1" ]]; then
    echo "ENABLE_RANK_DEDUP_DISPATCH must be 0 or 1, got: ${ENABLE_RANK_DEDUP_DISPATCH}" >&2
    exit 1
fi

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
    --micro-batch-size 1
    --global-batch-size 8
    --train-samples 400
    --seq-length 8192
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
    --dispatch-alpha 3.061243e-05
    --dispatch-beta 3.082963e-12
    --comp-coeff 2.323653e-07
"

DEDUP_LOG_SUFFIX="no_dedup"
if [[ "${ENABLE_RANK_DEDUP_DISPATCH}" == "1" ]]; then
    TRAINING_ARGS+=" --enable-rank-dedup-dispatch"
    DEDUP_LOG_SUFFIX="dedup"
fi

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}"

echo "REPO_ROOT=${REPO_ROOT}"
echo "ENABLE_RANK_DEDUP_DISPATCH=${ENABLE_RANK_DEDUP_DISPATCH}"
echo "GPU_ROUTER_MODE=comm_load"
echo "EXPERT_REPLICATION_FACTOR=2"
echo "LOG_FILE=${LOG_DIR}/log_3_comm_load_${DEDUP_LOG_SUFFIX}_50iter.log"

torchrun ${DISTRIBUTED_ARGS} ${REPO_ROOT}/pretrain_gpt.py ${MODEL_ARGS} ${TRAINING_ARGS} 

echo "Experiment 3 (Comm + Load) completed!"

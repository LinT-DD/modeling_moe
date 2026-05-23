#!/usr/bin/env bash
# ==============================================================================
# GLM-4.7-Flash - Experiment 0 B200: No Replication Baseline
# ==============================================================================
# 禁用专家复制 (replication_factor=1)
# 禁用GPU router优化
# B200 environment: /opt/conda/envs/megatron-b200 + /opt/cuda-12.8
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"
while [ "${REPO_ROOT}" != "/" ] && [ ! -f "${REPO_ROOT}/pretrain_gpt.py" ]; do
  REPO_ROOT="$(dirname "${REPO_ROOT}")"
done
if [ ! -f "${REPO_ROOT}/pretrain_gpt.py" ]; then
  echo "ERROR: could not find Megatron-LM root from ${SCRIPT_DIR}" >&2
  exit 1
fi
cd "${REPO_ROOT}"

CONDA_ENV_DIR="${CONDA_ENV_DIR:-/opt/conda/envs/megatron-b200}"
CUDA_HOME="${CUDA_HOME:-/opt/cuda-12.8}"
export CUDA_HOME
export PATH="${CONDA_ENV_DIR}/bin:${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
export TORCHINDUCTOR_DISABLE="${TORCHINDUCTOR_DISABLE:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

if [ "${CLEAR_TORCH_CACHE:-1}" = "1" ]; then
  rm -rf ~/.cache/torch ~/.triton /tmp/torchinductor_* /tmp/triton* || true
fi

echo "========== GLM-4.7-Flash B200: No Replication Baseline =========="
"${CONDA_ENV_DIR}/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("arch", torch.cuda.get_arch_list())
import fused_weight_gradient_mlp_cuda
print("fused_weight_gradient_mlp_cuda ok")
PY

OUTPUT_PATH="${OUTPUT_PATH:-${REPO_ROOT}/output/glm47_b200_no_replication}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/log}"
mkdir -p "${OUTPUT_PATH}" "${LOG_DIR}"

NNODES="${NNODES:-1}"
NPUS_PER_NODE="${NPUS_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-29513}"

DISTRIBUTED_ARGS="
    --standalone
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
    --moe-layer-freq [0]+[1]*7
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
    --disable-jit-fuser
    --no-persist-layer-norm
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
    --expert-replication-factor 1
    --gpu-router-mode none
"

"${CONDA_ENV_DIR}/bin/python" -m torch.distributed.run ${DISTRIBUTED_ARGS} \
  pretrain_gpt.py ${MODEL_ARGS} ${TRAINING_ARGS} \
  2>&1 | tee "${LOG_DIR}/test_0_no_replication_b200.log"

echo "Experiment 0 B200 completed."

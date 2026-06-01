#!/bin/bash
# ==============================================================================
# GLM-4.7-Flash 测试 - ep_size=4 + dedup on
# ==============================================================================
# 目的：验证 ep_size=4 时 dedup 的通信节省效果
# 预期：每个 rank 16 个专家，topk=4 更可能落在同一 rank，dedup 节省 ~30%
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

# 激活 conda 环境
export PATH=/opt/conda/envs/megatron-b200/bin:$PATH
export CONDA_DEFAULT_ENV=megatron-b200
export CUDA_HOME=/opt/conda/envs/megatron-b200
export CUDACXX=/opt/conda/envs/megatron-b200/bin/nvcc
export NVCC=/opt/conda/envs/megatron-b200/bin/nvcc
export LD_LIBRARY_PATH=/opt/conda/envs/megatron-b200/lib/python3.12/site-packages/nvidia/nccl/lib:/opt/conda/envs/megatron-b200/lib:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=/opt/conda/envs/megatron-b200/lib/python3.12/site-packages/nvidia/nccl/lib:${LIBRARY_PATH:-}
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
python - <<'PY'
import deep_ep
from deep_ep import Buffer
from megatron.core.transformer.moe import fused_a2a

print("DeepEP:", deep_ep.__version__, deep_ep.__file__)
print("DeepEP Buffer:", Buffer)
print("Megatron HAVE_DEEP_EP:", fused_a2a.HAVE_DEEP_EP)
assert fused_a2a.HAVE_DEEP_EP, "Megatron did not detect DeepEP"
PY
echo "======================================="

echo ""
echo "========== GLM-4.7-Flash: ep_size=4 + dedup ON =========="

NNODES=1
NPUS_PER_NODE=4
MASTER_ADDR=localhost
MASTER_PORT=29561

DISTRIBUTED_ARGS="
    --nproc_per_node=${NPUS_PER_NODE}
    --nnodes=${NNODES}
    --master_addr=${MASTER_ADDR}
    --master_port=${MASTER_PORT}
"

# 模型参数 - GLM-4.7-Flash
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
    --moe-router-score-function softmax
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

# 训练参数 - ep_size=4, dedup ON
TRAINING_ARGS="
    --enable-rank-dedup-dispatch
    --micro-batch-size 1
    --global-batch-size 4
    --train-samples 400
    --seq-length 2048
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model /home/admin/GLM-4.7-Flash
    --vocab-size 154880
    --data-path /home/admin/wiki-data/wiki_text_100k_text_document
    --split 99,1,0
    --load /home/admin/GLM-4.7-Flash
    --no-load-optim
    --no-load-rng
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
    --expert-model-parallel-size 4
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
    --expert-replication-factor 1
"

torchrun ${DISTRIBUTED_ARGS} ${REPO_ROOT}/pretrain_gpt.py ${MODEL_ARGS} ${TRAINING_ARGS}

echo "Experiment ep4+dedup completed!"

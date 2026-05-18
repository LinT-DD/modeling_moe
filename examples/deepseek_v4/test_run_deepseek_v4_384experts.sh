#!/bin/bash
# ==============================================================================
# DeepSeek-V4 with 384 Experts - Memory Optimized
# ==============================================================================
# 核心目标: 保持 384 专家配置与原版一致，适配 8x H100 80GB 显存
#
# 保持与原版一致的配置:
#   - num_experts: 384 (原版一致)
#   - moe_router_topk: 6 (原版一致)
#   - moe_router_topk_scaling_factor: 2.5 (原版一致)
#   - seq_aux_loss + expert_bias (原版一致)
#   - MLA 维度: q_lora=1536, kv_lora=512 等 (原版一致)
#   - GQA: num_query_groups=1 (原版一致)
#   - YaRN: rotary_scaling_factor=16 (原版一致)
#
# 缩减的配置 (适配显存):
#   - hidden_size: 7168 -> 1024 (约 1/7)
#   - num_layers: 61 -> 8 (约 1/7.6，4 dense + 4 MoE)
#   - num_attention_heads: 128 -> 8 (保持 head_dim=128)
#   - ffn_hidden_size: 18432 -> 2816 (SwiGLU)
#   - moe_ffn_hidden_size: 3072 -> 1024 (原版 1/3)
#
# 专家并行策略:
#   - EP=8: 每 GPU 48 专家 (8x H100 80GB)
# ==============================================================================

set -e

source /opt/conda/bin/activate megatron 2>/dev/null || echo "Using system Python"

echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA: $(python -c 'import torch; print(torch.version.cuda)')"
echo "TE: $(python -c 'import transformer_engine; print(transformer_engine.__version__)' 2>/dev/null || echo 'not found')"

MEGATRON_PATH="/ossfs/workspace/muwu/Megatron-LM-core_v0.16.0"
OUTPUT_PATH="/ossfs/workspace/muwu/output/deepseek_v4_384experts"
mkdir -p ${OUTPUT_PATH}

NNODES=${NNODES:-1}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}

DISTRIBUTED_ARGS="
    --nproc_per_node=${NPUS_PER_NODE}
    --nnodes=${NNODES}
    --master_addr=${MASTER_ADDR}
    --master_port=${MASTER_PORT}
"

MODEL_ARGS="
    --num-layers 8
    --hidden-size 1024
    --ffn-hidden-size 2816
    --num-attention-heads 8
    --num-query-groups 1
    --kv-channels 128
    --max-position-embeddings 1048576
    --make-vocab-size-divisible-by 3232
    --position-embedding-type rope
    --rotary-base 10000
    --normalization RMSNorm
    --norm-epsilon 1e-6
    --swiglu
    --untie-embeddings-and-output-weights
    --disable-bias-linear
    --init-method-std 0.02
    --multi-latent-attention
    --q-lora-rank 1536
    --kv-lora-rank 512
    --qk-head-dim 128
    --qk-pos-emb-head-dim 64
    --v-head-dim 128
    --qk-layernorm
    --rotary-scaling-factor 16
    --mscale 1.0
    --mscale-all-dim 1.0
    --num-experts 384
    --moe-layer-freq "[0]*4+[1]*4"
    --moe-ffn-hidden-size 1024
    --moe-shared-expert-intermediate-size 1024
    --moe-shared-expert-overlap
    --moe-router-topk 6
    --moe-router-topk-scaling-factor 2.5
    --moe-router-load-balancing-type seq_aux_loss
    --moe-aux-loss-coeff 1e-4
    --moe-router-score-function sigmoid
    --moe-router-enable-expert-bias
    --moe-router-bias-update-rate 1e-3
    --moe-router-pre-softmax
    --moe-router-dtype fp32
    --moe-router-num-groups 16
    --moe-router-group-topk 2
    --moe-token-dispatcher-type alltoall
    --moe-token-drop-policy probs
    --moe-grouped-gemm
    --mtp-num-layers 1
    --mtp-loss-scaling-factor 0.1
    --attention-dropout 0.0
    --hidden-dropout 0.0
"

TP_SIZE=${TP_SIZE:-1}
EP_SIZE=${EP_SIZE:-8}
PP_SIZE=${PP_SIZE:-1}
CP_SIZE=${CP_SIZE:-1}

TRAINING_ARGS="
    --micro-batch-size 1
    --global-batch-size 8
    --train-samples 10000
    --seq-length 2048
    --tokenizer-type NullTokenizer
    --vocab-size 129280
    --mock-data
    --split 99,1,0
    --optimizer adam
    --adam-beta1 0.9
    --adam-beta2 0.95
    --adam-eps 1e-8
    --lr 3.7e-4
    --min-lr 3.7e-5
    --lr-warmup-init 3.7e-5
    --lr-decay-style cosine
    --lr-warmup-samples 1000
    --lr-decay-samples 8000
    --weight-decay 0.1
    --clip-grad 1.0
    --bf16
    --tensor-model-parallel-size ${TP_SIZE}
    --expert-model-parallel-size ${EP_SIZE}
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-size ${PP_SIZE}
    --context-parallel-size ${CP_SIZE}
    --use-distributed-optimizer
    --recompute-granularity selective
    --moe-layer-recompute
    --save ${OUTPUT_PATH}/checkpoints
    --load ${OUTPUT_PATH}/checkpoints_init
    --save-interval 1000
    --no-save-optim
    --auto-detect-ckpt-format
    --eval-iters 10
    --eval-interval 500
    --log-interval 10
    --log-throughput
    --tensorboard-dir ${OUTPUT_PATH}/tensorboard
    --logging-level 40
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
"

cd ${MEGATRON_PATH}
export PYTHONPATH=${MEGATRON_PATH}:${PYTHONPATH}

echo "=============================================="
echo "DeepSeek-V4 with 384 Experts (Memory Optimized)"
echo "=============================================="
echo "GPUs: ${NNODES}x${NPUS_PER_NODE}=$[NNODES*NPUS_PER_NODE]"
echo "Parallel: TP=${TP_SIZE}, EP=${EP_SIZE}, PP=${PP_SIZE}, CP=${CP_SIZE}"
echo "Experts per GPU: $[384/EP_SIZE]"
echo "Model: 8 layers, 1024 hidden, 384 experts"
echo "MoE: topk=6, scaling=2.5, ffn=1024 (V4 original behavior)"
echo "MLA: q_lora=1536, kv_lora=512 (V4 original)"
echo "=============================================="

torchrun ${DISTRIBUTED_ARGS} pretrain_gpt.py ${MODEL_ARGS} ${TRAINING_ARGS}

#!/bin/bash
# ==============================================================================
# DeepSeek-V4-Pro-Base Scaled-Down Test Run
# ==============================================================================
# Scaled down to fit 4x H100 80GB while preserving all V4 architectural features:
#   - Multi-Latent Attention (MLA) with V4 original dims
#   - Mixture of Experts (MoE) with shared experts
#   - YaRN RoPE Scaling
#   - Multi-Token Prediction (MTP)
#   - Expert-bias-based load balancing (noaux_tc approximation)
#   - seq_aux_loss
#
# Scale factors vs real V4:
#   hidden_size:    7168 -> 2048
#   num_layers:     61   -> 10  (3 dense + 7 MoE)
#   num_heads:      128  -> 16
#   num_experts:    384  -> 16
#   moe_ffn:        3072 -> 1024
#   ffn_hidden:     18432-> 5632
#   MLA dims:       kept at V4 original (q_lora=1536, kv_lora=512,
#                   qk_head=128, rope=64, v_head=128)
#
# Environment: conda megatron (Python 3.12, PyTorch 2.11, TE 2.14, CUDA 12.8)
# Status: VERIFIED - 250 iterations completed successfully on 4x H100 80GB
#   - TE 2.14 auto backend works with MLA (no --attention-backend unfused needed)
#   - Loss dropped from 12.19 to ~0.12 over 250 iterations
#   - Throughput: ~50 TFLOP/s/GPU (steady state)
# ==============================================================================

set -e

# ========================= Conda Environment ===================================
source /opt/conda/bin/activate megatron

echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "TE: $(python -c 'import transformer_engine; print(transformer_engine.__version__)' 2>/dev/null || echo 'not found')"
echo "flash-attn: $(python -c 'import flash_attn; print(flash_attn.__version__)' 2>/dev/null || echo 'not found')"

MEGATRON_PATH="/ossfs/workspace/muwu/Megatron-LM-core_v0.16.0"
OUTPUT_PATH="/ossfs/workspace/muwu/output/deepseek_v4_test"
mkdir -p ${OUTPUT_PATH}

# ========================= Distributed Config ==================================
NNODES=1
NPUS_PER_NODE=4
MASTER_ADDR=localhost
MASTER_PORT=29500

DISTRIBUTED_ARGS="
    --nproc_per_node=${NPUS_PER_NODE} \
    --nnodes=${NNODES} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT}
"

# ========================= Model Arguments ====================================
MODEL_ARGS="
    --num-layers 10
    --hidden-size 2048
    --ffn-hidden-size 5632
    --num-attention-heads 16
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

    --num-experts 16
    --moe-layer-freq [0]*3+[1]*7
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
    --moe-router-num-groups 4
    --moe-router-group-topk 2
    --moe-token-dispatcher-type alltoall
    --moe-token-drop-policy probs
    --moe-grouped-gemm

    --mtp-num-layers 1
    --mtp-loss-scaling-factor 0.1

    --attention-dropout 0.0
    --hidden-dropout 0.0
"

# ========================= Training Arguments ==================================
TRAINING_ARGS="
    --micro-batch-size 1
    --global-batch-size 4
    --train-samples 1000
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
    --lr-warmup-samples 100
    --lr-decay-samples 800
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
    --recompute-modules mlp moe mla_up_proj layernorm
    --moe-layer-recompute

    --save ${OUTPUT_PATH}/checkpoints
    --load ${OUTPUT_PATH}/checkpoints_init
    --save-interval 1000
    --no-save-optim
    --auto-detect-ckpt-format

    --eval-iters 5
    --eval-interval 500

    --log-interval 1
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

# ========================= Launch ==============================================
cd ${MEGATRON_PATH}
export PYTHONPATH=${MEGATRON_PATH}:${PYTHONPATH}

echo "=============================================="
echo "DeepSeek-V4 Test Run (Scaled Down)"
echo "=============================================="
echo "GPUs: ${NPUS_PER_NODE}x H100 80GB"
echo "EP=4, TP=1, PP=1"
echo "MLA dims: qk=128, rope=64, v=128 (V4 original)"
echo "=============================================="

torchrun ${DISTRIBUTED_ARGS} pretrain_gpt.py ${MODEL_ARGS} ${TRAINING_ARGS}
#!/bin/bash
# ==============================================================================
# MoE 性能分析脚本
# 使用 Nsight Systems 分析每层操作时间
# ==============================================================================

set -euo pipefail

# 设置环境
export PATH=/opt/conda/envs/megatron-b200/bin:$PATH
export CONDA_DEFAULT_ENV=megatron-b200
export CUDA_HOME=/opt/conda/envs/megatron-b200
export LD_LIBRARY_PATH=/opt/conda/envs/megatron-b200/lib:${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST="10.0"
export TORCHINDUCTOR_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1

SCENARIO=${1:-test0}
OUTPUT_DIR="/tmp/nsys_${SCENARIO}"

mkdir -p ${OUTPUT_DIR}

echo "Running Nsight Systems profiling for ${SCENARIO}..."
echo "Output: ${OUTPUT_DIR}/trace.qdrep"

# 运行 Nsight Systems
nsys profile \
    -t cuda,nvtx,cudnn,cublas,nvtx \
    -o ${OUTPUT_DIR}/trace \
    --capture-range=cudaProfilerApi \
    --sample=cpu \
    --gpu-metrics-device=all \
    --cuda-memory-usage=true \
    --cuda-core-metrics=true \
    --force-overwrite=true \
    torchrun --nproc_per_node=8 --nnodes=1 \
        --master_addr=localhost --master_port=29500 \
        /ossfs/workspace/Megatron-LM/pretrain_gpt.py \
        --num-layers 8 \
        --hidden-size 2048 \
        --ffn-hidden-size 10240 \
        --num-attention-heads 20 \
        --num-query-groups 20 \
        --kv-channels 1 \
        --max-position-embeddings 2048 \
        --make-vocab-size-divisible-by 1 \
        --position-embedding-type rope \
        --rotary-base 1000000 \
        --normalization RMSNorm \
        --swiglu \
        --untie-embeddings-and-output-weights \
        --disable-bias-linear \
        --init-method-std 0.02 \
        --multi-latent-attention \
        --q-lora-rank 768 \
        --kv-lora-rank 512 \
        --qk-head-dim 192 \
        --qk-pos-emb-head-dim 64 \
        --v-head-dim 256 \
        --qk-layernorm \
        --num-experts 64 \
        --moe-layer-freq "[0]+[1]*7" \
        --moe-ffn-hidden-size 1536 \
        --moe-router-topk 4 \
        --moe-token-dispatcher-type alltoall \
        --moe-grouped-gemm \
        --micro-batch-size 1 \
        --global-batch-size 8 \
        --train-samples 16 \
        --seq-length 2048 \
        --tokenizer-type HuggingFaceTokenizer \
        --tokenizer-model /home/admin/GLM-4.7-Flash \
        --vocab-size 154880 \
        --data-path /home/admin/wiki-data/wiki_text_100k_text_document \
        --split 99,1,0 \
        --load /home/admin/GLM-4.7-Flash \
        --no-load-optim \
        --no-load-rng \
        --lr 1e-4 \
        --bf16 \
        --tensor-model-parallel-size 1 \
        --expert-model-parallel-size 8 \
        --pipeline-model-parallel-size 1 \
        --use-distributed-optimizer \
        --recompute-granularity selective \
        --save-interval 10000 \
        --no-save-optim \
        --eval-iters 0 \
        --eval-interval 10000 \
        --log-interval 1 \
        --use-mcore-models \
        --use-flash-attn \
        --no-check-for-nan-in-loss-and-grad \
        --num-workers 0 \
        --distributed-timeout-minutes 5 \
        --expert-replication-factor ${REPLICATION:-1} \
        --enable-rank-dedup-dispatch \
        --enable-gpu-router \
        --gpu-router-mode ${MODE:-none}

echo ""
echo "=========================================="
echo "分析完成！"
echo "=========================================="
echo ""
echo "查看结果:"
echo "  nsys view ${OUTPUT_DIR}/trace.qdrep"
echo ""
echo "或者使用命令行分析:"
echo "  nsys stats ${OUTPUT_DIR}/trace.qdrep --report gputrace"
echo "  nsys stats ${OUTPUT_DIR}/trace.qdrep --report nvtx"
echo ""
echo "关键指标:"
echo "  - GPU 利用率"
echo "  - 各层前向/后向时间"
echo "  - MoE All-to-All 通信时间"
echo "  - 专家计算时间"
echo "=========================================="
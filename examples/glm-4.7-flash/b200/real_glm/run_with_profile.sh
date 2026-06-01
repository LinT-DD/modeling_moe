#!/bin/bash
# ==============================================================================
# GLM-4.7-Flash Profiling Script
# 用于分析性能瓶颈和 dedup 效果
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

# 启用 MoE 监控
export MOE_MONITOR=1
export MOE_MONITOR_DIR="/tmp/moe_monitor"

# 分析类型: profile (PyTorch Profiler), nsys (Nsight Systems), ncu (Nsight Compute)
ANALYSIS_TYPE=${1:-profile}

NNODES=1
NPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=29500

# 基础参数
BASE_ARGS="
    --num-layers 8
    --hidden-size 2048
    --ffn-hidden-size 10240
    --num-attention-heads 20
    --num-query-groups 20
    --kv-channels 1
    --max-position-embeddings 2048
    --make-vocab-size-divisible-by 1
    --position-embedding-type rope
    --rotary-base 1000000
    --normalization RMSNorm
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
    --num-experts 64
    --moe-layer-freq "[0]+[1]*7"
    --moe-ffn-hidden-size 1536
    --moe-router-topk 4
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --micro-batch-size 1
    --global-batch-size 8
    --train-samples 32
    --seq-length 2048
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model /home/admin/GLM-4.7-Flash
    --vocab-size 154880
    --data-path /home/admin/wiki-data/wiki_text_100k_text_document
    --split 99,1,0
    --load /home/admin/GLM-4.7-Flash
    --no-load-optim
    --no-load-rng
    --lr 1e-4
    --bf16
    --tensor-model-parallel-size 1
    --expert-model-parallel-size 8
    --pipeline-model-parallel-size 1
    --use-distributed-optimizer
    --recompute-granularity selective
    --save-interval 10000
    --no-save-optim
    --eval-iters 0
    --eval-interval 10000
    --log-interval 1
    --use-mcore-models
    --use-flash-attn
    --no-check-for-nan-in-loss-and-grad
    --num-workers 0
    --distributed-timeout-minutes 5
"

# 测试场景
SCENARIO=${2:-test0}

case $SCENARIO in
    test0)
        echo "Running Test 0: No Replication Baseline"
        EXTRA_ARGS="--expert-replication-factor 1"
        ;;
    test1)
        echo "Running Test 1: Expert Replication Only"
        EXTRA_ARGS="--enable-rank-dedup-dispatch --expert-replication-factor 2 --enable-gpu-router --gpu-router-mode none"
        ;;
    test2)
        echo "Running Test 2: Load Only"
        EXTRA_ARGS="--enable-rank-dedup-dispatch --expert-replication-factor 2 --enable-gpu-router --gpu-router-mode load_only"
        ;;
    test3)
        echo "Running Test 3: Comm Load (Our Scheme)"
        EXTRA_ARGS="--enable-rank-dedup-dispatch --expert-replication-factor 2 --enable-gpu-router --gpu-router-mode comm_load --dispatch-alpha 3.074940e-05 --dispatch-beta 1.665900e-12 --comp-coeff 2.012659e-07"
        ;;
    *)
        echo "Unknown scenario: $SCENARIO"
        exit 1
        ;;
esac

OUTPUT_DIR="/tmp/moe_profile_${SCENARIO}"
mkdir -p ${OUTPUT_DIR}

if [ "$ANALYSIS_TYPE" = "profile" ]; then
    echo "Using PyTorch Profiler..."
    export PYTHONPATH=${REPO_ROOT}:${PYTHONPATH}

    python -c "
import os
import torch
import torch.distributed as dist
from pretrain_gpt import get_args
from examples.glm-4.7-flash.real_glm.moe_monitor import get_monitor

# 启用 PyTorch Profiler
with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
    on_trace_ready=torch.profiler.tensorboard_trace_handler('${OUTPUT_DIR}'),
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
    # 运行训练
    import sys
    sys.argv = ['pretrain_gpt.py'] + '''${BASE_ARGS} ${EXTRA_ARGS}'''.split()
    from pretrain_gpt import pretrain
    from model_provider import model_provider
    from gpt_builders import gpt_builder

    pretrain(
        train_valid_test_datasets_provider,
        partial(model_provider, gpt_builder),
        ModelType.encoder_or_decoder,
        forward_step,
    )

    # 打印监控结果
    monitor = get_monitor()
    monitor.print_summary()
    monitor.save_to_file()
"

elif [ "$ANALYSIS_TYPE" = "nsys" ]; then
    echo "Using Nsight Systems..."
    nsys profile -t cuda,nvtx,cudnn,cublas \
        -o ${OUTPUT_DIR}/trace \
        --capture-range=cudaProfilerApi \
        --sample=cpu \
        --gpu-metrics-device=all \
        torchrun --nproc_per_node=${NPUS_PER_NODE} \
            --nnodes=${NNODES} \
            --master_addr=${MASTER_ADDR} \
            --master_port=${MASTER_PORT} \
            ${REPO_ROOT}/pretrain_gpt.py \
            ${BASE_ARGS} ${EXTRA_ARGS}

    echo "Trace saved to ${OUTPUT_DIR}/trace.qdrep"
    echo "View with: nsys view ${OUTPUT_DIR}/trace.qdrep"

elif [ "$ANALYSIS_TYPE" = "ncu" ]; then
    echo "Using Nsight Compute..."
    # 先运行一次获取 kernel 名称
    torchrun --nproc_per_node=1 pretrain_gpt.py ${BASE_ARGS} ${EXTRA_ARGS} 2>&1 | grep -oP "cudaLaunchKernel\[\S+\]" | sort -u > ${OUTPUT_DIR}/kernels.txt

    # 运行 NCu
    ncu --set full \
        --metrics sm__throughput.avg.pct_of_peak_sustained,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,\
dram__bytes.sum,\
smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,\
smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct \
        -o ${OUTPUT_DIR}/ncu_result \
        torchrun --nproc_per_node=${NPUS_PER_NODE} \
            --nnodes=${NNODES} \
            --master_addr=${MASTER_ADDR} \
            --master_port=${MASTER_PORT} \
            ${REPO_ROOT}/pretrain_gpt.py \
            ${BASE_ARGS} ${EXTRA_ARGS}

    echo "NCu result saved to ${OUTPUT_DIR}/ncu_result.ncu-rep"
    echo "View with: ncu-ui ${OUTPUT_DIR}/ncu_result.ncu-rep"

else
    echo "Running without profiling..."
    torchrun --nproc_per_node=${NPUS_PER_NODE} \
        --nnodes=${NNODES} \
        --master_addr=${MASTER_ADDR} \
        --master_port=${MASTER_PORT} \
        ${REPO_ROOT}/pretrain_gpt.py \
        ${BASE_ARGS} ${EXTRA_ARGS}
fi

echo "Done!"
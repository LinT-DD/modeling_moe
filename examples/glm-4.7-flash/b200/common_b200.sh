#!/usr/bin/env bash

setup_b200_env() {
    export CONDA_ENV_DIR="${CONDA_ENV_DIR:-/opt/conda/envs/megatron-b200}"
    export CUDA_HOME="${CUDA_HOME:-/opt/cuda-12.8}"
    export CUDNN_ROOT="${CUDNN_ROOT:-${CONDA_ENV_DIR}/lib/python3.12/site-packages/nvidia/cudnn}"
    export NCCL_ROOT="${NCCL_ROOT:-${CONDA_ENV_DIR}/lib/python3.12/site-packages/nvidia/nccl}"

    export PATH="${CONDA_ENV_DIR}/bin:${CUDA_HOME}/bin:${PATH}"
    export CPATH="${CUDNN_ROOT}/include:${NCCL_ROOT}/include:${CPATH:-}"
    export CPLUS_INCLUDE_PATH="${CUDNN_ROOT}/include:${NCCL_ROOT}/include:${CPLUS_INCLUDE_PATH:-}"
    export C_INCLUDE_PATH="${CUDNN_ROOT}/include:${NCCL_ROOT}/include:${C_INCLUDE_PATH:-}"
    export LIBRARY_PATH="${CUDNN_ROOT}/lib:${NCCL_ROOT}/lib:${LIBRARY_PATH:-}"
    export LD_LIBRARY_PATH="${CONDA_ENV_DIR}/lib:${CONDA_ENV_DIR}/lib/python3.12/site-packages/torch/lib:${CUDA_HOME}/lib64:${CUDNN_ROOT}/lib:${NCCL_ROOT}/lib:${LD_LIBRARY_PATH:-}"

    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-10.0}"
    export CMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-100}"
    export NVTE_CUDA_ARCHS="${NVTE_CUDA_ARCHS:-100}"
    export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
    export MAX_JOBS="${MAX_JOBS:-1}"
    export NVCC_THREADS="${NVCC_THREADS:-1}"
    export TMPDIR="${TMPDIR:-/dev/shm}"

    export REPO_ROOT="${REPO_ROOT:-/ossfs/workspace/muwu/Megatron-LM}"
    export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
}

check_b200_env() {
    echo "CONDA_ENV_DIR=${CONDA_ENV_DIR}"
    echo "CUDA_HOME=${CUDA_HOME}"
    echo "CUDNN_ROOT=${CUDNN_ROOT}"
    echo "NCCL_ROOT=${NCCL_ROOT}"
    echo "python=${CONDA_ENV_DIR}/bin/python"
    echo "REPO_ROOT=${REPO_ROOT}"

    "${CONDA_ENV_DIR}/bin/python" - <<'PY'
import sys
import torch

print("python:", sys.executable)
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("arch list:", torch.cuda.get_arch_list())
print("device:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))
print(torch.ones(1, device="cuda"))

import fused_weight_gradient_mlp_cuda
print("fused_weight_gradient_mlp_cuda ok")

import transformer_engine
print("transformer_engine ok")

import transformer_engine_torch
print("transformer_engine_torch ok")
PY
}

run_glm47_b200() {
    local experiment_name="$1"
    local log_name="$2"
    local output_name="$3"
    local master_port="$4"
    local extra_training_args="$5"
    local post_filter="${6:-}"

    setup_b200_env

    local script_dir
    script_dir="$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)"
    local log_dir="${LOG_DIR:-${script_dir}/log}"
    local output_path="${OUTPUT_PATH:-${REPO_ROOT}/output/${output_name}}"

    mkdir -p "${log_dir}" "${output_path}"
    cd "${REPO_ROOT}"

    echo "========== GLM-4.7-Flash B200: ${experiment_name} =========="
    check_b200_env

    local nnodes="${NNODES:-1}"
    local npus_per_node="${NPUS_PER_NODE:-8}"
    local master_addr="${MASTER_ADDR:-localhost}"
    local distributed_args="
        --nproc_per_node=${npus_per_node}
        --nnodes=${nnodes}
        --master_addr=${master_addr}
        --master_port=${master_port}
    "

    local model_args='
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
    '

    local training_args="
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
        ${extra_training_args}
    "

    echo "LOG_FILE=${log_dir}/${log_name}.log"
    if [ -n "${post_filter}" ]; then
        "${CONDA_ENV_DIR}/bin/python" -m torch.distributed.run ${distributed_args} \
            pretrain_gpt.py ${model_args} ${training_args} \
            2>&1 | tee "${log_dir}/${log_name}.log" | grep -E "${post_filter}" | tail -20
    else
        "${CONDA_ENV_DIR}/bin/python" -m torch.distributed.run ${distributed_args} \
            pretrain_gpt.py ${model_args} ${training_args} \
            2>&1 | tee "${log_dir}/${log_name}.log"
    fi
}

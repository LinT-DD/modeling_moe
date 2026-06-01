#!/bin/bash
# Profiling comparison: load_only vs comm_load vs comm_load_local_first
# Runs each mode with MoE profiling enabled and captures output for analysis.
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

echo ""

    echo "========== Running mode: ${mode} =========="
    echo "Output: ${logfile}"

    torchrun --nproc_per_node=${NPUS_PER_NODE} --nnodes=${NNODES} \
        --master_addr=${MASTER_ADDR} --master_port=${port} \
        pretrain_gpt.py ${MODEL_ARGS} ${COMMON_TRAINING_ARGS} \
        --gpu-router-mode "${mode}" \
        ${extra_args} \
        2>&1 | tee "${logfile}" | { grep -E "MoE profiling|MoE planner|iteration.*time per iteration" || true; } | tail -30

    echo "Mode ${mode} completed. Log saved to ${logfile}"
}

# Test 1: load_only (round-robin, no comm awareness)
run_test "load_only" 29530 ""

# Test 2: comm_load (same as load_only, just computes stats)
run_test "comm_load" 29531 "--dispatch-alpha 1e-5 --dispatch-beta 1e-10 --comp-coeff 1e-5"

# Test 3: comm_load_local_first (prefers local replica)
run_test "comm_load_local_first" 29532 ""

echo ""
echo "========== All profiling tests completed =========="
echo "Logs saved in: ${OUTPUT_DIR}/"
echo ""
echo "To analyze results, run:"
echo "  python3 ${SCRIPT_DIR}/analyze_profiling.py ${OUTPUT_DIR}/"

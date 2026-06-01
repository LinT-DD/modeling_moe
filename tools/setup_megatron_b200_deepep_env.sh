#!/usr/bin/env bash
set -euo pipefail

ENV_PREFIX="${1:-${CONDA_PREFIX:-}}"

if [[ -z "${ENV_PREFIX}" ]]; then
  echo "Usage: $0 /path/to/megatron-b200-conda-env" >&2
  echo "Example: $0 /opt/conda/envs/megatron-b200" >&2
  exit 2
fi

if [[ ! -d "${ENV_PREFIX}" ]]; then
  echo "Conda env prefix does not exist: ${ENV_PREFIX}" >&2
  exit 2
fi

mkdir -p "${ENV_PREFIX}/etc/conda/activate.d" "${ENV_PREFIX}/etc/conda/deactivate.d"

cat > "${ENV_PREFIX}/etc/conda/activate.d/deepep_b200_env.sh" <<'HOOK'
#!/usr/bin/env bash

# DeepEP/Megatron B200 build and runtime defaults.
# This hook is evaluated whenever `conda activate megatron-b200` runs.

export CUDA_HOME="$CONDA_PREFIX"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"
export NVCC="$CONDA_PREFIX/bin/nvcc"
export TORCH_CUDA_ARCH_LIST="10.0"

case ":$PATH:" in
  *":$CONDA_PREFIX/bin:"*) ;;
  *) export PATH="$CONDA_PREFIX/bin:$PATH" ;;
esac

case ":${CPATH:-}:" in
  *":$CONDA_PREFIX/include:"*) ;;
  *) export CPATH="$CONDA_PREFIX/include:${CPATH:-}" ;;
esac

_DEEPEP_NCCL_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/nccl/lib"

if [ -d "$CONDA_PREFIX/lib" ]; then
  case ":${LD_LIBRARY_PATH:-}:" in
    *":$CONDA_PREFIX/lib:"*) ;;
    *) export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" ;;
  esac
fi

if [ -d "$_DEEPEP_NCCL_LIB" ]; then
  case ":${LD_LIBRARY_PATH:-}:" in
    *":$_DEEPEP_NCCL_LIB:"*) ;;
    *) export LD_LIBRARY_PATH="$_DEEPEP_NCCL_LIB:${LD_LIBRARY_PATH:-}" ;;
  esac
  case ":${LIBRARY_PATH:-}:" in
    *":$_DEEPEP_NCCL_LIB:"*) ;;
    *) export LIBRARY_PATH="$_DEEPEP_NCCL_LIB:${LIBRARY_PATH:-}" ;;
  esac
fi

unset _DEEPEP_NCCL_LIB
HOOK

cat > "${ENV_PREFIX}/etc/conda/deactivate.d/deepep_b200_env.sh" <<'HOOK'
#!/usr/bin/env bash

# Keep PATH-like variables intact on deactivate; conda will restore PATH.
unset CUDA_HOME
unset CUDACXX
unset NVCC
unset TORCH_CUDA_ARCH_LIST
HOOK

chmod +x \
  "${ENV_PREFIX}/etc/conda/activate.d/deepep_b200_env.sh" \
  "${ENV_PREFIX}/etc/conda/deactivate.d/deepep_b200_env.sh"

echo "Installed DeepEP B200 conda hooks into: ${ENV_PREFIX}"
echo "Run: conda deactivate && conda activate megatron-b200"
